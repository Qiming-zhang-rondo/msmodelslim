"""Export the fitted SWA V scales into a separate IQuest-Q1 checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile


INDEX = "quant_model_weights.safetensors.index.json"
SIDECAR = "c8_kv_v_scales.safetensors"
SCALE = re.compile(r"model\.layers\.(\d+)\.self_attn\.fa_v\.scale$")


def read_header(stream):
    size, = struct.unpack("<Q", stream.read(8))
    header = stream.read(size)
    return header, json.loads(header), 8 + size


def export_scales(source, destination, codes_file, metrics_file=None):
    source = source.resolve(strict=True)
    destination = destination.absolute()
    if destination.resolve().is_relative_to(source) or os.path.lexists(destination):
        raise ValueError("Destination must be a new directory outside the source")

    selected_bytes = codes_file.read_bytes()
    codes = json.loads(selected_bytes)
    # This package has Full layers 0, 1, 5, ..., 85, 86, 87.
    swa_layers = {str(i) for first in range(2, 83, 4) for i in range(first, first + 3)}
    if set(codes) != swa_layers:
        raise ValueError("Expected code vectors for exactly the 63 IQuest-Q1 SWA layers")
    updates = {}
    for layer, vector in codes.items():
        if (not isinstance(vector, list) or len(vector) != 1024
                or any(type(v) is not int or not 0 <= v <= 254 for v in vector)):
            raise ValueError(f"Layer {layer} needs 1024 finite E8M0 byte codes")
        updates[f"model.layers.{layer}.self_attn.fa_v.scale"] = bytes(vector)

    weight_map = json.loads((source / INDEX).read_text(encoding="utf-8"))["weight_map"]
    indexed_scales = {k for k in weight_map if SCALE.fullmatch(k)}
    if len(indexed_scales) != 88 or not all(weight_map.get(k) == SIDECAR for k in updates):
        raise ValueError("Source index does not describe the 88-layer SWA-vscale package")
    shards = {Path(v) for v in weight_map.values()}
    edits = {}
    seen = {key: {} for key in updates}
    for relative in sorted(shards):
        with (source / relative).open("rb") as stream:
            _, entries, base = read_header(stream)
            for key in entries.keys() & updates.keys():
                info = entries[key]
                start, stop = info["data_offsets"]
                if (info["dtype"] != "U8" or info["shape"] not in ([1024], [1024, 1])
                        or stop - start != 1024):
                    raise ValueError(f"Unexpected scale layout for {key} in {relative}")
                stream.seek(base + start)
                original = stream.read(1024)
                if len(original) != 1024:
                    raise ValueError(f"Incomplete scale for {key} in {relative}")
                seen[key][relative] = original
                if original != updates[key]:
                    edits.setdefault(relative, []).append((key, base + start, original))
    for key, occurrences in seen.items():
        if (Path(SIDECAR) not in occurrences or len(occurrences) != 2
                or len(set(occurrences.values())) != 1):
            raise ValueError(f"Expected matching sidecar and layer shard payload for {key}")

    if metrics_file is None and codes_file.name == "selected.json":
        sibling = codes_file.with_name("metrics.json")
        if sibling.is_file():
            metrics_file = sibling
    parent_records = []
    # Match lexical paths during cloning so a source shard symlink is materialized
    # as a private file whenever its tensor payload must change.
    def clone_file(src_name, dst_name):
        src, dst = Path(src_name), Path(dst_name)
        relative = src.relative_to(source)
        if src.name in {"full-audit.json", "provenance.json"}:
            record_bytes = src.read_bytes()
            record = json.loads(record_bytes)
            is_audit = src.name == "full-audit.json" and {"per_layer", "swa_layers", "pkg"} <= record.keys()
            is_quant_provenance = src.name == "provenance.json" and {
                "source_repository", "dataset_sha256", "model_path", "output_path",
            } <= record.keys()
            if is_audit or is_quant_provenance:
                if is_audit:
                    audited = {str(row["layer"]) for row in record["per_layer"]
                               if row["layer_type"] == "sliding_attention"}
                    if audited != swa_layers:
                        raise ValueError(f"Source audit has a different SWA layer set: {src}")
                archived = Path("parent-calibration") / relative
                target = staged / archived
                target.parent.mkdir(exist_ok=True, parents=True)
                target.write_bytes(record_bytes)
                parent_records.append({"source_path": str(src), "package_path": archived.as_posix(),
                                       "sha256": hashlib.sha256(record_bytes).hexdigest()})
                return
        if relative in edits:
            if os.name == "posix":
                subprocess.run(["cp", "--reflink=auto", "--", src, dst], check=True)
            else:
                shutil.copyfile(src, dst)
            if dst.samefile(src):
                raise ValueError(f"Private shard copy aliases source: {relative}")
            # A source package may be mounted or installed read-only.
            dst.chmod(dst.stat().st_mode | 0o200)
            with src.open("rb") as original_file, dst.open("r+b") as output:
                if read_header(original_file)[0] != read_header(output)[0]:
                    raise ValueError(f"Changed safetensors header: {relative}")
                if os.fstat(output.fileno()).st_size != os.fstat(original_file.fileno()).st_size:
                    raise ValueError(f"Changed shard length: {relative}")
                for key, position, original in edits[relative]:
                    output.seek(position)
                    if output.read(1024) != original:
                        raise ValueError(f"Unexpected source bytes: {relative} {key}")
                    output.seek(position)
                    output.write(updates[key])
                for key, position, original in edits[relative]:
                    original_file.seek(position)
                    output.seek(position)
                    if output.read(1024) != updates[key] or original_file.read(1024) != original:
                        raise ValueError(f"Scale verification failed: {relative} {key}")
            print(f"Updated {relative}: {len(edits[relative])} tensors", flush=True)
        elif src.is_symlink():
            dst.symlink_to(src.resolve(strict=True))
        elif src.suffix in {".safetensors", ".bin", ".pt"}:
            if src.stat().st_dev == dst.parent.stat().st_dev:
                os.link(src, dst)
            else:
                dst.symlink_to(src)
        else:
            shutil.copy2(src, dst)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".swa-vscale-") as tmp:
        staged = Path(tmp) / "model"
        # Follow directory links (e.g. mtp/) so all weights and companions are
        # available in their original layout. Files are handled by clone_file.
        shutil.copytree(source, staged, copy_function=clone_file)
        fit_dir = staged / "vscale-fit"
        fit_dir.mkdir()
        (fit_dir / "selected.json").write_bytes(selected_bytes)
        provenance = {
            "method": "Static per-channel E8M0 V scales fitted by squared BF16-to-E4M3FN reconstruction error",
            "output_path": str(destination),
            "modified_parameters": "model.layers.<SWA layer>.self_attn.fa_v.scale",
            "swa_layers": sorted(map(int, swa_layers)), "selection_split": "fit",
            "baseline_model": str(source),
            "baseline_files": {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                               for name in (INDEX, SIDECAR)},
            "candidate_sidecar_sha256": hashlib.sha256((staged / SIDECAR).read_bytes()).hexdigest(),
            "selected": {"source_path": str(codes_file.resolve()), "package_path": "vscale-fit/selected.json",
                         "sha256": hashlib.sha256(selected_bytes).hexdigest()},
            "parent_calibration_records": sorted(parent_records, key=lambda item: item["package_path"]),
        }
        if metrics_file is not None:
            metrics_bytes = metrics_file.read_bytes()
            metrics = json.loads(metrics_bytes)
            changed = sum(sum(a != b for a, b in zip(seen[k][Path(SIDECAR)], v)) for k, v in updates.items())
            if metrics["changed_channels"] != changed or metrics["selection_split"] != "fit":
                raise ValueError(f"Metrics disagree with selected codes: {metrics_file}")
            (fit_dir / "metrics.json").write_bytes(metrics_bytes)
            provenance["metrics"] = {"source_path": str(metrics_file.resolve()), "package_path": "vscale-fit/metrics.json",
                                     "sha256": hashlib.sha256(metrics_bytes).hexdigest(), "tokens": metrics["tokens"],
                                     "changed_channels": changed, "candidates": metrics["candidates"]}
        (fit_dir / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        if os.path.lexists(destination):
            raise FileExistsError(destination)
        staged.rename(destination)
    return {"destination": str(destination), "swa_layers": len(updates),
            "changed_layers": sum(next(iter(v.values())) != updates[k] for k, v in seen.items()),
            "changed_files": len(edits), "changed_tensors": sum(map(len, edits.values()))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--codes", type=Path, required=True)
    parser.add_argument("--metrics", type=Path, help="Defaults to metrics.json beside selected.json if present")
    args = parser.parse_args()
    print(json.dumps(export_scales(args.source, args.destination, args.codes, args.metrics)))
