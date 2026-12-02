"""Fit E8M0 SWA V-cache codes on fit captures and evaluate frozen codes on holdout."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from export_scales import SIDECAR, read_header
from vfit import CHANNELS, CANDIDATES, VHistogram, score


SWA_LAYERS = tuple(layer for first in range(2, 83, 4) for layer in range(first, first + 3))
SPLITS = ("fit", "holdout")
POLICIES = ("baseline", "fitted", "unit")


def read_baseline(model, layers):
    result = {}
    with (model / SIDECAR).open("rb") as handle:
        _, entries, start = read_header(handle)
        for layer in layers:
            key = f"model.layers.{layer}.self_attn.fa_v.scale"
            tensor = entries[key]
            lo, hi = tensor["data_offsets"]
            if (tensor["dtype"] != "U8" or tensor["shape"] not in ([1024], [1024, 1])
                    or hi - lo != 1024):
                raise ValueError(f"Unexpected baseline layout for {key}")
            handle.seek(start + lo)
            codes = np.frombuffer(handle.read(1024), dtype=np.uint8)
            if len(codes) != 1024 or np.any((codes == 0) | (codes == 255)):
                raise ValueError(f"Unexpected baseline payload for {key}")
            result[layer] = codes
    return result


def capture_file(root, split, layer, rank):
    return root / split / f"rank{rank}" / f"layer{layer}.bin"


def validate_captures(root, baseline):
    tokens = {}
    for split in SPLITS:
        for layer, codes in baseline.items():
            for rank in range(8):
                path = capture_file(root, split, layer, rank)
                rows, remainder = divmod(path.stat().st_size, 2 * CHANNELS)
                if (rows == 0 or remainder or rows != tokens.setdefault(split, rows)):
                    raise ValueError(f"Invalid or inconsistent {split} token count in {path} ({rows})")
                code_path = path.with_suffix(".codes")
                if code_path.exists() and code_path.read_bytes() != codes.reshape(8, CHANNELS)[rank].tobytes():
                    raise ValueError(f"Captured channel codes disagree with rank order: {code_path}")
    return tokens


def run_group(task, root):
    layer, rank, baseline = task
    stats_by_split = {}
    col = np.arange(CHANNELS)
    for split in SPLITS:
        hist = VHistogram()
        path = capture_file(root, split, layer, rank)
        raw = np.memmap(path, dtype="<u2", mode="r").reshape(-1, CHANNELS)
        hist.update(raw)
        stats = score(hist, baseline)
        if split == "fit":
            choice = np.argmin(stats["delta_sse"], axis=0)
            selected = stats["codes"][choice, col].tolist()
        summary = {}
        for name, index in zip(POLICIES, (0, choice, len(CANDIDATES) - 1)):
            summary[name] = {
                "values": int(raw.size),
                "sse": float(stats["sse"][index, col].sum()),
                "delta_sse": float(stats["delta_sse"][index, col].sum()),
                "clipped": int(stats["clipped"][index, col].sum()),
                "nonzero_to_zero": int(stats["zero"][index, col].sum()),
            }
        stats_by_split[split] = summary
    return layer, rank, selected, stats_by_split


def combine(parts):
    totals = {}
    for split in SPLITS:
        totals[split] = {}
        for policy in POLICIES:
            items = [part[split][policy] for part in parts]
            result = {key: sum(item[key] for item in items)
                      for key in ("values", "sse", "delta_sse", "clipped", "nonzero_to_zero")}
            result["mse"] = result["sse"] / result["values"]
            result["delta_mse_vs_baseline"] = result["delta_sse"] / result["values"]
            totals[split][policy] = result
    return totals


def report_markdown(report):
    lines = ["# SWA V 通道标定", "",
             f"每个通道用 {report['tokens']['fit']:,} 个样本拟合，用 {report['tokens']['holdout']:,} 个独立记录的样本评估。",
             f"共 {len(report['groups'])} 个层和 TP rank 组合，{report['changed_channels']:,} 个通道更换了 E8M0 码。",
             "", "## 留出集总体结果", "",
             "| 配置 | 重建 MSE | 与原码的配对 MSE 差 | 超出有限范围 | 非零变零 |",
             "|---|---:|---:|---:|---:|"]
    names = dict(baseline="原码", fitted="按拟合集选择", unit="scale=1")
    for key, data in report["overall"]["holdout"].items():
        lines.append(f"| {names[key]} | {data['mse']:.10g} | {data['delta_mse_vs_baseline']:+.8g} "
                     f"| {data['clipped']:,} | {data['nonzero_to_zero']:,} |")
    lines += ["", "## 各 SWA 层留出集结果", "",
              "| 层 | 更改通道 | 原码 MSE | 拟合 MSE | scale=1 MSE | 拟合后的超界数 | 拟合后的非零变零数 |",
              "|---:|---:|---:|---:|---:|---:|---:|"]
    for layer, info in report["layers"].items():
        data = info["holdout"]
        lines.append(f"| {layer} | {info['changed_channels']} | {data['baseline']['mse']:.8g} "
                     f"| {data['fitted']['mse']:.8g} | {data['unit']['mse']:.8g} "
                     f"| {data['fitted']['clipped']:,} | {data['fitted']['nonzero_to_zero']:,} |")
    return "\n".join(lines) + "\n"


def fit(captures, model, output, workers=8, layers=SWA_LAYERS):
    baseline = read_baseline(model, layers)
    tokens = validate_captures(captures, baseline)
    tasks = [(layer, rank, baseline[layer].reshape(8, CHANNELS)[rank])
             for layer in layers for rank in range(8)]
    worker = partial(run_group, root=captures)
    if workers == 1:
        rows = list(map(worker, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(worker, tasks, chunksize=1))

    selected = {str(layer): [] for layer in layers}
    groups, layer_results = {}, {}
    for layer, rank, codes, metrics in rows:
        selected[str(layer)].extend(codes)
        groups[f"{layer}/{rank}"] = combine([metrics])
    for layer in layers:
        result = combine([groups[f"{layer}/{rank}"] for rank in range(8)])
        result["changed_channels"] = int(np.count_nonzero(np.array(selected[str(layer)]) != baseline[layer]))
        layer_results[str(layer)] = result
    report = {
        "model": str(model), "captures": str(captures), "tokens": tokens,
        "candidates": list(CANDIDATES), "selection_split": "fit",
        "changed_channels": sum(x["changed_channels"] for x in layer_results.values()),
        "overall": combine(list(layer_results.values())), "layers": layer_results, "groups": groups,
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "selected.json").write_text(json.dumps(selected), encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "metrics.md").write_text(report_markdown(report), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = fit(args.captures, args.model, args.output, args.workers)
    print(json.dumps({k: result[k] for k in ("tokens", "changed_channels", "overall")}), flush=True)
