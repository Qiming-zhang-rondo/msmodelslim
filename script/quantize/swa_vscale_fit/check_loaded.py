"""Compare all actual TP scale bytes and reciprocals with the exported checkpoint."""
import argparse
import json
from pathlib import Path
import re
import struct

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("audit", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
with (args.model / "c8_kv_v_scales.safetensors").open("rb") as f:
    size = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(size))
    seen = set()
    for rank in range(8):
        for line in (args.audit / f"rank{rank}.jsonl").read_text().splitlines():
            row = json.loads(line)
            layer = int(re.search(r"layers\.(\d+)\.", row["prefix"])[1])
            slot = layer, rank
            if slot in seen or row["rank"] != rank:
                raise ValueError(f"Duplicate or misassigned rank {slot}")
            key = f"model.layers.{layer}.self_attn.fa_v.scale"
            offset = header[key]["data_offsets"][0]
            f.seek(8 + size + offset + rank * 128)
            codes = list(f.read(128))
            if row["before"] != codes or row["after"] != codes:
                raise ValueError(f"Scale codes differ for {slot}")
            if row["reciprocal"] != [2.0 ** (127 - c) for c in codes]:
                raise ValueError(f"Quantization multipliers differ for {slot}")
            seen.add(slot)
if seen != {(l, r) for l in range(88) for r in range(8)}:
    raise ValueError("Incomplete runtime scale coverage")
result = dict(model=str(args.model), matched_layer_rank_pairs=len(seen),
              matched_channels=len(seen) * 128, all_runtime_reciprocals_match=True)
args.out.write_text(json.dumps(result, indent=2))
print(json.dumps(result))
