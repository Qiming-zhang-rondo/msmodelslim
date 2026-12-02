"""Capture deployed pre-cache BF16 V for a single teacher-forced request."""
import json
import os
import re
from pathlib import Path

import numpy as np
import torch

_state = {}
_files = {}
_marker = None
_positions = None
_rank = None


def capture(impl, layer, value, n):
    global _marker, _positions, _rank
    if impl.sliding_window is None or not n:
        return
    root = Path(os.environ["VFIT_RUN"])
    marker = root / "active.json"
    if not marker.exists():
        return
    signature = marker.stat().st_mtime_ns
    if _marker is None or signature != _marker[0]:
        row = json.loads(marker.read_text())
        _marker = (signature, row)
        _positions = np.array(row["positions"], dtype=np.int64)
        _state.clear()
    row = _marker[1]
    name = getattr(layer, "layer_name", "") or getattr(getattr(layer, "quant_method", None), "prefix", "")
    idx = int(re.search(r"layers\.(\d+)\.", name)[1])
    start = _state.get(idx, 0)
    if start >= row["total"]:
        return
    end = min(start + n, row["total"])
    chosen = _positions[(_positions >= start) & (_positions < end)] - start
    if _rank is None:
        from vllm.distributed import get_tensor_model_parallel_rank
        _rank = get_tensor_model_parallel_rank()
    dest = root / "captures" / row["split"] / f"rank{_rank}"
    key = (row["split"], idx)
    if key not in _files:
        dest.mkdir(parents=True, exist_ok=True)
        scale = layer.v_cache_scale_float_reciprocal.detach().float().cpu().reshape(-1).numpy()
        codes = (127 - np.log2(scale)).astype(np.uint8)
        if len(codes) != 128 or not np.array_equal(scale, np.exp2(127 - codes.astype(int))):
            raise ValueError(f"Unexpected runtime V scale for {name}")
        (dest / f"layer{idx}.codes").write_bytes(codes.tobytes())
        _files[key] = (dest / f"layer{idx}.bin").open("ab", buffering=0)
    if len(chosen):
        v = value[:n].reshape(n, -1)
        if v.dtype != torch.bfloat16 or v.shape[1] != 128:
            raise ValueError(f"Unexpected V {v.shape}, {v.dtype}")
        indices = torch.as_tensor(chosen, device=v.device)
        data = torch.index_select(v, 0, indices).detach().to("cpu").contiguous()
        _files[key].write(data.view(torch.int16).numpy().tobytes())
    _state[idx] = end
