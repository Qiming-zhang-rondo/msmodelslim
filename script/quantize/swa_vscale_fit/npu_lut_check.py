"""Compare the deployed NPU V quantize call with the saturated E4M3 fitter."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from vfit import CHANNELS, magnitude_payload


def probe():
    # All BF16 normalized values between 2^-12 and 1024, including FP8
    # underflow/underflow ties, subnormals, normal ties, and clipping.
    bits = np.arange((127 - 12) << 7, ((127 + 10) << 7) + 1, dtype=np.uint32)
    magnitudes = np.concatenate(([0.], (bits << 16).view(np.float32))).astype(np.float32)
    signed = np.concatenate((magnitudes, -magnitudes))
    codes = np.resize(np.arange(119, 128), CHANNELS)
    scale = np.exp2(codes - 127)
    v = torch.from_numpy((signed[:, None] * scale).astype(np.float32)).bfloat16()
    real = v.float().numpy()
    normalized = real / scale
    reference = magnitude_payload(np.abs(normalized)).astype(np.uint8) | (np.signbit(real).astype(np.uint8) << 7)
    return v, codes, normalized, reference


def check(device):
    import torch_npu

    v, codes, normalized, reference = probe()
    reciprocal = torch.from_numpy(np.exp2(127 - codes).astype(np.float32)).to(device, dtype=torch.bfloat16)
    observed = []
    for chunk in v.split(512):
        fp8 = torch_npu.npu_quantize(chunk.to(device), reciprocal, None, torch.float8_e4m3fn, -1, False)
        observed.append(fp8.contiguous().view(torch.uint8).cpu().numpy())
    actual = np.concatenate(observed)
    different = actual != reference
    signed_zero_only = different & ((actual & 127) == 0) & ((reference & 127) == 0)
    numerical = different & ~signed_zero_only
    magnitude = np.abs(normalized)
    categories = {
        "exact_zero": magnitude == 0,
        "below_min_normal": (magnitude > 0) & (magnitude < 2.0 ** -6),
        "normal_range": (magnitude >= 2.0 ** -6) & (magnitude <= 448),
        "out_of_range": magnitude > 448,
    }
    examples = []
    for label, mask in categories.items():
        for r, c in np.argwhere(different & mask)[:4]:
            examples.append(dict(region=label, v=float(v[r, c]), code=int(codes[c]),
                                 normalized=float(normalized[r, c]), expected_byte=int(reference[r, c]),
                                 actual_byte=int(actual[r, c])))
    return {
        "device": str(device), "device_name": torch.npu.get_device_name(device),
        "torch": torch.__version__, "torch_npu": getattr(torch_npu, "__version__", None),
        "tested_codes": np.unique(codes).tolist(), "elements": int(actual.size),
        "byte_mismatches": int(different.sum()), "numerical_mismatches": int(numerical.sum()),
        "signed_zero_only": int(signed_zero_only.sum()),
        "regions": {key: {"tested": int(mask.sum()), "numerical_mismatches": int((mask & numerical).sum())}
                    for key, mask in categories.items()},
        "examples": examples,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = check(args.device)
    result = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(result, encoding="utf-8")
    print(result)
    raise SystemExit(2 if report["numerical_mismatches"] else 0)
