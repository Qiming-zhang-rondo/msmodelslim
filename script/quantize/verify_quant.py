#!/usr/bin/env python3
"""量化产物自检：分片、shard 完整性、FA3 描述、fa_v scale 形状。

用法:
    python3 verify_quant.py <量化产物目录> [--mode v1|c8] [--layers 88] [--fa-layers full|all]

`--fa-layers all` 用于本任务的 SWA V-scale 配方（88 层全部带 fa_v.scale）；
默认 `full` 保持仓库原有 25 Full 契约。kv_center 始终只要求 25 个 Full 层。

退出码 0 = 通过，非 0 = 有问题（打印原因）。
"""
import argparse
import glob
import json
import os
import sys

import torch

FULL_ATTN_LAYERS = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49,
                    53, 57, 61, 65, 69, 73, 77, 81, 85, 86, 87]
REQUIRED_FILES = [
    "config.json", "quant_model_description.json",
    "quant_model_weights.safetensors.index.json",
]


def fail(msg):
    print(f"[FAIL] {msg}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--mode", choices=["v1", "c8"], default=None)
    ap.add_argument("--layers", type=int, default=88)
    ap.add_argument("--fa-layers", choices=["full", "all"], default="full")
    args = ap.parse_args()
    d = args.out_dir

    for name in REQUIRED_FILES:
        if not os.path.exists(os.path.join(d, name)):
            fail(f"缺少 {name}")

    with open(os.path.join(d, "quant_model_description.json")) as f:
        desc = json.load(f)

    n_shard = len(glob.glob(os.path.join(d, "quant_model_weights-*-of-*.safetensors")))
    if n_shard == 0:
        fail("没有权重 shard")

    with open(os.path.join(d, "quant_model_weights.safetensors.index.json")) as f:
        idx = json.load(f)
    weight_map = idx.get("weight_map", {})
    if not weight_map:
        fail("index.json 的 weight_map 为空")

    suffix = sorted({v for v in weight_map.values()})
    missing = [s for s in suffix if not os.path.exists(os.path.join(d, s))]
    if missing:
        fail(f"index 引用了不存在的 shard: {missing[:3]}")

    q_keys = [k for k in desc if k.endswith(".weight_scale")]
    if not q_keys:
        fail("没有任何 *.weight_scale，量化描述无效")

    routed = [k for k in weight_map if "routed_experts" in k]
    if not routed:
        fail("没有 routed_experts.* 张量，MoE 专家融合没有写出，vLLM 无法加载")

    print(f"shards        : {n_shard}")
    print(f"desc keys     : {len(desc)}")
    print(f"weight_scale  : {len(q_keys)}")
    print(f"routed_experts: {len(routed)}")

    fa_scale = [k for k in desc if k.endswith(".self_attn.fa_v.scale")]
    fa_layers = sorted({int(k.split(".")[2]) for k in fa_scale})
    full_expected = [l for l in FULL_ATTN_LAYERS if l < args.layers]
    if args.fa_layers == "all":
        expected_fa = list(range(args.layers))
    else:
        expected_fa = full_expected
    if args.mode == "c8":
        if fa_layers != expected_fa:
            fail(f"C8 的 fa_v.scale 层不符: 期望 {len(expected_fa)} 层"
                 f"({args.fa_layers})，实际 {len(fa_layers)} 层，差异 {set(fa_layers) ^ set(expected_fa)}")
        for k in fa_scale:
            if desc[k] not in ("FAQuant", "FLOAT"):
                fail(f"{k} 的 desc 类型异常: {desc[k]}")
        qtypes = [desc[k] for k in desc if k.endswith(".self_attn.quant_type")]
        if len(qtypes) != len(expected_fa):
            fail(f"层的 quant_type 数量不符: {len(qtypes)} != {len(expected_fa)}")
        print(f"fa_v.scale    : {len(fa_scale)} 层（fa-layers={args.fa_layers}）OK")

        center_dir = os.path.join(args.out_dir, "kv_center")
        if not os.path.isdir(center_dir):
            fail("缺少 kv_center/ 目录（K 中心化没有产出，运行时每层都会报错）")
        got = sorted(
            int(name[:-3]) for name in os.listdir(center_dir) if name.endswith(".pt")
        )
        if got != full_expected:
            fail(f"kv_center 层不符: 期望 {len(full_expected)} 个 Full 层"
                 f"，实际 {len(got)} 层，差异 {set(got) ^ set(full_expected)}")
        sample = torch.load(
            os.path.join(center_dir, f"{full_expected[0]}.pt"), weights_only=True
        )
        if sample.ndim != 3 or sample.shape[0] != 2:
            fail(f"kv_center 形状异常: {tuple(sample.shape)}，期望 [2, nkv, head_dim]")
        print(f"kv_center     : {len(got)} 个 Full 层，shape={tuple(sample.shape)} OK")
    else:
        if fa_scale:
            print(f"[WARN] 发现 {len(fa_scale)} 个 fa_v.scale，v1 配方不应有")

    print("[PASS] 产物布局检查通过")


if __name__ == "__main__":
    main()
