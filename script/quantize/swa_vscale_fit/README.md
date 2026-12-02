# IQuest-Q1 SWA V scale 增量标定

输入为已有 88 层 V scale 的 IQuest-Q1 W8A8C8 权重包。工具仅为 63 个滑窗注意力层选择逐通道 E8M0 码。它读取已经过 W8A8 计算、即将写入 KV cache 的 BF16 V，因此可以直接复用部署权重。

## 数据与采集

1. 使用 `data/fit.jsonl` 的 64 条请求拟合，并在 `data/holdout.jsonl` 的 16 条独立请求上验证。数据来源、拆分与散列在 `data/provenance.json`。用 `generate_records.py` 调基线服务的聊天模板分词和生成接口，保存 prompt 与实际生成的 token ID。
2. 在采集服务的 E4M3 V 写缓存调用前挂接 `v_capture.capture`。66 节点的 `prepare_runtime.py` 会创建独立扩展副本和启动脚本。运行 `collect_v.py` 逐条回放完整 token 序列，采集时独占该服务并关闭前缀缓存。每条请求最多分别取 256 个提示位置、256 个回答位置，另覆盖 4096 窗口边界。采集的是这些文本轨迹在 prefill 回放中的 V。
3. `npu_lut_check.py` 在实际 NPU 上比较 `torch_npu.npu_quantize` 的 FP8 字节和离线选码器的数值表。码值的增减先转成有符号整数再运算。

## 拟合与导出

```bash
python3 fit_scales.py --model "$BASE_MODEL" --captures "$RUN/captures" --output "$RUN/fitted" --workers 12
python3 export_scales.py --source "$BASE_MODEL" --destination "$NEW_MODEL" --codes "$RUN/fitted/selected.json"
```

每个层、TP rank 及通道独立比较原码、原码 +1、+2、−1 和 127。根据拟合样本的 FP8 还原平方误差选码，同误差优先保留原码。留出样本仅用于报告。导出器校验运行包的原始布局，将新码同时写入新目录中的 sidecar 和对应分片，核对改写位置；其他大权重可与父模型共享文件。请将源包和导出的权重包作为只读产物使用。

## 推理精度验证

用 `heldout_compare.py` 在相同 token 上配对比较原模型和候选模型的续写负对数似然。基线本身生成了这些 token，因此该指标有利于度量二者在固定上下文的差异。用 `run_ifbench_ab.sh` 在相同 300 条正式评测题上比较指令遵循得分。`run_fit.sh` 和 `run_pair.sh` 对应本次 66 节点上的运行路径。
