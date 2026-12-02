#!/usr/bin/env bash
# Use the EvalScope 1.14.1 evaluation environment on the jump host.
# bash run_ifbench_ab.sh baseline  /path/to/new-pair http://baseline-host:3875
# bash run_ifbench_ab.sh candidate /path/to/new-pair http://candidate-host:3875
# bash run_ifbench_ab.sh compare   /path/to/new-pair
set -euo pipefail

arm=${1:?expected baseline, candidate or compare}
root=${2:?expected a dedicated output directory for this pair}
case "$arm" in
  baseline|candidate)
    base=${3:?expected the server URL, e.g. http://host:3875}
    base=${base%/}
    base=${base%/v1/chat/completions}
    base=${base%/v1}
    work="$root/$arm"
    eval_bin=${EVALSCOPE_BIN:-evalscope}
    command -v "$eval_bin" >/dev/null
    curl -fsS --max-time 10 "$base/health" >/dev/null
    mkdir -p -- "$root"
    mkdir -- "$work"  # Each arm is a fresh run. Never reuse cached predictions.
    curl -fsS --max-time 20 "$base/v1/models" > "$work/service-models.json"
    generation='{"batch_size":32,"max_tokens":65536,"temperature":1.0,"top_p":0.95,"top_k":20,"stream":true,"timeout":3600000,"seed":42}'
    PYTHONUNBUFFERED=1 "$eval_bin" eval \
      --model "${API_MODEL:-IQuest-Q1}" --model-id IQuest-Q1 --eval-type openai_api \
      --api-url "$base/v1/chat/completions" --api-key EMPTY \
      --datasets ifbench --eval-batch-size 32 --repeats 1 --seed 42 \
      --generation-config "$generation" --work-dir "$work" --no-timestamp \
      2>&1 | tee "$work/eval.log"
    ;;
  compare) ;;
  *) echo "Expected baseline, candidate or compare" >&2; exit 2 ;;
esac

python3 - "$arm" "$root" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

arm, root = sys.argv[1], Path(sys.argv[2])
reference_dataset_hash = "2fa1cf3b0cfe6a622207f6dd380f28de8ecca0186509e61f1a51d2422e55295f"
if arm == "compare":
    def read_arm(name):
        return json.loads((root / name / "paired-scores.json").read_text())

    a, b = read_arm("baseline"), read_arm("candidate")
    if a["dataset_hash"] != b["dataset_hash"] or a["scores"].keys() != b["scores"].keys():
        raise ValueError("The evaluations have different prompt sets")
    rows = {k: [v, b["scores"][k]] for k, v in a["scores"].items()}
    wins = [k for k, pair in rows.items() if pair == [0, 1]]
    losses = [k for k, pair in rows.items() if pair == [1, 0]]
    out = {"n": len(rows), "metric": "prompt_level_strict",
           "baseline_percent": 100 * sum(a["scores"].values()) / len(rows),
           "candidate_percent": 100 * sum(b["scores"].values()) / len(rows),
           "delta_percentage_points": 100 * (len(wins) - len(losses)) / len(rows),
           "candidate_only_pass_ids": wins, "baseline_only_pass_ids": losses,
           "both_pass": sum(v == [1, 1] for v in rows.values()),
           "both_fail": sum(v == [0, 0] for v in rows.values())}
    output = root / "paired-ifbench.json"
else:
    suite = root / arm
    predictions = suite / "predictions/IQuest-Q1/ifbench_default.jsonl"
    reviews = suite / "reviews/IQuest-Q1/ifbench_default.jsonl"
    metadata = {}
    for line in predictions.open(encoding="utf-8"):
        rec = json.loads(line)
        model_output = rec["model_output"]
        if model_output.get("error") or not model_output.get("choices"):
            raise ValueError(f"Invalid endpoint response at index {rec['index']}")
        meta = rec["metadata"]
        key = str(meta["key"])
        if key in metadata:
            raise ValueError(f"Repeated prediction for {key}")
        metadata[key] = {k: meta[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
    digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":")).encode()).hexdigest()
    if len(metadata) != 300 or digest != reference_dataset_hash:
        raise ValueError(f"IFBench prompts or scoring instructions differ from the archived 300: {digest}")
    scores = {}
    for line in reviews.open(encoding="utf-8"):
        row = json.loads(line)["sample_score"]
        key = str(row["sample_metadata"]["key"])
        score = row["score"]
        value = score["value"]["prompt_level_strict"]
        if key in scores or score["status"] != "success" or value not in (0, 1):
            raise ValueError(f"Invalid or repeated review for {key}")
        scores[key] = int(value)
    if scores.keys() != metadata.keys():
        raise ValueError("IFBench prediction and review IDs do not match")
    out = {"dataset_hash": digest, "n": len(scores), "scores": scores, "generation_seed": 42,
           "strict_percent": 100 * sum(scores.values()) / len(scores)}
    output = suite / "paired-scores.json"
with output.open("x", encoding="utf-8") as dest:
    json.dump(out, dest, ensure_ascii=False, indent=2)
    dest.write("\n")
print(f"{output}: {out.get('delta_percentage_points', out.get('strict_percent'))}")
PY
