#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
BASE=/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-SWA-vscale
OUT=/mnt/sfs_turbo/hxd/eval/results/swa_vscale_fit_v1_20261127
URL=http://10.222.43.66:3875
CTR=afde3922f13c
trap 'echo "$?" > "$ROOT/pair.exit"' EXIT
echo waiting_for_fit > pair.stage
while [[ ! -f fit.exit ]]; do sleep 10; done
[[ "$(cat fit.exit)" == 0 && -f baseline-nll.json && -d "${BASE}-fit-v1" ]]
mkdir -p "$OUT"
check_model() {
    curl -fsS "$URL/v1/models" | python3 -c 'import sys,json; assert json.load(sys.stdin)["data"][0]["root"] == sys.argv[1]' "$1"
}
check_model "$BASE"
echo baseline_ifbench > pair.stage
bash run_ifbench_ab.sh baseline "$OUT/ifbench" "$URL" > baseline-ifbench.log 2>&1
echo loading_candidate > pair.stage
python3 stop_listener.py "$BASE" stopped-calibration.json
docker exec "$CTR" bash -c "source /usr/local/Ascend/cann/set_env.sh; bash '$ROOT/start-candidate.sh'"
for ((i=0; i<540; i++)); do
    if curl -fsS --max-time 3 "$URL/health" >/dev/null 2>&1; then break; fi
    sleep 5
done
check_model "${BASE}-fit-v1"
echo candidate_nll > pair.stage
docker exec "$CTR" bash -c "cd '$ROOT'; python3 heldout_compare.py --url '$URL' --input records.jsonl --out candidate-nll.json --workers 1 && python3 heldout_compare.py --compare baseline-nll.json candidate-nll.json --out paired-nll.json" > candidate-nll.log 2>&1
echo candidate_ifbench > pair.stage
bash run_ifbench_ab.sh candidate "$OUT/ifbench" "$URL" > candidate-ifbench.log 2>&1
bash run_ifbench_ab.sh compare "$OUT/ifbench"
cp paired-nll.json baseline-nll.json candidate-nll.json npu_lut_check.json "$OUT/"
cp fitted/metrics.json fitted/metrics.md "$OUT/"
echo complete > pair.stage
