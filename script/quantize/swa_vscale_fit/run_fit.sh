#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
URL=http://10.222.43.66:3875
MODEL=/mnt/sfs_turbo/models/IQuest-Q1-W8A8C8-SWA-vscale
trap 'echo "$?" > "$ROOT/fit.exit"' EXIT
echo waiting_for_baseline > fit.stage
for ((i=0; i<240; i++)); do
    if curl -fsS --max-time 3 "$URL/health" >/dev/null 2>&1; then break; fi
    sleep 5
done
curl -fsS "$URL/v1/models" > capture-model.json
python3 -c 'import json,sys; assert json.load(open("capture-model.json"))["data"][0]["root"] == sys.argv[1]' "$MODEL"
echo generating > fit.stage
python3 -u generate_records.py --url "$URL" --data data --out records.jsonl --workers 8 > generate.log 2>&1
echo capturing > fit.stage
python3 -u collect_v.py --url "$URL" --root "$ROOT" --input records.jsonl > collect.log 2>&1
echo fitting > fit.stage
OPENBLAS_NUM_THREADS=1 python3 -u fit_scales.py --captures captures --model "$MODEL" --output fitted --workers 12 > fitting.log 2>&1
echo exporting > fit.stage
python3 -u export_scales.py --source "$MODEL" --destination "${MODEL}-fit-v1" --codes fitted/selected.json > export.log 2>&1 &
exportpid=$!
echo scoring_baseline > fit.stage
python3 -u heldout_compare.py --url "$URL" --input records.jsonl --out baseline-nll.json --workers 1 > baseline-nll.log 2>&1
wait "$exportpid"
echo fit_complete > fit.stage
