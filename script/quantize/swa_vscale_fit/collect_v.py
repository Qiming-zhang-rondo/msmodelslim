"""Replay fixed baseline trajectories, sampling prompt and continuation separately."""
import argparse
import json
import os
import urllib.request
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--url", default="http://10.222.43.66:3875")
    ap.add_argument("--input", type=Path, required=True)
    args = ap.parse_args()
    captures = args.root / "captures"
    active = args.root / "active.json"
    journal = args.root / "capture-journal.jsonl"
    active.unlink(missing_ok=True)
    records = [json.loads(x) for x in args.input.read_text().splitlines() if x.strip()]
    done = [json.loads(x) for x in journal.read_text().splitlines()] if journal.exists() else []
    if any(a["id"] != b["id"] for a,b in zip(done, records)) or len(done)>len(records):
        raise ValueError("Capture journal does not match input records")
    totals = {s: sum(x["rows"] for x in done if x["split"] == s) for s in ("fit","holdout")}
    def check(split, total):
        files = list((captures / split).glob("rank*/layer*.bin"))
        if (total and len(files) != 8*63) or any(f.stat().st_size != total*256 for f in files):
            from collections import Counter
            raise ValueError(f"{split} expected 504 layer/ranks, {total} rows; found {len(files)}, "
                             f"row counts {Counter(f.stat().st_size//256 for f in files)}")
    for split, total in totals.items():
        check(split, total)
    for rec in records[len(done):]:
        p, c = rec["prompt_token_ids"], rec["completion_token_ids"]
        seq = p + c
        # At most 256 prompt rows and 256 generated rows per request.
        # Keep both sides of the 4096 boundary for requests that reach it.
        pos = set(np.linspace(0,len(p)-1,min(256,len(p)),dtype=int).tolist())
        pos.update(np.linspace(len(p),len(seq)-1,min(256,len(c)),dtype=int).tolist())
        pos.update(i for i in (4094,4095,4096,4097) if i < len(seq))
        split = rec["split"]
        entry = dict(id=rec["id"],split=split,total=len(seq),positions=sorted(pos))
        tmp = active.with_suffix(".tmp")
        tmp.write_text(json.dumps(entry))
        os.replace(tmp,active)
        try:
            payload = dict(model="IQuest-Q1", prompt=seq, temperature=0,max_tokens=1)
            request=urllib.request.Request(args.url+"/v1/completions",json.dumps(payload).encode(),
                                           headers={"Content-Type":"application/json"})
            with urllib.request.urlopen(request,timeout=600) as response:
                result=json.load(response)
            if result["usage"]["prompt_tokens"] != len(seq):
                raise ValueError(f"Token count mismatch for {rec['id']}")
        finally:
            active.unlink(missing_ok=True)
        totals[split] += len(pos)
        check(split,totals[split])
        item=dict(id=rec["id"],split=split,rows=len(pos),prompt=len(p),generated=len(c))
        with journal.open("a") as out:
            print(json.dumps(item),file=out)
        print(json.dumps(item),flush=True)


if __name__ == "__main__":
    main()
