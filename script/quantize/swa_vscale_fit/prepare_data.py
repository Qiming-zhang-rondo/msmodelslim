"""Build fixed prompt-only calibration and held-out sets for SWA V fitting."""
import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


IF = "allenai/IF_multi_constraints_upto5"
LONG = "zai-org/LongAlign-10k"
MATH = "allenai/tulu-3-sft-personas-math"
COT = "https://raw.githubusercontent.com/Ascend/msmodelslim/master/lab_calib/qwen3_cot_w4a4.json"
COT_SHA = "91ed6009558f86319c25b03f0821a4ea528324e6527e8a45e5b61e48426d54ab"
SEED = 20261127


def fetch(url):
    for attempt in range(3):
        try:
            with urlopen(Request(url, headers={"User-Agent": "swa-v-calibration/1"}), timeout=60) as resp:
                return resp.read()
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def get_rows(job):
    repo, offset, length = job
    query = urlencode(dict(dataset=repo, config="default", split="train", offset=offset, length=length))
    rows = json.loads(fetch("https://datasets-server.huggingface.co/rows?" + query))["rows"]
    return [(repo, r["row_idx"], r["row"]) for r in rows if not r["truncated_cells"]]


def record(source, key, group, idx, content):
    return dict(id=f"{group}-{idx}", group=group, source=source, source_id=str(key),
                messages=[dict(role="user", content=content.strip())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cot", type=Path, help="Original lab_calib/qwen3_cot_w4a4.json")
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("data"))
    args = parser.parse_args()
    cot_bytes = args.cot.read_bytes() if args.cot else fetch(COT)
    if hashlib.sha256(cot_bytes).hexdigest() != COT_SHA:
        raise ValueError("Expected the recorded 42-prompt baseline source")
    cot = []
    for i, s in enumerate(json.loads(cot_bytes)):
        match = re.search(r"^### Answer:[^\r\n]*", s, re.M)
        if match:
            cot.append(record("msmodelslim/qwen3_cot_w4a4.json", i, "code", i,
                              s[:match.end()].removeprefix("### Question:").strip()))

    groups = {"instruction": [], "long": [], "math": [], "code": cot}
    jobs = [(IF, offset, 12) for offset in (523, 6538, 17710, 39114, 50832, 73180, 89234)]
    jobs += [(LONG, offset, 7) for offset in (30, 200, 913, 1634, 2928, 4313, 5588, 6744, 7652, 9066)]
    jobs += [(MATH, offset, 7) for offset in (245, 3372, 8651, 13131)]
    seen = set()
    with ThreadPoolExecutor(max_workers=6) as executor:
        for page in executor.map(get_rows, jobs):
            for repo, idx, r in page:
                group = {IF: "instruction", LONG: "long", MATH: "math"}[repo]
                key = str(r["key"] if repo == IF else r["id"])
                content = r["messages"][0]["content"]
                if repo == LONG and not (6000 <= r["length"] <= 18000 and 10000 <= len(content) <= 62500):
                    continue
                if len(content.strip()) < 40:
                    continue
                prefix = " ".join(content.lower().split())[:1024]
                if (repo, key) in seen or prefix in seen:
                    continue
                seen.update(((repo, key), prefix))
                row = record(repo, key, group, idx, content)
                if repo == LONG:
                    row["source_sequence_length"] = r["length"]
                groups[group].append(row)
    rng = random.Random(SEED)
    fit, holdout = [], []
    for group, (nfit, nval) in {"instruction": (32, 8), "math": (8, 4),
                                "code": (8, 0), "long": (16, 4)}.items():
        pool = groups[group]
        if len(pool) < nfit + nval:
            raise RuntimeError(f"Insufficient {group}: {len(pool)} for {nfit} + {nval}")
        rng.shuffle(pool)
        fit.extend(pool[:nfit])
        holdout.extend(pool[nfit:nfit+nval])
    args.out.mkdir(parents=True, exist_ok=True)
    summary = {"seed": SEED, "cot_sha256": COT_SHA, "hf_configuration": "default",
               "hf_split": "train", "page_requests": jobs, "splits": {}}
    for name, rows in (("fit", fit), ("holdout", holdout)):
        rng.shuffle(rows)
        output = args.out / (name + ".jsonl")
        payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
        output.write_bytes(payload)
        summary["splits"][name] = dict(groups=dict(Counter(r["group"] for r in rows)),
                                       sha256=hashlib.sha256(payload).hexdigest(), rows=len(rows))
    (args.out / "provenance.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary["splits"], indent=2))


if __name__ == "__main__":
    main()
