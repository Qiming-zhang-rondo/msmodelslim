"""Score identical held-out token sequences on a vLLM /v1/completions endpoint."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
from statistics import mean
import sys
import tempfile
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def sampled_positions(prompt_len, count):
    # Capture onset, progression, termination (when retained), and the first
    # positions crossing the model's 4096-token SWA window.
    positions = {0, 1, 3, 7, 15, 31, 63, count - 1}
    positions.update((count - 1) * i // 4 for i in (1, 2, 3))
    positions.update(4096 - prompt_len + offset for offset in (-1, 0, 1))
    return sorted(i for i in positions if 0 <= i < count)


def score_record(record, endpoint, model, cap, timeout):
    prompt = record["prompt_token_ids"]
    original = record["completion_token_ids"]
    target = original[:cap] if cap else original
    if (not prompt or not target or not isinstance(prompt, list) or not isinstance(original, list)
            or any(type(t) is not int or t < 0 for t in prompt + target)):
        raise ValueError(f"Invalid token sequence for {record['id']}")
    tokens = prompt + target
    data = {"model": model, "prompt": tokens, "add_special_tokens": False,
            "return_token_ids": True, "prompt_logprobs": 1, "temperature": 0,
            "max_tokens": 1, "stream": False}
    req = Request(endpoint, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(req, timeout=timeout) as resp:
            response = json.load(resp)
    except HTTPError as exc:
        raise RuntimeError(f"{record['id']} HTTP {exc.code}: {exc.read(2000).decode(errors='replace')}") from exc
    choice, = response["choices"]
    raw = choice.get("prompt_logprobs")
    if (choice.get("prompt_token_ids") != tokens or response["usage"]["prompt_tokens"] != len(tokens)
            or not isinstance(raw, list) or len(raw) != len(tokens)):
        raise ValueError(f"{record['id']}: expected exact echoed IDs and aligned raw prompt_logprobs")
    nlls, top1_ids = [], []
    for pos, label in enumerate(target, len(prompt)):
        distribution = raw[pos]
        if not distribution or str(label) not in distribution:
            raise ValueError(f"{record['id']}: target {label} missing at position {pos}")
        logp = distribution[str(label)]["logprob"]
        if not math.isfinite(logp) or logp > 1e-6 or logp <= -9999:
            raise ValueError(f"{record['id']}: invalid or clamped target log probability at {pos}: {logp}")
        # With k=1 the only non-target entry, if present, is the engine's
        # top-1 selection. Equal logits can give both entries rank 1.
        others = distribution.keys() - {str(label)}
        top = next(iter(others), str(label))
        if len(others) > 1 or distribution[top]["rank"] != 1:
            raise ValueError(f"{record['id']}: invalid top-1 distribution at {pos}")
        top1_ids.append(int(top))
        nlls.append(-logp)
    return {"id": record["id"], "token_sha256": hashlib.sha256(
                json.dumps(tokens, separators=(",", ":")).encode()).hexdigest(),
            "prompt_length": len(prompt), "original_completion_length": len(original),
            "target_ids": target, "nll": nlls, "top1_ids": top1_ids,
            "sampled_positions": sampled_positions(len(prompt), len(target)),
            "server_model": response.get("model")}


def summarize(rows, sampled=False):
    total_nll, correct, count = 0.0, 0, 0
    for row in rows:
        positions = row["sampled_positions"] if sampled else range(len(row["nll"]))
        for pos in positions:
            total_nll += row["nll"][pos]
            correct += row["top1_ids"][pos] == row["target_ids"][pos]
        count += len(positions)
    return {"tokens": count, "mean_nll": total_nll / count, "top1_target_accuracy": correct / count}


def score(args):
    base = args.url.rstrip("/")
    endpoint = base if base.endswith("/v1/completions") else base + (
        "/completions" if base.endswith("/v1") else "/v1/completions")
    with args.input.open(encoding="utf-8") as stream:
        rows = (json.loads(line) for line in stream if line.strip())
        records = [r for r in rows if r["split"] == "holdout"]
    if args.limit:
        records = records[:args.limit]
    if not records or len({r["id"] for r in records}) != len(records):
        raise ValueError("Expected at least one holdout record and unique holdout IDs")
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(lambda r: score_record(r, endpoint, args.model, args.max_completion_tokens,
                                                   args.timeout), records):
            rows.append(row)
            print(f"Scored {len(rows)}/{len(records)}: {row['id']}, {len(row['nll'])} tokens",
                  file=sys.stderr, flush=True)
    return {"method": "teacher_forced_prefill_prompt_logprobs", "endpoint": endpoint, "model": args.model,
            "max_completion_tokens": args.max_completion_tokens, "records": rows,
            "all": summarize(rows), "sampled": summarize(rows, sampled=True)}


def compare(base, candidate):
    rows = base["records"]
    by_id = {r["id"]: r for r in candidate["records"]}
    if ({r["id"] for r in rows} != set(by_id) or len(rows) != len(by_id)
            or len(candidate["records"]) != len(rows) or not rows):
        raise ValueError("Evaluation record IDs differ, repeat scoring on identical holdouts")
    results = []
    for ref in rows:
        alt = by_id[ref["id"]]
        fields = ("token_sha256", "prompt_length", "target_ids", "sampled_positions")
        if any(ref[k] != alt[k] for k in fields):
            raise ValueError(f"Evaluation token sequences or sampled positions differ: {ref['id']}")
        item = {"id": ref["id"], "token_sha256": ref["token_sha256"]}
        for mode in ("all", "sampled"):
            pp = ref["sampled_positions"] if mode == "sampled" else range(len(ref["target_ids"]))
            deltas = [alt["nll"][p] - ref["nll"][p] for p in pp]
            item[mode] = {"tokens": len(pp), "baseline_mean_nll": mean(ref["nll"][p] for p in pp),
                          "candidate_mean_nll": mean(alt["nll"][p] for p in pp),
                          "delta_mean_nll": mean(deltas),
                          "same_top1": sum(ref["top1_ids"][p] == alt["top1_ids"][p] for p in pp)}
        results.append(item)
    summary = {}
    for mode in ("all", "sampled"):
        ref = summarize(rows, sampled=mode == "sampled")
        alt = summarize(candidate["records"], sampled=mode == "sampled")
        stats = [r[mode] for r in results]
        summary[mode] = {"tokens": ref["tokens"], "baseline_mean_nll": ref["mean_nll"],
                         "candidate_mean_nll": alt["mean_nll"], "delta_mean_nll": alt["mean_nll"] - ref["mean_nll"],
                         "baseline_top1_target_accuracy": ref["top1_target_accuracy"],
                         "candidate_top1_target_accuracy": alt["top1_target_accuracy"],
                         "baseline_candidate_top1_agreement": sum(s["same_top1"] for s in stats) / ref["tokens"],
                         "lower_nll_records": sum(s["delta_mean_nll"] < 0 for s in stats),
                         "tied_nll_records": sum(s["delta_mean_nll"] == 0 for s in stats),
                         "higher_nll_records": sum(s["delta_mean_nll"] > 0 for s in stats)}
    return {"delta_definition": "candidate minus baseline, lower NLL is better",
            "summary": summary, "per_record": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--url", help="vLLM URL, URL/v1, or full /v1/completions URL")
    mode.add_argument("--compare", nargs="+", help="Two score files, baseline then candidate")
    parser.add_argument("--input", type=Path, help="records.jsonl with split and actual request/output token IDs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="IQuest-Q1")
    parser.add_argument("--max-completion-tokens", type=int, default=512, help="Per-record prefix cap, 0 for all")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="Score the first N holdouts, 0 for all")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    if args.compare:
        files = args.compare[0].split(",") if len(args.compare) == 1 else args.compare
        if len(files) != 2 or args.out.resolve() in [Path(p).resolve() for p in files]:
            parser.error("Select two score inputs and a distinct comparison output")
        result = compare(*(json.loads(Path(f).read_text(encoding="utf-8")) for f in files))
        result["score_files"] = files
    else:
        if (not args.input or args.max_completion_tokens < 0 or args.limit < 0 or args.workers < 1
                or args.timeout < 1 or args.out.resolve() == args.input.resolve()):
            parser.error("Invalid scoring arguments; see --help")
        result = score(args)
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=args.out.parent, delete=False) as out:
        json.dump(result, out, ensure_ascii=False, allow_nan=False)
        out.write("\n")
    os.replace(out.name, args.out)
    print(json.dumps(result.get("summary", result.get("all"))))


if __name__ == "__main__":
    main()
