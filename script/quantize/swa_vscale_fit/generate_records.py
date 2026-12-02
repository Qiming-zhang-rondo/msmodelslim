"""Generate replayable prompt/completion token IDs from the baseline vLLM service."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def post(url, body, timeout):
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as exc:
        detail = exc.read(2048).decode(errors="replace")
        raise RuntimeError(f"{url} returned HTTP {exc.code}: {detail}") from exc


def generate(row, params, signature, args):
    tokenized = post(args.url + "/tokenize", {"model": args.model, "messages": row["messages"],
                                             "add_generation_prompt": True}, args.timeout)
    prompt = tokenized["tokens"]
    if not prompt or any(type(t) is not int or t < 0 for t in prompt):
        raise ValueError(f"Invalid /tokenize response for {row['id']}")
    response = post(args.url + "/v1/completions", {
        **params, "prompt": prompt, "add_special_tokens": False,
        "return_token_ids": True, "stream": False, "ignore_eos": False
    }, args.timeout)
    choice = response["choices"][0]
    tokens = choice.get("token_ids")
    usage = response["usage"]
    if (not tokens or any(type(t) is not int or t < 0 for t in tokens)
            or len(tokens) != usage["completion_tokens"] or len(prompt) != usage["prompt_tokens"]
            or (choice.get("prompt_token_ids") is not None and choice["prompt_token_ids"] != prompt)):
        raise ValueError(f"Service token IDs and usage differ for {row['id']}")
    if choice.get("finish_reason") not in ("length", "stop"):
        raise ValueError(f"Unexpected finish reason for {row['id']}: {choice.get('finish_reason')!r}")
    return {"id": row["id"], "group": row["group"], "split": row["split"],
            "prompt_token_ids": prompt, "completion_token_ids": tokens,
            "finish_reason": choice["finish_reason"], "generation": params,
            "request_sha256": signature}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--out", type=Path, default=Path("records.jsonl"))
    parser.add_argument("--url", default="http://127.0.0.1:3875")
    parser.add_argument("--model", default="IQuest-Q1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=3600)
    parser.add_argument("--short-max", type=int, default=256)
    parser.add_argument("--reasoning-max", type=int, default=1024)
    parser.add_argument("--long-decode-max", type=int, default=4608)
    parser.add_argument("--long-fit", type=int, default=2)
    parser.add_argument("--long-holdout", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261127)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=20)
    args = parser.parse_args()
    args.url = args.url.rstrip("/").removesuffix("/v1")
    if min(args.workers, args.timeout, args.short_max, args.reasoning_max, args.long_decode_max) < 1:
        parser.error("workers, timeout and token budgets must be positive")
    plans = {}
    for split, nlong in (("fit", args.long_fit), ("holdout", args.long_holdout)):
        rows = [json.loads(line) for line in (args.data / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()]
        reasoning = [r["id"] for r in rows if r["group"] in ("math", "code")]
        if nlong < 0 or nlong > len(reasoning):
            parser.error(f"{split} has {len(reasoning)} requests eligible for long decode; requested {nlong}")
        long_decode = set(reasoning[:nlong])
        for row in rows:
            rid = row["id"]
            if rid in plans:
                raise ValueError(f"Duplicate request ID {rid}")
            row["split"] = split
            max_tokens = args.reasoning_max if rid in reasoning else args.short_max
            if rid in long_decode:
                max_tokens = args.long_decode_max
            seed = (args.seed + int.from_bytes(hashlib.sha256(rid.encode()).digest()[:4], "big")) % 2**31
            params = {"model": args.model, "max_tokens": max_tokens, "temperature": args.temperature,
                      "top_p": args.top_p, "top_k": args.top_k, "seed": seed}
            sig = hashlib.sha256(json.dumps([split, row["messages"], params], sort_keys=True).encode()).hexdigest()
            plans[rid] = row, params, sig

    args.out.parent.mkdir(parents=True, exist_ok=True)
    complete = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            saved = json.loads(line)
            rid = saved["id"]
            if rid not in plans or saved["request_sha256"] != plans[rid][2] or rid in complete:
                raise ValueError(f"Resume mismatch for request {rid} in {args.out}; use a different --out")
            complete[rid] = saved
    print(f"{len(complete)} resumed, {len(plans)-len(complete)} pending", flush=True)
    failed = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        requests = {pool.submit(generate, *plan, args): rid for rid, plan in plans.items() if rid not in complete}
        for future in as_completed(requests):
            rid = requests[future]
            try:
                result = future.result()
            except Exception as exc:
                failed.append(rid)
                print(f"{rid}: {exc}", file=sys.stderr, flush=True)
                continue
            complete[rid] = result
            tmp = args.out.with_name(args.out.name + ".tmp")
            with tmp.open("w", encoding="utf-8") as stream:
                for source_id in plans:
                    if source_id in complete:
                        stream.write(json.dumps(complete[source_id], separators=(",", ":")) + "\n")
            os.replace(tmp, args.out)
            print(f"{len(complete)}/{len(plans)} {rid} {len(result['prompt_token_ids'])}+"
                  f"{len(result['completion_token_ids'])} {result['finish_reason']}", flush=True)
    if failed:
        raise SystemExit(f"{len(failed)} requests failed. Rerun the same command to resume.")


if __name__ == "__main__":
    main()
