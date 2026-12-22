from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

import pandas as pd

from ..classifiers.common import CSV_ENCODING, SEED, prefer_ipv4, run_info
from ..processing.snapshot import PROCESSED_DIR
from .prompts import CHUNK, CONDITIONS, SIM_DIR, article_inputs, messages, near_duplicate, text_key
from .rounds import RETRIES, Complete, Thread, rejected_by_condition, run_rounds

MODEL = "Qwen/Qwen2.5-7B-Instruct"
TEMPERATURE = 0.8
TOP_P = 0.95
MAX_TOKENS = 6144
MAX_MODEL_LEN = 32768
GPU_MEMORY = 0.6


def vllm_complete(model: str, gpu_memory: float, max_model_len: int, use_schema: bool,
                  repetition_penalty: float = 1.0, temperature: float = TEMPERATURE) -> tuple[Complete, dict]:
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    import vllm
    from vllm import LLM, SamplingParams

    try:
        from vllm.sampling_params import StructuredOutputsParams

        def constrain(schema):
            return {"structured_outputs": StructuredOutputsParams(json=schema)}
    except ImportError:
        from vllm.sampling_params import GuidedDecodingParams

        def constrain(schema):
            return {"guided_decoding": GuidedDecodingParams(json=schema)}

    quantized = any(q in model.lower() for q in ("awq", "gptq"))
    llm = LLM(model=model, dtype="auto" if quantized else "bfloat16", max_model_len=max_model_len,
              gpu_memory_utilization=gpu_memory, seed=SEED)

    def complete(conversations, seeds, schemas):
        params = [SamplingParams(temperature=temperature, top_p=TOP_P, max_tokens=MAX_TOKENS, seed=s,
                                 repetition_penalty=repetition_penalty,
                                 **(constrain(sc) if use_schema else {}))
                  for s, sc in zip(seeds, schemas)]
        outputs = llm.chat(conversations, params, use_tqdm=False)
        return [o.outputs[0].text for o in outputs]

    return complete, {"vllm": vllm.__version__}


def build_threads(args) -> list[Thread]:
    arts = article_inputs()
    if args.max_comments:
        arts = [{**a, "n": min(a["n"], args.max_comments)} for a in arts]
    titles = {}
    if args.titles:
        t = pd.read_csv(args.titles, dtype={"article_id": str}, encoding=CSV_ENCODING)
        titles = dict(zip(t["article_id"], t["title"]))
        arts = [a for a in arts if a["article_id"] in titles]
    if args.ids_from:
        args.ids = sorted(set(args.ids or []) | {x for f in args.ids_from for x in pd.read_csv(
            f, dtype={"article_id": str}, encoding=CSV_ENCODING)["article_id"]})
    if args.ids:
        missing = set(args.ids) - {a["article_id"] for a in arts}
        if missing:
            raise SystemExit(f"not among the simulated articles: {sorted(missing)}")
        arts = [a for a in arts if a["article_id"] in set(args.ids)]
    if args.limit:
        arts = arts[:args.limit]
    return [Thread(a, c, titles.get(a["article_id"]), seed_offset=args.seed_offset) for a in arts
            for c in args.conditions]


def run(args) -> int:
    threads = build_threads(args)
    out = Path(args.out)
    path = out / "threads.jsonl"
    done = set()
    if path.exists():
        with open(path, encoding="utf-8") as f:
            done = {(r["article_id"], r["condition"]) for r in map(json.loads, f)}
    todo = [t for t in threads if t.key not in done]
    chunks = sum(-(-t.article["n"] // CHUNK) for t in todo)
    print(f"{len(threads)} threads ({len(done)} already in {path}); to do {len(todo)} threads, "
          f"{sum(t.article['n'] for t in todo)} comments, {chunks} calls", flush=True)
    if args.dry_run:
        for t in todo[:3]:
            msg = messages(t.article, t.condition, title=t.title)
            print(f"  {t.key}: n={t.article['n']}, first prompt {len(msg[1]['content'].split())} words")
        return 0
    if not todo:
        return 0
    prefer_ipv4()
    began = time.time()
    complete, versions = vllm_complete(args.model, args.gpu_memory, args.max_model_len, not args.no_schema,
                                      args.repetition_penalty, args.temperature)
    out.mkdir(parents=True, exist_ok=True)
    settings = {**run_info(), **versions, "model": args.model, "temperature": args.temperature, "top_p": TOP_P,
                "seed_offset": args.seed_offset, "max_comments": args.max_comments,
                "max_tokens": MAX_TOKENS, "repetition_penalty": args.repetition_penalty,
                "chunk": CHUNK, "retries": RETRIES, "schema": not args.no_schema,
                "conditions": args.conditions, "titles": args.titles, "threads": len(threads)}
    (out / "run.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")

    with open(path, "a", encoding="utf-8") as f:
        def save(t: Thread) -> None:
            f.write(json.dumps(t.record(), ensure_ascii=False) + "\n")
            f.flush()
        reasons = Counter()
        run_rounds(todo, complete, on_finish=save, log=lambda m: print(m, flush=True), reasons=reasons)

    with open(path, encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    settings.update({"finished_at": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": round((time.time() - began) / 60, 1),
                     "failed": sum(r["failed"] is not None for r in records),
                     "retries": sum(r["retries"] for r in records), "records": len(records),
                     "ids_stripped": sum(r.get("ids_stripped", 0) for r in records),
                     "problems_this_run": dict(reasons.most_common()),
                     "rejected_by_condition": rejected_by_condition(records)})
    (out / "run.json").write_text(json.dumps(settings, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: settings[k] for k in ("records", "failed", "retries", "minutes")}), flush=True)
    return 0


def max_depth(comments: list[dict]) -> int:
    parent, best = {c["id"]: c["parent"] for c in comments}, 0
    for c in comments:
        d, p = 1, c["parent"]
        while p:
            d, p = d + 1, parent.get(p)
        best = max(best, d)
    return best


def thread_stats(texts: list[str], parents: list, depth: int) -> dict:
    words = [len(str(x).split()) for x in texts]
    keys = [text_key(x) for x in texts]
    repeats = sum(any(near_duplicate(k, e) for e in keys[:i]) for i, k in enumerate(keys))
    return {"n": len(texts), "reply_ratio": sum(p is not None for p in parents) / len(texts), "max_depth": depth,
            "words_mean": sum(words) / len(words), "words_median": float(pd.Series(words).median()),
            "words_max": max(words), "short_le5": sum(w <= 5 for w in words) / len(words), "repeats": repeats}


def summary(out: str, show: str | None = None) -> int:
    with open(Path(out) / "threads.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    ok = [r for r in records if r["failed"] is None]
    rows = [{"condition": r["condition"], **thread_stats([c["text"] for c in r["comments"]],
                                                         [c["parent"] for c in r["comments"]],
                                                         max_depth(r["comments"]))} for r in ok]
    ids = {r["article_id"] for r in ok}
    comments = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["article_id", "comment_id", "text"])
    comments["article_id"] = comments["article_id"].astype(str)
    threads = pd.read_parquet(PROCESSED_DIR / "threads.parquet", columns=["article_id", "reply_ratio", "max_depth_rec"])
    threads["article_id"] = threads["article_id"].astype(str)
    for aid, g in comments[comments["article_id"].isin(ids)].groupby("article_id"):
        th = threads[threads["article_id"] == aid].iloc[0]
        st = thread_stats(g["text"].tolist(), [None] * len(g), int(th["max_depth_rec"]))
        rows.append({"condition": "real", **st, "reply_ratio": float(th["reply_ratio"])})
    table = pd.DataFrame(rows).groupby("condition").mean().round(2)
    print(f"{len(records)} threads, {len(records) - len(ok)} failed, {sum(r['retries'] for r in records)} retries")
    print(table.to_string())
    ex = pd.read_csv(SIM_DIR / "examples.csv", dtype={"comment_id": str}, encoding=CSV_ENCODING)
    ex_keys = [text_key(x) for x in comments.assign(comment_id=comments["comment_id"].astype(str))
               .merge(ex, on="comment_id")["text"]]
    copied = sum(any(near_duplicate(text_key(c["text"]), k) for k in ex_keys)
                 for r in ok if r["condition"] == "B" for c in r["comments"])
    print(f"condition B comments repeating a style example: {copied}")
    for r in ok:
        if r["article_id"] == show:
            print(f"\n{show} condition {r['condition']}:")
            for c in r["comments"][:8]:
                print(f"  [{c['id']} <- {c['parent']}] {c['text'][:200]}")
    return 0


def download(model: str) -> int:
    prefer_ipv4()
    from huggingface_hub import snapshot_download
    print(snapshot_download(model, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model"]), flush=True)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Generate simulated comment threads with vLLM")
    sub = p.add_subparsers(dest="command", required=True)
    d = sub.add_parser("download", help="download the model into the Hugging Face cache")
    d.add_argument("--model", default=MODEL)
    r = sub.add_parser("run", help="generate threads")
    r.add_argument("--out", required=True)
    r.add_argument("--conditions", nargs="+", default=["A", "B", "C", "D"], choices=CONDITIONS)
    r.add_argument("--ids", nargs="+", help="only these article ids")
    r.add_argument("--ids-from", nargs="+", help="only the article ids listed in these CSV files (column article_id)")
    r.add_argument("--limit", type=int, help="only the first N articles")
    r.add_argument("--titles", help="CSV article_id,title: generate with these headlines (rewrite scenario)")
    r.add_argument("--model", default=MODEL)
    r.add_argument("--gpu-memory", type=float, default=GPU_MEMORY)
    r.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    r.add_argument("--no-schema", action="store_true", help="no constrained JSON decoding")
    r.add_argument("--repetition-penalty", type=float, default=1.0)
    r.add_argument("--temperature", type=float, default=TEMPERATURE)
    r.add_argument("--seed-offset", type=int, default=0, help="k > 0: other sampling seeds (replicates)")
    r.add_argument("--max-comments", type=int, help="cap the comments per thread (rewrite scenario)")
    r.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("summary", help="per-condition thread statistics of a run next to the real threads")
    s.add_argument("--out", required=True)
    s.add_argument("--show", help="print a few comments of this article id")
    a = p.parse_args(argv)
    if a.command == "summary":
        return summary(a.out, a.show)
    return download(a.model) if a.command == "download" else run(a)


if __name__ == "__main__":
    sys.exit(main())
