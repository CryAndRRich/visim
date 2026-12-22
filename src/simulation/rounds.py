from __future__ import annotations

import hashlib
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable

from ..classifiers.common import SEED
from .prompts import CHUNK, SCHEMA, messages, strip_ids, validate

RETRIES = 5
PROBLEM_AT = re.compile(r"comment (\d+):")
Complete = Callable[[list, list, list], list]


@dataclass
class Thread:
    article: dict
    condition: str
    title: str | None = None
    comments: list = field(default_factory=list)
    retries: int = 0
    ids_stripped: int = 0
    attempt: int = 0
    failed: list | None = None
    seed_offset: int = 0
    rejected: Counter = field(default_factory=Counter)

    @property
    def key(self) -> tuple:
        return self.article["article_id"], self.condition

    @property
    def finished(self) -> bool:
        return self.failed is not None or len(self.comments) >= self.article["n"]

    def record(self) -> dict:
        return {"article_id": self.article["article_id"], "condition": self.condition, "title": self.title,
                "n": self.article["n"], "comments": self.comments, "retries": self.retries,
                "ids_stripped": self.ids_stripped, "failed": self.failed, "seed_offset": self.seed_offset,
                "rejected": dict(self.rejected)}


def chunk_seed(thread: Thread, start: int) -> int:
    text = f"{SEED}|{thread.article['article_id']}|{thread.condition}|{thread.title}|{start}|{thread.attempt}"
    if thread.seed_offset:
        text += f"|r{thread.seed_offset}"
    return int(hashlib.sha256(text.encode()).hexdigest()[:8], 16)


def chunk_schema(start: int, count: int) -> dict:
    items = SCHEMA["properties"]["comments"]
    return {**SCHEMA, "properties": {"comments": {**items, "minItems": count, "maxItems": count}}}


def keep_valid(comments: list, problems: list[str], start: int, count: int) -> list[dict]:
    if "invalid json" in problems:
        return []
    bad = {int(m.group(1)) for m in map(PROBLEM_AT.match, problems) if m}
    kept, new_id, dropped = [], {}, set()
    for i, c in enumerate(comments[:count]):
        if i in bad or not isinstance(c, dict) or c.get("parent") in dropped:
            if isinstance(c, dict):
                dropped.add(c.get("id"))
            continue
        nid = f"c{start + len(kept)}"
        new_id[c["id"]] = nid
        kept.append({"id": nid, "parent": new_id.get(c["parent"], c["parent"]), "text": c["text"]})
    return kept


def run_rounds(threads: list[Thread], complete: Complete, on_finish: Callable[[Thread], None] = lambda t: None,
               log: Callable[[str], None] = print, reasons: Counter | None = None) -> None:
    round_no = 0
    reasons = Counter() if reasons is None else reasons
    while True:
        active = [t for t in threads if not t.finished]
        if not active:
            return
        round_no += 1
        jobs = []
        for t in active:
            start = len(t.comments) + 1
            count = min(CHUNK, t.article["n"] - start + 1)
            conv = messages(t.article, t.condition, start=start, count=count, previous=t.comments or None,
                            title=t.title)
            jobs.append((t, start, count, conv, chunk_seed(t, start)))
        began = time.time()
        raws = complete([j[3] for j in jobs], [j[4] for j in jobs], [chunk_schema(j[1], j[2]) for j in jobs])
        bad = 0
        for (t, start, count, _, _), raw in zip(jobs, raws):
            comments, problems = validate(raw, count, start, {c["id"] for c in t.comments},
                                          [c["text"] for c in t.comments])
            kept = keep_valid(comments, problems, start, count)
            for c in kept:
                text, stripped = strip_ids(str(c["text"]))
                t.ids_stripped += stripped
                t.comments.append({"id": c["id"], "parent": c["parent"], "text": text})
            for problem in problems:
                reasons[PROBLEM_AT.sub("", problem).strip()] += 1
                t.rejected[PROBLEM_AT.sub("", problem).strip()] += 1
            if problems:
                bad += 1
                t.retries += 1
            if kept:
                t.attempt = 0
            elif problems:
                t.attempt += 1
                if t.attempt > RETRIES:
                    t.failed = problems[:5]
            if t.finished:
                on_finish(t)
        done = sum(t.finished for t in threads)
        log(f"round {round_no}: {len(jobs)} chunks, {bad} cut or rejected, {time.time() - began:.0f} s; "
            f"{done}/{len(threads)} threads finished; problems so far {dict(reasons.most_common(4))}")


def rejected_by_condition(records: list[dict]) -> dict:
    out = {}
    for r in records:
        o = out.setdefault(r["condition"], {"threads": 0, "failed": 0, "retries": 0, "ids_stripped": 0,
                                            "rejected": Counter()})
        o["threads"] += 1
        o["failed"] += r.get("failed") is not None
        o["retries"] += r.get("retries", 0)
        o["ids_stripped"] += r.get("ids_stripped", 0)
        o["rejected"].update(r.get("rejected") or {})
    return {k: {**v, "rejected": dict(v["rejected"].most_common())} for k, v in sorted(out.items())}
