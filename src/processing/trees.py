from __future__ import annotations

from collections import defaultdict
from typing import Iterable

ROOT = 0


def _time_key(c: dict) -> tuple:
    return (c["created_at"], c["comment_id"])


def _thread_roots(comments: list) -> tuple[dict, int]:
    ids = {c["comment_id"] for c in comments}
    roots, orphans = {}, 0
    for c in comments:
        if c["is_reply"] and c["parent_id"] in ids and c["parent_id"] != c["comment_id"]:
            roots[c["comment_id"]] = c["parent_id"]
        else:
            if c["is_reply"]:
                orphans += 1
            roots[c["comment_id"]] = c["comment_id"]
    return roots, orphans


def two_level_parents(comments: Iterable[dict]) -> dict:
    comments = list(comments)
    roots, _ = _thread_roots(comments)
    return {cid: (ROOT if root == cid else root) for cid, root in roots.items()}


def reconstructed_parents(comments: Iterable[dict]) -> tuple[dict, dict]:
    comments = list(comments)
    roots, orphans = _thread_roots(comments)
    parents = {cid: (ROOT if root == cid else root) for cid, root in roots.items()}
    info = {"mention_replies": 0, "reattached": 0, "to_top_author": 0, "unresolved": 0,
            "self_mentions": 0, "orphans": orphans}

    threads = defaultdict(list)
    for c in comments:
        threads[roots[c["comment_id"]]].append(c)
    for root_id, members in threads.items():
        top = [c for c in members if c["comment_id"] == root_id]
        replies = sorted((c for c in members if c["comment_id"] != root_id), key=_time_key)
        latest_by_user: dict = {}
        for c in top + replies:
            target = c.get("mention_user_hash")
            if c["comment_id"] != root_id and target:
                if target == c["user_hash"]:
                    info["self_mentions"] += 1
                else:
                    info["mention_replies"] += 1
                    found = latest_by_user.get(target)
                    if found is None:
                        info["unresolved"] += 1
                    elif found == root_id:
                        info["to_top_author"] += 1
                    else:
                        parents[c["comment_id"]] = found
                        info["reattached"] += 1
            latest_by_user[c["user_hash"]] = c["comment_id"]
    return parents, info
