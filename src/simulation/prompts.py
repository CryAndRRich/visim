from __future__ import annotations

import argparse
import json
import re
import sys

import pandas as pd

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR
from ..processing.snapshot import PROCESSED_DIR, PROJECT_ROOT

SIM_DIR = PROJECT_ROOT / "data" / "simulation"
GENERATED = SIM_DIR / "generated"
CONDITIONS = ("A", "B", "C", "D", "AR")
REPLY_NOTE = ("Dưới một bài báo thật, nhiều bình luận là câu trả lời cho bình luận của người khác (đồng tình, phản "
              "bác, hỏi lại).")
CHUNK = 25
MAX_BODY_WORDS = 1200
SCHEMA = {
    "type": "object", "required": ["comments"],
    "properties": {"comments": {"type": "array", "items": {
        "type": "object", "required": ["id", "parent", "text"],
        "properties": {"id": {"type": "string"}, "parent": {"type": ["string", "null"]}, "text": {"type": "string"}},
    }}},
}
SYSTEM = (
    "Bạn mô phỏng độc giả báo VnExpress viết bình luận dưới một bài báo. Viết bằng tiếng Việt, giống bình luận "
    "thật trên báo điện tử: độ dài, giọng điệu và quan điểm khác nhau giữa các độc giả; có người đồng tình, có "
    "người phản đối, có người hỏi thêm; một số bình luận trả lời bình luận trước đó. Không lặp lại ý hay câu chữ "
    "của bình luận đã có. Không nhắc id (c1, c2...) trong nội dung. Không nêu tên thật, số điện thoại hay email. "
    "Chỉ trả về JSON đúng schema, không viết gì thêm."
)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
ID_IN_TEXT = re.compile(r"\s*\(?\bc\d{1,3}\b\)?")
WORD = re.compile(r"\w+")
NEAR_DUPLICATE = 0.8


def text_key(text: str) -> tuple:
    return tuple(WORD.findall(str(text).lower()))


def near_duplicate(a: tuple, b: tuple) -> bool:
    if min(len(a), len(b)) < 4:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < 6:
        return False
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) >= NEAR_DUPLICATE


def chosen_articles() -> pd.DataFrame:
    return pd.read_csv(SIM_DIR / "articles.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)


def retrieval_baseline() -> pd.DataFrame:
    return pd.read_csv(SIM_DIR / "retrieval.csv", dtype={"article_id": str, "baseline_article_id": str},
                       encoding=CSV_ENCODING)


def article_inputs() -> list[dict]:
    chosen = chosen_articles()
    arts = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "title", "sapo", "body"])
    arts["article_id"] = arts["article_id"].astype(str)
    com = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "text"])
    com["comment_id"] = com["comment_id"].astype(str)
    text = com.set_index("comment_id")["text"]
    ex = pd.read_csv(SIM_DIR / "examples.csv", dtype={"comment_id": str}, encoding=CSV_ENCODING)
    by_cat = ex.assign(text=ex["comment_id"].map(text)).groupby("category")["text"].apply(list).to_dict()
    retrieved = {}
    path = SIM_DIR / "examples_retrieved.csv"
    if path.exists():
        r = pd.read_csv(path, dtype={"article_id": str, "comment_id": str}, encoding=CSV_ENCODING).sort_values("rank")
        retrieved = r.assign(text=r["comment_id"].map(text)).groupby("article_id")["text"].apply(list).to_dict()
    rows = chosen.merge(arts, on="article_id")
    return [{"article_id": r.article_id, "category": r.category, "clickbait": int(r.clickbait), "n": int(r.size),
             "title": r.title, "sapo": r.sapo or "", "body": " ".join(str(r.body or "").split()[:MAX_BODY_WORDS]),
             "examples": by_cat.get(r.category, []), "retrieved": retrieved.get(r.article_id, [])}
            for r in rows.itertuples()]


def user_prompt(art: dict, condition: str, start: int = 1, count: int | None = None,
                previous: list[dict] | None = None, title: str | None = None) -> str:
    count = count or min(CHUNK, art["n"] - start + 1)
    head = title or art["title"]
    parts = [f"Tiêu đề: {head}"]
    if condition in ("A", "B", "D", "AR"):
        parts += [f"Sapo: {art['sapo']}", f"Nội dung: {art['body']}"]
    if condition == "AR":
        parts.append(REPLY_NOTE)
    if condition == "B":
        parts.append("Ví dụ bình luận thật của độc giả cùng chuyên mục (chỉ để tham khảo văn phong, không chép lại):\n"
                     + "\n".join(f"- {t}" for t in art["examples"]))
    if condition == "D":
        if not art.get("retrieved"):
            raise ValueError(f"article {art['article_id']}: no retrieved examples (examples_retrieved.csv)")
        parts.append("Ví dụ bình luận thật của độc giả dưới các bài báo trước đây có nội dung gần với bài này (chỉ để "
                     "tham khảo văn phong và cách phản ứng, không chép lại):\n"
                     + "\n".join(f"- {t}" for t in art["retrieved"])
                     + "\nCác ví dụ trên chỉ gồm bình luận viết thẳng về bài; dưới một bài báo thật, nhiều bình luận là "
                     "câu trả lời cho bình luận của người khác (đồng tình, phản bác, hỏi lại).")
    if previous:
        parts.append("Các bình luận đã có:\n" + json.dumps({"comments": previous}, ensure_ascii=False))
    end = start + count - 1
    parts.append(
        f"Viết {count} bình luận mới, id từ c{start} đến c{end}, theo thứ tự thời gian. Trường parent là null nếu "
        f"bình luận viết thẳng về bài, hoặc là id của một bình luận trước đó (c1 đến c{end - 1}) nếu đó là câu trả "
        "lời. Trả về JSON dạng {\"comments\": [{\"id\": \"c" + str(start) + "\", \"parent\": null, \"text\": \"...\"}]}."
    )
    return "\n\n".join(parts)


def messages(art: dict, condition: str, **kw) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_prompt(art, condition, **kw)}]


def strip_ids(text: str) -> tuple[str, bool]:
    cleaned = ID_IN_TEXT.sub("", text)
    cleaned = re.sub(r"\s+([,.!?:;])", r"\1", " ".join(cleaned.split()))
    return cleaned, cleaned != " ".join(text.split())


def validate(raw: str, n: int, start: int = 1, known: set | None = None,
             earlier_texts: list | None = None) -> tuple[list[dict], list[str]]:
    problems = []
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        comments = json.loads(m.group(0))["comments"] if m else None
    except (json.JSONDecodeError, KeyError, TypeError):
        comments = None
    if not isinstance(comments, list):
        return [], ["invalid json"]
    if len(comments) != n:
        problems.append(f"{len(comments)} comments instead of {n}")
    seen = set(known or ())
    keys = [text_key(t) for t in earlier_texts or ()]
    for i, c in enumerate(comments):
        if not isinstance(c, dict) or not str(c.get("text", "")).strip():
            problems.append(f"comment {i}: empty or malformed")
            continue
        if c.get("id") != f"c{start + i}":
            problems.append(f"comment {i}: id {c.get('id')} instead of c{start + i}")
        if c.get("parent") is not None and c.get("parent") not in seen:
            problems.append(f"comment {i}: parent {c.get('parent')} is not an earlier comment")
        if CJK.search(str(c.get("text", ""))):
            problems.append(f"comment {i}: non-Vietnamese characters")
        key = text_key(c.get("text", ""))
        if any(near_duplicate(key, k) for k in keys):
            problems.append(f"comment {i}: repeats an earlier comment")
        keys.append(key)
        seen.add(c.get("id"))
    return comments, problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Reader simulation prompts")
    sub = p.add_subparsers(dest="command", required=True)
    pv = sub.add_parser("preview")
    pv.add_argument("article_id")
    pv.add_argument("condition", choices=CONDITIONS)
    a = p.parse_args(argv)
    art = next(x for x in article_inputs() if x["article_id"] == a.article_id)
    out = RESULTS_DIR / "simulation" / f"preview_{a.article_id}_{a.condition}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    msg = messages(art, a.condition)
    out.write_text(f"[system]\n{msg[0]['content']}\n\n[user]\n{msg[1]['content']}\n", encoding="utf-8")
    print(f"wrote {out} ({len(msg[1]['content'].split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
