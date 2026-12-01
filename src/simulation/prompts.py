"""Prompts, output schema and output checks for the reader simulation (generation runs on a GPU server).

Conditions (one thread per article and condition, as many comments as the real thread):
    A   title, sapo and article body
    B   as A, plus N_EXAMPLES real comments of the same category from the earlier period (style examples)
    C   title only
    D   as A, plus N_EXAMPLES real comments from the earlier articles most similar to this one (examples_retrieved.csv)
    E   as A, but comment by comment: each comment is written by one simulated reader who is shown five real
        comments of one frequent commenter of the earlier period (personas.csv) and the thread so far
    AR  as A, plus the sentence of D that says many real comments are replies (REPLY_NOTE), without examples:
        separates the effect of that sentence from the effect of D's retrieved examples

A to D and AR: the model answers with JSON {"comments": [{"id": "c1", "parent": null, "text": "..."}, ...]}, where
`parent` is null for a top-level comment or the id of an earlier comment it replies to. Long threads are
generated in chunks of at most CHUNK comments; each later chunk gets the comments written so far.
E: one comment per call, {"parent": null or "c<k>", "text": "..."}; the prompt shows the last MAX_CONTEXT comments.

    python -m src.simulation.prompts preview ID C    # writes the first-chunk prompt of article ID, condition
                                                     # C, to results/simulation/preview_<ID>_<C>.txt
`validate(raw, n)` checks one generated chunk (JSON, number of comments, parent links, language);
`validate_single` one comment of condition E.
"""
from __future__ import annotations

import argparse
import json
import re
import sys

import pandas as pd

from ..classifiers.common import CSV_ENCODING, RESULTS_DIR, ROOT
from ..processing.snapshot import PROCESSED_DIR

SIM_DIR = ROOT / "data" / "simulation"
CONDITIONS = ("A", "B", "C", "D", "E", "AR")
CHUNKED = ("A", "B", "C", "D", "AR")
REPLY_NOTE = ("Dưới một bài báo thật, nhiều bình luận là câu trả lời cho bình luận của người khác (đồng tình, phản "
              "bác, hỏi lại).")   # condition AR; D says the same after its examples
CHUNK = 25
MAX_CONTEXT = 40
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
SINGLE_SCHEMA = {
    "type": "object", "required": ["parent", "text"],
    "properties": {"parent": {"type": ["string", "null"]}, "text": {"type": "string"}},
}
SYSTEM_PERSONA = (
    "Bạn đóng vai một độc giả báo VnExpress. Dưới đây là vài bình luận bạn từng viết trên báo; hãy giữ đúng văn "
    "phong, độ dài, cách dùng từ và thái độ quen thuộc của mình. Viết một bình luận mới bằng tiếng Việt cho bài "
    "báo, có thể viết thẳng về bài hoặc trả lời một bình luận trước đó. Không tóm tắt lại bài báo, không viết kiểu "
    "văn mẫu; nói điều bạn thật sự nghĩ, kể cả khi trái ý người khác. Không lặp lại ý hay câu chữ của bình luận "
    "đã có. Không nhắc id (c1, c2...) trong nội dung. Không nêu tên thật, số điện thoại hay email. Chỉ trả về JSON "
    "đúng schema, không viết gì thêm."
)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")
ID_IN_TEXT = re.compile(r"\s*\(?\bc\d{1,3}\b\)?")   # lower case only: "cúp C1" is a football cup
WORD = re.compile(r"\w+")
NEAR_DUPLICATE = 0.8   # word-set Jaccard at or above which two comments count as the same


def text_key(text: str) -> tuple:
    return tuple(WORD.findall(str(text).lower()))


def near_duplicate(a: tuple, b: tuple) -> bool:
    """Same words, for comments of 4 words or more (real threads repeat short replies such as "đồng ý"), or
    a word-set Jaccard of at least NEAR_DUPLICATE, for comments of 6 words or more."""
    if min(len(a), len(b)) < 4:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < 6:
        return False
    sa, sb = set(a), set(b)
    return len(sa & sb) / len(sa | sb) >= NEAR_DUPLICATE


def article_inputs(which: str = "articles") -> list[dict]:
    """One record per simulated article (`which` = "articles") or pilot article ("pilot") with the text fields,
    the style examples of its category, its retrieved examples (condition D, when examples_retrieved.csv has
    them) and the number of distinct commenters of the real thread (condition E)."""
    chosen = pd.read_csv(SIM_DIR / f"{which}.csv", dtype={"article_id": str}, encoding=CSV_ENCODING)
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
             "n_users": int(getattr(r, "n_users", 0) or 0) or int(r.size),
             "title": r.title, "sapo": r.sapo or "", "body": " ".join(str(r.body or "").split()[:MAX_BODY_WORDS]),
             "examples": by_cat.get(r.category, []), "retrieved": retrieved.get(r.article_id, [])}
            for r in rows.itertuples()]


def persona_histories() -> dict[str, list[str]]:
    """persona id -> the texts of its real comments (personas.csv)."""
    p = pd.read_csv(SIM_DIR / "personas.csv", dtype={"comment_id": str}, encoding=CSV_ENCODING)
    com = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["comment_id", "text"])
    text = com.assign(comment_id=com["comment_id"].astype(str)).set_index("comment_id")["text"]
    return p.assign(text=p["comment_id"].map(text)).groupby("persona_id")["text"].apply(list).to_dict()


def user_prompt(art: dict, condition: str, start: int = 1, count: int | None = None,
                previous: list[dict] | None = None, title: str | None = None) -> str:
    """User message for comments c{start}..c{start+count-1}. `title` replaces the headline (rewrite scenario)."""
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


E_CONTEXT = 15   # condition E sees only the latest comments: with 40 it copied their wording (pilot articles)


def prior_reply_share() -> float:
    """Share of replies among the first-period comments of the first 48 hours (data published before the
    simulated articles); condition E draws reply or top-level with this probability."""
    c = pd.read_parquet(PROCESSED_DIR / "comments.parquet", columns=["article_id", "is_reply", "within_48h"])
    a = pd.read_parquet(PROCESSED_DIR / "articles.parquet", columns=["article_id", "period"])
    c = c.merge(a, on="article_id")
    c = c[(c["period"] == "p1") & c["within_48h"]]
    return float(c["is_reply"].mean())


def persona_messages(art: dict, history: list[str], previous: list[dict], title: str | None = None,
                     reply: bool | None = None) -> list[dict]:
    """Condition E: one comment, id c{len(previous) + 1}, by a reader with this comment history. `reply` (drawn
    by the caller) says whether it answers an earlier comment; None leaves the choice to the model."""
    nxt = len(previous) + 1
    parts = [f"Tiêu đề: {title or art['title']}", f"Sapo: {art['sapo']}", f"Nội dung: {art['body']}"]
    shown = previous[-E_CONTEXT:]
    if shown:
        lines = [f"{c['id']}" + (f" (trả lời {c['parent']})" if c.get("parent") else "") + f": {c['text']}"
                 for c in shown]
        parts.append("Các bình luận đã có dưới bài này, của những độc giả khác"
                     + (f" ({len(shown)} bình luận gần nhất)" if len(shown) < len(previous) else "") + ":\n"
                     + "\n".join(lines)
                     + "\nKhông lặp lại ý, cách mở đầu hay câu chữ của các bình luận này.")
    # the history comes last, next to the instruction, with its usual length: placed before the article it was
    # ignored on the pilot articles (long, uniform comments)
    words = sorted(len(WORD.findall(t)) for t in history) or [20]
    parts.append("Một số bình luận bạn từng viết trên báo (bài khác):\n" + "\n".join(f"- {t}" for t in history)
                 + f"\nBình luận của bạn thường dài khoảng {words[len(words) // 2]} từ; giữ độ dài và giọng điệu như vậy.")
    if nxt == 1 or reply is False:
        rule = "Bình luận này viết thẳng về bài, trường parent là null."
    elif reply:
        rule = (f"Bình luận này là câu trả lời: chọn một bình luận đã có mà bạn muốn đáp (đồng tình, phản bác hay "
                f"hỏi lại) và đặt parent là id của nó (c1 đến c{nxt - 1}).")
    else:
        rule = (f"Trường parent là null nếu bình luận viết thẳng về bài, hoặc là id của một bình luận trước đó (c1 "
                f"đến c{nxt - 1}) nếu đó là câu trả lời.")
    example = "\"c1\"" if reply and nxt > 1 else "null"
    parts.append(f"Viết bình luận tiếp theo (id c{nxt}). {rule} Trả về JSON dạng "
                 "{\"parent\": " + example + ", \"text\": \"...\"}.")
    return [{"role": "system", "content": SYSTEM_PERSONA}, {"role": "user", "content": "\n\n".join(parts)}]


def validate_single(raw: str, known: set, earlier_texts: list) -> tuple[dict | None, list[str]]:
    """Parse one comment of condition E; problems as in `validate` (bad JSON, parent, empty, CJK, repeat)."""
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        c = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        c = None
    if not isinstance(c, dict) or not str(c.get("text", "")).strip():
        return None, ["invalid json"]
    problems = []
    if c.get("parent") is not None and c.get("parent") not in known:
        problems.append("comment 0: parent is not an earlier comment")
    if CJK.search(str(c["text"])):
        problems.append("comment 0: non-Vietnamese characters")
    key = text_key(c["text"])
    if any(near_duplicate(key, text_key(t)) for t in earlier_texts):
        problems.append("comment 0: repeats an earlier comment")
    return {"parent": c.get("parent"), "text": str(c["text"])}, problems


def strip_ids(text: str) -> tuple[str, bool]:
    """Remove comment ids the model wrote into a comment ("đồng ý với bạn c7" -> "đồng ý với bạn")."""
    cleaned = ID_IN_TEXT.sub("", text)
    cleaned = re.sub(r"\s+([,.!?:;])", r"\1", " ".join(cleaned.split()))
    return cleaned, cleaned != " ".join(text.split())


def validate(raw: str, n: int, start: int = 1, known: set | None = None,
             earlier_texts: list | None = None) -> tuple[list[dict], list[str]]:
    """Parse one chunk; returns (comments, problems). Problems: bad JSON, wrong count or ids, parent not an
    earlier id, empty text, CJK characters (the model drifting out of Vietnamese), a comment that repeats
    (exactly or nearly) an earlier comment or another comment of the chunk."""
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
    pv.add_argument("--articles", default="articles", choices=["articles", "pilot"])
    a = p.parse_args(argv)
    art = next(x for x in article_inputs(a.articles) if x["article_id"] == a.article_id)
    out = RESULTS_DIR / "simulation" / f"preview_{a.article_id}_{a.condition}.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.condition == "E":
        hist = next(iter(persona_histories().values()))
        msg = persona_messages(art, hist, [])
    else:
        msg = messages(art, a.condition)
    out.write_text(f"[system]\n{msg[0]['content']}\n\n[user]\n{msg[1]['content']}\n", encoding="utf-8")
    print(f"wrote {out} ({len(msg[1]['content'].split())} words)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
