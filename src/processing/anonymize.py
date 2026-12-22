from __future__ import annotations

import hashlib
import hmac
import html
import os
import re
import secrets
from pathlib import Path

from bs4 import BeautifulSoup

HASH_LENGTH = 12

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
PHONE_RE = re.compile(r"(?<![\d.,])(?:\+84|0)(?:[\s.\-]?\d){8,10}(?![\d.,]?\d)")
WHITESPACE_RE = re.compile(r"\s+")
MENTION = re.compile(r"@USER_[0-9a-f]+\s*:?", re.IGNORECASE)


def load_or_create_key(path: Path) -> bytes:
    path = Path(path)
    if path.exists():
        key = path.read_text(encoding="ascii").strip()
        if len(key) < 32:
            raise ValueError(f"Hash key in {path} is too short")
        return key.encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    key = secrets.token_hex(32)
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="ascii") as f:
        f.write(key + "\n")
    return key.encode("ascii")


class UserHasher:
    def __init__(self, key: bytes):
        if not key:
            raise ValueError("Empty hash key")
        self._key = key

    def __call__(self, user_id) -> str:
        if user_id is None or str(user_id).strip() == "":
            return ""
        digest = hmac.new(self._key, str(user_id).strip().encode("utf-8"), hashlib.sha256)
        return digest.hexdigest()[:HASH_LENGTH]


def _is_mention_span(tag) -> bool:
    classes = tag.get("class") or []
    return tag.name == "span" and tag.has_attr("data-userid") and "reply_name" in classes


def mask_pii(text: str) -> str:
    text = EMAIL_RE.sub("[EMAIL]", text)
    return PHONE_RE.sub("[PHONE]", text)


def drop_mentions(text: str) -> str:
    return MENTION.sub(" ", str(text)).strip()


def generic_mentions(text: str) -> str:
    return MENTION.sub(" @user ", str(text)).strip()


def clean_comment_html(raw_html: str, hasher: UserHasher) -> tuple[str, list[str]]:
    if not raw_html:
        return "", []
    soup = BeautifulSoup(raw_html, "lxml")
    mentions: list[str] = []
    for span in soup.find_all(_is_mention_span):
        user_hash = hasher(span["data-userid"])
        if user_hash:
            mentions.append(user_hash)
        span.replace_with(f"@USER_{user_hash}" if user_hash else "@USER")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    text = html.unescape(soup.get_text(" "))
    text = WHITESPACE_RE.sub(" ", text).strip()
    return mask_pii(text), mentions
