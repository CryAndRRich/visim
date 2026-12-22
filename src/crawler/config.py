from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

BASE_URL = "https://vnexpress.net"
CATEGORIES = {
    "thoi-su": "Thời sự",
    "kinh-doanh": "Kinh doanh",
    "the-gioi": "Thế giới",
    "phap-luat": "Pháp luật",
    "giai-tri": "Giải trí",
}

COMMENT_API = "https://usi-saas.vnexpress.net/index/get"
REPLY_API = "https://usi-saas.vnexpress.net/index/getreplay"
SITE_ID = 1000000
COMMENT_PAGE_LIMIT = 24
REPLY_PAGE_LIMIT = 50
MAX_COMMENT_PAGES = 200
MAX_REPLY_PAGES = 50

MIN_INTERVAL_SECONDS = 1.5
REQUEST_TIMEOUT_SECONDS = 20
MAX_RETRIES = 3
RETRY_BACKOFF_SECONDS = (5, 15, 45)

_contact = os.environ.get("CRAWLER_CONTACT", "").strip()
USER_AGENT = (
    "IT4868-research-crawler/0.1 (academic course project, non-commercial"
    + (f"; contact: {_contact}" if _contact else "")
    + ")"
)

COMMENT_MIN_AGE_HOURS = 48
MAX_ARTICLE_FETCH_ATTEMPTS = 3
MAX_COMMENT_FETCH_ATTEMPTS = 3
COMMENT_COUNT_TOLERANCE = 0.95

DATA_DIR = Path(os.environ.get("CRAWLER_DATA_DIR", PROJECT_ROOT / "data" / "raw"))
LOG_DIR = Path(os.environ.get("CRAWLER_LOG_DIR", PROJECT_ROOT / "logs"))
HASH_KEY_FILE = Path(os.environ.get("CRAWLER_HASH_KEY_FILE", PROJECT_ROOT / "secrets" / "hash_key"))
