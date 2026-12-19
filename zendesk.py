"""Read the public Zendesk Help Center article feed."""

from __future__ import annotations

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ARTICLES_URL = (
    "https://support.optisigns.com/api/v2/help_center/en-us/articles.json"
    "?per_page=100&sort_by=created_at&sort_order=desc"
)
REQUEST_TIMEOUT_SECONDS = 30
MAX_PAGES = 200  # Safety net against a feed that never ends.


class ZendeskError(Exception):
    """The feed could not be read completely. Nothing may be written downstream."""


def make_session() -> requests.Session:
    """Session that retries transient GET failures with backoff and honors Retry-After."""
    retry = Retry(
        total=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET"}),
        respect_retry_after_header=True,
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    session.headers["User-Agent"] = "knowledge-sync/1.0"
    return session


def fetch_articles(session: requests.Session | None = None, url: str = ARTICLES_URL) -> list[dict]:
    """Return every article in the feed, deduplicated by ID.

    Follows next_page until it is null. Raises ZendeskError if the number of unique
    IDs differs from the feed's reported count, so a gap never goes unnoticed.
    """
    session = session or make_session()
    articles: dict[int, dict] = {}
    expected_count = None
    seen_urls: set[str] = set()

    while url:
        if url in seen_urls or len(seen_urls) >= MAX_PAGES:
            raise ZendeskError(f"Pagination did not terminate near {url}")
        seen_urls.add(url)

        try:
            response = session.get(url, timeout=REQUEST_TIMEOUT_SECONDS)
            response.raise_for_status()
            page = response.json()
            if expected_count is None:
                expected_count = page["count"]
            for article in page["articles"]:
                articles.setdefault(article["id"], article)
            url = page["next_page"]
        except (requests.RequestException, ValueError, KeyError, TypeError) as exc:
            raise ZendeskError(f"Could not read the article feed: {exc}") from exc

    if len(articles) != expected_count:
        raise ZendeskError(f"Feed reported {expected_count} articles but {len(articles)} unique IDs were read")
    return list(articles.values())
