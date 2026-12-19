"""Entry point of the knowledge sync job. Runs once and exits."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from converter import Article, InvalidArticle, convert_article
from zendesk import ZendeskError, fetch_articles

MIN_ARTICLES = 30
YOUTUBE_GUIDE_ID = 360051014713
OUTPUT_DIR = Path("articles")

log = logging.getLogger("knowledge_sync")


def setup_logging() -> None:
    """Log to stdout with UTC timestamps."""
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s", datefmt="%Y-%m-%dT%H:%M:%SZ")
    formatter.converter = time.gmtime
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    log.addHandler(handler)
    log.setLevel(logging.INFO)


def convert_all(raw_articles: list[dict]) -> tuple[list[Article], int, int]:
    """Convert every record. Returns (valid articles, invalid count, failed count).

    Invalid articles (drafts, empty content) are skipped with a warning.
    A record that cannot be converted counts as failed, and the others continue.
    """
    valid: list[Article] = []
    invalid = failed = 0
    for raw in raw_articles:
        article_id = raw.get("id", "unknown") if isinstance(raw, dict) else "unknown"
        try:
            valid.append(convert_article(raw))
        except InvalidArticle as exc:
            invalid += 1
            log.warning("id=%s action=invalid category=%s", article_id, exc)
        except Exception as exc:  # One bad record must not stop the rest.
            failed += 1
            log.error("id=%s action=failed category=conversion error=%r", article_id, exc)
    return valid, invalid, failed


def log_export_summary(exported: int, invalid: int, failed: int, guide: str) -> None:
    log.info("export-only summary exported=%d invalid=%d failed=%d guide=%s", exported, invalid, failed, guide)


def run_export_only(output_dir: Path = OUTPUT_DIR) -> int:
    """Fetch all articles, save them as Markdown and print the export count. Needs no credentials."""
    try:
        raw_articles = fetch_articles()
    except ZendeskError as exc:
        log.error("category=source error=%s", exc)
        log_export_summary(0, 0, 0, "unknown")
        return 1

    articles, invalid, failed = convert_all(raw_articles)
    has_guide = any(article.id == YOUTUBE_GUIDE_ID for article in articles)
    if len(articles) < MIN_ARTICLES or not has_guide:
        log.error("category=validation valid=%d minimum=%d guide=%s", len(articles), MIN_ARTICLES,
                  "yes" if has_guide else "missing")
        log_export_summary(0, invalid, failed, "yes" if has_guide else "missing")
        return 1

    output_dir.mkdir(parents=True, exist_ok=True)
    for article in articles:
        (output_dir / f"{article.id}.md").write_bytes(article.data)
        log.info("id=%d action=exported sha256=%s", article.id, article.content_hash)

    log_export_summary(len(articles), invalid, failed, "yes")
    return 1 if failed else 0


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sync public support articles into an OpenAI vector store.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--export-only", action="store_true",
                      help="save all valid articles as Markdown; needs no API key")
    mode.add_argument("--create-store", action="store_true", help="create the vector store and print its ID")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    setup_logging()
    if args.export_only:
        return run_export_only()
    # Sync and store creation are added in Phase 2.
    log.error("This mode is not implemented yet. Use --export-only.")
    return 2


if __name__ == "__main__":
    sys.exit(main())
