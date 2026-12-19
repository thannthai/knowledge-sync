"""Entry point of the knowledge sync job. Runs once and exits."""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from pathlib import Path

from converter import Article, InvalidArticle, convert_article
from zendesk import ZendeskError, fetch_articles

MIN_ARTICLES = 30
YOUTUBE_GUIDE_ID = 360051014713
OUTPUT_DIR = Path("articles")
STORE_NAME = "knowledge-sync"

SETUP_HELP = (
    "Set OPENAI_API_KEY (or API_KEY) and OPENAI_VECTOR_STORE_ID. "
    "Create the store once with: python main.py --create-store"
)

log = logging.getLogger("knowledge_sync")


class SourceError(Exception):
    """The articles cannot be used, so the run stops before touching the store."""

    def __init__(self, category: str, invalid: int = 0, failed: int = 0, guide: str = "unknown"):
        super().__init__(category)
        self.category, self.invalid, self.failed, self.guide = category, invalid, failed, guide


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


def load_articles() -> tuple[list[Article], int, int]:
    """Fetch and convert the feed. Raises SourceError if the run must not continue."""
    try:
        raw_articles = fetch_articles()
    except ZendeskError as exc:
        log.error("category=source error=%s", exc)
        raise SourceError("source") from exc

    articles, invalid, failed = convert_all(raw_articles)
    has_guide = any(article.id == YOUTUBE_GUIDE_ID for article in articles)
    if len(articles) < MIN_ARTICLES or not has_guide:
        guide = "yes" if has_guide else "missing"
        log.error("category=validation valid=%d minimum=%d guide=%s", len(articles), MIN_ARTICLES, guide)
        raise SourceError("validation", invalid, failed, guide)
    return articles, invalid, failed


def save_article(article: Article, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"{article.id}.md").write_bytes(article.data)


def log_export_summary(exported: int, invalid: int, failed: int, guide: str) -> None:
    log.info("export-only summary exported=%d invalid=%d failed=%d guide=%s", exported, invalid, failed, guide)


def run_export_only(output_dir: Path = OUTPUT_DIR) -> int:
    """Fetch all articles, save them as Markdown and print the export count. Needs no credentials."""
    try:
        articles, invalid, failed = load_articles()
    except SourceError as exc:
        log_export_summary(0, exc.invalid, exc.failed, exc.guide)
        return 1

    exported = 0
    try:
        for article in articles:
            save_article(article, output_dir)
            exported += 1
            log.info("id=%d action=exported sha256=%s", article.id, article.content_hash)
    except OSError as exc:
        log.error("category=local_write error=%s", exc)
        log_export_summary(exported, invalid, failed, "yes")
        return 1
    log_export_summary(exported, invalid, failed, "yes")
    return 1 if failed else 0


def read_api_key() -> str | None:
    return os.environ.get("OPENAI_API_KEY") or os.environ.get("API_KEY")


def run_create_store() -> int:
    """Create the dedicated vector store once and print its ID."""
    import openai  # Imported here so --export-only never loads the OpenAI SDK.
    from sync import describe_error, make_clients

    api_key = read_api_key()
    if not api_key:
        log.error("OPENAI_API_KEY (or API_KEY) is not set.")
        return 2
    _, writer = make_clients(api_key)
    try:
        store = writer.vector_stores.create(name=STORE_NAME)
    except openai.OpenAIError as exc:
        log.error("category=create_store error=%s", describe_error(exc))
        return 1
    print(store.id)
    log.info("Created vector store. Set OPENAI_VECTOR_STORE_ID to the ID above, locally and in the cloud job.")
    return 0


def run_sync_mode(output_dir: Path = OUTPUT_DIR) -> int:
    """Re-scrape, then index only new or changed articles into the vector store.

    Whatever goes wrong, the final summary line is printed.
    """
    from sync import Summary, describe_error, make_clients, run_sync  # Imported here so --export-only never loads the SDK.

    summary = Summary()
    exit_code = 1
    try:
        api_key, store_id = read_api_key(), os.environ.get("OPENAI_VECTOR_STORE_ID")
        if not api_key or not store_id:
            log.error("Missing configuration. %s", SETUP_HELP)
            summary.aborted, exit_code = "config", 2
        else:
            articles, _, summary.unreadable_records = load_articles()
            try:
                for article in articles:
                    save_article(article, output_dir)
            except OSError as exc:
                summary.aborted = "local_write"
                log.error("category=local_write error=%s", exc)
            else:
                reader, writer = make_clients(api_key)
                run_sync(articles, reader, writer, store_id, summary)
                exit_code = 0 if summary.ok else 1
    except SourceError as exc:
        summary.unreadable_records, summary.aborted = exc.failed, exc.category
    except Exception as exc:  # The summary must always be printed.
        summary.aborted = summary.aborted or "unexpected"
        log.error("category=%s error=%s", summary.aborted, describe_error(exc))
    log.info(summary.line())
    return exit_code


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
    if args.create_store:
        return run_create_store()
    return run_sync_mode()


if __name__ == "__main__":
    sys.exit(main())
