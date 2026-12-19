"""Synchronize articles with the OpenAI vector store: classify, index the changes, clean up."""

from __future__ import annotations

import functools
import logging
import math
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Callable

import openai
import tiktoken

from converter import Article

log = logging.getLogger("knowledge_sync")

CHUNK_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100
CHUNK_STRIDE = CHUNK_TOKENS - CHUNK_OVERLAP_TOKENS
CHUNKING = {
    "type": "static",
    "static": {"max_chunk_size_tokens": CHUNK_TOKENS, "chunk_overlap_tokens": CHUNK_OVERLAP_TOKENS},
}

GROUP_SIZE = 8  # Initial value. Tune it after measuring a real run.
POLL_DEADLINE_SECONDS = 120
REQUEST_TIMEOUT_SECONDS = 60
MAX_SEARCH_RESULTS = 500  # Safety net when counting chunks through search.

# Errors that make every further call pointless, so the run stops.
FATAL_ERRORS = (openai.AuthenticationError, openai.PermissionDeniedError)


class InventoryError(Exception):
    """The list of files in the store could not be read completely, so nothing may be written."""


class ArticleFailed(Exception):
    """One article failed. Its message is the error category. Other articles continue."""


@dataclass(frozen=True)
class Copy:
    """One managed file in the vector store: a version of an article."""

    id: str
    article_id: int
    content_hash: str
    status: str  # in_progress, completed, failed or cancelled
    created_at: int


@dataclass(frozen=True)
class Plan:
    """What to do for one article once no copy is in progress."""

    action: str  # skip, add or update
    detach_now: list[Copy] = field(default_factory=list)  # Failed copies and extra duplicates.
    detach_after: list[Copy] = field(default_factory=list)  # Old versions, removed after the replacement completes.


@dataclass
class Summary:
    """Counts for one run. Every valid article ends in exactly one outcome."""

    outcomes: dict[int, str] = field(default_factory=dict)
    unreadable_records: int = 0  # Feed records that could not be converted.
    warnings: int = 0
    files_indexed: int = 0
    chunks_estimated: int = 0
    chunks_observed: int = 0
    unobserved_files: int = 0
    aborted: str = ""  # Category of the error that stopped the run, if any.

    def set_outcome(self, article_id: int, outcome: str) -> None:
        assert article_id not in self.outcomes, f"article {article_id} counted twice"
        self.outcomes[article_id] = outcome

    def count(self, outcome: str) -> int:
        return Counter(self.outcomes.values())[outcome]

    @property
    def failed(self) -> int:
        return self.count("failed") + self.unreadable_records

    @property
    def ok(self) -> bool:
        return not self.aborted and self.failed == 0

    def line(self) -> str:
        observed = "unknown" if self.unobserved_files else str(self.chunks_observed)
        return (
            f"summary added={self.count('added')} updated={self.count('updated')} skipped={self.count('skipped')} "
            f"failed={self.failed} warnings={self.warnings} files_indexed={self.files_indexed} "
            f"chunks_estimated={self.chunks_estimated} chunks_observed={observed}"
            + (f" aborted={self.aborted}" if self.aborted else "")
        )


def describe_error(exc: BaseException) -> str:
    """Name, HTTP status and request ID of an error. The message is left out on purpose.

    SDK error messages can echo fragments of the API key or the response body.
    """
    parts = [type(exc).__name__]
    for label, attribute in (("status", "status_code"), ("request_id", "request_id")):
        value = getattr(exc, attribute, None)
        if value:
            parts.append(f"{label}={value}")
    return " ".join(parts)


# --- Clients --------------------------------------------------------------------------------


def make_clients(api_key: str):
    """Return (reader, writer). Reads retry with backoff. Writes are never retried inside a run."""
    reader = openai.OpenAI(api_key=api_key, timeout=REQUEST_TIMEOUT_SECONDS)
    return reader, reader.with_options(max_retries=0)


# --- Pure logic -----------------------------------------------------------------------------


def plan_article(copies: list[Copy], content_hash: str) -> Plan:
    """Decide what to do for one article. No copy may be in progress."""
    failed = [c for c in copies if c.status in ("failed", "cancelled")]
    completed = sorted((c for c in copies if c.status == "completed"), key=lambda c: (c.created_at, c.id))
    matching = [c for c in completed if c.content_hash == content_hash]

    if matching:
        keep = matching[0]
        return Plan("skip", detach_now=failed + [c for c in completed if c is not keep])
    if completed:
        return Plan("update", detach_now=failed, detach_after=completed)
    return Plan("add", detach_now=failed)


def estimate_chunks(token_count: int) -> int:
    """Chunks for static chunking with 800-token windows and a 700-token stride."""
    if token_count <= 0:
        return 0
    return 1 + math.ceil(max(0, token_count - CHUNK_TOKENS) / CHUNK_STRIDE)


@functools.cache
def _encoding():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoding().encode(text, disallowed_special=()))


# --- Reading the store ----------------------------------------------------------------------


def load_inventory(reader, store_id: str) -> dict[int, list[Copy]]:
    """Read every file in the store and group the managed ones by article ID.

    Files without an article_id attribute are not ours and are ignored.
    Any error while paging means the inventory is incomplete.
    """
    inventory: dict[int, list[Copy]] = {}
    try:
        for item in reader.vector_stores.files.list(store_id, limit=100):
            attributes = item.attributes or {}
            try:
                article_id = int(str(attributes["article_id"]))
            except (KeyError, ValueError):
                continue
            copy = Copy(item.id, article_id, str(attributes.get("content_hash", "")), item.status, item.created_at)
            inventory.setdefault(article_id, []).append(copy)
    except FATAL_ERRORS:
        raise
    except Exception as exc:
        raise InventoryError(f"Could not read the store inventory ({describe_error(exc)})") from exc
    return inventory


def observe_chunks(client, store_id: str, article: Article, file_id: str) -> int | None:
    """Count the search results that belong to the new file. Returns None if it cannot be observed.

    Search is not documented as exhaustive, so this is an observation and never a guaranteed count.
    Pass the client that never retries: an observation is tried once. Credential errors still stop the run.
    """
    try:
        results = client.vector_stores.search(
            store_id,
            query=article.title,
            filters={"type": "eq", "key": "article_id", "value": str(article.id)},
            max_num_results=50,
            ranking_options={"ranker": "none", "score_threshold": 0},
            rewrite_query=False,
        )
        seen = count = 0
        for item in results:  # The SDK follows the pages.
            seen += 1
            if seen > MAX_SEARCH_RESULTS:
                return None
            if item.file_id == file_id:
                count += 1
    except FATAL_ERRORS:
        raise
    except Exception as exc:
        log.warning("id=%s action=observe_failed category=search error=%s", article.id, describe_error(exc))
        return None
    return count or None


# --- The run --------------------------------------------------------------------------------


def run_sync(
    articles: list[Article],
    reader,
    writer,
    store_id: str,
    summary: Summary | None = None,
    group_size: int = GROUP_SIZE,
    deadline: float = POLL_DEADLINE_SECONDS,
    tokens: Callable[[str], int] = count_tokens,
) -> Summary:
    """Bring the store in line with the articles. Never raises: problems end up in the summary."""
    summary = summary or Summary()
    try:
        inventory = load_inventory(reader, store_id)
        _warn_missing_from_source(inventory, articles, summary)
        pending = _classify_all(articles, inventory, reader, writer, store_id, deadline, summary)
        for start in range(0, len(pending), group_size):
            _index_group(pending[start:start + group_size], reader, writer, store_id, deadline, tokens, summary)
    except FATAL_ERRORS as exc:
        summary.aborted = "auth"
        log.error("category=auth error=%s", describe_error(exc))
    except InventoryError as exc:
        summary.aborted = "inventory"
        log.error("category=inventory error=%s", exc)  # Already built from describe_error.
    return summary


def _warn_missing_from_source(inventory, articles: list[Article], summary: Summary) -> None:
    """A managed article with no valid source is only reported. Its copy stays in the store."""
    valid_ids = {a.id for a in articles}
    for article_id in sorted(set(inventory) - valid_ids):
        summary.warnings += 1
        log.warning("id=%s action=missing_from_source", article_id)


def _classify_all(articles, inventory, reader, writer, store_id, deadline, summary):
    """Settle pending copies and clean up. Returns the (article, plan) pairs that need indexing."""
    pending = []
    for article in articles:
        try:
            copies = _settle_in_progress(inventory.get(article.id, []), reader, store_id, deadline)
            plan = plan_article(copies, article.content_hash)
            _detach(plan.detach_now, writer, store_id, article.id)
        except FATAL_ERRORS:
            raise
        except Exception as exc:
            _fail(summary, article.id, exc)
            continue
        if plan.action == "skip":
            summary.set_outcome(article.id, "skipped")
            log.info("id=%d action=skipped", article.id)
        else:
            pending.append((article, plan))
    return pending


def _settle_in_progress(copies: list[Copy], reader, store_id: str, deadline: float) -> list[Copy]:
    """Wait for copies left in progress by an earlier run. A timeout fails the article."""
    settled = []
    for copy in copies:
        if copy.status == "in_progress":
            try:
                current = reader.vector_stores.files.poll(copy.id, vector_store_id=store_id, max_wait_seconds=deadline)
            except TimeoutError as exc:
                raise ArticleFailed("poll_timeout") from exc
            copy = replace(copy, status=current.status)
        settled.append(copy)
    return settled


def _detach(copies: list[Copy], writer, store_id: str, article_id: int) -> None:
    """Remove copies from this store only. The underlying Files are never deleted."""
    for copy in copies:
        try:
            writer.vector_stores.files.delete(copy.id, vector_store_id=store_id)
        except FATAL_ERRORS:
            raise
        except Exception as exc:
            raise ArticleFailed("cleanup") from exc
        log.info("id=%d action=detached file_id=%s status=%s", article_id, copy.id, copy.status)


def _index_group(group, reader, writer, store_id, deadline, tokens, summary) -> None:
    """Submit every article of the group, then poll each one and finish it."""
    submitted = []
    for article, plan in group:
        try:
            submitted.append((article, plan, _submit(article, writer, store_id)))
        except FATAL_ERRORS:
            raise
        except Exception as exc:
            _fail(summary, article.id, exc)

    for article, plan, file_id in submitted:
        try:
            _finish(article, plan, file_id, reader, writer, store_id, deadline, tokens, summary)
        except FATAL_ERRORS:
            raise
        except Exception as exc:
            _fail(summary, article.id, exc)


def _submit(article: Article, writer, store_id: str) -> str:
    """Upload the Markdown and attach it with its attributes. Returns the vector store file ID."""
    uploaded = writer.files.create(file=(f"{article.id}.md", article.data, "text/markdown"), purpose="assistants")
    log.info("id=%d action=uploaded file_id=%s", article.id, uploaded.id)
    try:
        attached = writer.vector_stores.files.create(
            store_id,
            file_id=uploaded.id,
            attributes={"article_id": str(article.id), "content_hash": article.content_hash},
            chunking_strategy=CHUNKING,
        )
    except Exception as exc:
        log.error("id=%d action=attach_failed file_id=%s (uploaded file is not attached)", article.id, uploaded.id)
        if isinstance(exc, FATAL_ERRORS):
            raise
        raise ArticleFailed("attach") from exc
    return attached.id


def _finish(article, plan, file_id, reader, writer, store_id, deadline, tokens, summary) -> None:
    try:
        indexed = reader.vector_stores.files.poll(file_id, vector_store_id=store_id, max_wait_seconds=deadline)
    except TimeoutError as exc:
        raise ArticleFailed("poll_timeout") from exc
    if indexed.status != "completed":
        error = getattr(indexed.last_error, "code", "unknown")
        raise ArticleFailed(f"indexing_{indexed.status}:{error}")

    # The new copy is usable. Count it before cleanup so a cleanup failure does not hide it.
    summary.files_indexed += 1
    summary.chunks_estimated += estimate_chunks(tokens(article.markdown))
    observed = observe_chunks(writer, store_id, article, file_id)  # The client without retries.
    if observed is None:
        summary.unobserved_files += 1
    else:
        summary.chunks_observed += observed

    _detach(plan.detach_after, writer, store_id, article.id)
    outcome = "updated" if plan.detach_after else "added"
    summary.set_outcome(article.id, outcome)
    log.info("id=%d action=%s file_id=%s", article.id, outcome, file_id)


def _fail(summary: Summary, article_id: int, exc: Exception) -> None:
    category = str(exc) if isinstance(exc, ArticleFailed) else "error"
    cause = exc.__cause__ if isinstance(exc, ArticleFailed) else exc
    detail = f" error={describe_error(cause)}" if cause else ""
    summary.set_outcome(article_id, "failed")
    log.error("id=%d action=failed category=%s%s", article_id, category, detail)
