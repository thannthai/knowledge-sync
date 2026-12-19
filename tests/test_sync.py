import logging

import pytest

import sync
from converter import Article
from fake_openai import FakeOpenAI, auth_error, permission_error
from sync import Copy, Summary, estimate_chunks, plan_article, run_sync

STORE = "vs_test"


def make_article(article_id: int, text: str = "body") -> Article:
    markdown = f"# Title {article_id}\n\nArticle URL: https://example.com/{article_id}\n\n{text}\n"
    return Article(id=article_id, title=f"Title {article_id}", url=f"https://example.com/{article_id}", markdown=markdown)


def run(fake, articles, **options) -> Summary:
    options.setdefault("tokens", lambda text: 100)  # No tokenizer download in logic tests.
    return run_sync(articles, fake, fake, STORE, **options)


def outcomes(summary: Summary) -> dict[str, int]:
    return {name: summary.count(name) for name in ("added", "updated", "skipped")} | {"failed": summary.failed}


# --- Pure functions ---------------------------------------------------------------------------


@pytest.mark.parametrize("tokens, chunks", [(0, 0), (1, 1), (800, 1), (801, 2), (1500, 2), (1501, 3), (6000, 9)])
def test_chunk_estimate_formula(tokens, chunks):
    assert estimate_chunks(tokens) == chunks


def test_token_count_uses_cl100k_base():
    assert sync.count_tokens("hello world") == 2
    assert sync.count_tokens("text with <|endoftext|> inside") > 0  # Special-token text must not raise.


def copy(copy_id, content_hash, status="completed", created_at=1) -> Copy:
    return Copy(copy_id, 1, content_hash, status, created_at)


def test_plan_without_copies_is_add():
    assert plan_article([], "h").action == "add"


def test_plan_with_matching_copy_keeps_the_oldest_and_detaches_the_rest():
    copies = [copy("new", "h", created_at=5), copy("old", "h", created_at=2), copy("stale", "x", created_at=1),
              copy("bad", "h", status="failed")]
    plan = plan_article(copies, "h")
    assert plan.action == "skip"
    assert sorted(c.id for c in plan.detach_now) == ["bad", "new", "stale"]
    assert plan.detach_after == []


def test_plan_with_only_old_copies_is_update_and_detaches_them_after_indexing():
    plan = plan_article([copy("a", "x"), copy("b", "y", status="cancelled")], "h")
    assert plan.action == "update"
    assert [c.id for c in plan.detach_now] == ["b"]
    assert [c.id for c in plan.detach_after] == ["a"]


# --- Delta ------------------------------------------------------------------------------------


def test_delta_added_updated_skipped_and_one_copy_each():
    fake = FakeOpenAI()
    a, b = make_article(1, "first"), make_article(2, "second")
    assert outcomes(run(fake, [a, b])) == {"added": 2, "updated": 0, "skipped": 0, "failed": 0}

    a_changed, c = make_article(1, "first, edited"), make_article(3, "third")
    summary = run(fake, [a_changed, b, c])

    assert outcomes(summary) == {"added": 1, "updated": 1, "skipped": 1, "failed": 0}
    for article in (a_changed, b, c):
        copies = fake.copies_of(article.id)
        assert len(copies) == 1 and copies[0].status == "completed"
        assert copies[0].attributes["content_hash"] == article.content_hash


def test_uploads_use_static_chunking_and_both_attributes():
    fake = FakeOpenAI()
    article = make_article(1)
    run(fake, [article])
    call = fake.attach_calls[0]
    assert call["attributes"] == {"article_id": "1", "content_hash": article.content_hash}
    assert call["chunking_strategy"] == {"type": "static",
                                         "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 100}}


def test_unchanged_input_skips_everything_without_uploading():
    fake = FakeOpenAI()
    articles = [make_article(i) for i in range(1, 6)]
    run(fake, articles)
    file_ids, uploads = sorted(fake.items), fake.uploads

    summary = run(fake, articles)

    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 5, "failed": 0}
    assert fake.uploads == uploads and sorted(fake.items) == file_ids
    assert summary.files_indexed == 0 and summary.line().endswith("chunks_estimated=0 chunks_observed=0")


def test_unmanaged_files_are_ignored_and_never_detached():
    fake = FakeOpenAI()
    foreign = fake.seed(0, "", attributes=None)
    other = fake.seed(0, "", attributes={"article_id": "not-a-number"})
    run(fake, [make_article(1)])
    assert foreign in fake.items and other in fake.items and fake.deleted == []


# --- Failures and recovery --------------------------------------------------------------------


def test_failed_replacement_keeps_the_old_copy_and_a_later_run_converges():
    fake = FakeOpenAI()
    run(fake, [make_article(1, "v1")])
    old_id = fake.copies_of(1)[0].id

    fake.final_status[1] = "failed"
    summary = run(fake, [make_article(1, "v2")])
    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 0, "failed": 1}
    assert fake.items[old_id].status == "completed"  # Still searchable.

    del fake.final_status[1]
    summary = run(fake, [make_article(1, "v2")])
    assert outcomes(summary) == {"added": 0, "updated": 1, "skipped": 0, "failed": 0}
    copies = fake.copies_of(1)
    assert len(copies) == 1 and copies[0].attributes["content_hash"] == make_article(1, "v2").content_hash


def test_cleanup_failure_marks_failed_and_the_next_run_converges_without_uploading():
    fake = FakeOpenAI()
    run(fake, [make_article(1, "v1")])
    old_id = fake.copies_of(1)[0].id

    fake.fail_delete.add(old_id)
    summary = run(fake, [make_article(1, "v2")])
    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 0, "failed": 1}
    assert summary.files_indexed == 1  # The new copy was indexed even though cleanup failed.
    assert len(fake.copies_of(1)) == 2

    fake.fail_delete.clear()
    uploads = fake.uploads
    summary = run(fake, [make_article(1, "v2")])
    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 1, "failed": 0}
    assert fake.uploads == uploads
    assert len(fake.copies_of(1)) == 1


def test_interrupted_replacement_detaches_the_old_copy_without_uploading():
    fake = FakeOpenAI()
    article = make_article(1, "v2")
    old = fake.seed(1, make_article(1, "v1").content_hash)
    fake.seed(1, article.content_hash)

    summary = run(fake, [article])

    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 1, "failed": 0}
    assert fake.uploads == 0 and old in fake.deleted
    assert len(fake.copies_of(1)) == 1


def test_failed_and_cancelled_copies_are_detached_and_the_article_is_indexed():
    fake = FakeOpenAI()
    bad = fake.seed(1, "x", status="failed")
    cancelled = fake.seed(1, "y", status="cancelled")
    summary = run(fake, [make_article(1)])
    assert outcomes(summary)["added"] == 1
    assert {bad, cancelled} <= set(fake.deleted)


def test_one_failed_submission_does_not_affect_the_rest_of_the_group():
    fake = FakeOpenAI()
    fake.fail_upload.add(2)
    summary = run(fake, [make_article(i) for i in (1, 2, 3)], group_size=3)
    assert outcomes(summary) == {"added": 2, "updated": 0, "skipped": 0, "failed": 1}
    assert fake.copies_of(2) == []


def test_attach_failure_is_isolated():
    fake = FakeOpenAI()
    fake.fail_attach.add(1)
    summary = run(fake, [make_article(1), make_article(2)])
    assert outcomes(summary) == {"added": 1, "updated": 0, "skipped": 0, "failed": 1}


def test_indexing_timeout_fails_only_that_article_and_the_next_run_settles_it():
    fake = FakeOpenAI()
    fake.final_status[1] = "timeout"
    summary = run(fake, [make_article(1), make_article(2)], group_size=2)
    assert outcomes(summary) == {"added": 1, "updated": 0, "skipped": 0, "failed": 1}
    assert fake.copies_of(1)[0].status == "in_progress"  # Server-side work was not cancelled.

    del fake.final_status[1]
    uploads = fake.uploads
    summary = run(fake, [make_article(1), make_article(2)])
    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 2, "failed": 0}
    assert fake.uploads == uploads


def test_in_progress_copy_that_never_finishes_fails_the_article_without_uploading():
    fake = FakeOpenAI()
    fake.seed(1, make_article(1).content_hash, status="in_progress")
    fake.final_status[1] = "timeout"
    summary = run(fake, [make_article(1)])
    assert outcomes(summary) == {"added": 0, "updated": 0, "skipped": 0, "failed": 1}
    assert fake.uploads == 0


def test_missing_from_source_is_a_warning_and_keeps_the_copy():
    fake = FakeOpenAI()
    gone = fake.seed(99, "h")
    summary = run(fake, [make_article(1)])
    assert summary.warnings == 1 and summary.ok
    assert gone in fake.items and fake.deleted == []
    assert 99 not in summary.outcomes


def test_incomplete_inventory_aborts_before_any_write():
    fake = FakeOpenAI()
    fake.seed(1, "h")
    fake.seed(2, "h")
    fake.list_error_after = 1
    summary = run(fake, [make_article(3)])
    assert summary.aborted == "inventory" and not summary.ok
    assert fake.uploads == 0 and fake.deleted == []


def test_invalid_credentials_stop_the_run():
    fake = FakeOpenAI()
    fake.list_error_after, fake.list_error = 0, auth_error()
    fake.seed(1, "h")
    summary = run(fake, [make_article(1)])
    assert summary.aborted == "auth" and not summary.ok


def test_every_article_is_counted_exactly_once():
    fake = FakeOpenAI()
    fake.fail_upload.add(3)
    fake.seed(2, make_article(2).content_hash)
    summary = run(fake, [make_article(i) for i in (1, 2, 3)])
    assert sorted(summary.outcomes) == [1, 2, 3]
    assert sum(summary.count(name) for name in ("added", "updated", "skipped", "failed")) == 3


# --- Chunk reporting --------------------------------------------------------------------------


def test_estimate_and_observation_cover_only_newly_indexed_files():
    fake = FakeOpenAI()
    fake.chunks_per_file = 3
    summary = run(fake, [make_article(1), make_article(2)], tokens=lambda text: 801)
    assert summary.files_indexed == 2
    assert summary.chunks_estimated == 4  # 2 chunks each.
    assert summary.line().endswith("chunks_estimated=4 chunks_observed=6")


def test_observation_ignores_results_of_the_old_copy():
    fake = FakeOpenAI()
    fake.chunks_per_file = 2
    run(fake, [make_article(1, "v1")])
    summary = run(fake, [make_article(1, "v2")])  # The old copy is still searchable during observation.
    assert summary.chunks_observed == 2


def test_failed_observation_reports_unknown_without_failing_the_sync():
    fake = FakeOpenAI()
    fake.search_error = True
    summary = run(fake, [make_article(1)])
    assert summary.ok and summary.count("added") == 1
    assert summary.line().endswith("chunks_observed=unknown")


def test_summary_line_matches_the_documented_format(caplog):
    summary = Summary(outcomes={1: "added", 2: "updated", 3: "skipped"}, warnings=1, files_indexed=2,
                      chunks_estimated=8, chunks_observed=8)
    assert summary.line() == ("summary added=1 updated=1 skipped=1 failed=0 warnings=1 "
                              "files_indexed=2 chunks_estimated=8 chunks_observed=8")


def test_logs_do_not_contain_article_text(caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    run(FakeOpenAI(), [make_article(1, "SECRET BODY TEXT")])
    assert "SECRET BODY TEXT" not in caplog.text


# --- Review fixes: credentials, retries and log hygiene ---------------------------------------


@pytest.mark.parametrize("error", [auth_error(), permission_error()], ids=["401", "403"])
def test_credential_errors_while_attaching_stop_the_run(error):
    fake = FakeOpenAI()
    fake.attach_exception = error
    summary = run(fake, [make_article(i) for i in (1, 2, 3)], group_size=3)
    assert summary.aborted == "auth" and not summary.ok
    assert fake.uploads == 1  # No further uploads, so no further unattached files.
    assert summary.failed == 0


def test_credential_error_while_counting_chunks_stops_the_run():
    fake = FakeOpenAI()
    fake.search_exception = auth_error()
    summary = run(fake, [make_article(1)])
    assert summary.aborted == "auth" and not summary.ok


def test_chunk_observation_uses_the_client_that_never_retries():
    reader, writer = FakeOpenAI(), FakeOpenAI()
    writer.items = reader.items  # One shared store, two clients.
    run_sync([make_article(1)], reader, writer, STORE, tokens=lambda text: 100)
    assert reader.search_calls == 0 and writer.search_calls == 1


def test_summary_line_reports_why_the_run_stopped():
    assert Summary(aborted="auth").line().endswith("chunks_observed=0 aborted=auth")
    assert "aborted" not in Summary().line()


def test_logs_do_not_contain_exception_messages(caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    fake = FakeOpenAI()
    fake.fail_upload.add(1)
    run(fake, [make_article(1)])
    fake.list_error_after, fake.list_error = 0, auth_error("Incorrect API key provided: sk-test-SECRET1234")
    fake.seed(2, "h")
    run(fake, [make_article(1)])
    assert "SECRET-IN-MESSAGE" not in caplog.text and "SECRET1234" not in caplog.text
    assert "AuthenticationError" in caplog.text and "RuntimeError" in caplog.text
