import logging

import pytest

import main
from zendesk import ZendeskError


def raw(article_id, **overrides):
    record = {
        "id": article_id,
        "title": f"Title {article_id}",
        "html_url": f"https://example.com/articles/{article_id}",
        "draft": False,
        "body": f"<p>Body of article {article_id}</p>",
    }
    record.update(overrides)
    return record


def feed(count=31, guide=True):
    articles = [raw(i) for i in range(1, count + 1)]
    if guide:
        articles.append(raw(main.YOUTUBE_GUIDE_ID))
    return articles


def run(monkeypatch, tmp_path, articles):
    monkeypatch.setattr(main, "fetch_articles", lambda: articles)
    return main.run_export_only(tmp_path), sorted(p.name for p in tmp_path.glob("*.md"))


def test_exports_every_valid_article(monkeypatch, tmp_path):
    code, files = run(monkeypatch, tmp_path, feed())
    assert code == 0
    assert len(files) == 32
    assert f"{main.YOUTUBE_GUIDE_ID}.md" in files


def test_invalid_articles_are_skipped_without_failing(monkeypatch, tmp_path):
    articles = feed() + [raw(9001, draft=True), raw(9002, body="")]
    code, files = run(monkeypatch, tmp_path, articles)
    assert code == 0
    assert len(files) == 32


def test_failed_record_exits_nonzero_but_others_are_exported(monkeypatch, tmp_path):
    broken = {"id": 9003, "title": "No URL", "body": "<p>x</p>"}  # html_url is missing
    code, files = run(monkeypatch, tmp_path, feed() + [broken])
    assert code == 1
    assert len(files) == 32


def test_fewer_than_30_valid_articles_writes_nothing(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    code, files = run(monkeypatch, tmp_path, feed(count=28))  # 28 + guide = 29
    assert code == 1
    assert files == []
    assert "export-only summary exported=0" in caplog.text


def test_missing_youtube_guide_writes_nothing(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    code, files = run(monkeypatch, tmp_path, feed(count=40, guide=False))
    assert code == 1
    assert files == []
    assert "guide=missing" in caplog.text


def test_unreadable_feed_exits_nonzero_and_still_logs_a_summary(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")

    def broken():
        raise ZendeskError("boom")

    monkeypatch.setattr(main, "fetch_articles", broken)
    assert main.run_export_only(tmp_path) == 1
    assert list(tmp_path.glob("*.md")) == []
    assert "export-only summary exported=0" in caplog.text


def test_modes_are_mutually_exclusive():
    with pytest.raises(SystemExit):
        main.parse_args(["--export-only", "--create-store"])
