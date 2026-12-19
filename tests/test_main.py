import logging
import subprocess
import sys
from pathlib import Path

import pytest

import main
import sync
from fake_openai import FakeOpenAI, auth_error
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


# --- Sync and store creation (always against the fake client) -----------------------------------

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def configured(monkeypatch):
    """Environment with credentials, and a fake OpenAI client instead of the real one."""
    fake = FakeOpenAI()
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-not-real")
    monkeypatch.setenv("OPENAI_VECTOR_STORE_ID", "vs_test")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(sync, "make_clients", lambda api_key: (fake, fake))
    return fake


def summary_line(caplog) -> str:
    return next(r.getMessage() for r in caplog.records if r.getMessage().startswith("summary "))


def test_sync_indexes_everything_then_skips_everything(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())

    assert main.run_sync_mode(tmp_path) == 0
    assert "summary added=32 updated=0 skipped=0 failed=0" in summary_line(caplog)
    assert len(list(tmp_path.glob("*.md"))) == 32  # The Markdown is also saved locally.
    uploads = configured.uploads

    caplog.clear()
    assert main.run_sync_mode(tmp_path) == 0
    assert "summary added=0 updated=0 skipped=32 failed=0" in summary_line(caplog)
    assert configured.uploads == uploads


def test_sync_without_configuration_exits_2_and_does_nothing(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    for name in ("OPENAI_API_KEY", "API_KEY", "OPENAI_VECTOR_STORE_ID"):
        monkeypatch.delenv(name, raising=False)

    def must_not_run():
        raise AssertionError("the feed must not be read without configuration")

    monkeypatch.setattr(main, "fetch_articles", must_not_run)
    assert main.run_sync_mode(tmp_path) == 2
    assert summary_line(caplog).endswith("aborted=config")


def test_api_key_alias_is_accepted(configured, monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.setenv("API_KEY", "alias-key-not-real")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())
    assert main.run_sync_mode(tmp_path) == 0


def test_unreadable_record_fails_the_run_but_the_rest_is_indexed(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    broken = {"id": 9003, "title": "No URL", "body": "<p>x</p>"}
    monkeypatch.setattr(main, "fetch_articles", lambda: feed() + [broken])
    assert main.run_sync_mode(tmp_path) == 1
    assert "added=32 updated=0 skipped=0 failed=1" in summary_line(caplog)


def test_unusable_feed_prints_a_summary_and_never_touches_the_store(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed(count=10))
    assert main.run_sync_mode(tmp_path) == 1
    assert "summary added=0" in summary_line(caplog)
    assert configured.uploads == 0 and configured.items == {}


def test_invalid_credentials_exit_nonzero_with_a_summary(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    configured.list_error_after, configured.list_error = 0, auth_error()
    configured.seed(1, "h")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())
    assert main.run_sync_mode(tmp_path) == 1
    assert "summary added=0" in summary_line(caplog)
    assert "test-key-not-real" not in caplog.text


def test_create_store_prints_only_the_store_id(configured, capsys):
    assert main.run_create_store() == 0
    assert capsys.readouterr().out.strip() == "vs_created"


def test_create_store_requires_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)
    assert main.run_create_store() == 2


def test_export_only_never_loads_the_openai_sdk(tmp_path):
    """--export-only must work without OpenAI, so importing and running it may not load the SDK."""
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "import main\n"
        "main.fetch_articles = lambda: [{'id': i, 'title': f'T{i}', 'html_url': f'https://e.com/{i}', "
        "'draft': False, 'body': '<p>x</p>'} for i in list(range(1, 31)) + [main.YOUTUBE_GUIDE_ID]]\n"
        f"assert main.run_export_only(Path({str(tmp_path)!r})) == 0\n"
        "assert 'openai' not in sys.modules and 'tiktoken' not in sys.modules, 'SDK was loaded'\n"
    )
    result = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_local_write_failure_still_prints_a_summary(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())

    def disk_full(article, output_dir):
        raise OSError("no space left on device")

    monkeypatch.setattr(main, "save_article", disk_full)
    assert main.run_sync_mode(tmp_path) == 1
    assert summary_line(caplog).endswith("aborted=local_write")
    assert configured.uploads == 0


def test_unexpected_error_still_prints_a_summary_without_the_message(configured, monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())

    def explode(*args, **kwargs):
        raise RuntimeError("secret detail sk-test-SECRET1234")

    monkeypatch.setattr(sync, "run_sync", explode)
    assert main.run_sync_mode(tmp_path) == 1
    assert summary_line(caplog).endswith("aborted=unexpected")
    assert "SECRET1234" not in caplog.text and "RuntimeError" in caplog.text


def test_create_store_failure_does_not_log_the_error_message(configured, monkeypatch, caplog):
    def refuse(name):
        raise auth_error("Incorrect API key provided: sk-test-SECRET1234")

    monkeypatch.setattr(configured.vector_stores, "create", refuse)
    assert main.run_create_store() == 1
    assert "SECRET1234" not in caplog.text and "AuthenticationError" in caplog.text


def test_export_only_write_failure_still_prints_a_summary(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="knowledge_sync")
    monkeypatch.setattr(main, "fetch_articles", lambda: feed())

    def disk_full(article, output_dir):
        raise OSError("no space left on device")

    monkeypatch.setattr(main, "save_article", disk_full)
    assert main.run_export_only(tmp_path) == 1
    assert "export-only summary" in caplog.text
