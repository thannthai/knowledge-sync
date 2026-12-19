from pathlib import Path

import pytest

from converter import InvalidArticle, convert_article, html_to_markdown

FIXTURES = Path(__file__).parent / "fixtures"


def raw_article(**overrides) -> dict:
    raw = {
        "id": 1001,
        "title": "Sample   Article\nTitle",
        "html_url": "https://example.com/hc/en-us/articles/1001-sample",
        "draft": False,
        "body": (FIXTURES / "sample_article.html").read_text(encoding="utf-8"),
    }
    raw.update(overrides)
    return raw


def test_golden_output_matches_byte_for_byte():
    """The saved document for a fixed input never changes unnoticed (it drives re-indexing)."""
    article = convert_article(raw_article())
    assert article.data == (FIXTURES / "sample_article.md").read_bytes()


def test_hash_is_stable_across_conversions():
    assert convert_article(raw_article()).content_hash == convert_article(raw_article()).content_hash


def test_hash_changes_with_title_url_or_body():
    base = convert_article(raw_article()).content_hash
    assert convert_article(raw_article(title="Other title")).content_hash != base
    assert convert_article(raw_article(html_url="https://example.com/other")).content_hash != base
    assert convert_article(raw_article(body="<p>Different body</p>")).content_hash != base


def test_document_format_is_stable():
    document = convert_article(raw_article()).markdown
    assert document.startswith("# Sample Article Title\n\nArticle URL: https://example.com/hc/en-us/articles/1001-sample\n\n")
    assert document.endswith("\n\nArticle URL: https://example.com/hc/en-us/articles/1001-sample\n")
    assert "\r" not in document
    assert "\xa0" not in document
    assert all(line == line.rstrip() for line in document.split("\n") if not line.startswith(("    ", "\t")))


def test_relative_links_code_and_headings_are_preserved():
    body = html_to_markdown((FIXTURES / "sample_article.html").read_text(encoding="utf-8"))
    assert "[related guide](/hc/en-us/articles/2002-related-guide)" in body
    assert '```\ndef hello():\n    print("hi")\n\n\n    return 1\n```' in body
    assert "\n## Getting started\n" in f"\n{body}"
    assert "`config_value`" in body


def test_noise_and_empty_alt_images_are_removed():
    body = html_to_markdown((FIXTURES / "sample_article.html").read_text(encoding="utf-8"))
    for noise in ("trackPageView", ".hidden", "Home", "decoration.png", "canva.com"):
        assert noise not in body


def test_video_embed_becomes_link():
    body = html_to_markdown('<iframe src="//www.youtube-nocookie.com/embed/abc"></iframe>')
    assert body == "[Embedded video](https://www.youtube-nocookie.com/embed/abc)"


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"draft": True}, "draft"),
        ({"title": "   "}, "empty_title"),
        ({"title": None}, "empty_title"),
        ({"html_url": ""}, "empty_url"),
        ({"body": None}, "empty_body"),
        ({"body": ""}, "empty_body"),
        ({"body": "<p>&nbsp;</p><script>x()</script>"}, "empty_body"),
    ],
)
def test_invalid_articles_are_rejected(overrides, reason):
    with pytest.raises(InvalidArticle, match=reason):
        convert_article(raw_article(**overrides))


def test_missing_required_field_is_a_schema_error():
    raw = raw_article()
    del raw["id"]
    with pytest.raises(KeyError):
        convert_article(raw)


def test_adjacent_bold_runs_are_merged():
    assert html_to_markdown("<p><strong>Click</strong><strong>Save</strong> now</p>") == "**ClickSave** now"
    assert html_to_markdown("<p><strong>Instruction 2</strong><strong>:</strong> text</p>") == "**Instruction 2:** text"
    assert html_to_markdown("<p><b>a</b><strong>b</strong><b>c</b></p>") == "**abc**"


def test_bold_markup_that_breaks_the_converter_is_simplified():
    assert html_to_markdown('<p><strong><span class="u">Instruction 2</span>:</strong> text</p>') == "**Instruction 2:** text"
    assert html_to_markdown("<p><strong><strong>Thank You</strong></strong> - text</p>") == "**Thank You** - text"
    assert html_to_markdown("<p><strong>Free plan</strong><strong>*</strong></p>") == "**Free plan***"
    assert html_to_markdown('<p><strong><img src="https://x/a.png" alt="Step 3"></strong></p>') == "![Step 3](https://x/a.png)"
    assert html_to_markdown("<p>Click <strong>+</strong> or <strong>-</strong></p>") == "Click **+** or **-**"


def test_literal_asterisks_in_text_are_not_removed():
    """Only adjacent bold tags are merged. Masked values such as passwords stay intact."""
    assert html_to_markdown("<p>Password: ****</p>") == "Password: ****"
    assert html_to_markdown("<p>Use <code>****</code> as a mask</p>") == "Use `****` as a mask"
