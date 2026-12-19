"""Validate a Zendesk article and convert its HTML body into the indexed Markdown document."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from urllib.parse import urlparse

from bs4 import BeautifulSoup
from markdownify import markdownify

# Tags that never carry article content.
NOISE_TAGS = ("script", "style", "noscript", "nav", "aside", "form")

# Embeds from these hosts become a plain link. Any other iframe is dropped.
VIDEO_HOSTS = ("youtube.com", "youtube-nocookie.com", "youtu.be", "vimeo.com", "wistia.com", "loom.com")

# A table containing any of these inside a cell cannot be a one-line-per-row Markdown table.
BLOCKS_IN_CELL = ("ul", "ol", "table", "pre", "img", "figure", "iframe", "video", "hr",
                  "h1", "h2", "h3", "h4", "h5", "h6", "blockquote")
TABLE_PARTS = ("table", "thead", "tbody", "tfoot", "tr", "td", "th")


class InvalidArticle(Exception):
    """The article is not publishable or has no usable content. It is skipped, not an error."""


@dataclass(frozen=True)
class Article:
    """A valid article ready to be saved and indexed."""

    id: int
    title: str
    url: str
    markdown: str

    @property
    def data(self) -> bytes:
        """The exact bytes that are saved, uploaded and hashed."""
        return self.markdown.encode("utf-8")

    @property
    def content_hash(self) -> str:
        return hashlib.sha256(self.data).hexdigest()


def convert_article(raw: dict) -> Article:
    """Build an Article from one Zendesk record.

    Raises InvalidArticle for drafts and articles without a title, URL or body text.
    A record missing a required field raises KeyError, which callers treat as a schema error.
    """
    article_id = int(raw["id"])
    title = " ".join((raw["title"] or "").split())
    url = (raw["html_url"] or "").strip()
    if raw.get("draft"):
        raise InvalidArticle("draft")
    if not title:
        raise InvalidArticle("empty_title")
    if not url:
        raise InvalidArticle("empty_url")

    body = html_to_markdown(raw.get("body") or "")
    if not body:
        raise InvalidArticle("empty_body")

    document = f"# {title}\n\nArticle URL: {url}\n\n{body}\n\nArticle URL: {url}\n"
    return Article(id=article_id, title=title, url=url, markdown=document)


def html_to_markdown(html: str) -> str:
    """Convert an article body to normalized Markdown. Returns an empty string if no text remains."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(NOISE_TAGS):
        tag.decompose()
    _convert_embeds(soup)
    _drop_images_without_alt(soup)
    _simplify_bold(soup)
    _merge_adjacent_bold(soup)
    _prepare_tables(soup)
    text = markdownify(
        str(soup),
        heading_style="ATX",
        bullets="-",
        escape_underscores=False,
        escape_asterisks=False,
    )
    return _normalize(text)


def _convert_embeds(soup: BeautifulSoup) -> None:
    """Replace video iframes and <video> tags with a link. Drop every other embed."""
    for tag in soup(["iframe", "video"]):
        src = tag.get("src") or (tag.find("source") or {}).get("src") or ""
        if src.startswith("//"):
            src = "https:" + src
        host = urlparse(src).hostname or ""
        if any(host == h or host.endswith("." + h) for h in VIDEO_HOSTS):
            link = soup.new_tag("a", href=src)
            link.string = "Embedded video"
            paragraph = soup.new_tag("p")
            paragraph.append(link)
            tag.replace_with(paragraph)
        else:
            tag.decompose()


def _drop_images_without_alt(soup: BeautifulSoup) -> None:
    """Keep images that have alt text. An image without it adds only a URL."""
    for img in soup("img"):
        if not (img.get("alt") or "").strip() or not img.get("src"):
            img.decompose()


def _simplify_bold(soup: BeautifulSoup) -> None:
    """Remove markup that makes the Markdown converter emit stray ``****``.

    Spans carry no Markdown meaning. Bold inside bold adds nothing. Bold around no text
    (only an image) or around asterisks only (a footnote marker) is dropped. Bold around other
    symbols such as ``+`` or ``->`` stays, because it marks a button label.
    """
    for span in soup("span"):
        span.unwrap()
    for tag in soup(["strong", "b"]):
        text = tag.get_text().strip()
        if tag.find_parent(["strong", "b"]) or not text or set(text) == {"*"}:
            tag.unwrap()


def _merge_adjacent_bold(soup: BeautifulSoup) -> None:
    """Join <strong>a</strong><strong>b</strong> so it renders as **ab** instead of **a****b**."""
    for tag in soup(["strong", "b"]):
        if tag.parent is None:  # Already merged into an earlier tag.
            continue
        following = tag.next_sibling
        while following is not None and getattr(following, "name", None) in ("strong", "b"):
            for child in list(following.contents):
                tag.append(child)
            after = following.next_sibling
            following.decompose()
            following = after


def _prepare_tables(soup: BeautifulSoup) -> None:
    """Keep simple tables as Markdown tables and flatten the rest into plain blocks.

    The text of a flattened table stays in reading order, so no custom table parser is needed.
    """
    for table in soup("table"):
        if _is_simple_table(table):
            _promote_first_row_to_header(table)
        else:
            for part in table.find_all(["colgroup", "col", "caption"]):
                part.decompose()
            for part in table.find_all(TABLE_PARTS):
                part.name = "div"
            table.name = "div"


def _is_simple_table(table) -> bool:
    cells = table.find_all(["td", "th"])
    if not cells:
        return False
    for cell in cells:
        if cell.has_attr("colspan") or cell.has_attr("rowspan"):
            return False
        if cell.find(BLOCKS_IN_CELL) or len(cell.find_all("p")) > 1:
            return False
    return True


def _promote_first_row_to_header(table) -> None:
    """Markdown tables need a header row. Use the first row when the source has none."""
    first_row = table.find("tr")
    if first_row is not None and not first_row.find("th"):
        for cell in first_row.find_all("td"):
            cell.name = "th"


def _normalize(text: str) -> str:
    """Stable formatting: LF endings, no trailing spaces, at most one blank line.

    Lines inside fenced code blocks are left untouched, so code indentation survives.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lines: list[str] = []
    in_fence = False
    blank_run = 0
    for line in text.split("\n"):
        is_fence = line.lstrip().startswith("```")
        if is_fence:
            in_fence = not in_fence
        if in_fence or is_fence:
            lines.append(line)
            blank_run = 0
            continue
        line = line.rstrip()
        if not line:
            blank_run += 1
            if blank_run > 1:
                continue
        else:
            blank_run = 0
        lines.append(line)
    return "\n".join(lines).strip()
