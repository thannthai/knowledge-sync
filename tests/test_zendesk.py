import pytest
import requests

from zendesk import ZendeskError, fetch_articles


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status

    def raise_for_status(self):
        if self.status >= 400:
            raise requests.HTTPError(f"HTTP {self.status}")

    def json(self):
        return self.payload


class FakeSession:
    """Serves pages by URL and records the requested URLs."""

    def __init__(self, pages, status=200):
        self.pages, self.status, self.requested = pages, status, []

    def get(self, url, timeout):
        self.requested.append(url)
        return FakeResponse(self.pages[url], self.status)


def page(ids, count, next_url=None):
    return {"count": count, "next_page": next_url, "articles": [{"id": i} for i in ids]}


def test_follows_next_page_until_null():
    session = FakeSession({"p1": page([1, 2], 3, "p2"), "p2": page([3], 3)})
    assert [a["id"] for a in fetch_articles(session, "p1")] == [1, 2, 3]
    assert session.requested == ["p1", "p2"]


def test_duplicates_are_removed_by_id():
    session = FakeSession({"p1": page([1, 2], 3, "p2"), "p2": page([2, 3], 3)})
    assert sorted(a["id"] for a in fetch_articles(session, "p1")) == [1, 2, 3]


def test_count_mismatch_is_an_error():
    session = FakeSession({"p1": page([1, 2], 3)})
    with pytest.raises(ZendeskError, match="3 articles but 2"):
        fetch_articles(session, "p1")


def test_repeated_next_page_is_an_error():
    session = FakeSession({"p1": page([1], 1, "p1")})
    with pytest.raises(ZendeskError, match="did not terminate"):
        fetch_articles(session, "p1")


def test_http_error_is_wrapped():
    session = FakeSession({"p1": page([1], 1)}, status=500)
    with pytest.raises(ZendeskError, match="Could not read"):
        fetch_articles(session, "p1")


def test_malformed_page_is_wrapped():
    session = FakeSession({"p1": {"articles": []}})
    with pytest.raises(ZendeskError, match="Could not read"):
        fetch_articles(session, "p1")


def test_record_without_id_stops_the_read():
    """A record with no ID cannot be deduplicated or counted, so the whole read is rejected."""
    session = FakeSession({"p1": {"count": 1, "next_page": None, "articles": [{"title": "no id"}]}})
    with pytest.raises(ZendeskError, match="Could not read"):
        fetch_articles(session, "p1")
