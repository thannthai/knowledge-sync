"""Check the requests the real OpenAI SDK builds for our calls. The HTTP transport is mocked, so nothing is sent."""

import json

import openai
import pytest

import sync
from converter import Article

try:
    import httpx2 as httpx
except ImportError:
    import httpx

FILE_ITEM = {"id": "file-1", "object": "vector_store.file", "created_at": 1, "vector_store_id": "vs_t",
             "usage_bytes": 0, "last_error": None}


@pytest.fixture
def wire():
    """A real SDK client whose HTTP calls are recorded and answered with canned responses."""
    requests = []

    def handler(request):
        body = request.content.decode() if request.content else ""
        requests.append((request.method, request.url.path, request.url.query.decode(), body))
        path, method = request.url.path, request.method
        if method == "POST" and path == "/v1/files":
            return httpx.Response(200, json={"id": "file-1", "object": "file", "bytes": 1, "created_at": 1,
                                             "filename": "1.md", "purpose": "assistants", "status": "processed"})
        if method == "POST" and path == "/v1/vector_stores/vs_t/files":
            return httpx.Response(200, json={**FILE_ITEM, "status": "in_progress"})
        if method == "GET" and path == "/v1/vector_stores/vs_t/files/file-1":
            return httpx.Response(200, json={**FILE_ITEM, "status": "completed"})
        if method == "GET" and path == "/v1/vector_stores/vs_t/files":
            item = {**FILE_ITEM, "id": "file-0", "status": "completed",
                    "attributes": {"article_id": "7", "content_hash": "abc"}}
            return httpx.Response(200, json={"object": "list", "data": [item], "has_more": False})
        if method == "POST" and path == "/v1/vector_stores/vs_t/search":
            result = {"file_id": "file-1", "filename": "1.md", "score": 0.5, "attributes": {},
                      "content": [{"type": "text", "text": "chunk"}]}
            return httpx.Response(200, json={"object": "vector_store.search_results.page", "search_query": ["q"],
                                             "has_more": False, "next_page": None, "data": [result]})
        if method == "DELETE" and path == "/v1/vector_stores/vs_t/files/file-1":
            return httpx.Response(200, json={"id": "file-1", "object": "vector_store.file.deleted", "deleted": True})
        return httpx.Response(404, json={"error": {"message": f"unexpected {method} {path}"}})

    client = openai.OpenAI(api_key="not-a-real-key", base_url="https://mock.invalid/v1", max_retries=0,
                           http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    return client, requests


def test_the_real_sdk_sends_the_requests_the_spec_describes(wire):
    client, requests = wire
    article = Article(id=1, title="T", url="https://e.com/1", markdown="# T\n\nbody\n")

    inventory = sync.load_inventory(client, "vs_t")
    file_id = sync._submit(article, client, "vs_t")
    indexed = client.vector_stores.files.poll(file_id, vector_store_id="vs_t", max_wait_seconds=5)
    observed = sync.observe_chunks(client, "vs_t", article, file_id)
    client.vector_stores.files.delete(file_id, vector_store_id="vs_t")

    assert [c.article_id for c in inventory[7]] == [7] and inventory[7][0].content_hash == "abc"
    assert file_id == "file-1" and indexed.status == "completed" and observed == 1

    by_call = {(method, path): body for method, path, _query, body in requests}
    attach = json.loads(by_call[("POST", "/v1/vector_stores/vs_t/files")])
    assert attach["file_id"] == "file-1"
    assert attach["attributes"] == {"article_id": "1", "content_hash": article.content_hash}
    assert attach["chunking_strategy"] == {"type": "static",
                                           "static": {"max_chunk_size_tokens": 800, "chunk_overlap_tokens": 100}}
    search = json.loads(by_call[("POST", "/v1/vector_stores/vs_t/search")])
    assert search["filters"] == {"type": "eq", "key": "article_id", "value": "1"}
    assert search["max_num_results"] == 50 and search["rewrite_query"] is False
    assert search["ranking_options"] == {"ranker": "none", "score_threshold": 0}
    assert ("DELETE", "/v1/vector_stores/vs_t/files/file-1") in by_call
    assert next(q for m, p, q, _ in requests if m == "GET" and p == "/v1/vector_stores/vs_t/files") == "limit=100"


def test_make_clients_never_retries_writes():
    reader, writer = sync.make_clients("not-a-real-key")
    assert writer.max_retries == 0 and reader.max_retries > 0
