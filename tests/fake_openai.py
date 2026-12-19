"""In-memory stand-in for the parts of the OpenAI client that sync.py uses.

It also lets a test inject the failures the job must survive.
"""

from types import SimpleNamespace

try:
    import httpx2 as httpx  # The OpenAI SDK may ship its HTTP client under this name.
except ImportError:
    import httpx
import openai


def auth_error(message: str = "invalid key") -> openai.AuthenticationError:
    response = httpx.Response(401, request=httpx.Request("GET", "https://api.openai.com/v1/test"))
    return openai.AuthenticationError(message, response=response, body=None)


def permission_error() -> openai.PermissionDeniedError:
    response = httpx.Response(403, request=httpx.Request("POST", "https://api.openai.com/v1/test"))
    return openai.PermissionDeniedError("no permission", response=response, body=None)


class FakeOpenAI:
    def __init__(self):
        self.files = SimpleNamespace(create=self._upload)
        self.vector_stores = SimpleNamespace(
            files=SimpleNamespace(list=self._list, create=self._attach, poll=self._poll, delete=self._delete),
            search=self._search,
            create=self._create_store,
        )
        self.items: dict[str, SimpleNamespace] = {}  # Vector store files by ID.
        self._clock = 0
        self._names: dict[str, int] = {}  # Uploaded file ID -> article ID.
        # What the tests can observe.
        self.uploads = 0
        self.attach_calls: list[dict] = []
        self.deleted: list[str] = []
        # Failures the tests can inject.
        self.fail_upload: set[int] = set()  # Article IDs.
        self.fail_attach: set[int] = set()
        self.final_status: dict[int, str] = {}  # Article ID -> failed, cancelled or timeout.
        self.fail_delete: set[str] = set()  # File IDs.
        self.list_error_after: int | None = None
        self.list_error: Exception | None = None
        self.search_error = False
        self.search_exception: Exception | None = None
        self.search_calls = 0
        self.attach_exception: Exception | None = None
        self.chunks_per_file = 2

    def with_options(self, **_):
        return self

    # --- helpers for tests ---
    def seed(self, article_id: int, content_hash: str, status: str = "completed", attributes=None) -> str:
        """Put a copy directly into the store, as if an earlier run had left it there."""
        self._clock += 1
        file_id = f"seed-{self._clock}"
        attrs = attributes if attributes is not None else {"article_id": str(article_id), "content_hash": content_hash}
        self.items[file_id] = SimpleNamespace(id=file_id, status=status, attributes=attrs,
                                              created_at=self._clock, last_error=None)
        return file_id

    def copies_of(self, article_id: int) -> list[SimpleNamespace]:
        return [i for i in self.items.values() if (i.attributes or {}).get("article_id") == str(article_id)]

    # --- the client surface ---
    def _upload(self, file, purpose):
        name, _data, _mime = file
        article_id = int(name.removesuffix(".md"))
        if article_id in self.fail_upload:
            raise RuntimeError("upload failed token=SECRET-IN-MESSAGE")
        self.uploads += 1
        file_id = f"file-{self.uploads}"
        self._names[file_id] = article_id
        return SimpleNamespace(id=file_id)

    def _attach(self, store_id, file_id, attributes, chunking_strategy):
        article_id = self._names[file_id]
        if self.attach_exception:
            raise self.attach_exception
        if article_id in self.fail_attach:
            raise RuntimeError("attach failed")
        self.attach_calls.append({"attributes": attributes, "chunking_strategy": chunking_strategy})
        self._clock += 1
        self.items[file_id] = SimpleNamespace(id=file_id, status="in_progress", attributes=attributes,
                                              created_at=self._clock, last_error=None)
        return self.items[file_id]

    def _poll(self, file_id, vector_store_id, max_wait_seconds):
        item = self.items[file_id]
        if item.status == "in_progress":
            outcome = self.final_status.get(int(item.attributes["article_id"]), "completed")
            if outcome == "timeout":
                raise TimeoutError("still in progress")
            item.status = outcome
            if outcome == "failed":
                item.last_error = SimpleNamespace(code="server_error", message="boom")
        return item

    def _delete(self, file_id, vector_store_id):
        if file_id in self.fail_delete:
            raise RuntimeError("delete failed")
        del self.items[file_id]
        self.deleted.append(file_id)

    def _list(self, store_id, limit):
        for position, item in enumerate(list(self.items.values())):
            if self.list_error_after is not None and position >= self.list_error_after:
                raise self.list_error or RuntimeError("page failed")
            yield item

    def _search(self, store_id, query, filters, max_num_results, ranking_options, rewrite_query):
        self.search_calls += 1
        if self.search_exception:
            raise self.search_exception
        if self.search_error:
            raise RuntimeError("search failed")
        wanted = filters["value"]
        return [
            SimpleNamespace(file_id=item.id, content=[SimpleNamespace(text="chunk")])
            for item in self.items.values()
            if (item.attributes or {}).get("article_id") == wanted and item.status == "completed"
            for _ in range(self.chunks_per_file)
        ]

    def _create_store(self, name):
        return SimpleNamespace(id="vs_created", name=name)
