"""Search and rerank backends behind scisearch-mcp. Injected at process start.

- `HttpRetrieval` calls the existing retrieval service (`POST /search`), whose collection label
  is the index generation every answer carries.
- `LocalDense` ranks a small store exhaustively with vectors from the same encoder. It serves
  SciFact, which has no Vespa projection in the reduced workbench, and fixture stores in tests.
- `TeiReranker` scores query-document pairs with a cross-encoder served by TEI (`POST /rerank`).
"""

from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class BackendUnavailable(RuntimeError):
    """A dependency failed; the tool call is refused rather than answered partially."""


class SearchBackend(Protocol):
    generation: str
    modes: tuple[str, ...]

    def search(self, query: str, k: int, mode: str) -> list[tuple[str, float]]: ...


class Reranker(Protocol):
    name: str

    def scores(self, query: str, texts: list[str]) -> list[float]: ...


def _post(url: str, body: dict, timeout: float) -> dict | list:
    request = Request(url, json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"}, method="POST")
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())
    except HTTPError as error:
        raise BackendUnavailable(f"{url} answered {error.code}") from error
    except (URLError, OSError, ValueError) as error:
        raise BackendUnavailable(f"{url} failed: {error}") from error


class HttpRetrieval:
    modes = ("hybrid", "bm25", "dense")

    def __init__(self, url: str, *, timeout: float = 5.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        try:
            with urlopen(self.url + "/health", timeout=timeout) as response:
                self.generation = json.loads(response.read())["collection"]
        except (URLError, OSError, ValueError, KeyError) as error:
            raise BackendUnavailable("The retrieval service did not report its collection") from error

    def search(self, query, k, mode):
        answer = _post(self.url + "/search", {"query": query, "route": mode, "k": k}, self.timeout)
        try:
            return [(str(doc), float(score)) for doc, score in answer["hits"]]
        except (KeyError, TypeError, ValueError) as error:
            raise BackendUnavailable("Malformed retrieval answer") from error


class Encoder(Protocol):
    def encode_queries(self, queries: list[str]) -> list[list[float]]: ...


@dataclass
class LocalDense:
    """Exact inner-product search over unit vectors held in memory."""

    ids: list[str]
    vectors: "object"  # numpy array (n, d), rows unit-normalized
    encoder: Encoder
    label: str
    modes = ("dense",)

    def __post_init__(self):
        import numpy as np

        self.vectors = np.asarray(self.vectors, dtype=np.float32)
        if self.vectors.ndim != 2 or self.vectors.shape[0] != len(self.ids) or len(set(self.ids)) != len(self.ids):
            raise ValueError("One unique ID per vector row")
        digest = sha256(self.label.encode())
        digest.update("\n".join(self.ids).encode())
        digest.update(self.vectors.tobytes())
        self.generation = f"local-{digest.hexdigest()[:24]}"

    def search(self, query, k, mode):
        import numpy as np

        if mode not in self.modes:
            raise ValueError(f"This backend serves {self.modes}")
        vector = np.asarray(self.encoder.encode_queries([query])[0], dtype=np.float32)
        scores = self.vectors @ vector
        order = sorted(range(len(self.ids)), key=lambda i: (-float(scores[i]), self.ids[i]))[:k]
        return [(self.ids[i], float(scores[i])) for i in order]


class TeiReranker:
    def __init__(self, url: str, name: str, *, timeout: float = 10.0, max_chars: int = 2000):
        self.url, self.name, self.timeout, self.max_chars = url.rstrip("/"), name, timeout, max_chars

    def scores(self, query, texts):
        if not texts:
            return []
        answer = _post(self.url + "/rerank", {"query": query, "texts": [t[:self.max_chars] for t in texts],
                                              "raw_scores": False, "truncate": True}, self.timeout)
        try:
            by_index = {int(row["index"]): float(row["score"]) for row in answer}
        except (KeyError, TypeError, ValueError) as error:
            raise BackendUnavailable("Malformed rerank answer") from error
        if set(by_index) != set(range(len(texts))):
            raise BackendUnavailable("The reranker did not score every text")
        return [by_index[i] for i in range(len(texts))]
