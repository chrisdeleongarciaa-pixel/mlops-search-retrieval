"""Record model and tool exchanges, and replay them exactly.

Sampling at temperature 0 on a batching server is not bitwise deterministic, so an agent run cannot
promise byte-identical outputs the way a ranking run does. It records instead: every model request
and tool call is keyed by the SHA-256 of its canonical JSON and stored with its response. Replay
serves the stored responses, and an agent replayed from its cassette produces byte-identical
`run.trec` and `per-query.jsonl` on any machine, without a GPU or an index. A request the cassette
does not hold fails the replay, so a code change that alters any request is detected.
"""

import asyncio
import gzip
from hashlib import sha256
import json
from pathlib import Path

from search_retrieval.contracts.canonical import canonical_json


class ReplayMiss(KeyError):
    """The replayed run issued a request that the recorded run did not."""


def request_key(kind: str, request: dict) -> str:
    return sha256(canonical_json({"kind": kind, "request": request})).hexdigest()


class Cassette:
    def __init__(self, path: Path, mode: str):
        if mode not in ("record", "replay"):
            raise ValueError("A cassette records or replays")
        self.path, self.mode = Path(path), mode
        self._entries: dict[str, dict] = {}
        self._lock = asyncio.Lock()
        if mode == "replay":
            with gzip.open(self.path, "rt", encoding="utf-8") as source:
                for line in source:
                    entry = json.loads(line)
                    self._entries[entry["key"]] = entry
        elif self.path.exists():
            raise FileExistsError(self.path)
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)

    def __len__(self) -> int:
        return len(self._entries)

    def lookup(self, kind: str, request: dict) -> dict:
        key = request_key(kind, request)
        try:
            return self._entries[key]["response"]
        except KeyError as error:
            raise ReplayMiss(f"{kind} request {key[:12]} is not in {self.path.name}") from error

    async def store(self, kind: str, request: dict, response: dict) -> None:
        async with self._lock:
            self.store_now(kind, request, response)

    def store_now(self, kind: str, request: dict, response: dict) -> None:
        """For synchronous callers; on one event loop no other task runs in between."""
        if self.mode != "record":
            raise RuntimeError("A replaying cassette is read-only")
        key = request_key(kind, request)
        # Identical requests can recur within a run (a repeated query); keep the first answer.
        self._entries.setdefault(key, {"key": key, "kind": kind, "request": request, "response": response})

    def save(self) -> str:
        """Write entries sorted by key, so the file depends only on its contents. Returns its SHA-256."""
        if self.mode != "record":
            raise RuntimeError("Only a recording cassette is saved")
        staging = self.path.with_name(self.path.name + ".partial")
        with open(staging, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0, filename="") as target:
            for key in sorted(self._entries):
                target.write(canonical_json(self._entries[key]) + b"\n")
        staging.rename(self.path)
        return sha256(self.path.read_bytes()).hexdigest()
