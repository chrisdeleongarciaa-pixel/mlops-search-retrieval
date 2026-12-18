"""Read-only SQLite store of papers and their citable chunks.

A store is built once from a pinned corpus and identified by its generation: the SHA-256 of every
paper's source digest and every chunk row, in paper and ordinal order. Each chunk records which
source text it slices, its UTF-8 byte range and the SHA-256 of those bytes, so a citation
`paper:ordinal` can be checked against the bytes it claims to quote by anyone holding the corpus.

Source texts of a paper:
- `abstract`: title + U+0020 + abstract, the bibliographic representation the index ranks.
  Ordinal 0 is always the whole of it.
- `full_paper`: the paper's full text, chunked by `chunking.chunk_text` (ordinals 1..n).
- `sentence`: one abstract sentence of a sentence-split corpus such as SciFact (ordinal i + 1 for
  sentence i), as a byte range of the abstract column, whose sentences are joined by U+0020.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import threading

from search_retrieval.agent.schemas import Paper, Passage
from search_retrieval.paperstore.chunking import check_chunks, chunk_text, digest
from search_retrieval.paperstore.lexical import normalized_title


SCHEMA = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE papers (
    paper_id TEXT PRIMARY KEY, title TEXT NOT NULL, abstract TEXT NOT NULL, full_text TEXT,
    title_key TEXT NOT NULL, source_sha256 TEXT NOT NULL, n_chunks INTEGER NOT NULL
);
CREATE TABLE chunks (
    paper_id TEXT NOT NULL REFERENCES papers(paper_id), ordinal INTEGER NOT NULL, source TEXT NOT NULL,
    byte_start INTEGER NOT NULL, byte_end INTEGER NOT NULL, sha256 TEXT NOT NULL,
    PRIMARY KEY (paper_id, ordinal)
);
CREATE INDEX papers_title ON papers(title_key);
"""


class StoreError(ValueError):
    """The store is missing, inconsistent with its generation, or a reference does not resolve."""


@dataclass(frozen=True)
class PaperRecord:
    paper_id: str
    title: str
    abstract: str
    full_text: str | None = None
    sentences: tuple[str, ...] | None = None


def representation(title: str, abstract: str) -> str:
    return f"{title} {abstract}"


def _chunk_rows(record: PaperRecord, max_bytes: int) -> list[tuple[int, str, int, int, str]]:
    text = representation(record.title, record.abstract).encode("utf-8")
    rows = [(0, "abstract", 0, len(text), digest(text))]
    if record.sentences is not None:
        if record.full_text is not None or " ".join(record.sentences) != record.abstract:
            raise StoreError(f"{record.paper_id}: sentences must join with U+0020 into the abstract")
        position = 0
        for index, sentence in enumerate(record.sentences):
            data = sentence.encode("utf-8")
            rows.append((index + 1, "sentence", position, position + len(data), digest(data)))
            position += len(data) + 1
    elif record.full_text:
        data = record.full_text.encode("utf-8")
        ranges = chunk_text(record.full_text, max_bytes)
        check_chunks(record.full_text, ranges, max_bytes)
        rows.extend((index + 1, "full_paper", start, end, digest(data[start:end]))
                    for index, (start, end) in enumerate(ranges))
    return rows


def source_digest(record: PaperRecord) -> str:
    body = {"title": record.title, "abstract": record.abstract, "full_text": record.full_text,
            "sentences": list(record.sentences) if record.sentences is not None else None}
    return digest(json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8"))


def _generation(connection: sqlite3.Connection) -> str:
    """Digest of paper sources and chunk rows, in paper ID and ordinal order, independent of insertion order."""
    generation = sha256()
    papers = connection.execute("SELECT paper_id, source_sha256 FROM papers ORDER BY paper_id")
    for paper_id, source in papers.fetchall():
        generation.update(f"{paper_id}\t{source}\n".encode())
        for row in connection.execute("SELECT ordinal, source, byte_start, byte_end, sha256 FROM chunks "
                                      "WHERE paper_id = ? ORDER BY ordinal", (paper_id,)):
            generation.update(("\t".join(map(str, row)) + "\n").encode())
    return generation.hexdigest()


def build(records: Iterable[PaperRecord], path: Path, *, name: str, max_bytes: int = 1500) -> str:
    """Write a new store and return its generation. Refuses an existing path and duplicate IDs."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    staging = path.with_name(path.name + ".partial")
    staging.unlink(missing_ok=True)
    connection = sqlite3.connect(staging)
    try:
        connection.executescript(SCHEMA)
        papers = 0
        for record in records:  # streamed: a corpus with full texts does not fit comfortably in memory
            record = replace(record, full_text=record.full_text or None)
            if not record.paper_id or ":" in record.paper_id:
                raise StoreError(f"Invalid paper ID: {record.paper_id!r}")
            chunks = _chunk_rows(record, max_bytes)
            try:
                connection.execute("INSERT INTO papers VALUES (?, ?, ?, ?, ?, ?, ?)", (
                    record.paper_id, record.title, record.abstract, record.full_text or None,
                    normalized_title(record.title), source_digest(record), len(chunks)))
            except sqlite3.IntegrityError as error:
                raise StoreError(f"Duplicate paper ID: {record.paper_id}") from error
            connection.executemany("INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?)",
                                   [(record.paper_id, *row) for row in chunks])
            papers += 1
        if not papers:
            raise StoreError("A store holds at least one paper")
        value = _generation(connection)
        connection.executemany("INSERT INTO meta VALUES (?, ?)", [
            ("generation", value), ("name", name), ("papers", str(papers)), ("max_bytes", str(max_bytes))])
        connection.commit()
    finally:
        connection.close()
    staging.rename(path)
    return value


class PaperStore:
    def __init__(self, path: Path, *, expected_generation: str | None = None):
        path = Path(path)
        if not path.is_file():
            raise StoreError(f"No paper store at {path}")
        self._local = threading.local()
        self.path = path
        meta = dict(self._db().execute("SELECT key, value FROM meta"))
        self.generation, self.name, self.papers = meta["generation"], meta["name"], int(meta["papers"])
        if expected_generation is not None and expected_generation != self.generation:
            raise StoreError(f"Store generation {self.generation} differs from {expected_generation}")

    def _db(self) -> sqlite3.Connection:
        connection = getattr(self._local, "connection", None)
        if connection is None:
            connection = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True)
            self._local.connection = connection
        return connection

    def _paper_row(self, paper_id: str):
        row = self._db().execute(
            "SELECT title, abstract, full_text, source_sha256, n_chunks FROM papers WHERE paper_id = ?",
            (paper_id,)).fetchone()
        if row is None:
            raise StoreError(f"Unknown paper: {paper_id}")
        return row

    def __contains__(self, paper_id: str) -> bool:
        return self._db().execute("SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)).fetchone() is not None

    def paper(self, paper_id: str) -> Paper:
        title, abstract, full_text, source, n_chunks = self._paper_row(paper_id)
        sentences = [p.text for p in self.passages(paper_id) if p.source == "sentence"] or None
        return Paper(paper_id=paper_id, title=title, abstract=abstract, n_chunks=n_chunks,
                     has_full_text=bool(full_text), sentences=sentences, source_sha256=source,
                     store_generation=self.generation)

    def title(self, paper_id: str) -> str:
        return self._paper_row(paper_id)[0]

    def snippet(self, paper_id: str, limit: int = 600) -> str:
        title, abstract, *_ = self._paper_row(paper_id)
        text = representation(title, abstract)
        return text if len(text) <= limit else text[:limit - 1].rstrip() + "…"

    def _text(self, source: str, title: str, abstract: str, full_text: str | None) -> bytes:
        if source == "abstract":
            return representation(title, abstract).encode("utf-8")
        if source == "sentence":
            return abstract.encode("utf-8")
        return (full_text or "").encode("utf-8")

    def passages(self, paper_id: str) -> list[Passage]:
        """Every chunk of a paper, in ordinal order, with its bytes checked against its digest."""
        title, abstract, full_text, *_ = self._paper_row(paper_id)
        result = []
        for ordinal, source, start, end, expected in self._db().execute(
                "SELECT ordinal, source, byte_start, byte_end, sha256 FROM chunks WHERE paper_id = ? ORDER BY ordinal",
                (paper_id,)):
            data = self._text(source, title, abstract, full_text)[start:end]
            if digest(data) != expected:
                raise StoreError(f"Chunk {paper_id}:{ordinal} does not match its digest")
            result.append(Passage(chunk_id=f"{paper_id}:{ordinal}", paper_id=paper_id, source=source,
                                  text=data.decode("utf-8"), byte_start=start, byte_end=end, sha256=expected,
                                  store_generation=self.generation))
        return result

    def passage(self, chunk_id: str) -> Passage:
        paper_id, _, ordinal = chunk_id.rpartition(":")
        if not paper_id or not ordinal.isdigit():
            raise StoreError(f"Invalid chunk ID: {chunk_id}")
        for passage in self.passages(paper_id):
            if passage.chunk_id == chunk_id:
                return passage
        raise StoreError(f"Unknown chunk: {chunk_id}")

    def by_title(self, title: str) -> list[str]:
        key = normalized_title(title)
        if not key:
            return []
        return [row[0] for row in self._db().execute(
            "SELECT paper_id FROM papers WHERE title_key = ? ORDER BY paper_id", (key,))]

    def iter_ids(self) -> Iterator[str]:
        for (paper_id,) in self._db().execute("SELECT paper_id FROM papers ORDER BY paper_id"):
            yield paper_id

    def verify(self) -> None:
        """Recompute the generation and every chunk digest from the texts. Reads the whole store."""
        for paper_id in list(self.iter_ids()):
            passages = self.passages(paper_id)  # raises on a chunk whose bytes differ from its digest
            title, abstract, full_text, source, _ = self._paper_row(paper_id)
            sentences = tuple(p.text for p in passages if p.source == "sentence") or None
            if source_digest(PaperRecord(paper_id, title, abstract, full_text, sentences)) != source:
                raise StoreError(f"Paper {paper_id} does not match its source digest")
        if _generation(self._db()) != self.generation:
            raise StoreError("Store contents do not match the recorded generation")
