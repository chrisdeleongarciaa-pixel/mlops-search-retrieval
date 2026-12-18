"""Deterministic chunking of a paper's text into citable UTF-8 byte ranges.

Postconditions, checked by `check_chunks` and its tests:
- every chunk is a contiguous byte range `[start, end)` of the UTF-8 encoding of the source text;
- ranges are ordered, do not overlap, never split a code point and never exceed `max_bytes`;
- the bytes outside all ranges are whitespace only, so no content is lost between chunks;
- the same text and limit always produce the same ranges.

Paragraphs (blank-line or single-newline separated) are packed greedily up to `max_bytes`; a
paragraph longer than the limit is cut at the last whitespace before it, or at a code-point
boundary when it has none.
"""

from hashlib import sha256
import re


PARAGRAPH = re.compile(r"\S(?:.*\S)?", re.DOTALL)
SEPARATOR = re.compile(r"\n\s*")


def _spans(text: str) -> list[tuple[int, int]]:
    """Character spans of non-blank paragraphs, split at line breaks."""
    spans, position = [], 0
    for separator in SEPARATOR.finditer(text):
        spans.append((position, separator.start()))
        position = separator.end()
    spans.append((position, len(text)))
    result = []
    for start, end in spans:
        piece = text[start:end]
        if match := PARAGRAPH.search(piece):
            result.append((start + match.start(), start + match.end()))
    return result


def _cut(text: str, start: int, end: int, offsets: list[int], max_bytes: int) -> list[tuple[int, int]]:
    """Split one character span into pieces whose UTF-8 length is at most max_bytes."""
    pieces = []
    while offsets[end] - offsets[start] > max_bytes:
        limit = start
        while limit < end and offsets[limit + 1] - offsets[start] <= max_bytes:
            limit += 1
        cut = text.rfind(" ", start + 1, limit)
        cut = cut if cut > start else limit
        pieces.append((start, cut))
        start = cut
        while start < end and text[start].isspace():
            start += 1
    if start < end:
        pieces.append((start, end))
    return pieces


def chunk_text(text: str, max_bytes: int = 1500) -> list[tuple[int, int]]:
    """Return UTF-8 byte ranges of the chunks of `text`."""
    if type(text) is not str or max_bytes < 16:
        raise ValueError("Expected text and a byte limit of at least 16")
    offsets = [0]
    for character in text:
        offsets.append(offsets[-1] + len(character.encode("utf-8")))
    pieces = []
    for start, end in _spans(text):
        pieces.extend(_cut(text, start, end, offsets, max_bytes))
    chunks, current = [], None
    for start, end in pieces:
        if current and offsets[end] - offsets[current[0]] <= max_bytes:
            current = (current[0], end)
        else:
            if current:
                chunks.append(current)
            current = (start, end)
    if current:
        chunks.append(current)
    return [(offsets[start], offsets[end]) for start, end in chunks]


def check_chunks(text: str, ranges: list[tuple[int, int]], max_bytes: int) -> None:
    data = text.encode("utf-8")
    previous = 0
    for start, end in ranges:
        if not previous <= start < end <= len(data) or end - start > max_bytes:
            raise ValueError("Chunk range out of order, empty or oversized")
        if data[previous:start].strip():
            raise ValueError("Content lost between chunks")
        data[start:end].decode("utf-8")  # raises on a split code point
        previous = end
    if data[previous:].strip():
        raise ValueError("Content lost after the last chunk")


def digest(data: bytes) -> str:
    return sha256(data).hexdigest()
