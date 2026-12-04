"""Split source pages while retaining citation metadata."""

from bisect import bisect_right
from collections.abc import Iterator
import os
from pathlib import Path
import re

import tiktoken

from .ingestion import Chunk, DocumentPage


SEPARATORS = (
    re.compile(r"\n[ \t]*\n+"),
    re.compile(r"\n"),
    re.compile(r"(?<=[.!?])[^\S\n]+"),
)


def default_encoding() -> tiktoken.Encoding:
    if "DATA_GYM_CACHE_DIR" not in os.environ:
        cache = Path(__file__).resolve().parents[1] / "data" / "tiktoken-cache"
        os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(cache))
    return tiktoken.get_encoding("cl100k_base")


def _token_windows(
    text: str, encoding: tiktoken.Encoding, size: int, overlap: int
) -> Iterator[str]:
    tokens = encoding.encode_ordinary(text)
    raw = text.encode("utf-8")
    offsets = [0]
    boundaries = [0]
    for index, token in enumerate(tokens, start=1):
        offset = offsets[-1] + len(encoding.decode_single_token_bytes(token))
        offsets.append(offset)
        if offset == len(raw) or raw[offset] & 0xC0 != 0x80:
            boundaries.append(index)

    start = 0
    while start < len(tokens):
        end_index = bisect_right(boundaries, start + size) - 1
        end = boundaries[end_index]
        if end <= start:
            raise ValueError("Token budget cannot fit the next UTF-8 character.")
        yield raw[offsets[start]:offsets[end]].decode("utf-8")
        if end == len(tokens):
            return
        start = boundaries[bisect_right(boundaries, max(start, end - overlap - 1))]


def fixed_size_chunks(
    page: DocumentPage,
    *,
    size: int = 512,
    overlap: int = 64,
    encoding: tiktoken.Encoding | None = None,
) -> list[Chunk]:
    if not 0 <= overlap < size:
        raise ValueError("Expected 0 <= overlap < size.")
    if not page.text.strip():
        return []
    encoding = encoding or default_encoding()
    return [
        Chunk(page, index, text)
        for index, text in enumerate(_token_windows(page.text, encoding, size, overlap))
    ]


def recursive_chunks(
    page: DocumentPage,
    *,
    size: int = 512,
    encoding: tiktoken.Encoding | None = None,
) -> list[Chunk]:
    if size <= 0:
        raise ValueError("Expected a positive token budget.")
    if not page.text.strip():
        return []
    encoding = encoding or default_encoding()

    def fits(text: str) -> bool:
        return len(encoding.encode_ordinary(text)) <= size

    def split(text: str, level: int) -> Iterator[str]:
        if fits(text):
            yield text
        elif level == len(SEPARATORS):
            for fragment in _token_windows(text, encoding, size, 0):
                # Token merges can differ when a fragment is encoded on its own.
                if fits(fragment):
                    yield fragment
                else:
                    middle = len(fragment) // 2
                    yield from split(fragment[:middle], level)
                    yield from split(fragment[middle:], level)
        else:
            start = 0
            for separator in SEPARATORS[level].finditer(text):
                yield from split(text[start:separator.end()], level + 1)
                start = separator.end()
            if start < len(text):
                yield from split(text[start:], level + 1)

    chunks = []
    current = ""
    for part in split(page.text, 0):
        if current and not fits(current + part):
            chunks.append(Chunk(page, len(chunks), current))
            current = ""
        current += part
    if current:
        chunks.append(Chunk(page, len(chunks), current))
    return chunks
