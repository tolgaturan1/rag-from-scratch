"""Load source documents with stable citation locations."""

from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf


@dataclass(frozen=True)
class DocumentPage:
    source: str
    page: int
    text: str
    headings: tuple[str, ...] = ()


@dataclass(frozen=True)
class Chunk:
    document: DocumentPage
    index: int
    text: str

    @property
    def citation(self) -> str:
        return f"[{self.document.source}:{self.document.page}]"


PDF_LINE_HYPHEN = re.compile(r"(?<=[^\W\d_])[-\u00ad][ \t]*\n[ \t]*(?=[^\W\d_A-Z])")
HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*)|[ \t]*)$")
FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")


def read_pdf(path: Path) -> list[DocumentPage]:
    with pymupdf.open(path) as document:
        return [
            DocumentPage(
                path.name,
                page.number + 1,
                PDF_LINE_HYPHEN.sub("", page.get_text(sort=True)).strip(),
            )
            for page in document
        ]


def read_markdown(path: Path) -> list[DocumentPage]:
    """Represent each nonempty ATX heading section as a synthetic page."""
    sections = []
    headings: list[tuple[int, str]] = []
    lines = []
    fence = ""

    def save_section() -> None:
        body = "\n".join(lines).strip()
        if body:
            sections.append(DocumentPage(
                path.name, len(sections) + 1, body, tuple(title for _, title in headings)
            ))

    for line in path.read_text(encoding="utf-8-sig").splitlines():
        marker = FENCE.match(line)
        if fence:
            if marker and marker[1][0] == fence[0] and len(marker[1]) >= len(fence) and not marker[2].strip():
                fence = ""
        elif marker:
            fence = marker[1]
        elif match := HEADING.match(line):
            save_section()
            lines.clear()
            level = len(match[1])
            title = re.sub(r"(?:^|[ \t]+)#+[ \t]*$", "", match[2] or "").strip()
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, title))
            continue
        lines.append(line)
    save_section()
    return sections


def read_document(path: Path) -> list[DocumentPage]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return read_pdf(path)
    if suffix == ".md":
        return read_markdown(path)
    raise ValueError(f"Unsupported document type: {path.suffix}")
