"""Structure-aware chunker.

Rules:
* Never cross a heading boundary: every chunk belongs to exactly one heading path, so its citation
  (document > section > page) is exact.
* Inside a section, pack whole paragraphs up to `max_chars`; oversized paragraphs are split on
  sentence boundaries. Consecutive chunks of the same section share a short tail overlap.
* Every chunk carries doc title, heading path, page, version, date and a stable chunk_id.
"""
from __future__ import annotations

import re

from .models import DocumentChunk, ParsedDocument

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


_STRUCTURAL_LINE = re.compile(r"^\s*(?:[-•*]\s|\d+[.)]\s|.*\s\|\s)")


def unwrap_lines(text: str) -> list[str]:
    """Join hard-wrapped lines into logical lines; list items and table rows stay separate."""
    logical: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        cur = ""
        for line in para.split("\n"):
            line = line.strip()
            if not line:
                continue
            if not cur or _STRUCTURAL_LINE.match(line) or _STRUCTURAL_LINE.match(cur) and " | " in cur:
                if cur:
                    logical.append(cur)
                cur = line
            else:
                cur = f"{cur} {line}"
        if cur:
            logical.append(cur)
    return logical


def split_sentences(text: str) -> list[str]:
    out = []
    for line in unwrap_lines(text):
        out.extend(s.strip() for s in _SENT_SPLIT.split(line) if s.strip())
    return out


def _split_long(paragraph: str, max_chars: int) -> list[str]:
    if len(paragraph) <= max_chars:
        return [paragraph]
    pieces, cur = [], ""
    for sent in split_sentences(paragraph):
        while len(sent) > max_chars:  # pathological sentence: hard wrap on whitespace
            if cur:
                pieces.append(cur)
                cur = ""
            cut = sent.rfind(" ", 0, max_chars)
            cut = cut if cut > 0 else max_chars
            pieces.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if len(cur) + len(sent) + 1 > max_chars and cur:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _tail(text: str, n: int) -> str:
    """Last whole sentences of `text` totalling at most n characters."""
    sents, acc = split_sentences(text), []
    for s in reversed(sents):
        if sum(len(x) for x in acc) + len(s) > n:
            break
        acc.insert(0, s)
    return " ".join(acc)


def chunk_document(doc: ParsedDocument, max_chars: int = 900, overlap_chars: int = 150) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    n = 0
    for section in doc.sections:
        paragraphs: list[str] = []
        for p in re.split(r"\n\s*\n", section.text):
            p = p.strip()
            if p:
                paragraphs.extend(_split_long(p, max_chars))
        cur: list[str] = []
        cur_len = 0
        packed: list[str] = []
        for p in paragraphs:
            if cur and cur_len + len(p) + 2 > max_chars:
                packed.append("\n\n".join(cur))
                overlap = _tail(cur[-1], overlap_chars) if overlap_chars else ""
                cur = [overlap] if overlap and overlap != p else []
                cur_len = len(overlap) if cur else 0
            cur.append(p)
            cur_len += len(p) + 2
        if cur:
            packed.append("\n\n".join(cur))
        for text in packed:
            chunks.append(DocumentChunk(
                chunk_id=f"{doc.doc_id}-c{n:03d}", doc_id=doc.doc_id, doc_title=doc.title,
                source_path=doc.source_path, file_type=doc.file_type, heading_path=section.heading_path,
                page=section.page, version=doc.version, date=doc.date, text=text))
            n += 1
    return chunks


def chunk_documents(docs: list[ParsedDocument], max_chars: int = 900, overlap_chars: int = 150) -> list[DocumentChunk]:
    out: list[DocumentChunk] = []
    for d in docs:
        out.extend(chunk_document(d, max_chars, overlap_chars))
    return out
