"""Pydantic data models shared across ingestion, retrieval, generation and evaluation."""
from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class AnswerStatus(str, Enum):
    ANSWERED = "ANSWERED"
    CONFLICT_DETECTED = "CONFLICT_DETECTED"
    AMBIGUOUS_NEEDS_CLARIFICATION = "AMBIGUOUS_NEEDS_CLARIFICATION"
    UNANSWERABLE = "UNANSWERABLE"


class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class Section(BaseModel):
    """A contiguous block of text under one heading path, produced by a parser."""

    heading_path: list[str] = Field(default_factory=list)
    text: str
    page: Optional[int] = None


class ParsedDocument(BaseModel):
    doc_id: str
    title: str
    source_path: str
    file_type: str
    version: Optional[str] = None
    date: Optional[str] = None
    sections: list[Section] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    source_path: str
    file_type: str
    heading_path: list[str] = Field(default_factory=list)
    page: Optional[int] = None
    version: Optional[str] = None
    date: Optional[str] = None
    text: str

    @property
    def section(self) -> str:
        return " > ".join(self.heading_path) if self.heading_path else "(document body)"

    @property
    def page_or_loc(self) -> str:
        return f"p. {self.page}" if self.page else f"§ {self.section}"

    def context_header(self) -> str:
        meta = []
        if self.version:
            meta.append(f"version {self.version}")
        if self.date:
            meta.append(f"dated {self.date}")
        meta_s = f" ({', '.join(meta)})" if meta else ""
        return f"{self.doc_title}{meta_s} | {self.section}"

    def index_text(self) -> str:
        """Text used for indexing: heading context is prepended so section titles are searchable."""
        return f"{self.context_header()}\n{self.text}"


class RetrievalResult(BaseModel):
    chunk: DocumentChunk
    rrf_score: float
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    bm25_score: Optional[float] = None
    vector_score: Optional[float] = None


class Citation(BaseModel):
    chunk_id: str
    doc_title: str = ""
    section: str = ""
    page_or_loc: str = ""
    verbatim_excerpt: str
    verified: bool = False  # set by the generator after checking the excerpt against the chunk


class LLMAnswer(BaseModel):
    """Schema the LLM must return. Kept flat and simple so every provider can produce it."""

    status: AnswerStatus
    confidence_score: Confidence
    answer_markdown: str
    conflict_summary: Optional[str] = None
    clarification_question: Optional[str] = None
    citations: list[Citation] = Field(default_factory=list)


class GroundedAnswer(LLMAnswer):
    question: str = ""
    provider: str = ""
    retrieved: list[RetrievalResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    signals: dict = Field(default_factory=dict)
