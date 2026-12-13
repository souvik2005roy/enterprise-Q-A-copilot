"""Central settings. Values come from environment variables (.env supported) with safe defaults."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional at runtime
    pass

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
SAMPLE_CORPUS_DIR = DATA_DIR / "sample_corpus"
UPLOAD_DIR = DATA_DIR / "uploads"
EVAL_DIR = ROOT_DIR / "eval"
EVAL_RESULTS_DIR = EVAL_DIR / "results"

SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}

PROVIDERS = ("gemini", "openai", "offline")

# Context dimensions used for ambiguity detection. If retrieved sections are split across
# several values of one dimension and the question names none of them, the question is ambiguous.
CONTEXT_DIMENSIONS: dict[str, list[str]] = {
    "environment": ["staging", "production", "development", "sandbox"],
    "plan tier": ["free", "standard", "enterprise"],
    "operating system": ["windows", "macos", "linux"],
}
DIMENSION_ALIASES: dict[str, str] = {"prod": "production", "dev": "development", "mac": "macos"}


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "gemini").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", ""))
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    )
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 6))
    candidate_k: int = 25  # depth of each ranked list fed into RRF
    rrf_k: int = field(default_factory=lambda: _env_int("RRF_K", 60))
    bm25_weight: float = field(default_factory=lambda: _env_float("BM25_WEIGHT", 1.0))
    vector_weight: float = field(default_factory=lambda: _env_float("VECTOR_WEIGHT", 1.0))
    chunk_max_chars: int = 900
    chunk_overlap_chars: int = 150
    temperature: float = 0.0
    # Evidence gate: IDF-weighted share of the question's content terms found in the best chunk.
    min_term_coverage: float = 0.35

    def api_key_for(self, provider: str) -> str:
        return {"gemini": self.gemini_api_key, "openai": self.openai_api_key}.get(provider, "")
