"""Hybrid retriever: BM25Okapi + dense embeddings (sentence-transformers) in FAISS, fused with RRF."""
from __future__ import annotations

import logging
import re
from typing import Optional

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from .models import DocumentChunk, RetrievalResult

log = logging.getLogger(__name__)

STOPWORDS = set("""a an the and or but if then else of to in on at by for with from into onto over under about as is are
was were be been being do does did doing have has had having i me my we our you your he she it its they them their this that
these those what which who whom whose when where why how can could should would may might must shall will not no yes so than
too very just also any all each every some such only own same other more most few there here up down out off again once per
get gets got please tell know need want much many""".split())

_TOKEN = re.compile(r"[a-z0-9]+(?:[-_.][a-z0-9]+)*")


def _stem(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    if len(tok) > 5 and tok.endswith("ed") and not tok.endswith("eed"):
        return tok[:-2]
    if len(tok) > 6 and tok.endswith("ing"):
        return tok[:-3]
    return tok


def tokenize(text: str, keep_stopwords: bool = False) -> list[str]:
    """Lowercase tokens. Compound identifiers (ERR-403-AUTH, prod.yaml, request_timeout) are kept whole
    AND split into parts so both exact-code and partial matches score."""
    out: list[str] = []
    for tok in _TOKEN.findall(text.lower()):
        tok = tok.strip(".")
        if not tok:
            continue
        parts = re.split(r"[-_.]", tok)
        if len(parts) > 1:
            out.append(tok)
            out.extend(_stem(p) for p in parts if p and (keep_stopwords or p not in STOPWORDS))
        elif keep_stopwords or tok not in STOPWORDS:
            out.append(_stem(tok))
    return out


# --------------------------------------------------------------------------- embedders
class SentenceTransformerEmbedder:
    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        self.query_prefix = "Represent this sentence for searching relevant passages: " if "bge" in model_name.lower() else ""

    def fit(self, texts: list[str]) -> None:  # pretrained: nothing to fit
        return None

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        vecs = self.model.encode(texts, batch_size=32, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vecs, dtype="float32")


class LSAEmbedder:
    """Offline fallback (TF-IDF + truncated SVD) used only when the transformer model cannot be loaded,
    e.g. in air-gapped environments. It is a real, if weaker, dense semantic space."""

    def __init__(self):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.name = "tfidf-lsa (offline fallback)"
        self.vectorizer = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None,
                                          ngram_range=(1, 2), sublinear_tf=True, min_df=1)
        self._svd_cls = TruncatedSVD
        self.svd = None

    def fit(self, texts: list[str]) -> None:
        x = self.vectorizer.fit_transform(texts)
        n_comp = max(2, min(128, x.shape[0] - 1, x.shape[1] - 1))
        self.svd = self._svd_cls(n_components=n_comp, random_state=0).fit(x)

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        v = self.svd.transform(self.vectorizer.transform(texts)).astype("float32")
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        return v / np.clip(norms, 1e-9, None)


_EMBEDDER_CACHE: dict[str, SentenceTransformerEmbedder] = {}


def load_embedder(model_name: str):
    if model_name in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[model_name]
    try:
        emb = SentenceTransformerEmbedder(model_name)
        _EMBEDDER_CACHE[model_name] = emb
        return emb
    except Exception as exc:  # network blocked / model missing
        log.warning("Could not load '%s' (%s). Falling back to offline LSA embeddings.", model_name, exc)
        return LSAEmbedder()


# --------------------------------------------------------------------------- hybrid retriever
class HybridRetriever:
    def __init__(self, embedding_model: str, rrf_k: int = 60):
        self.embedding_model = embedding_model
        self.rrf_k = rrf_k
        self.chunks: list[DocumentChunk] = []
        self.bm25: Optional[BM25Okapi] = None
        self.index: Optional[faiss.Index] = None
        self.embedder = None
        self._idf_floor = 0.0
        self._idf_max = 1.0

    @property
    def embedder_name(self) -> str:
        return getattr(self.embedder, "name", "none")

    def build(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            raise ValueError("No chunks to index.")
        self.chunks = chunks
        texts = [c.index_text() for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) for t in texts])
        idfs = list(self.bm25.idf.values())
        self._idf_floor = 0.1 * (sum(idfs) / len(idfs))
        self._idf_max = max(idfs) if idfs else 1.0
        if self.embedder is None or isinstance(self.embedder, LSAEmbedder):
            self.embedder = load_embedder(self.embedding_model)
        self.embedder.fit(texts)
        vecs = self.embedder.encode(texts)
        self.index = faiss.IndexFlatIP(vecs.shape[1])
        self.index.add(vecs)

    # -- individual rankers
    def bm25_search(self, query: str, n: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def vector_search(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self.embedder.encode([query], is_query=True)
        sims, idx = self.index.search(q, min(n, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(idx[0], sims[0]) if i >= 0]

    def search(self, query: str, top_k: int = 6, candidate_k: int = 25,
               bm25_weight: float = 1.0, vector_weight: float = 1.0) -> list[RetrievalResult]:
        """Weighted Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d)), ranks 1-based."""
        if not self.chunks:
            return []
        bm = self.bm25_search(query, candidate_k)
        vec = self.vector_search(query, candidate_k)
        fused: dict[int, dict] = {}
        for rank, (i, s) in enumerate(bm, start=1):
            d = fused.setdefault(i, {"score": 0.0})
            d["score"] += bm25_weight / (self.rrf_k + rank)
            d["bm25_rank"], d["bm25_score"] = rank, s
        for rank, (i, s) in enumerate(vec, start=1):
            d = fused.setdefault(i, {"score": 0.0})
            d["score"] += vector_weight / (self.rrf_k + rank)
            d["vector_rank"], d["vector_score"] = rank, s
        ranked = sorted(fused.items(), key=lambda kv: -kv[1]["score"])[:top_k]
        return [RetrievalResult(chunk=self.chunks[i], rrf_score=d["score"], bm25_rank=d.get("bm25_rank"),
                                vector_rank=d.get("vector_rank"), bm25_score=d.get("bm25_score"),
                                vector_score=d.get("vector_score")) for i, d in ranked]

    # -- evidence strength
    def idf(self, token: str) -> float:
        if self.bm25 is None:
            return 1.0
        if token not in self.bm25.idf:
            return self._idf_max  # unseen term: maximally informative and absent
        return max(self.bm25.idf[token], self._idf_floor)

    def term_coverage(self, query: str, text: str) -> float:
        """IDF-weighted fraction of the query's content terms present in `text` (0..1)."""
        q_terms = set(tokenize(query))
        if not q_terms:
            return 0.0
        t_terms = set(tokenize(text))
        total = sum(self.idf(t) for t in q_terms)
        hit = sum(self.idf(t) for t in q_terms if t in t_terms)
        return hit / total if total else 0.0
