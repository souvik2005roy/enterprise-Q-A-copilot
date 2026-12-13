"""Automated evaluation: retrieval quality (Hit@K, MRR@K, evidence recall, BM25/vector/hybrid ablation) and
answer quality (status routing accuracy, conflict detection, fallback accuracy, citation groundedness,
citation precision, key-fact recall).

Usage:
    python eval/run_evaluation.py --provider offline
    python eval/run_evaluation.py --provider gemini --top-k 6
Results are written to eval/results/results_<provider>.json and .md
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.config import EVAL_DIR, EVAL_RESULTS_DIR, SAMPLE_CORPUS_DIR, Settings  # noqa: E402
from src.generator import QAEngine  # noqa: E402
from src.models import AnswerStatus, DocumentChunk  # noqa: E402

ANSWERABLE = {"direct", "paraphrase"}


def load_dataset(path: Path = EVAL_DIR / "test_dataset.json") -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["questions"]


def is_relevant(chunk: DocumentChunk, gold: list[dict]) -> list[int]:
    """Indices of gold evidence items this chunk satisfies."""
    return [i for i, g in enumerate(gold) if chunk.doc_id == g["doc_id"] and g["contains"].lower() in chunk.text.lower()]


def retrieval_metrics(engine: QAEngine, dataset: list[dict], ks: list[int],
                      bm25_weight: float, vector_weight: float) -> dict:
    s = engine.settings
    rows = []
    for q in dataset:
        if not q["gold_evidence"]:
            continue
        res = engine.retriever.search(q["question"], top_k=max(ks), candidate_k=s.candidate_k,
                                      bm25_weight=bm25_weight, vector_weight=vector_weight)
        first_rank, covered_at = None, {}
        for rank, r in enumerate(res, start=1):
            hits = is_relevant(r.chunk, q["gold_evidence"])
            if hits and first_rank is None:
                first_rank = rank
            for h in hits:
                covered_at.setdefault(h, rank)
        row = {"id": q["id"], "first_relevant_rank": first_rank}
        for k in ks:
            row[f"hit@{k}"] = int(first_rank is not None and first_rank <= k)
            row[f"mrr@{k}"] = (1.0 / first_rank) if first_rank and first_rank <= k else 0.0
            row[f"evidence_recall@{k}"] = sum(1 for r in covered_at.values() if r <= k) / len(q["gold_evidence"])
        rows.append(row)
    agg = {m: round(sum(r[m] for r in rows) / len(rows), 3) for m in rows[0] if m not in ("id", "first_relevant_rank")}
    return {"aggregate": agg, "per_question": rows}


def answer_metrics(engine: QAEngine, dataset: list[dict], provider: str, sleep: float = 0.0) -> dict:
    rows = []
    for q in dataset:
        t0 = time.time()
        try:
            ans = engine.answer(q["question"], provider=provider)
            err = None
        except Exception as exc:  # keep evaluating other questions
            ans, err = None, str(exc)
        latency = time.time() - t0
        if ans is None:
            rows.append({"id": q["id"], "category": q["category"], "expected": q["expected_status"],
                         "predicted": "ERROR", "error": err, "correct_status": False})
            continue
        cits = ans.citations
        relevant_cits = [c for c in cits
                         if any(is_relevant(r.chunk, q["gold_evidence"]) for r in ans.retrieved if r.chunk.chunk_id == c.chunk_id)]
        text = (ans.answer_markdown + " " + (ans.conflict_summary or "")).lower()
        kw = q["expected_keywords"]
        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "expected": q["expected_status"], "predicted": ans.status.value,
            "correct_status": ans.status.value == q["expected_status"],
            "confidence": ans.confidence_score.value,
            "n_citations": len(cits), "n_verified": sum(c.verified for c in cits),
            "n_relevant_citations": len(relevant_cits),
            "keyword_recall": (sum(k.lower() in text for k in kw) / len(kw)) if kw else None,
            "answer": ans.answer_markdown, "conflict_summary": ans.conflict_summary,
            "clarification_question": ans.clarification_question,
            "citations": [c.model_dump() for c in cits], "warnings": ans.warnings,
            "latency_s": round(latency, 2)})
        if sleep:
            time.sleep(sleep)

    def rate(sel, pred):
        sel = [r for r in rows if sel(r)]
        return round(sum(pred(r) for r in sel) / len(sel), 3) if sel else None

    total_c = sum(r.get("n_citations", 0) for r in rows)
    agg = {
        "status_accuracy": rate(lambda r: True, lambda r: r["correct_status"]),
        "answerable_accuracy": rate(lambda r: r["category"] in ANSWERABLE, lambda r: r["correct_status"]),
        "conflict_detection_recall": rate(lambda r: r["expected"] == "CONFLICT_DETECTED",
                                          lambda r: r["predicted"] == "CONFLICT_DETECTED"),
        "conflict_false_positive_rate": rate(lambda r: r["expected"] != "CONFLICT_DETECTED",
                                             lambda r: r["predicted"] == "CONFLICT_DETECTED"),
        "ambiguity_accuracy": rate(lambda r: r["expected"] == "AMBIGUOUS_NEEDS_CLARIFICATION",
                                   lambda r: r["correct_status"]),
        "unanswerable_accuracy": rate(lambda r: r["expected"] == "UNANSWERABLE", lambda r: r["correct_status"]),
        "fallback_accuracy": rate(lambda r: r["expected"] in ("UNANSWERABLE", "AMBIGUOUS_NEEDS_CLARIFICATION"),
                                  lambda r: r["correct_status"]),
        "false_refusal_rate": rate(lambda r: r["category"] in ANSWERABLE, lambda r: r["predicted"] == "UNANSWERABLE"),
        "citation_groundedness": round(sum(r.get("n_verified", 0) for r in rows) / total_c, 3) if total_c else None,
        "citation_precision": round(sum(r.get("n_relevant_citations", 0) for r in rows) / total_c, 3) if total_c else None,
        "key_fact_recall": rate(lambda r: r.get("keyword_recall") is not None and r["correct_status"],
                                lambda r: r["keyword_recall"]),
        "mean_latency_s": rate(lambda r: "latency_s" in r, lambda r: r["latency_s"]),
    }
    return {"aggregate": agg, "per_question": rows}


def run_evaluation(engine: QAEngine, provider: str, ks: list[int] | None = None, sleep: float = 0.0) -> dict:
    ks = ks or [1, 3, 5]
    dataset = load_dataset()
    s = engine.settings
    return {
        "provider": provider, "embedder": engine.retriever.embedder_name, "top_k": s.top_k, "rrf_k": s.rrf_k,
        "n_questions": len(dataset), "n_chunks": len(engine.chunks),
        "retrieval": {
            "hybrid_rrf": retrieval_metrics(engine, dataset, ks, s.bm25_weight, s.vector_weight),
            "bm25_only": retrieval_metrics(engine, dataset, ks, 1.0, 0.0),
            "vector_only": retrieval_metrics(engine, dataset, ks, 0.0, 1.0),
        },
        "answers": answer_metrics(engine, dataset, provider, sleep),
    }


def to_markdown(res: dict) -> str:
    lines = [f"# Evaluation results — provider `{res['provider']}`", "",
             f"Embedder: `{res['embedder']}` · chunks: {res['n_chunks']} · top-K: {res['top_k']} · RRF k: {res['rrf_k']}", "",
             "## Retrieval (answerable, conflict and ambiguous questions)", "",
             "| Ranker | " + " | ".join(res["retrieval"]["hybrid_rrf"]["aggregate"]) + " |",
             "|---|" + "---|" * len(res["retrieval"]["hybrid_rrf"]["aggregate"])]
    for name, r in res["retrieval"].items():
        lines.append(f"| {name} | " + " | ".join(str(v) for v in r["aggregate"].values()) + " |")
    lines += ["", "## Answer quality", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in res["answers"]["aggregate"].items()]
    lines += ["", "## Per question", "", "| ID | Category | Expected | Predicted | OK | Citations (verified) | Key-fact recall |",
              "|---|---|---|---|---|---|---|"]
    for r in res["answers"]["per_question"]:
        lines.append(f"| {r['id']} | {r['category']} | {r['expected']} | {r['predicted']} | "
                     f"{'✅' if r['correct_status'] else '❌'} | {r.get('n_citations', 0)} ({r.get('n_verified', 0)}) | "
                     f"{r.get('keyword_recall')} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=None, help="gemini | openai | offline (default: LLM_PROVIDER env)")
    ap.add_argument("--corpus", default=str(SAMPLE_CORPUS_DIR))
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--ks", default="1,3,5")
    ap.add_argument("--sleep", type=float, default=0.0, help="seconds between LLM calls (rate-limited free tiers)")
    args = ap.parse_args()

    settings = Settings()
    if args.top_k:
        settings.top_k = args.top_k
    provider = (args.provider or settings.llm_provider).lower()
    corpus = Path(args.corpus)
    if not any(corpus.glob("*")):
        sys.exit(f"Corpus folder {corpus} is empty. Run: python scripts/generate_sample_data.py")
    engine = QAEngine(settings)
    errors = engine.ingest_paths(sorted(p for p in corpus.iterdir() if p.is_file()))
    for e in errors:
        print("ingestion error:", e)

    res = run_evaluation(engine, provider, [int(k) for k in args.ks.split(",")], args.sleep)
    EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (EVAL_RESULTS_DIR / f"results_{provider}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    md = to_markdown(res)
    (EVAL_RESULTS_DIR / f"results_{provider}.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
