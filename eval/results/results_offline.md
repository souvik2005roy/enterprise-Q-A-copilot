# Evaluation results — provider `offline`

Embedder: `tfidf-lsa (offline fallback)` · chunks: 37 · top-K: 6 · RRF k: 60

## Retrieval (answerable, conflict and ambiguous questions)

| Ranker | hit@1 | mrr@1 | evidence_recall@1 | hit@3 | mrr@3 | evidence_recall@3 | hit@5 | mrr@5 | evidence_recall@5 |
|---|---|---|---|---|---|---|---|---|---|
| hybrid_rrf | 0.75 | 0.75 | 0.583 | 0.833 | 0.778 | 0.833 | 0.833 | 0.778 | 0.833 |
| bm25_only | 0.75 | 0.75 | 0.583 | 0.833 | 0.778 | 0.833 | 0.833 | 0.778 | 0.833 |
| vector_only | 0.75 | 0.75 | 0.583 | 0.833 | 0.792 | 0.833 | 0.833 | 0.792 | 0.833 |

## Answer quality

| Metric | Value |
|---|---|
| status_accuracy | 0.857 |
| answerable_accuracy | 0.75 |
| conflict_detection_recall | 1.0 |
| conflict_false_positive_rate | 0.0 |
| ambiguity_accuracy | 1.0 |
| unanswerable_accuracy | 1.0 |
| fallback_accuracy | 1.0 |
| false_refusal_rate | 0.25 |
| citation_groundedness | 1.0 |
| citation_precision | 0.967 |
| key_fact_recall | 0.9 |
| mean_latency_s | 0.0 |

## Per question

| ID | Category | Expected | Predicted | OK | Citations (verified) | Key-fact recall |
|---|---|---|---|---|---|---|
| q01 | direct | ANSWERED | ANSWERED | ✅ | 2 (2) | 1.0 |
| q02 | direct | ANSWERED | ANSWERED | ✅ | 3 (3) | 1.0 |
| q03 | direct | ANSWERED | ANSWERED | ✅ | 3 (3) | 1.0 |
| q04 | paraphrase | ANSWERED | ANSWERED | ✅ | 3 (3) | 1.0 |
| q05 | paraphrase | ANSWERED | ANSWERED | ✅ | 1 (1) | 0.0 |
| q06 | paraphrase | ANSWERED | UNANSWERABLE | ❌ | 0 (0) | 0.0 |
| q07 | paraphrase | ANSWERED | UNANSWERABLE | ❌ | 0 (0) | 0.0 |
| q08 | conflict | CONFLICT_DETECTED | CONFLICT_DETECTED | ✅ | 4 (4) | 1.0 |
| q09 | conflict | CONFLICT_DETECTED | CONFLICT_DETECTED | ✅ | 4 (4) | 1.0 |
| q10 | ambiguous | AMBIGUOUS_NEEDS_CLARIFICATION | AMBIGUOUS_NEEDS_CLARIFICATION | ✅ | 4 (4) | 1.0 |
| q11 | ambiguous | AMBIGUOUS_NEEDS_CLARIFICATION | AMBIGUOUS_NEEDS_CLARIFICATION | ✅ | 4 (4) | 1.0 |
| q12 | direct | ANSWERED | ANSWERED | ✅ | 2 (2) | 1.0 |
| q13 | unanswerable | UNANSWERABLE | UNANSWERABLE | ✅ | 0 (0) | None |
| q14 | unanswerable | UNANSWERABLE | UNANSWERABLE | ✅ | 0 (0) | None |
