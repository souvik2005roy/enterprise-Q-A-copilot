# Enterprise Documentation Q&A Assistant

A grounded RAG assistant that answers employee questions (account access, configuration, billing, usage limits,
troubleshooting) **only** from supplied PDF / HTML / Markdown / TXT documents, cites every claim with a verified
verbatim excerpt, surfaces version conflicts, asks for clarification on ambiguous questions and refuses when the
evidence is insufficient.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # add GEMINI_API_KEY or OPENAI_API_KEY
python scripts/generate_sample_data.py                 # writes data/sample_corpus/ (5 docs, 4 formats)
streamlit run app.py                                   # UI: sidebar -> "Load Sample Enterprise Corpus"
python eval/run_evaluation.py --provider gemini        # or openai / offline
```

The first run downloads `all-MiniLM-L6-v2` (~90 MB) from Hugging Face. No API key? Pick provider `offline`
(deterministic extractive answerer) to exercise the full pipeline.

## Project layout

```text
app.py                         Streamlit UI: Chat, Document Manager, Evaluation & Diagnostics tabs
scripts/generate_sample_data.py  Synthetic "Nimbus Cloud" corpus with planted conflict + ambiguity
src/config.py                  Settings (env/.env), context dimensions for ambiguity detection
src/models.py                  Pydantic models: Section, ParsedDocument, DocumentChunk, RetrievalResult, Citation, GroundedAnswer
src/ingestion.py               PDF (PyMuPDF), HTML (BeautifulSoup), Markdown, TXT parsers + version/date inference
src/chunking.py                Heading-bounded, paragraph-packing chunker with sentence-safe overlap
src/retriever.py               BM25Okapi + sentence-transformers/FAISS + weighted RRF; evidence-coverage scoring
src/generator.py               Evidence analysis, prompts, Gemini/OpenAI/offline providers, citation verification, QAEngine
eval/test_dataset.json         14 labelled questions (direct, paraphrase, conflict, ambiguous, unanswerable)
eval/run_evaluation.py         Hit@K, MRR@K, evidence recall, ranker ablation, routing/conflict/fallback/groundedness
```

## Supported formats and ingestion

| Format | Parser | Structure recovered |
|---|---|---|
| PDF | PyMuPDF `get_text("dict")` | Headings inferred from font size/bold relative to the body-text size; heading level = size rank; page numbers per section; running headers/footers and "Page N" removed |
| HTML | BeautifulSoup | `h1`–`h4` hierarchy; script/style/nav/header/footer/aside/forms and cookie/sidebar/breadcrumb elements removed; tables flattened to `a | b` rows; `<meta name=version/date>` |
| Markdown | custom | `#` headings, YAML front matter (title/version/date), tables, lists; inline formatting stripped |
| TXT | custom | `Key: value` metadata header; headings from `===`/`---` underlines and ALL-CAPS lines |

Version and date come from explicit fields first (front matter, meta tags, "Version:", "Effective date:"), then
from the filename (`_v2`, `_2026`). These are attached to every chunk and shown to the LLM, which is what makes
version conflicts explainable.

## Chunking

* A chunk **never crosses a heading boundary**, so every chunk has exactly one `doc > section > subsection` path
  and (for PDFs) one page. Page breaks also split sections.
* Inside a section, whole paragraphs are packed up to 900 characters; an over-long paragraph is split on sentence
  boundaries. Consecutive chunks of one section share up to 150 characters of whole-sentence overlap.
* Chunk IDs are stable and readable: `<doc_id>-c<NNN>` (e.g. `troubleshooting_faq-c004`).
* The indexed text is `"<title> (version, date) | <heading path>\n<body>"`, so section titles are searchable by
  both BM25 and the embedding model, while citations quote only the body.

Trade-off: heading-bounded chunks give precise citations and stop unrelated sections from diluting each other,
at the cost of very small chunks for one-line sections. For support documentation (short, well-headed sections),
precision matters more than packing efficiency.

## Retrieval: BM25 + dense + RRF

* **BM25Okapi** over a tokenizer that keeps compound identifiers whole *and* split (`err-403-auth`, `err`, `403`,
  `auth`; `prod.yaml`; `request_timeout`) plus light suffix stemming. This handles error codes, config keys and
  acronyms that embeddings blur.
* **Dense**: `all-MiniLM-L6-v2` (or `BAAI/bge-small-en-v1.5`, with its query instruction) embeddings, L2-normalised,
  in a FAISS `IndexFlatIP` (exact cosine; the corpus is small enough that ANN is unnecessary).
* **Weighted RRF**: `score(d) = w_bm25/(k + rank_bm25(d)) + w_vec/(k + rank_vec(d))`, `k = 60`, each list cut at
  25 candidates. RRF uses ranks only, so it needs no score calibration between BM25 (unbounded) and cosine
  (−1..1). Weights and k are adjustable in the sidebar.
* If the embedding model cannot be downloaded (air-gapped machine), the retriever logs a warning and falls back to
  a TF-IDF + truncated-SVD (LSA) dense space so the app still runs. The active embedder is shown in the sidebar and
  in evaluation output.

## Answer generation and guardrails

1. **Evidence analysis** (`analyze_evidence`, deterministic):
   * *Coverage*: IDF-weighted share of the question's content terms found in each chunk.
     Weak evidence = low coverage **and** low cosine similarity.
   * *Conflict signal*: two relevant chunks from different documents whose question-relevant sentences state
     different quantities (dates and bare years excluded).
   * *Ambiguity signal*: relevant chunks whose headings name different values of a context dimension
     (environment, plan tier, OS) that the question does not mention.
2. **LLM call** (Gemini via `google-genai`, or any OpenAI-compatible endpoint) with a strict system prompt, the
   evidence chunks with their metadata, and the signals as *hints to verify*. JSON mode is requested and the
   output is validated against the Pydantic `LLMAnswer` schema; one repair retry on invalid JSON.
3. **Post-verification** (`verify_and_repair`) — the model is not trusted for provenance:
   * citation metadata (doc title, section, page) is overwritten from the index;
   * citations to chunks that were not retrieved are dropped;
   * each excerpt must be a verbatim substring of its chunk (whitespace/quote-normalised); near-misses are replaced
     by the closest real sentence and flagged, unmatched excerpts are marked unverified;
   * `ANSWERED`/`CONFLICT_DETECTED` with zero verified citations is downgraded to `UNANSWERABLE`.
4. **Offline provider**: an extractive answerer that routes on the same signals and only ever copies sentences from
   the evidence. It is the no-key fallback and a reproducible baseline in evaluation.

Output schema: `status`, `confidence_score`, `answer_markdown` (inline `[chunk_id]`), `conflict_summary`,
`clarification_question`, `citations[] {chunk_id, doc_title, section, page_or_loc, verbatim_excerpt, verified}`.

## Assumptions

* Documents are text-based (no OCR for scanned PDFs; such files are rejected with a clear error).
* "Version-sensitive" conflicts are detected as differing *quantities*; purely qualitative contradictions
  ("allowed" vs "not allowed") are left to the LLM.
* Ambiguity dimensions are configured in `src/config.py` (`CONTEXT_DIMENSIONS`); extend them for new products.
* The index lives in memory per Streamlit session; re-indexing the sample corpus takes a few seconds.

## Design trade-offs

| Choice | Why | Cost |
|---|---|---|
| Heading-bounded chunks | Exact citations, no cross-topic dilution | Small chunks for short sections |
| RRF over score blending | No score normalisation, robust across query types | Ignores score magnitudes (a near-tie and a landslide rank the same) |
| Exact FAISS flat index | Exact results, zero tuning | O(N) query; switch to HNSW above ~100k chunks |
| Heuristic conflict/ambiguity signals + LLM judgement | Deterministic, explainable hints; LLM handles nuance | Heuristics miss non-numeric conflicts |
| Post-hoc citation verification | Hallucinated quotes cannot reach the user unflagged | Extra CPU per answer (negligible) |
| In-memory index | Simple, no services to run | Not persistent across restarts |
