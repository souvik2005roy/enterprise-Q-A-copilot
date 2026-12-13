"""Streamlit UI: Chat + Document Manager + Evaluation & Diagnostics.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import logging
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from src.config import PROVIDERS, ROOT_DIR, SAMPLE_CORPUS_DIR, SUPPORTED_EXTENSIONS, UPLOAD_DIR, Settings
from src.generator import LLMError, QAEngine
from src.models import AnswerStatus, GroundedAnswer

logging.basicConfig(level=logging.INFO)
st.set_page_config(page_title="Enterprise Docs Q&A", page_icon="📚", layout="wide")

STATUS_STYLE = {
    "ANSWERED": ("✅ Answered", "#1a7f37"),
    "CONFLICT_DETECTED": ("⚠️ Conflict detected", "#b35900"),
    "AMBIGUOUS_NEEDS_CLARIFICATION": ("❓ Needs clarification", "#8250df"),
    "UNANSWERABLE": ("🚫 Not found / insufficient evidence", "#cf222e"),
}
CONF_STYLE = {"High": "#1a7f37", "Medium": "#9a6700", "Low": "#cf222e"}


def badge(text: str, color: str) -> str:
    return (f"<span style='background:{color};color:white;padding:2px 10px;border-radius:12px;"
            f"font-size:0.8rem;margin-right:6px'>{html.escape(text)}</span>")


# --------------------------------------------------------------------------- state
if "engine" not in st.session_state:
    st.session_state.engine = QAEngine(Settings())
    st.session_state.messages = []
    st.session_state.eval_result = None
engine: QAEngine = st.session_state.engine
cfg = engine.settings

# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    provider = st.selectbox("LLM provider", PROVIDERS, index=PROVIDERS.index(cfg.llm_provider)
                            if cfg.llm_provider in PROVIDERS else 0,
                            help="'offline' = deterministic extractive answerer (no API key, verbatim sentences only).")
    cfg.llm_provider = provider
    if provider == "gemini":
        cfg.gemini_api_key = st.text_input("Gemini API key", value=cfg.gemini_api_key, type="password")
        cfg.gemini_model = st.text_input("Gemini model", value=cfg.gemini_model)
    elif provider == "openai":
        cfg.openai_api_key = st.text_input("OpenAI(-compatible) API key", value=cfg.openai_api_key, type="password")
        cfg.openai_model = st.text_input("Model", value=cfg.openai_model)
        cfg.openai_base_url = st.text_input("Base URL (optional)", value=cfg.openai_base_url,
                                            help="For Azure/Groq/Ollama/vLLM. Blank = api.openai.com")

    st.subheader("Retrieval")
    cfg.top_k = st.slider("Top-K evidence passages", 2, 15, cfg.top_k)
    cfg.rrf_k = st.slider("RRF k", 1, 100, cfg.rrf_k, help="Larger k flattens rank differences (60 is standard).")
    cfg.bm25_weight = st.slider("BM25 weight in RRF", 0.0, 2.0, float(cfg.bm25_weight), 0.1)
    cfg.vector_weight = st.slider("Vector weight in RRF", 0.0, 2.0, float(cfg.vector_weight), 0.1)
    emb = st.selectbox("Embedding model", ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5"],
                       index=0 if "MiniLM" in cfg.embedding_model else 1)
    if emb != cfg.embedding_model:
        cfg.embedding_model = emb
        engine.retriever.embedding_model = emb
        engine.retriever.embedder = None
        if engine.documents:
            with st.spinner("Re-embedding corpus..."):
                engine.rebuild_index()

    st.subheader("Documents")
    uploads = st.file_uploader("Upload PDF / HTML / MD / TXT", accept_multiple_files=True,
                               type=[e.lstrip(".") for e in SUPPORTED_EXTENSIONS])
    if uploads and st.button("Index uploaded files", type="primary"):
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        paths = []
        for f in uploads:
            p = UPLOAD_DIR / Path(f.name).name
            p.write_bytes(f.getbuffer())
            paths.append(p)
        with st.spinner("Parsing, chunking and embedding..."):
            errs = engine.ingest_paths(paths)
        for e in errs:
            st.error(e)
        st.success(f"Indexed {len(paths) - len(errs)} file(s).")
    if st.button("📦 Load Sample Enterprise Corpus"):
        if not SAMPLE_CORPUS_DIR.exists() or not any(SAMPLE_CORPUS_DIR.iterdir()):
            subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "generate_sample_data.py")], check=True)
        with st.spinner("Indexing sample corpus..."):
            errs = engine.ingest_paths(sorted(p for p in SAMPLE_CORPUS_DIR.iterdir() if p.is_file()))
        for e in errs:
            st.error(e)
        st.success("Sample corpus loaded.")
    if st.button("🗑️ Clear index"):
        engine.documents.clear()
        engine.chunks = []
        st.session_state.messages = []
        st.rerun()
    st.caption(f"{len(engine.documents)} documents · {len(engine.chunks)} chunks · "
               f"embedder: {engine.retriever.embedder_name if engine.chunks else '—'}")

# --------------------------------------------------------------------------- rendering helpers
def render_answer(ans: GroundedAnswer) -> None:
    label, color = STATUS_STYLE[ans.status.value]
    st.markdown(badge(label, color) + badge(f"Confidence: {ans.confidence_score.value}",
                                            CONF_STYLE[ans.confidence_score.value]) +
                badge(f"via {ans.provider}", "#57606a"), unsafe_allow_html=True)
    if ans.status == AnswerStatus.CONFLICT_DETECTED and ans.conflict_summary:
        st.warning(f"**Conflict between sources:** {ans.conflict_summary}")
    st.markdown(ans.answer_markdown)
    if ans.status == AnswerStatus.AMBIGUOUS_NEEDS_CLARIFICATION and ans.clarification_question:
        st.info(f"**Clarification needed:** {ans.clarification_question}")
    for w in ans.warnings:
        st.caption(f"⚠️ {w}")
    if ans.citations:
        st.markdown(f"**Citations ({len(ans.citations)})**")
        for i, c in enumerate(ans.citations, 1):
            tick = "✅ verified verbatim" if c.verified else "❌ not verified"
            loc = f" — {c.page_or_loc}" if c.page_or_loc.startswith("p.") else ""
            with st.expander(f"[{i}] {c.doc_title} — {c.section}{loc}"):
                st.markdown(f"`{c.chunk_id}` · {tick}")
                st.markdown(f"> {c.verbatim_excerpt}")
    if ans.retrieved:
        with st.expander("🔎 Retrieved evidence & signals (diagnostics)"):
            cov = ans.signals.get("term_coverage", {})
            st.dataframe(pd.DataFrame([{
                "rank": i, "chunk_id": r.chunk.chunk_id, "document": r.chunk.doc_title, "section": r.chunk.section,
                "rrf": round(r.rrf_score, 4), "bm25_rank": r.bm25_rank, "vector_rank": r.vector_rank,
                "vector_sim": None if r.vector_score is None else round(r.vector_score, 3),
                "term_coverage": cov.get(r.chunk.chunk_id)} for i, r in enumerate(ans.retrieved, 1)]),
                hide_index=True, width="stretch")
            st.json({k: v for k, v in ans.signals.items() if k != "term_coverage"}, expanded=False)


# --------------------------------------------------------------------------- tabs
st.title("📚 Enterprise Documentation Q&A Assistant")
tab_chat, tab_docs, tab_eval = st.tabs(["💬 Chat", "🗂️ Document Manager", "📊 Evaluation & Diagnostics"])

with tab_chat:
    if not engine.chunks:
        st.info("No documents indexed. Upload files or click **Load Sample Enterprise Corpus** in the sidebar.")
    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            if m["role"] == "user":
                st.markdown(m["content"])
            elif "answer" in m:
                render_answer(GroundedAnswer.model_validate(m["answer"]))
            else:
                st.error(m["content"])
    question = st.chat_input("Ask about account access, billing, limits, configuration, troubleshooting...")
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            try:
                with st.spinner("Retrieving evidence and generating a grounded answer..."):
                    ans = engine.answer(question, provider=provider)
                render_answer(ans)
                st.session_state.messages.append({"role": "assistant", "answer": ans.model_dump(mode="json")})
            except LLMError as exc:
                st.error(str(exc))
                st.session_state.messages.append({"role": "assistant", "content": str(exc)})
            except Exception as exc:  # API/network errors surfaced to the user, not swallowed
                msg = f"{type(exc).__name__}: {exc}"
                st.error(msg)
                st.session_state.messages.append({"role": "assistant", "content": msg})

with tab_docs:
    if not engine.documents:
        st.info("No documents indexed yet.")
    else:
        counts = pd.Series([c.doc_id for c in engine.chunks]).value_counts()
        st.dataframe(pd.DataFrame([{
            "doc_id": d.doc_id, "title": d.title, "type": d.file_type, "version": d.version, "date": d.date,
            "sections": len(d.sections), "chunks": int(counts.get(d.doc_id, 0)), "source": Path(d.source_path).name}
            for d in engine.documents.values()]), hide_index=True, width="stretch")
        c1, c2 = st.columns([2, 1])
        doc_id = c1.selectbox("Inspect / remove document", list(engine.documents))
        if c2.button("Remove selected document"):
            engine.remove_document(doc_id)
            st.rerun()
        for ch in [c for c in engine.chunks if c.doc_id == doc_id]:
            with st.expander(f"{ch.chunk_id} — {ch.section} — {ch.page_or_loc}"):
                st.text(ch.text)

with tab_eval:
    st.markdown("Runs the labelled set in `eval/test_dataset.json` against the **sample corpus** "
                "(retrieval metrics, BM25/vector/hybrid ablation, status routing, conflict/fallback accuracy, "
                "citation groundedness).")
    eval_provider = st.selectbox("Provider for answer evaluation", PROVIDERS, index=PROVIDERS.index(provider))
    sleep = st.number_input("Seconds between LLM calls (free-tier rate limits)", 0.0, 30.0, 0.0, 0.5)
    if st.button("▶️ Run evaluation suite", type="primary"):
        from eval.run_evaluation import run_evaluation, to_markdown

        if not SAMPLE_CORPUS_DIR.exists() or not any(SAMPLE_CORPUS_DIR.iterdir()):
            subprocess.run([sys.executable, str(ROOT_DIR / "scripts" / "generate_sample_data.py")], check=True)
        eval_engine = QAEngine(engine.settings)
        with st.spinner("Indexing sample corpus and running evaluation..."):
            eval_engine.ingest_paths(sorted(p for p in SAMPLE_CORPUS_DIR.iterdir() if p.is_file()))
            st.session_state.eval_result = run_evaluation(eval_engine, eval_provider, [1, 3, 5], sleep)
            st.session_state.eval_md = to_markdown(st.session_state.eval_result)
    res = st.session_state.eval_result
    if res:
        a = res["answers"]["aggregate"]
        h = res["retrieval"]["hybrid_rrf"]["aggregate"]
        cols = st.columns(6)
        for col, (name, val) in zip(cols, [("Hit@3", h["hit@3"]), ("MRR@5", h["mrr@5"]),
                                           ("Status accuracy", a["status_accuracy"]),
                                           ("Conflict recall", a["conflict_detection_recall"]),
                                           ("Fallback accuracy", a["fallback_accuracy"]),
                                           ("Citation groundedness", a["citation_groundedness"])]):
            col.metric(name, "—" if val is None else f"{val:.2f}")
        st.subheader("Retrieval ablation")
        st.dataframe(pd.DataFrame({k: v["aggregate"] for k, v in res["retrieval"].items()}).T, width="stretch")
        st.subheader("Answer-quality metrics")
        st.dataframe(pd.DataFrame([a]).T.rename(columns={0: "value"}), width="stretch")
        st.subheader("Per question")
        per_q = pd.DataFrame(res["answers"]["per_question"])
        st.dataframe(per_q[[c for c in ["id", "category", "question", "expected", "predicted", "correct_status",
                                        "confidence", "n_citations", "n_verified", "keyword_recall"]
                            if c in per_q]], hide_index=True, width="stretch")
        for r in res["answers"]["per_question"]:
            with st.expander(f"{r['id']} · {r.get('question', '')} → {r['predicted']}"):
                st.markdown(r.get("answer") or r.get("error", ""))
                if r.get("conflict_summary"):
                    st.warning(r["conflict_summary"])
                if r.get("clarification_question"):
                    st.info(r["clarification_question"])
                for c in r.get("citations", []):
                    st.caption(f"[{c['chunk_id']}] {c['doc_title']} — {c['section']} — {c['page_or_loc']}: "
                               f"“{c['verbatim_excerpt']}”")
        st.download_button("Download results JSON", json.dumps(res, indent=2), file_name="eval_results.json")
        st.download_button("Download results Markdown", st.session_state.eval_md, file_name="eval_results.md")
