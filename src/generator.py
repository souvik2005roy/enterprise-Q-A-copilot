"""Answer generation: evidence analysis (weak / conflicting / ambiguous), prompting, provider wrappers,
structured-output validation and citation verification. Also hosts `QAEngine`, the end-to-end pipeline."""
from __future__ import annotations

import difflib
import json
import logging
import re
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from .chunking import chunk_documents, split_sentences
from .config import CONTEXT_DIMENSIONS, DIMENSION_ALIASES, Settings
from .ingestion import parse_document
from .models import (AnswerStatus, Citation, Confidence, DocumentChunk, GroundedAnswer, LLMAnswer,
                     ParsedDocument, RetrievalResult)
from .retriever import HybridRetriever, LSAEmbedder, tokenize

log = logging.getLogger(__name__)

# =========================================================================== evidence analysis
_NUM = re.compile(r"(?<![\w\-/.])\$?\d[\d,]*(?:\.\d+)?%?(?![\w\-/])")
_ISO_DATE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")


def extract_numbers(text: str) -> set[str]:
    text = _ISO_DATE.sub(" ", text)
    nums = set()
    for m in _NUM.findall(text):
        n = m.replace(",", "").rstrip(".")
        if re.fullmatch(r"(19|20)\d{2}", n):  # bare years are dates, not quantities
            continue
        nums.add(n)
    return nums


def relevant_sentences(question: str, chunk: DocumentChunk, retriever: HybridRetriever,
                       min_cov: float = 0.25, limit: int = 3) -> list[str]:
    scored = [(retriever.term_coverage(question, s), i, s) for i, s in enumerate(split_sentences(chunk.text))]
    scored = [x for x in scored if x[0] >= min_cov and len(x[2]) > 15]
    scored.sort(key=lambda x: (-x[0], x[1]))
    top = sorted(scored[:limit], key=lambda x: x[1])  # restore reading order
    return [s for _, _, s in top]


def _dimension_values(text: str) -> dict[str, set[str]]:
    words = set(re.findall(r"[a-z]+", text.lower()))
    words |= {DIMENSION_ALIASES[w] for w in words if w in DIMENSION_ALIASES}
    found: dict[str, set[str]] = {}
    for dim, values in CONTEXT_DIMENSIONS.items():
        hit = {v for v in values if v in words}
        if hit:
            found[dim] = hit
    return found


def analyze_evidence(question: str, results: list[RetrievalResult], retriever: HybridRetriever,
                     settings: Settings) -> dict:
    """Deterministic pre-analysis. Feeds hints to the LLM and fully drives the offline provider."""
    cov = {r.chunk.chunk_id: retriever.term_coverage(question, r.chunk.index_text()) for r in results}
    best_cov = max(cov.values(), default=0.0)
    best_vec = max((r.vector_score or 0.0 for r in results), default=0.0)
    dense_is_semantic = not isinstance(retriever.embedder, LSAEmbedder)
    # Weak evidence: lexical coverage is low AND (when a real semantic model is loaded) similarity is low too.
    weak = best_cov < settings.min_term_coverage and (not dense_is_semantic or best_vec < 0.45)

    rel_cut = max(settings.min_term_coverage, 0.6 * best_cov)
    relevant = [r for r in results if cov[r.chunk.chunk_id] >= rel_cut]

    # ---- conflicts: relevant chunks from different documents stating different quantities
    conflicts = []
    facts = {}
    for r in relevant:
        sents = relevant_sentences(question, r.chunk, retriever, limit=5)
        facts[r.chunk.chunk_id] = (sents, set().union(*[extract_numbers(s) for s in sents]) if sents else set())
    for i, a in enumerate(relevant):
        for b in relevant[i + 1:]:
            if a.chunk.doc_id == b.chunk.doc_id:
                continue
            na, nb = facts[a.chunk.chunk_id][1], facts[b.chunk.chunk_id][1]
            if na and nb and (na - nb) and (nb - na):
                conflicts.append({
                    "chunk_a": a.chunk.chunk_id, "chunk_b": b.chunk.chunk_id,
                    "doc_a": a.chunk.doc_title, "doc_b": b.chunk.doc_title,
                    "version_a": a.chunk.version, "version_b": b.chunk.version,
                    "date_a": a.chunk.date, "date_b": b.chunk.date,
                    "values_a": sorted(na), "values_b": sorted(nb)})

    # ---- ambiguity: relevant sections split across values of a context dimension the question omits
    q_dims = _dimension_values(question)
    split: dict[str, dict[str, list[str]]] = {}
    for r in relevant:
        for dim, vals in _dimension_values(" ".join(r.chunk.heading_path)).items():
            for v in vals:
                split.setdefault(dim, {}).setdefault(v, []).append(r.chunk.chunk_id)
    ambiguous_dims = {d: v for d, v in split.items() if len(v) >= 2 and d not in q_dims}

    return {"term_coverage": {k: round(v, 3) for k, v in cov.items()}, "best_coverage": round(best_cov, 3),
            "best_vector_score": round(best_vec, 3), "weak_evidence": weak,
            "relevant_chunks": [r.chunk.chunk_id for r in relevant], "conflicts": conflicts,
            "ambiguous_dimensions": ambiguous_dims}


# =========================================================================== prompting
SYSTEM_PROMPT = """You are an enterprise documentation assistant. You answer employee questions using ONLY the
EVIDENCE passages supplied in the user message. You have no other knowledge.

Rules (all mandatory):
1. Groundedness: every statement in answer_markdown must be directly supported by an EVIDENCE passage. Do not add
   facts, numbers, steps, product names or advice that are not in the evidence. Do not guess.
2. Citations: put the chunk id in square brackets after every claim, e.g. "Lockout lasts 30 minutes [access-c004]".
   For each cited chunk add an entry to "citations" whose "verbatim_excerpt" is copied EXACTLY, character for
   character, from that chunk's text (one or two sentences, no ellipses, no paraphrase).
3. Conflicts: if passages disagree, or differ by product version, release date or environment, do NOT pick one
   silently. Set status "CONFLICT_DETECTED", present each version with its own citation, document version and date,
   and explain the difference in conflict_summary. You may note which source is newer, but state it as a
   date comparison, not as certainty about which applies to the user.
4. Ambiguity: if the correct answer depends on context the question does not give (environment, plan tier, OS,
   product version) and the evidence differs per context, set status "AMBIGUOUS_NEEDS_CLARIFICATION", briefly
   summarise what the documents say for each possibility (with citations), and ask ONE specific
   clarification_question.
5. Insufficient evidence: if the evidence does not answer the question, set status "UNANSWERABLE", say clearly
   that the documentation does not cover it, do not speculate, and return an empty citations list.
6. Confidence: "High" = explicit, direct, single consistent answer; "Medium" = answer needs light synthesis or
   evidence is partial; "Low" = weak or indirect evidence, ambiguity or not found.
7. Be concise: short paragraphs or bullets. No preamble.

The AUTOMATED SIGNALS block is produced by heuristics. Treat it as a hint to check, not as truth: confirm or
reject each signal by reading the evidence yourself.

Return ONLY a JSON object with exactly these keys:
{
  "status": "ANSWERED" | "CONFLICT_DETECTED" | "AMBIGUOUS_NEEDS_CLARIFICATION" | "UNANSWERABLE",
  "confidence_score": "High" | "Medium" | "Low",
  "answer_markdown": string,
  "conflict_summary": string or null,
  "clarification_question": string or null,
  "citations": [{"chunk_id": string, "doc_title": string, "section": string, "page_or_loc": string,
                 "verbatim_excerpt": string}]
}"""


def build_user_prompt(question: str, results: list[RetrievalResult], signals: dict) -> str:
    blocks = []
    for r in results:
        c = r.chunk
        blocks.append(
            f"<chunk id=\"{c.chunk_id}\">\n"
            f"document: {c.doc_title}\nversion: {c.version or 'n/a'}\ndate: {c.date or 'n/a'}\n"
            f"section: {c.section}\nlocation: {c.page_or_loc}\n---\n{c.text}\n</chunk>")
    hints = []
    if signals.get("weak_evidence"):
        hints.append("- Lexical/semantic match between question and evidence is weak; the answer may not be present.")
    for cf in signals.get("conflicts", []):
        hints.append(f"- Possible conflict: [{cf['chunk_a']}] ({cf['doc_a']}, v{cf['version_a']}, {cf['date_a']}) "
                     f"states {cf['values_a']} vs [{cf['chunk_b']}] ({cf['doc_b']}, v{cf['version_b']}, "
                     f"{cf['date_b']}) states {cf['values_b']}.")
    for dim, vals in signals.get("ambiguous_dimensions", {}).items():
        hints.append(f"- Evidence is split by {dim} ({', '.join(sorted(vals))}) and the question does not specify one.")
    return (f"QUESTION:\n{question}\n\nEVIDENCE:\n" + "\n\n".join(blocks) +
            "\n\nAUTOMATED SIGNALS:\n" + ("\n".join(hints) if hints else "- none") +
            "\n\nReturn the JSON object now.")


# =========================================================================== providers
class LLMError(RuntimeError):
    pass


def call_gemini(system: str, user: str, api_key: str, model: str, temperature: float) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=model, contents=user,
        config=types.GenerateContentConfig(system_instruction=system, temperature=temperature,
                                           response_mime_type="application/json"))
    if not resp.text:
        raise LLMError("Gemini returned an empty response (possibly blocked by safety filters).")
    return resp.text


def call_openai(system: str, user: str, api_key: str, model: str, temperature: float,
                base_url: Optional[str] = None) -> str:
    import openai

    client = openai.OpenAI(api_key=api_key, base_url=base_url or None)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    try:
        resp = client.chat.completions.create(model=model, messages=messages, temperature=temperature,
                                              response_format={"type": "json_object"})
    except openai.BadRequestError:
        # Some OpenAI-compatible servers / reasoning models reject json mode or temperature.
        resp = client.chat.completions.create(model=model, messages=messages)
    content = resp.choices[0].message.content
    if not content:
        raise LLMError("OpenAI-compatible endpoint returned an empty response.")
    return content


def parse_llm_json(raw: str) -> LLMAnswer:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    if not text.startswith("{"):
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            raise LLMError("No JSON object found in model output.")
        text = m.group(0)
    data = json.loads(text)
    for key in ("conflict_summary", "clarification_question"):
        if data.get(key) in ("", "null", "None"):
            data[key] = None
    return LLMAnswer.model_validate(data)


# =========================================================================== offline extractive provider
def _fmt_src(c: DocumentChunk) -> str:
    bits = [b for b in [f"v{c.version}" if c.version else None, c.date] if b]
    return f"**{c.doc_title}**" + (f" ({', '.join(bits)})" if bits else "")


def _best_sentence(question: str, chunk: DocumentChunk, retriever: HybridRetriever) -> str:
    sents = relevant_sentences(question, chunk, retriever, min_cov=0.0, limit=1)
    return sents[0] if sents else split_sentences(chunk.text)[0]


def offline_answer(question: str, results: list[RetrievalResult], signals: dict,
                   retriever: HybridRetriever) -> LLMAnswer:
    """Deterministic extractive answerer: no LLM, every sentence is copied verbatim from evidence.
    Used when no API key is configured and as a reproducible baseline in evaluation."""
    by_id = {r.chunk.chunk_id: r.chunk for r in results}

    def cite(c: DocumentChunk, excerpt: str) -> Citation:
        return Citation(chunk_id=c.chunk_id, doc_title=c.doc_title, section=c.section,
                        page_or_loc=c.page_or_loc, verbatim_excerpt=excerpt)

    if signals["weak_evidence"] or not signals["relevant_chunks"]:
        return LLMAnswer(status=AnswerStatus.UNANSWERABLE, confidence_score=Confidence.LOW,
                         answer_markdown="**Not found / insufficient evidence.** The supplied documents do not "
                                         "contain enough information to answer this question.", citations=[])

    if signals["ambiguous_dimensions"]:
        dim, vals = next(iter(signals["ambiguous_dimensions"].items()))
        lines, cits = [], []
        for v in sorted(vals):
            c = by_id[vals[v][0]]
            sents = relevant_sentences(question, c, retriever, min_cov=0.0, limit=2)
            lines.append(f"- **{v.title()}:** " + " ".join(sents) + f" [{c.chunk_id}]")
            cits.extend(cite(c, s) for s in sents)
        options = " or ".join(v.title() for v in sorted(vals))
        return LLMAnswer(
            status=AnswerStatus.AMBIGUOUS_NEEDS_CLARIFICATION, confidence_score=Confidence.LOW,
            answer_markdown=f"The documentation gives different answers depending on the **{dim}**:\n\n" + "\n".join(lines),
            clarification_question=f"Which {dim} are you asking about: {options}?", citations=cits)

    if signals["conflicts"]:
        cf = signals["conflicts"][0]
        a, b = by_id[cf["chunk_a"]], by_id[cf["chunk_b"]]
        older, newer = sorted([a, b], key=lambda c: c.date or "")
        sa = relevant_sentences(question, older, retriever, limit=2)
        sb = relevant_sentences(question, newer, retriever, limit=2)
        ans = ("The documents **disagree** on this point:\n\n"
               f"- {_fmt_src(older)}: " + " ".join(sa) + f" [{older.chunk_id}]\n"
               f"- {_fmt_src(newer)}: " + " ".join(sb) + f" [{newer.chunk_id}]")
        na, nb = extract_numbers(" ".join(sa)), extract_numbers(" ".join(sb))
        summary = (f"{older.doc_title} states {', '.join(sorted(na - nb)) or 'a different value'}; "
                   f"{newer.doc_title} states {', '.join(sorted(nb - na)) or 'a different value'}.")
        if older.date and newer.date and older.date != newer.date:
            summary += f" The second source is dated later ({newer.date} vs {older.date}); confirm which applies to you."
        return LLMAnswer(status=AnswerStatus.CONFLICT_DETECTED, confidence_score=Confidence.MEDIUM,
                         answer_markdown=ans, conflict_summary=summary,
                         citations=[cite(older, s) for s in sa] + [cite(newer, s) for s in sb])

    cov = signals["term_coverage"]
    top = by_id[max(signals["relevant_chunks"], key=lambda cid: cov[cid])]  # max() keeps retrieval order on ties
    all_sents = split_sentences(top.text)
    best = _best_sentence(question, top, retriever)
    i = all_sents.index(best) if best in all_sents else 0
    sents = all_sents[i:i + 3]  # best-matching sentence plus its immediate context
    conf = Confidence.HIGH if signals["best_coverage"] >= 0.7 else Confidence.MEDIUM
    return LLMAnswer(status=AnswerStatus.ANSWERED, confidence_score=conf,
                     answer_markdown=" ".join(sents) + f" [{top.chunk_id}]",
                     citations=[cite(top, s) for s in sents])


# =========================================================================== verification
def _norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", s).strip().lower()


def verify_and_repair(ans: LLMAnswer, results: list[RetrievalResult], question: str,
                      retriever: HybridRetriever) -> tuple[LLMAnswer, list[str]]:
    """Enforce grounding: metadata comes from the index (not the model); excerpts must be verbatim."""
    warnings: list[str] = []
    by_id = {r.chunk.chunk_id: r.chunk for r in results}
    fixed: list[Citation] = []
    for c in ans.citations:
        chunk = by_id.get(c.chunk_id)
        if chunk is None:
            warnings.append(f"Dropped citation to unknown chunk '{c.chunk_id}' (not in retrieved evidence).")
            continue
        c.doc_title, c.section, c.page_or_loc = chunk.doc_title, chunk.section, chunk.page_or_loc
        excerpt = c.verbatim_excerpt.strip().strip('"').rstrip(".…").strip()
        if excerpt and _norm(excerpt) in _norm(chunk.text):
            c.verified = True
        else:
            sents = split_sentences(chunk.text)
            best = max(sents, key=lambda s: difflib.SequenceMatcher(None, _norm(s), _norm(excerpt)).ratio(), default="")
            ratio = difflib.SequenceMatcher(None, _norm(best), _norm(excerpt)).ratio() if best else 0.0
            if ratio >= 0.6:
                warnings.append(f"Excerpt for [{c.chunk_id}] was not verbatim; replaced with the closest source sentence.")
                c.verbatim_excerpt, c.verified = best, True
            else:
                warnings.append(f"Excerpt for [{c.chunk_id}] could not be matched to the source text.")
                c.verified = False
        fixed.append(c)

    # chunk ids cited inline but missing from the citations list
    inline = list(dict.fromkeys(re.findall(r"\[([A-Za-z0-9_\-]+-c\d{3})\]", ans.answer_markdown)))
    listed = {c.chunk_id for c in fixed}
    for cid in inline:
        if cid not in by_id:
            warnings.append(f"Answer cites [{cid}], which is not in the retrieved evidence.")
        elif cid not in listed:
            ch = by_id[cid]
            fixed.append(Citation(chunk_id=cid, doc_title=ch.doc_title, section=ch.section, page_or_loc=ch.page_or_loc,
                                  verbatim_excerpt=_best_sentence(question, ch, retriever), verified=True))
    ans.citations = fixed

    verified = [c for c in fixed if c.verified]
    if ans.status in (AnswerStatus.ANSWERED, AnswerStatus.CONFLICT_DETECTED) and not verified:
        warnings.append("No verifiable citation supports this answer; downgraded to UNANSWERABLE.")
        ans.status, ans.confidence_score = AnswerStatus.UNANSWERABLE, Confidence.LOW
        ans.answer_markdown = ("**Not found / insufficient evidence.** The assistant could not ground an answer in "
                               "the supplied documents.")
        ans.citations = []
    if ans.status == AnswerStatus.UNANSWERABLE:
        ans.citations = []
    if ans.status == AnswerStatus.AMBIGUOUS_NEEDS_CLARIFICATION and not ans.clarification_question:
        ans.clarification_question = "Could you specify the environment, plan tier, or product version you are using?"
    if ans.status == AnswerStatus.CONFLICT_DETECTED and not ans.conflict_summary:
        ans.conflict_summary = "The cited sources give different values; see each citation."
    return ans, warnings


# =========================================================================== end-to-end engine
class QAEngine:
    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or Settings()
        self.retriever = HybridRetriever(self.settings.embedding_model, rrf_k=self.settings.rrf_k)
        self.documents: dict[str, ParsedDocument] = {}
        self.chunks: list[DocumentChunk] = []

    # ---- indexing
    def ingest_paths(self, paths: list[str | Path]) -> list[str]:
        errors = []
        for p in paths:
            try:
                doc = parse_document(p)
                self.documents[doc.doc_id] = doc
            except Exception as exc:
                errors.append(f"{Path(p).name}: {exc}")
        self.rebuild_index()
        return errors

    def remove_document(self, doc_id: str) -> None:
        self.documents.pop(doc_id, None)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        self.chunks = chunk_documents(list(self.documents.values()), self.settings.chunk_max_chars,
                                      self.settings.chunk_overlap_chars)
        self.retriever.rrf_k = self.settings.rrf_k
        if self.chunks:
            self.retriever.build(self.chunks)

    # ---- retrieval
    def retrieve(self, question: str, top_k: Optional[int] = None) -> list[RetrievalResult]:
        s = self.settings
        self.retriever.rrf_k = s.rrf_k
        return self.retriever.search(question, top_k=top_k or s.top_k, candidate_k=s.candidate_k,
                                     bm25_weight=s.bm25_weight, vector_weight=s.vector_weight)

    # ---- answering
    def answer(self, question: str, provider: Optional[str] = None) -> GroundedAnswer:
        s = self.settings
        provider = (provider or s.llm_provider).lower()
        if not self.chunks:
            return GroundedAnswer(status=AnswerStatus.UNANSWERABLE, confidence_score=Confidence.LOW,
                                  answer_markdown="No documents are indexed yet. Upload files or load the sample corpus.",
                                  question=question, provider=provider)
        results = self.retrieve(question)
        signals = analyze_evidence(question, results, self.retriever, s)
        warnings: list[str] = []

        if provider == "offline":
            llm_ans = offline_answer(question, results, signals, self.retriever)
        else:
            key = s.api_key_for(provider)
            if not key:
                raise LLMError(f"No API key configured for provider '{provider}'.")
            system, user = SYSTEM_PROMPT, build_user_prompt(question, results, signals)
            raw = ""
            llm_ans = None
            for attempt in range(2):
                try:
                    if provider == "gemini":
                        raw = call_gemini(system, user, key, s.gemini_model, s.temperature)
                    elif provider == "openai":
                        raw = call_openai(system, user, key, s.openai_model, s.temperature, s.openai_base_url)
                    else:
                        raise LLMError(f"Unknown provider '{provider}'.")
                    llm_ans = parse_llm_json(raw)
                    break
                except (json.JSONDecodeError, ValidationError, LLMError) as exc:
                    if attempt == 1 or (isinstance(exc, LLMError) and "No JSON" not in str(exc)):
                        raise LLMError(f"Model did not return valid structured output: {exc}") from exc
                    user = (build_user_prompt(question, results, signals) +
                            f"\n\nYour previous reply was invalid ({exc}). Return ONLY the JSON object.")

        llm_ans, ver_warnings = verify_and_repair(llm_ans, results, question, self.retriever)
        warnings.extend(ver_warnings)
        if signals["weak_evidence"] and llm_ans.status == AnswerStatus.ANSWERED:
            warnings.append("Retrieval signals indicate weak evidence for this question; verify the citations.")
            if llm_ans.confidence_score == Confidence.HIGH:
                llm_ans.confidence_score = Confidence.MEDIUM
        return GroundedAnswer(**llm_ans.model_dump(), question=question, provider=provider, retrieved=results,
                              warnings=warnings, signals=signals)
