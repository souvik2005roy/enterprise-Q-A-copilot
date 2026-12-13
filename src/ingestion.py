"""Multi-format parsers (PDF, HTML, Markdown, TXT) that emit heading-aware sections plus metadata."""
from __future__ import annotations

import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Optional

from bs4 import BeautifulSoup, Comment

from .config import SUPPORTED_EXTENSIONS
from .models import ParsedDocument, Section

MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august",
     "september", "october", "november", "december"], start=1)}


# --------------------------------------------------------------------------- text utilities
def clean_text(text: str) -> str:
    """Normalise unicode, repair hyphenated line breaks and collapse whitespace (keeps paragraph breaks)."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("­", "").replace("​", "").replace("\t", " ")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)          # de-hyphenate "configu-\nration"
    text = re.sub(r"[ \f\v\r]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _parse_date(text: str) -> Optional[str]:
    m = re.search(r"\b(20\d{2})-(\d{2})-(\d{2})\b", text)
    if m:
        return m.group(0)
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(\d{1,2}),?\s+(20\d{2})\b", text, re.I)
    if m:
        return f"{m.group(3)}-{MONTHS[m.group(1).lower()]:02d}-{int(m.group(2)):02d}"
    m = re.search(r"\b(" + "|".join(MONTHS) + r")\s+(20\d{2})\b", text, re.I)
    if m:
        return f"{m.group(2)}-{MONTHS[m.group(1).lower()]:02d}"
    return None


def infer_version_and_date(filename: str, header_text: str) -> tuple[Optional[str], Optional[str]]:
    """Version/date from explicit header fields first, then from the filename."""
    head = header_text[:2000]
    version = None
    m = re.search(r"\b(?:version|release|platform)\s*:?\s*v?(\d+(?:\.\d+)*)\b", head, re.I)
    if m:
        version = m.group(1)
    if not version:
        m = re.search(r"(?:^|[_\-\s])v(\d+(?:[._]\d+)*)(?=$|[_\-.\s])", Path(filename).stem, re.I)
        if m:
            version = m.group(1).replace("_", ".")
    date = None
    m = re.search(r"(?:effective|last updated|updated|release date|published|date)\s*(?:date)?\s*:?\s*([^\n]{0,40})",
                  head, re.I)
    if m:
        date = _parse_date(m.group(1))
    if not date:
        date = _parse_date(head)
    if not date:
        m = re.search(r"(?:^|[_\-])(20\d{2})(?:[_\-](\d{2}))?(?=$|[_\-])", Path(filename).stem)
        if m:
            date = m.group(1) + (f"-{m.group(2)}" if m.group(2) else "")
    return version, date


def _title_from_filename(path: Path) -> str:
    return re.sub(r"[_\-]+", " ", path.stem).strip().title()


# --------------------------------------------------------------------------- PDF
_PAGE_FURNITURE = re.compile(r"^(page\s+\d+(\s+of\s+\d+)?|\d+\s*/\s*\d+|\d+|confidential.*|internal use only.*)$", re.I)


def parse_pdf(path: Path) -> ParsedDocument:
    import pymupdf

    doc = pymupdf.open(str(path))
    lines: list[dict] = []  # {text, size, bold, page, y0, y1, page_h}
    for pno, page in enumerate(doc, start=1):
        page_h = page.rect.height
        for block in page.get_text("dict")["blocks"]:
            if block.get("type") != 0:
                continue
            for line in block["lines"]:
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                size = max(s["size"] for s in spans)
                bold = all((s["flags"] & 16) or "bold" in s["font"].lower() for s in spans)
                lines.append({"text": text, "size": round(size, 1), "bold": bold, "page": pno,
                              "y0": line["bbox"][1], "y1": line["bbox"][3], "page_h": page_h})
    n_pages = len(doc)
    meta_title = (doc.metadata or {}).get("title") or ""
    doc.close()

    # Running headers/footers: identical text repeated in top/bottom 8% of many pages.
    edge = Counter(l["text"] for l in lines if l["y0"] < 0.08 * l["page_h"] or l["y1"] > 0.92 * l["page_h"])
    repeated = {t for t, c in edge.items() if n_pages > 1 and c >= max(2, n_pages // 2)}
    lines = [l for l in lines if l["text"] not in repeated and not _PAGE_FURNITURE.match(l["text"])]

    # Body font size = most common size weighted by characters.
    size_counts: Counter = Counter()
    for l in lines:
        size_counts[l["size"]] += len(l["text"])
    body = size_counts.most_common(1)[0][0] if size_counts else 10.0

    def is_heading(l: dict) -> bool:
        short = len(l["text"]) <= 90 and not l["text"].endswith((".", ":", ";", ","))
        return short and (l["size"] >= body + 1.5 or (l["bold"] and l["size"] >= body))

    heading_sizes = sorted({l["size"] for l in lines if is_heading(l)}, reverse=True)
    level_of = {s: i for i, s in enumerate(heading_sizes)}

    title = meta_title.strip()
    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    buf_page: Optional[int] = None
    prev: Optional[dict] = None

    def flush():
        nonlocal buf, buf_page
        txt = clean_text("\n".join(buf))
        if txt:
            sections.append(Section(heading_path=[h for _, h in stack], text=txt, page=buf_page))
        buf, buf_page = [], None

    for l in lines:
        if is_heading(l):
            flush()
            if level_of[l["size"]] == 0 and (not title or l["text"].strip() == title):
                title = title or l["text"]
                prev = l
                continue
            lvl = level_of[l["size"]]
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, l["text"]))
        else:
            if buf and prev is not None and prev["page"] != l["page"]:
                flush()  # page boundary -> new section piece so page numbers stay exact
            if buf_page is None:
                buf_page = l["page"]
            # paragraph break when vertical gap is large
            if buf and prev is not None and prev["page"] == l["page"] and l["y0"] - prev["y1"] > l["size"] * 0.9:
                buf.append("")
            buf.append(l["text"])
        prev = l
    flush()

    # join wrapped lines inside paragraphs
    for s in sections:
        paras = [re.sub(r"\n(?!\s*(?:[-•*]|\d+\.)\s)", " ", p) for p in s.text.split("\n\n")]
        s.text = "\n\n".join(p.strip() for p in paras if p.strip())

    title = title or _title_from_filename(path)
    header_text = title + "\n" + "\n".join(s.text for s in sections[:2])
    version, date = infer_version_and_date(path.name, header_text)
    return ParsedDocument(doc_id=slugify(path.stem), title=title, source_path=str(path), file_type="pdf",
                          version=version, date=date, sections=sections)


# --------------------------------------------------------------------------- HTML
_NOISE_TAGS = ["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "iframe", "svg", "button"]
_NOISE_ATTR = re.compile(r"cookie|banner|sidebar|breadcrumb|advert|promo|skip-link|share", re.I)
_BLOCKS = ["h1", "h2", "h3", "h4", "p", "li", "pre", "blockquote", "table", "dt", "dd"]


def parse_html(path: Path) -> ParsedDocument:
    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="ignore"), "html.parser")
    for c in soup.find_all(string=lambda s: isinstance(s, Comment)):
        c.extract()
    meta = {m.get("name", "").lower(): m.get("content", "") for m in soup.find_all("meta") if m.get("name")}
    page_title = soup.title.get_text(strip=True) if soup.title else ""
    for t in soup.find_all(_NOISE_TAGS):
        t.decompose()
    noisy = [t for t in soup.find_all(True)
             if _NOISE_ATTR.search(" ".join([t.get("id") or ""] + list(t.get("class") or [])))]
    for t in noisy:
        if not getattr(t, "decomposed", False):
            t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    h1_title = ""

    def flush():
        nonlocal buf
        txt = clean_text("\n\n".join(buf))
        if txt:
            sections.append(Section(heading_path=[h for _, h in stack], text=txt))
        buf = []

    for el in root.find_all(_BLOCKS):
        if el.find_parent(_BLOCKS):
            continue  # nested block already captured by its ancestor
        name = el.name
        if name in ("h1", "h2", "h3", "h4"):
            flush()
            lvl = int(name[1])
            text = el.get_text(" ", strip=True)
            if lvl == 1 and not h1_title:
                h1_title = text
                continue
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, text))
        elif name == "table":
            rows = []
            for tr in el.find_all("tr"):
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                buf.append("\n".join(rows))
        elif name == "li":
            buf.append("- " + re.sub(r"\s+([.,;:!?)])", r"\1", el.get_text(" ", strip=True)))
        else:
            text = el.get_text(" ", strip=True) if name != "pre" else el.get_text()
            text = re.sub(r"\s+([.,;:!?)])", r"\1", text) if name != "pre" else text
            if text:
                buf.append(text)
    flush()

    title = h1_title or page_title or _title_from_filename(path)
    header_text = "\n".join([title, meta.get("version", ""), meta.get("date", ""),
                             "\n".join(s.text for s in sections[:2])])
    version, date = infer_version_and_date(path.name, header_text)
    version = meta.get("version", "").lstrip("vV") or version
    date = _parse_date(meta.get("date", "")) or date
    return ParsedDocument(doc_id=slugify(path.stem), title=title, source_path=str(path), file_type="html",
                          version=version, date=date, sections=sections)


# --------------------------------------------------------------------------- Markdown
def _strip_md_inline(text: str) -> str:
    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"(\*\*|__)(.+?)\1", r"\2", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"<[^>]+>", "", text)
    return text


def parse_markdown(path: Path) -> ParsedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    front: dict[str, str] = {}
    fm = re.match(r"^---\n(.*?)\n---\n", raw, re.S)
    if fm:
        for line in fm.group(1).splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                front[k.strip().lower()] = v.strip().strip("'\"")
        raw = raw[fm.end():]

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []
    title = front.get("title", "")
    in_code = False

    def flush():
        nonlocal buf
        txt = clean_text("\n".join(buf))
        if txt:
            sections.append(Section(heading_path=[h for _, h in stack], text=txt))
        buf = []

    for line in raw.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            continue
        h = None if in_code else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if h:
            flush()
            lvl, text = len(h.group(1)), _strip_md_inline(h.group(2))
            if lvl == 1 and not title:
                title = text
                continue
            if lvl == 1 and text == title:
                continue
            while stack and stack[-1][0] >= lvl:
                stack.pop()
            stack.append((lvl, text))
            continue
        if not in_code:
            if re.match(r"^\s*\|?\s*:?-{3,}", line):  # table separator row
                continue
            if "|" in line and line.strip().startswith("|"):
                line = " | ".join(c.strip() for c in line.strip().strip("|").split("|"))
            line = re.sub(r"^\s*[*+]\s+", "- ", line)
            line = re.sub(r"^\s*>\s?", "", line)
            line = _strip_md_inline(line)
        buf.append(line)
    flush()

    title = title or _title_from_filename(path)
    header_text = "\n".join([title] + [f"{k}: {v}" for k, v in front.items()] + [s.text for s in sections[:2]])
    version, date = infer_version_and_date(path.name, header_text)
    version = front.get("version", "").lstrip("vV") or version
    date = _parse_date(front.get("date", "") or front.get("effective_date", "")) or date
    return ParsedDocument(doc_id=slugify(path.stem), title=title, source_path=str(path), file_type="md",
                          version=version, date=date, sections=sections)


# --------------------------------------------------------------------------- Plain text
def _is_caps_heading(line: str) -> bool:
    s = line.strip()
    letters = [c for c in s if c.isalpha()]
    return (3 <= len(s) <= 80 and len(letters) >= 3 and sum(c.isupper() for c in letters) / len(letters) > 0.85
            and not s.endswith((".", ","))) and not re.match(r"^[A-Z]+-\d+", s)


def _smart_title(line: str) -> str:
    """'SSO LOGIN ISSUES' -> 'SSO Login Issues' (short all-caps words are kept as acronyms)."""
    small = {"and", "or", "of", "for", "to", "in", "on", "the", "a", "an", "with"}
    words = []
    for i, w in enumerate(line.strip().split()):
        lw = w.lower()
        if lw in small and i > 0:
            words.append(lw)
        elif len(w) <= 4 and w.isalpha():
            words.append(w)
        else:
            words.append(w.capitalize())
    return " ".join(words)


def parse_txt(path: Path) -> ParsedDocument:
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    meta: dict[str, str] = {}
    body_start = 0
    # leading "Key: value" metadata block (Title:, Version:, Last Updated:)
    for i, line in enumerate(lines[:15]):
        m = re.match(r"^\s*(title|version|last updated|updated|date|effective date|owner)\s*:\s*(.+)$", line, re.I)
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
            body_start = i + 1
        elif line.strip() and meta:
            break

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush():
        nonlocal buf
        txt = clean_text("\n".join(buf))
        if txt:
            sections.append(Section(heading_path=[h for _, h in stack], text=txt))
        buf = []

    def push(lvl: int, text: str):
        flush()
        while stack and stack[-1][0] >= lvl:
            stack.pop()
        stack.append((lvl, text.strip()))

    i = body_start
    while i < len(lines):
        line = lines[i]
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and re.fullmatch(r"\s*={3,}\s*", nxt):
            push(1, line); i += 2; continue
        if line.strip() and re.fullmatch(r"\s*-{3,}\s*", nxt):
            push(2, line); i += 2; continue
        if re.fullmatch(r"\s*[=\-*#]{3,}\s*", line):
            i += 1; continue  # decorative rule
        if _is_caps_heading(line) and (not buf or not buf[-1].strip() or i == body_start):
            push(1, _smart_title(line) if line.isupper() else line); i += 1; continue
        buf.append(line)
        i += 1
    flush()

    title = meta.get("title") or _title_from_filename(path)
    header_text = "\n".join([title] + [f"{k}: {v}" for k, v in meta.items()])
    version, date = infer_version_and_date(path.name, header_text)
    return ParsedDocument(doc_id=slugify(path.stem), title=title, source_path=str(path), file_type="txt",
                          version=version, date=date, sections=sections)


# --------------------------------------------------------------------------- dispatcher
PARSERS = {".pdf": parse_pdf, ".html": parse_html, ".htm": parse_html,
           ".md": parse_markdown, ".markdown": parse_markdown, ".txt": parse_txt}


def parse_document(path: str | Path) -> ParsedDocument:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in PARSERS:
        raise ValueError(f"Unsupported file type '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}")
    doc = PARSERS[ext](path)
    if not doc.sections:
        raise ValueError(f"No extractable text found in {path.name} (scanned PDF or empty file?)")
    return doc


def load_directory(directory: str | Path) -> list[ParsedDocument]:
    docs = []
    for p in sorted(Path(directory).iterdir()):
        if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.is_file():
            docs.append(parse_document(p))
    return docs
