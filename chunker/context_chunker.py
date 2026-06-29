"""
Context-aware chunker: heading → paragraph → sentence cascade.
Tracks heading hierarchy, preserves list atomicity, merges small chunks.

Public API:
  chunk_text(text, chunk_size, overlap, source_url) -> list[dict]
  clean_markdown(text) -> str
  generate_page_id(url) -> str
  content_quality_score(text) -> float
"""

import re

__all__ = ["chunk_text", "clean_markdown", "generate_page_id", "content_quality_score"]

PAGE_LEVEL_MAX_WORDS = 500  # whole page as single chunk if under this

# ─────────────────────────────────────────────────────────────────────────────
# Public
# ─────────────────────────────────────────────────────────────────────────────

# ? Updates
def chunk_text(
    text: str, chunk_size: int = 500, overlap: int = 100, source_url: str = ""
) -> list[dict]:
    max_words = max(1, chunk_size // 4)
    min_words = max(60, max_words // 4)  # raised floor to 60
    overlap_chars = overlap

    cleaned = clean_markdown(text)
    if not cleaned:
        return []

    word_count = len(cleaned.split())

    # ── Page-level shortcut: entire page fits in one chunk ──
    if word_count <= PAGE_LEVEL_MAX_WORDS:
        return [
            {
                "text": cleaned,
                "heading_path": [f"page: {source_url}"] if source_url else [],
                "strategy": "full_page",
                "chunk_index": 0,
                "total_chunks": 1,
                "word_count": word_count,
            }
        ]

    # ── Extract page summary for context prepending ──
    page_summary = _extract_page_summary(cleaned, source_url)

    sections = _extract_sections(cleaned)
    if not sections:
        return []

    # Preamble fold
    if (
        len(sections) > 1
        and sections[0]["heading_path"] == []
        and len(sections[0]["content"].split()) < min_words
    ):
        sections[1]["content"] = (
            sections[0]["content"].strip() + "\n\n" + sections[1]["content"].strip()
        )
        sections = sections[1:]

    raw: list[dict] = []
    for sec in sections:
        raw.extend(_process_section(sec, max_words, min_words))

    raw = [c for c in raw if c["text"].strip()]
    chunks = _merge_small_chunks(raw, min_words)
    chunks = _apply_overlap(chunks, overlap_chars)

    # ── Prepend page summary context to every chunk ──
    if page_summary:
        for chunk in chunks:
            chunk["text"] = f"{page_summary}\n\n---\n\n{chunk['text']}"

    total = len(chunks)
    for i, chunk in enumerate(chunks):
        chunk["chunk_index"] = i
        chunk["total_chunks"] = total
        chunk["word_count"] = len(chunk["text"].split())

    return chunks

# ? Updates
def _extract_page_summary(text: str, source_url: str = "") -> str:
    """
    Extract 2-3 lines of page context to prepend to every chunk.
    Uses H1 title + first meaningful paragraph.
    Never more than 60 words — this is context, not content.
    """
    lines = text.split("\n")
    title = ""
    first_para_lines = []
    in_first_para = False

    for line in lines:
        s = line.strip()
        if not title and re.match(r"^#(?!#)\s+(.+)$", s):
            title = re.match(r"^#(?!#)\s+(.+)$", s).group(1).strip()
            continue
        if title and not in_first_para and s and not s.startswith("#"):
            in_first_para = True
        if in_first_para:
            if not s:
                break
            first_para_lines.append(s)
            if len(" ".join(first_para_lines).split()) > 40:
                break

    parts = []
    if source_url:
        parts.append(f"Source: {source_url}")
    if title:
        parts.append(f"Page: {title}")
    if first_para_lines:
        parts.append(" ".join(first_para_lines))

    summary = "\n".join(parts)
    # Hard cap at 60 words
    words = summary.split()
    if len(words) > 60:
        summary = " ".join(words[:60])

    return summary


def clean_markdown(text: str) -> str:
    """
    Normalize and clean markdown before chunking.
    Returns empty string if the result is below the 80-word quality gate.
    """
    # ── Escape sequences and typographic normalization ──────────────────────
    text = text.replace("\\n", " ").replace("\\r", " ").replace("\\b", " ")
    text = (
        text.replace("‘", "'")
        .replace("’", "'")
        .replace("“", '"')
        .replace("”", '"')
        .replace("—", "-")
        .replace("–", "-")
        .replace(" ", " ")
    )

    # ── HTML ─────────────────────────────────────────────────────────────────
    text = re.sub(r"<[^>]+>", "", text)

    # ── Images: keep alt text only if descriptive ────────────────────────────
    def _img(m: re.Match) -> str:
        alt = m.group(1).strip()
        return alt if len(alt.split()) > 3 else ""

    text = re.sub(r"!\[([^\]]*)\]\([^)]*\)", _img, text)

    # ── Markdown links → text only ───────────────────────────────────────────
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)

    # ── Tables → flattened prose ─────────────────────────────────────────────
    text = _flatten_tables(text)

    # ── Code blocks ──────────────────────────────────────────────────────────
    text = _process_code_blocks(text)

    # ── Line-level cleaning ───────────────────────────────────────────────────
    _CTA = {
        "get started",
        "sign up",
        "watch demo",
        "try free",
        "book a demo",
        "start free",
        "learn more",
        "see pricing",
        "contact us",
        "get started free",
        "start for free",
        "try it free",
    }
    cleaned: list[str] = []
    for line in text.split("\n"):
        s = line.strip()
        if re.match(r"^[-*=]{3,}$", s):  # horizontal rules
            continue
        if s.startswith("http://") or s.startswith("https://"):  # bare URLs
            continue
        if len(s.split()) < 6 and s.lower() in _CTA:  # CTA lines
            continue
        cleaned.append(line)
    text = "\n".join(cleaned)

    # ── Navigation blocks and testimonials ────────────────────────────────────
    text = _strip_nav_blocks(text)
    text = _strip_testimonials(text)

    # ── Normalize whitespace ─────────────────────────────────────────────────
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text.split()) < 40:
        return ""
    return text


def generate_page_id(url: str) -> str:
    """Stable, deterministic page identifier from a URL."""
    pid = re.sub(r"^https?://", "", url).rstrip("/").lower()
    pid = re.sub(r"[^a-z0-9]", "-", pid)
    pid = re.sub(r"-+", "-", pid)
    return pid.strip("-")


def content_quality_score(text: str) -> float:
    """
    Heuristic support-content quality score in [0.0, 1.0].
    Penalises very short/long text and content with no support signals.
    """
    score = 1.0
    words = len(text.split())
    if words < 100:
        score -= 0.6
    if words > 10_000:
        score -= 0.3
    _SIGNALS = (
        "how to",
        "how do",
        "what is",
        "when",
        "where",
        "why",
        "step",
        "guide",
        "help",
        "faq",
        "support",
        "contact",
        "return",
        "refund",
        "shipping",
        "policy",
        "error",
        "issue",
        "problem",
        "fix",
        "setup",
    )
    tl = text.lower()
    if not any(s in tl for s in _SIGNALS):
        score -= 0.4
    return max(0.0, score)


# ─────────────────────────────────────────────────────────────────────────────
# clean_markdown helpers
# ─────────────────────────────────────────────────────────────────────────────


def _flatten_tables(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if "|" in lines[i] and lines[i].lstrip().startswith("|"):
            tbl: list[str] = []
            while i < len(lines) and "|" in lines[i]:
                tbl.append(lines[i])
                i += 1
            sep = next(
                (j for j, l in enumerate(tbl) if re.match(r"^\s*\|[\s\-:|]+\|\s*$", l)),
                None,
            )
            if sep is not None and sep > 0:
                headers = [h.strip() for h in tbl[0].strip("|").split("|")]
                for row in tbl[sep + 1 :]:
                    vals = [v.strip() for v in row.strip("|").split("|")]
                    pairs = [f"{h}: {v}" for h, v in zip(headers, vals) if h and v]
                    if pairs:
                        out.append(", ".join(pairs) + ".")
            # else: malformed table — strip entirely
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


_CODE_SIGNALS = frozenset(
    {
        "$",
        "npm",
        "pip",
        "curl",
        "git",
        "yarn",
        "brew",
        "sudo",
        "chmod",
        "export",
        "bash",
        "sh",
        "python",
        "node",
        "docker",
        "import",
        "require(",
        "const ",
        "def ",
        "class ",
        "ENV",
        "API_KEY",
    }
)


def _process_code_blocks(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip().startswith("```"):
            block: list[str] = [lines[i]]
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            if i < len(lines):
                block.append(lines[i])
            i += 1
            body = "\n".join(block)
            if len(block) >= 3 or any(sig in body for sig in _CODE_SIGNALS):
                out.extend(block)
            # else: strip — short block with no recognisable signal
        else:
            out.append(lines[i])
            i += 1
    return "\n".join(out)


_URL_RE = re.compile(r"https?://|www\.")


def _strip_nav_blocks(text: str) -> str:
    """Drop paragraph blocks where > 60% of lines are bare URLs or under 4 words.
    Heading lines (starting with #) are always exempt — they are short by design.
    """
    kept: list[str] = []
    for block in text.split("\n\n"):
        lines = [l for l in block.split("\n") if l.strip()]
        if not lines:
            kept.append(block)
            continue
        nav_count = sum(
            1
            for l in lines
            if not l.strip().startswith("#")  # headings are never nav noise
            and (_URL_RE.search(l) or len(l.strip().split()) < 4)
        )
        if nav_count / len(lines) <= 0.6:
            kept.append(block)
    return "\n\n".join(kept)


_TESTIMONIAL_HDG = re.compile(
    r"^#{1,4}\s+(testimonials?|reviews?|what\s+(people|users|customers)\s+say)",
    re.IGNORECASE,
)
_ATTRIBUTION_RE = re.compile(r'^["“].*["”]\s*[-–—]\s*\w')
_RATING_RE = re.compile(r"[⭐★]|\d/5\s*stars?", re.IGNORECASE)
_USERNAME_RE = re.compile(r"@\w+")


def _strip_testimonials(text: str) -> str:
    lines = text.split("\n")
    out: list[str] = []
    skip_level: int | None = None

    for line in lines:
        s = line.strip()
        hm = re.match(r"^(#{1,4})\s", s)
        if hm:
            level = len(hm.group(1))
            if _TESTIMONIAL_HDG.match(s):
                skip_level = level
                continue
            if skip_level is not None and level <= skip_level:
                skip_level = None
        if skip_level is not None:
            continue
        if _ATTRIBUTION_RE.match(s):
            continue
        if _RATING_RE.search(s):
            continue
        if _USERNAME_RE.search(s) and len(s.split()) < 10:
            continue
        out.append(line)

    return "\n".join(out)


# ─────────────────────────────────────────────────────────────────────────────
# Section extraction
# ─────────────────────────────────────────────────────────────────────────────


def _extract_sections(text: str) -> list[dict]:
    """
    Split cleaned text on H2 and H3 boundaries.
    H1 is extracted as page_title and stored at heading_path[0] for all sections.
    H4+ are left in section content for _process_section to handle if needed.
    Returns list of {heading_path: list[str], content: str}.
    """
    lines = text.split("\n")
    sections: list[dict] = []
    page_title = ""
    heading_path: list[str] = []
    buf: list[str] = []

    def _flush():
        content = "\n".join(buf).strip()
        if content:
            sections.append({"heading_path": list(heading_path), "content": content})
        buf.clear()

    for line in lines:
        s = line.strip()

        # H1 — page metadata, never a section boundary
        m1 = re.match(r"^#(?!#)\s+(.+)$", s)
        if m1:
            page_title = m1.group(1).strip()
            continue

        # H2 — primary boundary
        m2 = re.match(r"^##(?!#)\s+(.+)$", s)
        if m2:
            _flush()
            h2 = m2.group(1).strip()
            heading_path = ([f"H1: {page_title}"] if page_title else []) + [f"H2: {h2}"]
            continue

        # H3 — secondary boundary within H2
        m3 = re.match(r"^###(?!#)\s+(.+)$", s)
        if m3:
            _flush()
            h3 = m3.group(1).strip()
            base = [
                p
                for p in heading_path
                if not p.startswith("H3:") and not p.startswith("H4:")
            ]
            heading_path = base + [f"H3: {h3}"]
            continue

        buf.append(line)

    _flush()
    return sections


# ─────────────────────────────────────────────────────────────────────────────
# Chunking cascade
# ─────────────────────────────────────────────────────────────────────────────


def _process_section(sec: dict, max_words: int, min_words: int) -> list[dict]:
    """
    Level 1 → 2 → 3 cascade for a single section.
    Level 1: section fits in max_words → single heading chunk.
    Level 2: split on H4 boundaries (if present) then paragraph.
    Level 3: sentence split as last resort.
    """
    content = sec["content"]
    path = sec["heading_path"]

    if not content.strip():
        return []

    if len(content.split()) <= max_words:
        return [_make_chunk(content, path, "heading")]

    # Try H4 sub-splits before falling to paragraphs
    h4_subs = _split_on_h4(content, path)
    if len(h4_subs) > 1:
        out: list[dict] = []
        for sub in h4_subs:
            if len(sub["content"].split()) <= max_words:
                out.append(_make_chunk(sub["content"], sub["heading_path"], "heading"))
            else:
                out.extend(_para_split(sub["content"], sub["heading_path"], max_words))
        return out

    return _para_split(content, path, max_words)


def _split_on_h4(content: str, base_path: list) -> list[dict]:
    """Extract H4+ sub-sections from content."""
    lines = content.split("\n")
    subs: list[dict] = []
    cur_path = list(base_path)
    cur_buf: list[str] = []

    for line in lines:
        m4 = re.match(r"^#{4,}\s+(.+)$", line.strip())
        if m4:
            body = "\n".join(cur_buf).strip()
            if body:
                subs.append({"heading_path": cur_path, "content": body})
            cur_buf = []
            h4 = m4.group(1).strip()
            cur_path = list(base_path) + [f"H4: {h4}"]
        else:
            cur_buf.append(line)

    body = "\n".join(cur_buf).strip()
    if body:
        subs.append({"heading_path": cur_path, "content": body})

    return [s for s in subs if s["content"]]


def _para_split(content: str, path: list, max_words: int) -> list[dict]:
    """
    Level 2: split on paragraph (double-newline) boundaries.
    List blocks are treated as atomic — never split mid-list.
    Overflows to sentence split if a single paragraph exceeds max_words.
    """
    paragraphs = [p for p in re.split(r"\n\n+", content) if p.strip()]
    out: list[dict] = []
    buf: list[str] = []
    buf_words = 0

    for para in paragraphs:
        pw = len(para.split())

        if pw > max_words:
            # Flush buffer first
            if buf:
                out.append(_make_chunk("\n\n".join(buf), path, "paragraph"))
                buf, buf_words = [], 0
            # Sentence split (list blocks stay atomic)
            out.extend(_sentence_split(para, path, max_words))

        elif buf_words + pw > max_words:
            out.append(_make_chunk("\n\n".join(buf), path, "paragraph"))
            buf, buf_words = [para], pw

        else:
            buf.append(para)
            buf_words += pw

    if buf:
        out.append(_make_chunk("\n\n".join(buf), path, "paragraph"))

    return out


def _sentence_split(text: str, path: list, max_words: int) -> list[dict]:
    """
    Level 3: split on sentence-ending punctuation.
    List blocks are kept atomic regardless of size.
    """
    lines = text.split("\n")
    if _is_list_block(lines):
        return [_make_chunk(text, path, "overflow")]

    sentences = re.split(r"(?<=[.!?])\s+", text)
    out: list[dict] = []
    buf: list[str] = []
    buf_words = 0

    for sent in sentences:
        sw = len(sent.split())
        if buf_words + sw > max_words and buf:
            out.append(_make_chunk(" ".join(buf), path, "overflow"))
            buf, buf_words = [sent], sw
        else:
            buf.append(sent)
            buf_words += sw

    if buf:
        out.append(_make_chunk(" ".join(buf), path, "overflow"))

    return out


def _is_list_block(lines: list[str]) -> bool:
    if not lines:
        return False
    hits = sum(1 for l in lines if re.match(r"^\s*(\d+\.|[-*+])\s", l))
    return hits / len(lines) > 0.5


# ─────────────────────────────────────────────────────────────────────────────
# Post-split: merge, overlap, helpers
# ─────────────────────────────────────────────────────────────────────────────


def _merge_small_chunks(chunks: list[dict], min_words: int) -> list[dict]:
    """
    Merge consecutive pairs where both are below min_words and share the same H2.
    Never merges across different H2 sections.
    """
    out: list[dict] = []
    i = 0
    while i < len(chunks):
        curr = chunks[i]
        if (
            i + 1 < len(chunks)
            and len(curr["text"].split()) < min_words
            and len(chunks[i + 1]["text"].split()) < min_words
            and _same_h2(curr["heading_path"], chunks[i + 1]["heading_path"])
        ):
            nxt = chunks[i + 1]
            merged = _make_chunk(
                curr["text"] + "\n\n" + nxt["text"],
                _combine_paths(curr["heading_path"], nxt["heading_path"]),
                "merged",
            )
            out.append(merged)
            i += 2
        else:
            out.append(curr)
            i += 1
    return out


def _apply_overlap(chunks: list[dict], overlap_chars: int) -> list[dict]:
    """
    Prepend the last overlap_chars of the previous chunk as context prefix.
    Snaps to a word boundary so the prefix always starts at a complete word.
    Skipped when chunks are in different H2 sections.
    """
    if overlap_chars <= 0:
        return chunks
    for i in range(1, len(chunks)):
        prev, curr = chunks[i - 1], chunks[i]
        if _h2_of(prev["heading_path"]) != _h2_of(curr["heading_path"]):
            continue
        raw_prefix = prev["text"][-overlap_chars:]
        # Snap to the first complete word (skip any partial word at the cut point)
        space = raw_prefix.find(" ")
        prefix = raw_prefix[space + 1 :] if space >= 0 else raw_prefix
        if prefix:
            chunks[i]["text"] = (prefix + " " + curr["text"]).strip()
    return chunks


def _same_h2(p1: list, p2: list) -> bool:
    return _h2_of(p1) == _h2_of(p2)


def _h2_of(path: list) -> str | None:
    return next((p for p in path if p.startswith("H2:")), None)


def _combine_paths(p1: list, p2: list) -> list:
    combined = list(p1)
    for p in p2:
        if p not in combined:
            combined.append(p)
    return combined


def _make_chunk(text: str, heading_path: list, strategy: str) -> dict:
    return {
        "text": text.strip(),
        "heading_path": list(heading_path),
        "strategy": strategy,
        "chunk_index": 0,  # set in final pass
        "total_chunks": 0,  # set in final pass
        "word_count": 0,  # set in final pass
    }
