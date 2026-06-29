"""
QIndex-RAG (API version)
Embedding: OpenAI text-embedding-3-small
LLM: Anthropic Claude Haiku

Ingest generates semantic questions per chunk, embeds the questions (not
the chunk text), and stores the chunk as payload. At query time the user's
question is embedded with the same model and matched against the stored
question vectors — question-to-question similarity, not question-to-chunk.
"""

import asyncio
import uuid
import json
import re
import os
from openai import OpenAI
import anthropic
from urllib.parse import urlparse, urljoin
from bs4 import BeautifulSoup
from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance, VectorParams, PointStruct,
    Filter, FieldCondition, MatchValue, MatchText, FilterSelector,
)
from chunker.context_chunker import chunk_text

# ── Crawl4AI config ───────────────────────────────────────────────────────────
run_conf = CrawlerRunConfig(
    markdown_generator=DefaultMarkdownGenerator(
        content_filter=PruningContentFilter(
            threshold=0.45,
            threshold_type="fixed",
            min_word_threshold=10,
        )
    )
)

# ── Constants ─────────────────────────────────────────────────────────────────
COLLECTION_NAME      = "qindex_docs_v1"
EMBED_MODEL          = "text-embedding-3-small"
LLM_MODEL            = "claude-haiku-4-5-20251001"
EMBED_DIM            = 1536
CHUNK_SIZE           = 500
CHUNK_OVERLAP        = 100
TOP_K                = 3
CONFIDENCE_THRESHOLD = 0.60

# ── Clients ───────────────────────────────────────────────────────────────────
qdrant           = QdrantClient(host="localhost", port=6333)
openai_client    = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

# ── URL block list ────────────────────────────────────────────────────────────
_BLOCKED_PATTERNS = [
    "/assets/", "/static/", "/cdn/", "/images/", "/fonts/", "/media/",
    "/admin", "/login", "/logout", "/checkout", "/cart", "/sitemap",
    ".pdf", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".css", ".js",
    ".xml", ".ico", ".woff", "?sort=", "?filter=", "?page=", "?utm_",
]

# ── Collection ────────────────────────────────────────────────────────────────
def ensure_collection():
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION_NAME not in existing:
        qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBED_DIM, distance=Distance.COSINE),
        )
        print(f"Created collection: {COLLECTION_NAME}")

# ── URL helpers ───────────────────────────────────────────────────────────────
def url_to_page_id(url: str) -> str:
    pid = re.sub(r"^https?://", "", url).rstrip("/").lower()
    pid = re.sub(r"[^a-z0-9]", "-", pid)
    pid = re.sub(r"-+", "-", pid)
    return pid.strip("-")

def _is_blocked(url: str) -> bool:
    return any(p in url for p in _BLOCKED_PATTERNS)

# ── Multi-page crawler ────────────────────────────────────────────────────────
async def crawl_site(base_url: str, max_pages: int = 50) -> list[dict]:
    parsed_base = urlparse(base_url)
    root_domain  = parsed_base.netloc
    visited: set[str]  = set()
    queue: list[str]   = [base_url.rstrip("/")]
    pages: list[dict]  = []

    browser_conf = BrowserConfig(headless=True)

    async with AsyncWebCrawler(config=browser_conf) as crawler:
        while queue and len(pages) < max_pages:
            url = queue.pop(0)
            if url in visited:
                continue
            visited.add(url)
            if _is_blocked(url):
                continue

            try:
                result = await crawler.arun(url, config=run_conf)

                raw_markdown = ""
                fit_markdown = ""

                if result.markdown:
                    if hasattr(result.markdown, "fit_markdown"):
                        fit_markdown = result.markdown.fit_markdown or ""
                        raw_markdown = result.markdown.raw_markdown or ""
                    else:
                        raw_markdown = str(result.markdown)

                # Prefer raw_markdown — preserves code blocks and install commands.
                # Fall back to fit_markdown only for nav-heavy pages (raw > 4x fit words).
                fit_words = len(fit_markdown.split()) if fit_markdown else 0
                raw_words = len(raw_markdown.split()) if raw_markdown else 0
                nav_heavy = fit_words >= 40 and raw_words > fit_words * 4
                markdown  = fit_markdown if nav_heavy else (raw_markdown if raw_markdown else fit_markdown)
                html      = result.html or ""

                pages.append({"url": url, "markdown": markdown})
                ratio_str = f"{raw_words/fit_words:.1f}x" if fit_words else "n/a"
                print(f"  [{len(pages)}/{max_pages}] {url} — {len(markdown)} chars")
                print(
                    f"  fit: {fit_words}w, raw: {raw_words}w, ratio: {ratio_str}, "
                    f"using: {'fit (nav-heavy)' if nav_heavy else 'raw'}"
                )

                soup = BeautifulSoup(html, "html.parser")
                for tag in soup.find_all("a", href=True):
                    href = tag["href"].strip()
                    if not href or href.startswith("mailto:") or href.startswith("tel:"):
                        continue
                    full_url = urljoin(url, href).split("#")[0].rstrip("/")
                    if not full_url:
                        continue
                    if urlparse(full_url).netloc != root_domain:
                        continue
                    if _is_blocked(full_url):
                        continue
                    if full_url not in visited and full_url not in queue:
                        queue.append(full_url)

            except Exception as e:
                print(f"  Error crawling {url}: {e}")
                continue

    return pages

# ── Qdrant deduplication ──────────────────────────────────────────────────────
def delete_page_vectors(page_id: str):
    try:
        existing, _ = qdrant.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=Filter(
                must=[FieldCondition(key="page_id", match=MatchValue(value=page_id))]
            ),
            limit=1,
            with_payload=False,
            with_vectors=False,
        )
        if existing:
            qdrant.delete(
                collection_name=COLLECTION_NAME,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[FieldCondition(key="page_id", match=MatchValue(value=page_id))]
                    )
                ),
            )
            print(f"  Cleared existing vectors for {page_id}")
    except Exception as e:
        print(f"  Warning: could not clear existing vectors for {page_id}: {e}")

# ── Grounding check ───────────────────────────────────────────────────────────
def _is_grounded(question: str, chunk: str) -> bool:
    """Question must share ≥2 meaningful words with its chunk."""
    chunk_words    = {w.lower().strip(".,;:\"'`") for w in chunk.split() if len(w) > 4}
    question_words = {w.lower().strip("?,.:\"'`") for w in question.split()}
    return len(chunk_words & question_words) >= 2

# ── Question validation ───────────────────────────────────────────────────────
def validate_questions(questions: list, chunk_text: str = "") -> list[str]:
    valid = []
    seen  = set()
    for q in questions:
        if not isinstance(q, str):
            continue
        q = q.strip()
        if len(q.split()) < 4:
            continue
        if not q.endswith("?"):
            q += "?"
        normalized = q.lower().strip("?").strip()
        if normalized in seen:
            continue
        if chunk_text and not _is_grounded(q, chunk_text):
            continue
        seen.add(normalized)
        valid.append(q)
    return valid[:5]

# ── Question generation ───────────────────────────────────────────────────────
def generate_questions(
    chunk_text: str,
    source_url: str,
    heading_path: list[str] | None = None,
    strategy: str = "heading",
) -> list[str]:
    if len(chunk_text.split()) < 60:
        return []

    max_q = 2 if strategy == "overflow" else 5

    breadcrumb   = " > ".join(heading_path) if heading_path else ""
    context_line = f"Page: {breadcrumb}" if breadcrumb else f"Source: {source_url}"

    prompt = f"""You are indexing content for a support knowledge base.

{context_line}

Content:
{chunk_text[:1200]}

Generate {max_q} questions that meet ALL of these rules:
1. Each question must be answerable using ONLY the content above — no outside knowledge
2. Each question must contain at least one specific term or phrase from the content above
3. Vary the phrasing across: "how do I", "what is", "how does", "where can I", "which", "what are"
4. Include the main topic from the page context naturally in the questions where relevant

Return ONLY a valid JSON array of strings. No explanation. No markdown.
Example format: ["<question using a term from the content>?", "<question using a different term from the content>?"]"""

    response = anthropic_client.messages.create(
        model=LLM_MODEL,
        max_tokens=512,
        temperature=0.3,
        messages=[{"role": "user", "content": prompt}],
    )

    raw = response.content[0].text.strip()
    raw = re.sub(r"```json\n?", "", raw)
    raw = re.sub(r"```\n?",      "", raw)
    raw = raw.strip()

    try:
        questions = json.loads(raw)
        if isinstance(questions, list):
            return validate_questions(questions, chunk_text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\[.*?\]", raw, re.DOTALL)
    if match:
        try:
            questions = json.loads(match.group())
            if isinstance(questions, list):
                return validate_questions(questions, chunk_text)
        except json.JSONDecodeError:
            pass

    lines = [
        line.strip().strip('"').strip("'")
        for line in raw.split("\n")
        if "?" in line and len(line.split()) >= 4
    ]
    return validate_questions(lines[:max_q], chunk_text)

# ── Embed ─────────────────────────────────────────────────────────────────────
def embed(text: str) -> list[float]:
    response = openai_client.embeddings.create(model=EMBED_MODEL, input=[text])
    return response.data[0].embedding

# ── Ingest site ───────────────────────────────────────────────────────────────
async def ingest_site(base_url: str, max_pages: int = 50):
    ensure_collection()
    print(f"\nCrawling {base_url} (max {max_pages} pages)...\n")

    pages = await crawl_site(base_url, max_pages)
    print(f"\nCrawled {len(pages)} pages. Starting ingestion...\n")

    total_chunks    = 0
    total_questions = 0
    skipped_pages   = 0

    for page_num, page in enumerate(pages, 1):
        url         = page["url"]
        markdown    = page["markdown"]
        page_id     = url_to_page_id(url)
        domain_path = url.replace("https://", "").replace("http://", "").rstrip("/")

        chunks = chunk_text(
            markdown,
            chunk_size=CHUNK_SIZE,
            overlap=CHUNK_OVERLAP,
            source_url=url,
        )

        if not chunks:
            print(f"Page {page_num}/{len(pages)}: {domain_path} — skipped (too short after cleaning)")
            skipped_pages += 1
            continue

        delete_page_vectors(page_id)

        page_questions = 0
        points: list[PointStruct] = []

        for chunk in chunks:
            questions = generate_questions(
                chunk["text"],
                url,
                heading_path=chunk.get("heading_path", []),
                strategy=chunk.get("strategy", "heading"),
            )

            if not questions:
                print(f"  Chunk skipped — no valid questions generated")
                continue

            for question in questions:
                vector = embed(question)
                points.append(PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vector,
                    payload={
                        "question":     question,
                        "chunk_text":   chunk["text"],
                        "source_url":   url,
                        "chunk_index":  chunk["chunk_index"],
                        "page_id":      page_id,
                        "strategy":     chunk.get("strategy", "heading"),
                        "heading_path": chunk.get("heading_path", []),
                    },
                ))
            page_questions += len(questions)

        if points:
            try:
                qdrant.upsert(collection_name=COLLECTION_NAME, points=points)
            except Exception as e:
                print(f"  Qdrant upsert failed for {url}: {e}")
                continue

        total_chunks    += len(chunks)
        total_questions += page_questions
        print(
            f"Page {page_num}/{len(pages)}: {domain_path} — "
            f"{len(chunks)} chunks, {page_questions} questions stored"
        )

    crawled = len(pages) - skipped_pages
    print(f"\nDone. Pages: {crawled} crawled, {skipped_pages} skipped (too short).")
    print(f"Chunks: {total_chunks}. Questions: {total_questions}. Vectors stored: {total_questions}.")

# ── Retrieve ──────────────────────────────────────────────────────────────────
def retrieve(query: str, top_k: int = TOP_K, site: str | None = None) -> list[dict]:
    query_vector = embed(query)

    query_filter = (
        Filter(must=[FieldCondition(key="source_url", match=MatchText(text=site))])
        if site else None
    )

    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
    )

    return [
        {
            "text":             r.payload["chunk_text"],
            "matched_question": r.payload["question"],
            "source":           r.payload["source_url"],
            "score":            round(r.score, 4),
        }
        for r in results.points
    ]

# ── Generate ──────────────────────────────────────────────────────────────────
def generate(query: str, chunks: list[dict]) -> str:
    context_blocks = []
    for c in chunks:
        source_line = f"[Source: {c['source']}]" if c.get("source") else ""
        context_blocks.append(f"{source_line}\n{c['text']}".strip())

    context = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a helpful support assistant. Answer the question using ONLY the context below.

Rules:
- Use only information explicitly present in the context
- Reproduce commands, package names, URLs, and code exactly as written — do not modify them
- If the answer is not in the context, say "I don't have enough information about that"
- Keep the answer concise and direct

Context:
{context}

Question: {query}
Answer:"""

    response = anthropic_client.messages.create(
        model=LLM_MODEL,
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text

# ── Ask ───────────────────────────────────────────────────────────────────────
def ask(query: str, site: str | None = None) -> str:
    chunks = retrieve(query, site=site)

    print(f"\nRetrieved {len(chunks)} chunks" + (f" from {site}" if site else "") + ":")
    for i, c in enumerate(chunks):
        flag = "" if c["score"] >= CONFIDENCE_THRESHOLD else " [below threshold — excluded]"
        print(f"  [{i+1}] score={c['score']}{flag}")
        print(f"       matched: {c['matched_question']}")
        print(f"       source:  {c['source']}")

    confident_chunks = [c for c in chunks if c["score"] >= CONFIDENCE_THRESHOLD]

    if not confident_chunks:
        return "I don't have enough information about that."

    return generate(query, confident_chunks)

# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage:")
        print("  python qindex_rag.py ingest <base_url> [max_pages]")
        print("  python qindex_rag.py ask '<question>' [--site <domain>]")
        print()
        print("Examples:")
        print("  python qindex_rag.py ingest https://docs.example.com 30")
        print("  python qindex_rag.py ask 'how do I install the package'")
        print("  python qindex_rag.py ask 'how do I install the package' --site docs.example.com")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest" and len(sys.argv) >= 3:
        base_url  = sys.argv[2]
        max_pages = int(sys.argv[3]) if len(sys.argv) == 4 else 50
        asyncio.run(ingest_site(base_url, max_pages))

    elif command == "ask" and len(sys.argv) >= 3:
        query = sys.argv[2]
        site  = sys.argv[sys.argv.index("--site") + 1] if "--site" in sys.argv else None
        answer = ask(query, site=site)
        print(f"\nAnswer:\n{answer}")

    else:
        print("Unknown command. Use: ingest <base_url> [max_pages] | ask '<question>' [--site <domain>]")
