import asyncio
import json
import os
import re
import ipaddress
import uuid
from urllib.parse import urlparse
from pathlib import Path
from typing import AsyncIterator

import chromadb
import fitz
import httpx
from bs4 import BeautifulSoup
from ddgs import DDGS
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DB_DIR = BASE_DIR / "chroma_db"
METADATA_FILE = BASE_DIR / "documents.json"
UPLOAD_DIR.mkdir(exist_ok=True)
DB_DIR.mkdir(exist_ok=True)

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen3.5:4b")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
NUM_CTX = int(os.getenv("NUM_CTX", "4096"))
NUM_PREDICT = int(os.getenv("NUM_PREDICT", "4096"))
TOP_K = int(os.getenv("TOP_K", "5"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "20")) * 1024 * 1024
EMBED_BATCH_SIZE = int(os.getenv("EMBED_BATCH_SIZE", "24"))
WEB_SEARCH_RESULTS = int(os.getenv("WEB_SEARCH_RESULTS", "5"))
WEB_PAGE_CHAR_LIMIT = int(os.getenv("WEB_PAGE_CHAR_LIMIT", "7000"))
MAX_CONTEXT_CHARS = int(os.getenv("MAX_CONTEXT_CHARS", "14000"))

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150

app = FastAPI(title="Research X API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5500",
        "http://localhost:5500",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

chroma = chromadb.PersistentClient(path=str(DB_DIR))
collection = chroma.get_or_create_collection(
    name="research_x_documents",
    metadata={"hnsw:space": "cosine"},
)

metadata_lock = asyncio.Lock()


class ResearchRequest(BaseModel):
    query: str = Field(min_length=3, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=10)
    scope: str = Field(default="library", pattern="^(library|web|both)$")


def load_documents() -> dict:
    if not METADATA_FILE.exists():
        return {}
    try:
        data = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_documents(data: dict) -> None:
    temp_path = METADATA_FILE.with_suffix(".tmp")
    temp_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    temp_path.replace(METADATA_FILE)


def chunk_page(
    text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size // 2:
                end = boundary
        part = text[start:end].strip()
        if part:
            chunks.append(part)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


async def ollama_embed(texts: list[str]) -> list[list[float]]:
    if not texts:
        return []
    all_vectors = []
    timeout = httpx.Timeout(180.0, connect=10.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for offset in range(0, len(texts), EMBED_BATCH_SIZE):
            batch = texts[offset : offset + EMBED_BATCH_SIZE]
            response = await client.post(
                f"{OLLAMA_URL}/api/embed",
                json={
                    "model": EMBEDDING_MODEL,
                    "input": batch,
                    "keep_alive": KEEP_ALIVE,
                },
            )
            if response.is_error:
                raise RuntimeError(
                    f"Ollama embedding request failed ({response.status_code}): "
                    f"{response.text[:500]}"
                )
            vectors = response.json().get("embeddings", [])
            if len(vectors) != len(batch):
                raise RuntimeError(
                    "Ollama returned an unexpected number of embeddings."
                )
            all_vectors.extend(vectors)
    return all_vectors


def extract_pdf(path: Path) -> tuple[list[dict], int]:
    pages = []

    with fitz.open(path) as pdf:
        if pdf.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")

        total_pages = len(pdf)

        print(f"\n[PDF DEBUG] File: {path.name}")
        print(f"[PDF DEBUG] Total PDF pages: {total_pages}")

        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            print(f"[PDF DEBUG] Page {page_no}: " f"{len(text)} extracted characters")

            if text:
                pages.append({"page": page_no, "text": text})

    print(f"[PDF DEBUG] Pages with text: {len(pages)}")

    return pages, total_pages


@app.get("/")
async def root():
    return {"name": "Research X", "status": "running", "docs": "/docs"}


@app.get("/api/health")
async def health():
    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.get(f"{OLLAMA_URL}/api/tags")
            response.raise_for_status()
            models = [
                item.get("name", "") for item in response.json().get("models", [])
            ]
        return {
            "status": "ok",
            "ollama": "connected",
            "chat_model": OLLAMA_MODEL,
            "embedding_model": EMBEDDING_MODEL,
            "chat_model_available": any(
                name == OLLAMA_MODEL or name.startswith(OLLAMA_MODEL + ":")
                for name in models
            ),
            "embedding_model_available": any(
                name == EMBEDDING_MODEL or name.startswith(EMBEDDING_MODEL + ":")
                for name in models
            ),
            "indexed_chunks": collection.count(),
        }
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Ollama is unavailable: {exc}")


@app.get("/api/documents")
async def list_documents():
    docs = load_documents()
    return {
        "documents": sorted(
            docs.values(),
            key=lambda item: item.get("uploaded_at", ""),
            reverse=True,
        ),
        "total": len(docs),
    }


@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...)):
    original_name = Path(file.filename or "document.pdf").name
    if Path(original_name).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    await file.close()

    if not content:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )
    if not content.startswith(b"%PDF-"):
        raise HTTPException(
            status_code=400, detail="The file does not have a valid PDF signature."
        )

    document_id = str(uuid.uuid4())
    stored_path = UPLOAD_DIR / f"{document_id}.pdf"
    stored_path.write_bytes(content)

    try:
        pages, total_pages = extract_pdf(stored_path)
        if not pages:
            raise HTTPException(
                status_code=422,
                detail="No selectable text was found. This may be a scanned PDF; OCR is not included yet.",
            )

        chunks = []
        for page in pages:
            for index, text in enumerate(chunk_page(page["text"]), start=1):
                chunks.append(
                    {
                        "id": f"{document_id}_p{page['page']}_c{index}",
                        "text": text,
                        "page": page["page"],
                        "chunk_index": index,
                    }
                )

        vectors = await ollama_embed([item["text"] for item in chunks])
        collection.upsert(
            ids=[item["id"] for item in chunks],
            embeddings=vectors,
            documents=[item["text"] for item in chunks],
            metadatas=[
                {
                    "document_id": document_id,
                    "filename": original_name,
                    "page": item["page"],
                    "chunk_index": item["chunk_index"],
                }
                for item in chunks
            ],
        )

        from datetime import datetime, timezone

        record = {
            "document_id": document_id,
            "filename": original_name,
            "file_size": len(content),
            "total_pages": total_pages,
            "pages_with_text": len(pages),
            "total_chunks": len(chunks),
            "status": "indexed",
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }
        async with metadata_lock:
            docs = load_documents()
            docs[document_id] = record
            save_documents(docs)

        return {"status": "success", **record}
    except HTTPException:
        stored_path.unlink(missing_ok=True)
        raise
    except Exception as exc:
        stored_path.unlink(missing_ok=True)
        # Remove any partially inserted vectors for this document.
        try:
            collection.delete(where={"document_id": document_id})
        except Exception:
            pass
        raise HTTPException(status_code=502, detail=f"PDF indexing failed: {exc}")


@app.delete("/api/documents/{document_id}")
async def delete_document(document_id: str):
    try:
        uuid.UUID(document_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid document ID.")

    async with metadata_lock:
        docs = load_documents()
        record = docs.get(document_id)
        if not record:
            raise HTTPException(status_code=404, detail="Document not found.")
        collection.delete(where={"document_id": document_id})
        (UPLOAD_DIR / f"{document_id}.pdf").unlink(missing_ok=True)
        docs.pop(document_id, None)
        save_documents(docs)

    return {"status": "success", "deleted_document_id": document_id}


async def retrieve_sources(query: str, top_k: int) -> list[dict]:
    if collection.count() == 0:
        return []
    query_vectors = await ollama_embed([query])
    result = collection.query(
        query_embeddings=query_vectors,
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    sources = []
    ids = (result.get("ids") or [[]])[0]
    documents = (result.get("documents") or [[]])[0]
    metadatas = (result.get("metadatas") or [[]])[0]
    distances = (result.get("distances") or [[]])[0]
    for idx, text in enumerate(documents):
        meta = metadatas[idx] or {}
        sources.append(
            {
                "chunk_id": ids[idx],
                "filename": meta.get("filename", "Unknown document"),
                "document_id": meta.get("document_id", ""),
                "page": meta.get("page"),
                "chunk_index": meta.get("chunk_index"),
                "text": text,
                "distance": distances[idx] if idx < len(distances) else None,
            }
        )
    return sources


async def search_web(query: str) -> list[dict]:
    """
    Free web search using DDGS.
    Uses automatic provider selection and a regional fallback.
    """

    def run_search(region: str):
        with DDGS(timeout=15) as ddgs:
            return list(
                ddgs.text(
                    query=query,
                    region=region,
                    safesearch="moderate",
                    max_results=max(WEB_SEARCH_RESULTS, 8),
                    backend="auto",
                )
            )

    raw_results = []
    errors = []

    # First attempt: India-oriented results.
    for region in ("in-en", "wt-wt"):
        try:
            raw_results = await asyncio.to_thread(run_search, region)

            if raw_results:
                print(
                    f"[WEB SEARCH] Found {len(raw_results)} results "
                    f"using region {region}"
                )
                break

        except Exception as exc:
            errors.append(f"{region}: {exc}")
            print(f"[WEB SEARCH] {region} failed: {exc}")

    if not raw_results:
        if errors:
            raise RuntimeError(
                "Web search providers could not return results. " + " | ".join(errors)
            )

        print("[WEB SEARCH] Search returned zero results.")
        return []

    results = []
    seen = set()

    for item in raw_results:
        url = (item.get("href") or item.get("url") or "").strip()

        if not url:
            continue

        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()

        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue

        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            continue

        try:
            address = ipaddress.ip_address(host)

            if not address.is_global:
                continue

        except ValueError:
            pass

        normalized_url = url.split("#")[0]

        if normalized_url in seen:
            continue

        seen.add(normalized_url)

        results.append(
            {
                "title": (item.get("title") or "Untitled result")[:300],
                "url": normalized_url,
                "snippet": (item.get("body") or item.get("snippet") or "")[:1500],
            }
        )

        if len(results) >= WEB_SEARCH_RESULTS:
            break

    print(f"[WEB SEARCH] Returning {len(results)} usable results.")

    return results


async def fetch_web_pages(results: list[dict]) -> list[dict]:
    """
    Fetch web pages concurrently and extract readable text.
    Search snippets remain available when a website blocks access.
    """

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/130.0.0.0 Safari/537.36"
        ),
        "Accept": ("text/html,application/xhtml+xml," "text/plain;q=0.9,*/*;q=0.8"),
    }

    limits = httpx.Limits(
        max_connections=5,
        max_keepalive_connections=3,
    )

    timeout = httpx.Timeout(
        15.0,
        connect=7.0,
    )

    async def fetch_one(
        client: httpx.AsyncClient,
        result: dict,
    ):
        fallback = {
            **result,
            "content": result.get("snippet", ""),
            "retrieved": False,
        }

        try:
            response = await client.get(
                result["url"],
                follow_redirects=True,
            )

            response.raise_for_status()

            content_type = response.headers.get("content-type", "").lower()

            if "text/html" not in content_type and "text/plain" not in content_type:
                return fallback

            if "text/plain" in content_type:
                text = response.text

            else:
                soup = BeautifulSoup(
                    response.text,
                    "html.parser",
                )

                for node in soup(
                    [
                        "script",
                        "style",
                        "nav",
                        "footer",
                        "header",
                        "noscript",
                        "svg",
                        "form",
                        "iframe",
                    ]
                ):
                    node.decompose()

                main = soup.find("main") or soup.find("article") or soup.body or soup

                text = main.get_text(
                    " ",
                    strip=True,
                )

                if soup.title:
                    page_title = soup.title.get_text(
                        " ",
                        strip=True,
                    )
                else:
                    page_title = result["title"]

                result = {
                    **result,
                    "title": page_title[:300],
                }

            text = re.sub(r"\s+", " ", text).strip()

            if len(text) < 150:
                return fallback

            return {
                **result,
                "content": text[:WEB_PAGE_CHAR_LIMIT],
                "retrieved": True,
            }

        except Exception as exc:
            print(f"[WEB FETCH] Could not fetch " f"{result.get('url')}: {exc}")

            return fallback

    async with httpx.AsyncClient(
        headers=headers,
        timeout=timeout,
        limits=limits,
    ) as client:

        pages = await asyncio.gather(
            *[fetch_one(client, item) for item in results],
            return_exceptions=True,
        )

    usable_pages = []

    for index, page in enumerate(pages):
        if isinstance(page, Exception):
            print(f"[WEB FETCH] Unexpected page error: {page}")
            usable_pages.append(
                {
                    **results[index],
                    "content": results[index].get("snippet", ""),
                    "retrieved": False,
                }
            )
        else:
            usable_pages.append(page)

    print(f"[WEB FETCH] Processed {len(usable_pages)} pages.")

    return usable_pages


async def retrieve_web_evidence(
    query: str,
    top_k: int,
) -> list[dict]:
    """
    Search the web, extract pages, rank them using local embeddings,
    and return the most relevant evidence.
    """

    results = await search_web(query)

    if not results:
        return []

    pages = await fetch_web_pages(results)

    usable = [page for page in pages if page.get("content", "").strip()]

    if not usable:
        return []

    # Keep ranking inputs compact to reduce embedding latency.
    ranking_texts = [page["content"][:1800] for page in usable]

    # Generate page embeddings and the query embedding locally.
    vectors = await ollama_embed(ranking_texts + [query])

    if len(vectors) != len(usable) + 1:
        raise RuntimeError("Unexpected number of web search embeddings returned.")

    query_vector = vectors[-1]
    page_vectors = vectors[:-1]

    import math

    def cosine_distance(a, b):
        if len(a) != len(b):
            return 1.0

        dot = sum(x * y for x, y in zip(a, b))

        norm_a = math.sqrt(sum(x * x for x in a))

        norm_b = math.sqrt(sum(y * y for y in b))

        if not norm_a or not norm_b:
            return 1.0

        return 1.0 - (dot / (norm_a * norm_b))

    ranked = []

    for page, vector in zip(
        usable,
        page_vectors,
    ):
        distance = cosine_distance(
            query_vector,
            vector,
        )

        ranked.append((distance, page))

    ranked.sort(key=lambda item: item[0])

    evidence = []

    for distance, page in ranked[:top_k]:

        evidence.append(
            {
                "filename": page["title"],
                "page": None,
                "chunk_index": None,
                # Preserve the larger extract for answer generation.
                "text": page["content"][:WEB_PAGE_CHAR_LIMIT],
                "distance": distance,
                "url": page["url"],
                "retrieved": page["retrieved"],
            }
        )

    print(f"[WEB RETRIEVAL] Returning " f"{len(evidence)} ranked sources.")

    return evidence


@app.post("/api/research/stream")
async def research_stream(request: ResearchRequest):
    query = request.query.strip()
    scope = request.scope
    if scope in {"library", "both"} and collection.count() == 0 and scope == "library":
        raise HTTPException(
            status_code=400, detail="Upload and index at least one PDF first."
        )

    async def event_stream() -> AsyncIterator[str]:
        def event(payload: dict) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        try:

            sources = []
            web_error = None

            # 1. Retrieve uploaded PDF evidence.
            if scope in {"library", "both"} and collection.count() > 0:
                library_sources = await retrieve_sources(
                    query,
                    request.top_k or TOP_K,
                )

                for item in library_sources:
                    item["source_type"] = "PDF"

                sources.extend(library_sources)

            # 2. Retrieve web evidence independently.
            if scope in {"web", "both"}:
                try:
                    web_sources = await retrieve_web_evidence(
                        query,
                        request.top_k or TOP_K,
                    )

                    for item in web_sources:
                        item["source_type"] = "WEB"

                    sources.extend(web_sources)

                    if not web_sources:
                        web_error = "Web search returned no usable results."

                except Exception as exc:
                    web_error = str(exc)

                    print(f"[WEB RETRIEVAL ERROR] {web_error}")

            # 3. Do not silently continue without evidence.
            if not sources:
                message = (
                    "No research evidence was retrieved. "
                    "Try another question or check the web search connection."
                )

                if web_error:
                    message += f" Web search details: {web_error}"

                yield event(
                    {
                        "type": "error",
                        "message": message,
                    }
                )

                return

            # 4. Continue with PDF evidence if web search fails.
            # This is particularly important for hybrid mode.
            if web_error and scope == "both":
                print(
                    "[HYBRID RESEARCH] Continuing with PDF evidence. "
                    f"Web search warning: {web_error}"
                )

            context_parts = []
            public_sources = []
            used_context_chars = 0
            for index, source in enumerate(sources, start=1):
                if source.get("source_type") == "WEB":
                    label = f"[WEB SOURCE {index}: {source['filename']} | {source.get('url', '')}]"
                    evidence_text = source["text"][:2200]
                else:
                    label = f"[PDF SOURCE {index}: {source['filename']}, page {source['page']}]"
                    evidence_text = source["text"][:2200]
                remaining = MAX_CONTEXT_CHARS - used_context_chars
                if remaining <= 0:
                    break
                evidence_text = evidence_text[:remaining]
                used_context_chars += len(evidence_text)
                context_parts.append(f"{label}\n{evidence_text}")
                public_sources.append(
                    {
                        "type": source.get("source_type", "PDF"),
                        "filename": source["filename"],
                        "page": source.get("page"),
                        "chunk_index": source.get("chunk_index"),
                        "distance": source.get("distance"),
                        "url": source.get("url"),
                        "retrieved": source.get("retrieved"),
                    }
                )

            context = "\n\n---\n\n".join(context_parts)
            yield event({"type": "sources", "sources": public_sources})
            if web_error and scope == "both":
                yield event({
                    "type": "warning",
                    "message": (
                        "Web search was unavailable. "
                        "The answer will use your uploaded PDF evidence."
                    ),
                })

            system_prompt = (
                "You are Research X, a careful research assistant. "
                "Answer using ONLY the supplied retrieved evidence. "
                "Do not use pretrained knowledge to fill evidence gaps. "
                "If the evidence is insufficient, say so clearly. "
                "Never invent facts, citations, page numbers, quotations or URLs. "
                "For PDF evidence, cite as [filename.pdf, p. 4]. "
                "For web evidence, cite the exact source title and URL supplied in the context. "
                "Distinguish evidence from interpretation and note conflicting evidence. "
                "Use concise headings and bullets when useful."
            )
            user_prompt = (
                f"QUESTION:\n{query}\n\nRETRIEVED EVIDENCE:\n{context}\n\n"
                "Write an evidence-grounded answer and cite each important claim."
            )
            payload = {
                "model": OLLAMA_MODEL,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                "stream": True,
                "think": False,
                "keep_alive": KEEP_ALIVE,
                "options": {
                    "num_ctx": NUM_CTX,
                    "num_predict": NUM_PREDICT,
                    "temperature": 0.2,
                    "top_p": 0.9,
                    "repeat_penalty": 1.1,
                },
            }

            timeout = httpx.Timeout(300.0, connect=10.0)

            generated_chars = 0
            thinking_chars = 0
            ollama_done = False
            final_event = {}

            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream(
                    "POST", f"{OLLAMA_URL}/api/chat", json=payload
                ) as response:

                    if response.is_error:
                        body = (await response.aread()).decode(
                            "utf-8", errors="replace"
                        )

                        yield event(
                            {
                                "type": "error",
                                "message": (
                                    f"Ollama chat failed "
                                    f"({response.status_code}): {body[:500]}"
                                ),
                            }
                        )
                        return

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue

                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            print("[OLLAMA DEBUG] Invalid stream line:", line[:200])
                            continue

                        message = item.get("message") or {}

                        token = message.get("content") or ""
                        thinking = message.get("thinking") or ""

                        if thinking:
                            thinking_chars += len(thinking)

                        if token:
                            generated_chars += len(token)
                            yield event({"type": "token", "content": token})

                        if item.get("error"):
                            yield event(
                                {
                                    "type": "error",
                                    "message": f"Ollama error: {item['error']}",
                                }
                            )
                            return

                        if item.get("done"):
                            ollama_done = True
                            final_event = item

                            print("\n[OLLAMA DEBUG] Generation completed")
                            print("[OLLAMA DEBUG] Model:", item.get("model"))
                            print("[OLLAMA DEBUG] Answer characters:", generated_chars)
                            print("[OLLAMA DEBUG] Thinking characters:", thinking_chars)
                            print(
                                "[OLLAMA DEBUG] Done reason:", item.get("done_reason")
                            )
                            print(
                                "[OLLAMA DEBUG] Evaluation count:",
                                item.get("eval_count"),
                            )
                            print(
                                "[OLLAMA DEBUG] Prompt evaluation count:",
                                item.get("prompt_eval_count"),
                            )

                            break

            if not ollama_done:
                yield event(
                    {
                        "type": "error",
                        "message": (
                            "Ollama stream ended without a completion signal. "
                            "Check the backend terminal."
                        ),
                    }
                )
                return

            if generated_chars == 0:
                done_reason = final_event.get("done_reason", "unknown")

                print(
                    "[OLLAMA DEBUG] Empty answer diagnosis:",
                    {
                        "thinking_chars": thinking_chars,
                        "done_reason": done_reason,
                        "eval_count": final_event.get("eval_count"),
                        "prompt_eval_count": final_event.get("prompt_eval_count"),
                    },
                )

                yield event(
                    {
                        "type": "error",
                        "message": (
                            "Ollama completed without producing final answer "
                            f"text. Done reason: {done_reason}. "
                            f"Thinking characters: {thinking_chars}. "
                            "Check the backend terminal."
                        ),
                    }
                )
                return

            yield event({"type": "done"})

        except Exception as exc:
            yield event({"type": "error", "message": str(exc)})

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
