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
NUM_PREDICT = int(os.getenv("NUM_PREDICT", "700"))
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


def chunk_page(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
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
            batch = texts[offset:offset + EMBED_BATCH_SIZE]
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
                raise RuntimeError("Ollama returned an unexpected number of embeddings.")
            all_vectors.extend(vectors)
    return all_vectors


def extract_pdf(path: Path) -> tuple[list[dict], int]:
    pages = []
    with fitz.open(path) as pdf:
        if pdf.is_encrypted:
            raise ValueError("Password-protected PDFs are not supported.")
        total_pages = len(pdf)
        for page_no, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_no, "text": text})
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
                item.get("name", "")
                for item in response.json().get("models", [])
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
        raise HTTPException(status_code=400, detail="The file does not have a valid PDF signature.")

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
                chunks.append({
                    "id": f"{document_id}_p{page['page']}_c{index}",
                    "text": text,
                    "page": page["page"],
                    "chunk_index": index,
                })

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
        sources.append({
            "chunk_id": ids[idx],
            "filename": meta.get("filename", "Unknown document"),
            "document_id": meta.get("document_id", ""),
            "page": meta.get("page"),
            "chunk_index": meta.get("chunk_index"),
            "text": text,
            "distance": distances[idx] if idx < len(distances) else None,
        })
    return sources




async def search_web(query: str) -> list[dict]:
    """Free, keyless metasearch via DDGS. Public search engines may rate-limit requests."""
    def run_search():
        with DDGS() as ddgs:
            return list(ddgs.text(query, max_results=WEB_SEARCH_RESULTS))

    try:
        raw_results = await asyncio.to_thread(run_search)
    except Exception as exc:
        raise RuntimeError(f"Free web search failed: {exc}") from exc

    # Keep only ordinary HTTP(S) links and avoid duplicate URLs.
    results = []
    seen = set()
    for item in raw_results:
        url = (item.get("href") or item.get("url") or "").strip()
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower()
        if parsed.scheme not in {"http", "https"} or not parsed.netloc or url in seen:
            continue
        if host in {"localhost", "localhost.localdomain"} or host.endswith(".local"):
            continue
        try:
            address = ipaddress.ip_address(host)
            if not address.is_global:
                continue
        except ValueError:
            pass
        seen.add(url)
        results.append({
            "title": (item.get("title") or "Untitled result")[:300],
            "url": url,
            "snippet": (item.get("body") or item.get("snippet") or "")[:1200],
        })
    return results


async def fetch_web_pages(results: list[dict]) -> list[dict]:
    """Fetch result pages with bounded concurrency and extract readable text."""
    headers = {
        "User-Agent": "ResearchX/1.0 (local research assistant; page retrieval)"
    }
    limits = httpx.Limits(max_connections=6, max_keepalive_connections=3)
    timeout = httpx.Timeout(12.0, connect=5.0)

    async def fetch_one(client: httpx.AsyncClient, result: dict):
        try:
            response = await client.get(result["url"], follow_redirects=True)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if "text/html" not in content_type and "text/plain" not in content_type:
                return {**result, "content": result["snippet"], "retrieved": False}
            soup = BeautifulSoup(response.text, "html.parser")
            for node in soup(["script", "style", "nav", "footer", "header", "noscript", "svg"]):
                node.decompose()
            main = soup.find("main") or soup.find("article") or soup.body or soup
            text = re.sub(r"\s+", " ", main.get_text(" ", strip=True))
            text = text[:WEB_PAGE_CHAR_LIMIT]
            return {
                **result,
                "title": (soup.title.get_text(" ", strip=True) if soup.title else result["title"])[:300],
                "content": text if len(text) > 200 else result["snippet"],
                "retrieved": len(text) > 200,
            }
        except Exception:
            return {**result, "content": result["snippet"], "retrieved": False}

    async with httpx.AsyncClient(
        headers=headers, timeout=timeout, limits=limits
    ) as client:
        return await asyncio.gather(*(fetch_one(client, item) for item in results))


async def retrieve_web_evidence(query: str, top_k: int) -> list[dict]:
    results = await search_web(query)
    if not results:
        return []
    pages = await fetch_web_pages(results)
    usable = [page for page in pages if page.get("content")]
    if not usable:
        return []

    # Embed page extracts locally and rank semantically against the user's question.
    page_texts = [page["content"][:WEB_PAGE_CHAR_LIMIT] for page in usable]
    vectors = await ollama_embed(page_texts + [query])
    query_vector = vectors[-1]
    page_vectors = vectors[:-1]

    # Cosine distance, implemented locally to avoid an extra database round-trip.
    import math
    def cosine_distance(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return 1.0 - (dot / (na * nb)) if na and nb else 1.0

    ranked = []
    for page, vector in zip(usable, page_vectors):
        ranked.append((cosine_distance(query_vector, vector), page))
    ranked.sort(key=lambda pair: pair[0])

    evidence = []
    for distance, page in ranked[:top_k]:
        evidence.append({
            "filename": page["title"],
            "page": None,
            "chunk_index": None,
            "text": page["content"],
            "distance": distance,
            "url": page["url"],
            "retrieved": page["retrieved"],
        })
    return evidence


@app.post("/api/research/stream")
async def research_stream(request: ResearchRequest):
    query = request.query.strip()
    scope = request.scope
    if scope in {"library", "both"} and collection.count() == 0 and scope == "library":
        raise HTTPException(status_code=400, detail="Upload and index at least one PDF first.")

    async def event_stream() -> AsyncIterator[str]:
        def event(payload: dict) -> str:
            return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

        try:
            sources = []
            if scope in {"library", "both"} and collection.count() > 0:
                library_sources = await retrieve_sources(query, request.top_k or TOP_K)
                for item in library_sources:
                    item["source_type"] = "PDF"
                sources.extend(library_sources)

            if scope in {"web", "both"}:
                web_sources = await retrieve_web_evidence(query, request.top_k or TOP_K)
                for item in web_sources:
                    item["source_type"] = "WEB"
                sources.extend(web_sources)

            if not sources:
                yield event({
                    "type": "error",
                    "message": "No evidence was retrieved. Check your indexed PDFs or try web search again.",
                })
                return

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
                public_sources.append({
                    "type": source.get("source_type", "PDF"),
                    "filename": source["filename"],
                    "page": source.get("page"),
                    "chunk_index": source.get("chunk_index"),
                    "distance": source.get("distance"),
                    "url": source.get("url"),
                    "retrieved": source.get("retrieved"),
                })

            context = "\n\n---\n\n".join(context_parts)
            yield event({"type": "sources", "sources": public_sources})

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
            async with httpx.AsyncClient(timeout=timeout) as client:
                async with client.stream("POST", f"{OLLAMA_URL}/api/chat", json=payload) as response:
                    if response.is_error:
                        body = (await response.aread()).decode("utf-8", errors="replace")
                        yield event({
                            "type": "error",
                            "message": f"Ollama chat request failed ({response.status_code}): {body[:400]}",
                        })
                        return
                    async for line in response.aiter_lines():
                        if not line:
                            continue
                        try:
                            item = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        token = item.get("message", {}).get("content", "")
                        if token:
                            yield event({"type": "token", "content": token})
                        if item.get("done"):
                            yield event({"type": "done"})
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
