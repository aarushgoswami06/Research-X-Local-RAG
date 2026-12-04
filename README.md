# Research X — Local PDF Research Assistant

A local-first research workspace combining PDF RAG and free web research. Local inference uses Ollama; no paid APIs or API keys are required.

## Features
- Three research modes: PDF library, free web search, or both together
- Web page extraction and local semantic ranking before answer generation
- Upload and index multiple text-based PDFs
- PDF extraction with page tracking
- Overlapping text chunks
- Local embeddings through Ollama (`nomic-embed-text`)
- Persistent ChromaDB vector storage
- Semantic retrieval across indexed papers
- Grounded answer generation with Ollama (`qwen3.5:4b`)
- Streaming answers and source references
- Free, keyless web search using the `ddgs` package
- Fetch and extract readable webpage text
- Choose PDF library, web search, or both as evidence sources
- Clickable original web references
- List and delete indexed documents
- Warm white / beige responsive frontend

## Requirements
- Python 3.10+
- Ollama installed and running
- Recommended starting models:
  - `qwen3.5:4b`
  - `nomic-embed-text`

Your RTX 3050 6 GB / 16 GB RAM system may need a smaller context or shorter output if memory pressure is high.

## Setup (Windows PowerShell)

1. Pull the local models:

```powershell
ollama pull qwen3.5:4b
ollama pull nomic-embed-text
```

2. Open the backend folder:

```powershell
cd backend
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

If PowerShell blocks activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

3. Start the backend (keep this terminal open):

```powershell
uvicorn main:app --reload
```

4. In a second terminal, serve the frontend:

```powershell
cd frontend
python -m http.server 5500
```

5. Open http://127.0.0.1:5500

API docs: http://127.0.0.1:8000/docs

## How to use
1. Upload one or more text-based research PDFs (optional for web-only research).
2. Choose `My PDF library`, `Free web search`, or `PDF library + web`.
3. Ask a focused research question.
4. Research X retrieves passages, ranks web evidence locally, and streams an answer grounded in the retrieved sources.
5. Inspect source cards for PDF page references or clickable original webpages.

## Important limitations
- This version handles PDFs with selectable text. Scanned/image-only PDFs need OCR, which is a later feature.
- Answers are grounded in retrieved passages, but citations must still be checked against the original paper. Retrieval can miss relevant evidence.
- Web search uses the free `ddgs` metasearch package without a paid API key. Public search engines may rate-limit, change access, or return incomplete results; this is not a guaranteed search SLA. Some webpages block automated retrieval, in which case the search-result snippet is used. Respect website terms and robots policies.
- This is a local development build, not a hardened public deployment. Do not expose it directly to the public internet.
- ChromaDB stores vectors under `backend/chroma_db`; uploaded PDFs and metadata are stored locally.

## Latency settings
The `.env.example` uses:
- `OLLAMA_KEEP_ALIVE=30m` to reduce repeated model loading
- `NUM_CTX=4096`
- `NUM_PREDICT=700`
- `TOP_K=5`
- Web search result count defaults to 5
- embedding batches of 24

For faster responses, reduce `NUM_PREDICT` to 350–500 and `TOP_K` to 3–4. Web and PDF evidence sent to the model is also bounded to keep prompts manageable. Lower context can reduce memory use, but may reduce how much evidence fits in the prompt. Streaming improves time-to-visible-answer, not raw token generation speed.

## Troubleshooting
- Check `ollama ps` while generating. It shows whether the model is on GPU, CPU or split.
- Check `nvidia-smi` during generation.
- Check backend terminal logs if upload/indexing fails.
- Confirm `OLLAMA_URL` and model names in `.env`.
- If a model is missing, run `ollama pull <model-name>`.

## Updating an existing Research X installation safely

Before replacing your old project folder, keep a backup of:
- `backend/.env` (your local Ollama/model settings)
- `backend/uploads/` (uploaded PDF files)
- `backend/chroma_db/` (the persistent vector database)
- `backend/documents.json` (the document library metadata)

Extract this project to a new folder first. Copy those four items from the old `backend` folder into the new `backend` folder. Do not overwrite your existing `.env` blindly; compare it with `.env.example` and add the new `MAX_CONTEXT_CHARS` setting if desired.
