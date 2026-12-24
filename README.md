# Document Chat RAG (Local)

[![CI](https://github.com/G4NT4R/document-chat-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/G4NT4R/document-chat-rag/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.68%2B-FF4B4B.svg)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A local **chat-with-your-PDFs** app built with **Streamlit + LlamaIndex + Ollama**.  
Upload one or more PDFs, index them locally, and ask grounded questions with source snippets and inline citations.

This project is a customized/refactored version I prepared for my AI engineering portfolio, focused on clean local setup, practical RAG UX, and transparent answers.

**Author:** Zine-eddine ([G4NT4R](https://github.com/G4NT4R))

![Document Chat RAG running locally](resources/screenshot.png)

## Why this project

This project demonstrates a practical Retrieval-Augmented Generation (RAG) workflow:

1. Load and chunk one or more PDF documents
2. Create embeddings locally (`BAAI/bge-large-en-v1.5`)
3. Retrieve the most relevant chunks for a user question across all uploaded PDFs
4. Generate a grounded answer with a local LLM via Ollama
5. Show source snippets (with file name + page) used for the answer

## Features

- **Local LLM inference** via Ollama (no cloud API key required)
- **Multi-PDF upload + chat UI** in Streamlit with a light/dark theme toggle — each PDF gets its own cached index, and results are fused across all active documents (sources show file name + page)
- **OCR fallback for scanned PDFs** — pages with little extractable text are rendered locally and read with RapidOCR (`rapidocr-onnxruntime` + `pypdfium2`), no cloud service needed
- **Dynamic Ollama model picker** populated from your locally pulled models
- **Streaming responses** for better UX
- **Inline citations** (`[S1]`, `[S2]`, ...) mapped to numbered source snippets with page labels
- **Overview-aware retrieval** — summary questions pull evenly sampled chunks across the whole document
- **Conversation memory** — short follow-up questions are rewritten using recent chat turns
- **Hybrid retrieval (BM25 + vector)** fused with Reciprocal Rank Fusion, with an optional local **cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2`)
- **Relevance threshold + Top-K controls** to tune grounding strictness
- **Configurable RAG settings** in the UI (model, top-k, retrieval mode, reranker, relevance threshold, temperature)
- **Ollama connection status check** in the sidebar
- **Persistent local index cache** (reuses a saved index for the same PDF + embedding model)
- **Session caching** to avoid rebuilding/reloading unnecessarily during a session
- **Speed optimizations for CPU** — capped Ollama context window (`num_ctx=4096` instead of the model's 131k max), token cap per answer, keep-alive, and an in-session LRU **answer cache** (repeat questions return instantly; Regenerate bypasses it)
- **Feedback (thumbs up/down) and Regenerate** on answers
- **Quick-start prompt chips** and basic document stats (pages/chunks)

## Tech stack

- Python
- Streamlit
- LlamaIndex
- Ollama
- Hugging Face embeddings (`BAAI/bge-large-en-v1.5`)
- Cross-encoder reranking (`cross-encoder/ms-marco-MiniLM-L-6-v2`) and BM25 (`rank_bm25`)
- Local OCR for scanned pages (RapidOCR via ONNX Runtime + `pypdfium2`)

## Project structure

```text
.
├── app.py                          # Streamlit UI and app flow
├── src/
│   ├── rag_utils.py                # UI-independent RAG helpers (retrieval, citations, rewriting)
│   └── pdf_loader.py               # PDF page extraction + OCR fallback for scanned pages
├── scripts/
│   └── evaluate_rag.py             # Retrieval + answer evaluation harness
├── eval/
│   └── dspy_golden.json            # Sample golden Q&A/retrieval set for docs/dspy.pdf
├── tests/
│   ├── test_rag_utils.py           # Fast unit tests
│   ├── test_pdf_loader.py          # PDF text extraction + OCR fallback tests
│   └── test_app_smoke.py           # Optional Streamlit AppTest smoke test
├── .github/workflows/ci.yml        # CI: ruff lint + unit tests
├── requirements.txt                # App dependencies
├── requirements-dev.txt            # App + test/lint dependencies
├── pyproject.toml                  # pytest + ruff configuration
├── .env.example                    # Optional environment variable template
├── .streamlit/config.toml          # Dual light/dark teal theme
├── .gitignore
├── LICENSE
├── README.md
├── docs/                           # Sample PDFs
├── resources/                      # Screenshot + images/assets
├── rag_demo.ipynb                  # RAG notebook demo
└── main_self_hosted_vectorDB.ipynb # Qdrant-based notebook demo
```

## Prerequisites

- Python **3.11+** (recommended)
- Streamlit **1.68+** (for native PDF preview, badges, and dual light/dark theming)
- [Ollama](https://ollama.com/) installed and running
- Enough RAM/CPU for the selected local model (embedding model downloads on first run)

## Quick start

### 1) Install dependencies

```bash
pip install -r requirements.txt
```

### 2) Pull an Ollama model

The app defaults to `llama3.2`:

```bash
ollama pull llama3.2
```

You can use another local model (for example `llama3.1`, `llama3.3` if your machine supports it) and set it in the sidebar or via environment variable.

### 3) Run the app

```bash
streamlit run app.py
```

Open the local URL shown in the terminal, upload a PDF, and start chatting.

## Configuration

The app supports these environment variables:

- `APP_TITLE` (default: `Chat with your PDF`)
- `OLLAMA_MODEL` (default: `llama3.2`)
- `OLLAMA_BASE_URL` (default: `http://localhost:11434`)
- `OLLAMA_REQUEST_TIMEOUT` (default: `300`, useful for slower CPU-only machines)
- `OLLAMA_TEMPERATURE` (default: `0.1`)
- `OLLAMA_NUM_CTX` (default: `4096`, context window sent to Ollama; keep it small on CPU for fast prompt evaluation)
- `OLLAMA_MAX_TOKENS` (default: `512`, max tokens per answer; `0` uses the model default)
- `OLLAMA_KEEP_ALIVE` (default: `30m`, how long Ollama keeps the model loaded between questions)
- `OLLAMA_NUM_THREAD` (default: `0` = Ollama auto; try your logical core count, e.g. `12`, for faster CPU prompt evaluation)
- `RAG_CHUNK_SIZE` (default: `512` tokens; smaller chunks let top-k context fit a 4096-token window in one LLM call)
- `RAG_CHUNK_OVERLAP` (default: `64` tokens)
- `EMBED_MODEL` (default: `BAAI/bge-large-en-v1.5`)
- `RAG_TOP_K` (default: `6`)
- `RAG_SCORE_THRESHOLD` (default: `0.35`, minimum similarity score for retrieved chunks; in hybrid mode it gates the vector stage)
- `RAG_RETRIEVAL_MODE` (default: `hybrid`, options: `hybrid` or `vector`)
- `RAG_RERANK` (default: `1`, cross-encoder reranking of top candidates; set to `0` to disable)
- `RAG_RERANK_MODEL` (default: `cross-encoder/ms-marco-MiniLM-L-6-v2`)
- `RAG_PERSIST_INDEX` (default: `1`, set to `0` to disable disk persistence)
- `RAG_PERSIST_DIR` (default: `.cache/rag_indexes`)

See `.env.example` for a template.

Example (PowerShell):

```powershell
$env:OLLAMA_MODEL="llama3.2"
$env:RAG_TOP_K="6"
$env:RAG_SCORE_THRESHOLD="0.35"
$env:OLLAMA_TEMPERATURE="0.1"
streamlit run app.py
```

## Testing

### Quick manual check

1. Start Ollama and run `streamlit run app.py`.
2. Upload `docs/dspy.pdf` (and optionally a second PDF) and wait for the "Ready to chat" status. Sources should show the file name next to each page.
3. Try a specific question (e.g. *"What is DSPy and what are its core abstractions?"*), a follow-up (*"What about its limitations?"*), and an overview question (*"Summarize this document in 5 bullet points"*).
4. Check inline `[S1]` tags match the numbered sources under the answer, then try **Regenerate**, thumbs feedback, and switching light/dark theme.
5. Optional OCR check: upload a scanned/image-only PDF — the sidebar caption should say `Scanned-PDF OCR: available` and the page is OCR'd automatically during indexing.

### Automated tests and lint

```bash
pip install -r requirements-dev.txt
ruff check src scripts tests app.py
pytest -m "not integration" -q        # fast unit tests (no Ollama needed)
pytest -m integration -q              # optional full-app Streamlit smoke test
```

### Retrieval and answer evaluation

`scripts/evaluate_rag.py` scores the retrieval pipeline against `eval/dspy_golden.json` (page hit rate, keyword recall, zero-context rate). It reuses the local index cache in `.cache/rag_indexes` and needs no LLM for the default run:

```bash
python scripts/evaluate_rag.py
python scripts/evaluate_rag.py --top-k 6 --threshold 0.35  # default top_k is already 6
python scripts/evaluate_rag.py --retrieval-mode vector
python scripts/evaluate_rag.py --retrieval-mode hybrid --rerank
python scripts/evaluate_rag.py --json eval/results.json
```

Add `--generate` to also call Ollama and score answer keyword recall + inline `[S#]` citation compliance (slower on CPU):

```bash
python scripts/evaluate_rag.py --generate --model llama3.2 --json eval/results.json
```

### Retrieval evaluation results

Sample run on `docs/dspy.pdf` (9 questions, `top_k=6`, threshold `0.35`, 512-token chunks):

| Retrieval | Page hit rate | Keyword recall | Zero-context | Mean retrieval |
|---|---|---|---|---|
| Vector only | 100% (8/8) | 96.3% | 0% | ~266 ms |
| Hybrid (BM25 + vector) | 100% (8/8) | 92.6% | 0% | ~267 ms |
| Hybrid + cross-encoder rerank | 100% (8/8) | 96.3% | 0% | ~1.84 s |

The sample set is small and dense retrieval is already strong on this paper. Hybrid retrieval mainly helps on larger documents with exact names, codes, or numbers, and the reranker recovers keyword coverage when BM25 keyword hits crowd out broader chunks (as on "What is DSPy?"). Default `top_k` is `6` because 512-token chunks are half the size of the earlier 1024-token ones, so six chunks still fit comfortably in the 4096-token context window.

## Performance notes (CPU)

The app is honest about its performance on a local CPU, and a few settings matter a lot:

- **Context window cap:** LlamaIndex's Ollama wrapper defaults to `context_window=-1`, which resolves to the model's maximum (131,072 for `llama3.2`) and sends `num_ctx=131072` to Ollama. On CPU that giant KV cache makes prompt evaluation extremely slow. Capping it at `4096` cut prompt evaluation for a ~2,000-token RAG prompt from **36.8 s to 0.2 s** in local benchmarks.
- **Generation speed:** on this laptop (Ryzen 5 7535U, CPU-only, `llama3.2` Q4) generation runs at roughly **6–9 tokens/s**, so a concise ~120-token answer takes ~15–25 s regardless of retrieval.
- **Answer cache:** identical questions with unchanged settings return instantly from the in-session answer cache. Changing documents, model, retrieval mode, top-k, threshold, temperature, rerank, or following a different chat history misses the cache; **Regenerate** always bypasses it.
- **Fewer wasted LLM calls:** follow-up rewriting is limited to clearly context-dependent questions (summary/overview requests and standalone questions skip the extra call), and the reranker model plus embedding model stay cached in memory.
- **Smaller chunks, one LLM call:** indexing now uses 512-token chunks (overlap 64) instead of 1024, so a top-5 prompt (~2,000 tokens) fits comfortably in the 4096-token window. With 1024-token chunks the prompt could exceed 4096 tokens, which made the compact synthesizer run a second refine call (roughly doubling answer time) or risk silent context truncation.
- **Threads:** on this Ryzen 5 7535U, setting `OLLAMA_NUM_THREAD=12` improved prompt evaluation from ~48 s to ~31 s for a 2,500-token prompt.

Measured in the app on this laptop (`llama3.2`, hybrid + rerank, 512-token chunks, `top_k=6`): first answers took **~45–90 s** (vs ~120–220 s before these changes; the spread depends on how long the model chooses to make its answer), a cached repeat came back in **~1 s**, and a follow-up took ~80–100 s including the extra query-rewrite call.

If you raise `RAG_TOP_K` a lot or upload many documents, raise `OLLAMA_NUM_CTX` (e.g. `8192`) so the retrieved context still fits without truncation.

## How it works (RAG flow)

- **Ingestion:** each uploaded PDF is read page-by-page with `pypdf` (upload several at once, or add more later). Pages with almost no text are rendered with `pypdfium2` and OCR'd locally with RapidOCR, then indexed like normal pages.
- **Indexing:** every PDF gets its own `VectorStoreIndex` built from its chunks.
- **Persistence (local):** each index is saved to disk (by file signature + embedding model) so the same PDF can be reused faster next time.
- **Query rewriting:** short follow-up questions are condensed into standalone queries using recent chat history.
- **Retrieval:** per-file vector top-k chunks above the relevance threshold are fused with BM25 keyword hits (Reciprocal Rank Fusion), then all files are merged with RRF and optionally reranked by a local cross-encoder. Summary/overview questions also receive evenly sampled chunks from each document.
- **Grounding:** each context block is tagged (`[S1 | file.pdf, page 4]`) so the prompt can enforce inline citations.
- **Generation:** Ollama LLM answers using a prompt constrained to retrieved context.
- **Transparency:** the UI displays numbered source snippets (and page labels when available) matching the inline tags.

## Notes and limitations

- Multiple PDFs can be active at once. Removing a file from the uploader drops it from the active set immediately; its cached index stays on disk for next time.
- A local on-disk index cache is enabled by default for faster reloads, but this is still a lightweight demo (not a multi-user DB setup).
- Scanned PDFs work through local OCR, but OCR is slower on CPU (several seconds per scanned page) and the first scanned upload may download the small OCR models. OCR accuracy depends on scan quality.
- Answer quality depends on the local model, chunking, and retrieval settings.
- When cross-encoder reranking is on, source scores shown in the UI are sigmoid-normalized reranker relevance (0–1), not cosine similarity; reranking adds ~1–2 s per question on CPU.
- This is a learning/portfolio project, not production-hardened.

## Recommended next improvements (roadmap)

- [x] Local persistent index cache for faster reloads
- [x] Source snippets with page labels (when available)
- [x] Inline citations (`[S1]`) mapped to numbered source snippets
- [x] Overview-aware retrieval and follow-up question rewriting
- [x] Feedback + regenerate controls and dual light/dark theme
- [x] Multi-document indexing and document management
- [x] Reranker / hybrid (BM25 + vector) retrieval
- [x] OCR support for scanned PDFs
- [x] Evaluation harness (retrieval page-hit/keyword recall + optional answer checks)
- [x] Unit tests, linting, and GitHub Actions CI
- [x] CPU speed optimizations (context-window cap, keep-alive, answer cache)

## Optional: Qdrant notebook demo

The `main_self_hosted_vectorDB.ipynb` notebook explores a Qdrant-backed setup.  
`app.py` does **not** use Qdrant by default.

To run Qdrant locally (optional):

```bash
docker run -p 6333:6333 -p 6334:6334 \
  -v $(pwd)/qdrant_storage:/qdrant/storage:z \
  qdrant/qdrant
```

## What I customized (portfolio notes)

This repository is based on an open-source document RAG demo and was refactored/customized by **Zine-eddine (G4NT4R)**.

Key improvements I made:
- Fixed Streamlit state/flow bugs (chat before indexing, PDF preview handling, stale state issues)
- Cleaned and simplified the codebase (removed unused code, clearer structure)
- Added reproducible setup files (`requirements.txt`, `.gitignore`, `.env.example`)
- Improved UX (status checks, settings, quick prompts, document stats, remove-document action)
- Added grounded-answer transparency (inline citations, numbered source snippets, page labels)
- Added local persistent index caching for faster reloading of the same PDF
- Added dynamic Ollama model picker, relevance threshold, overview-aware retrieval, and conversation memory
- Added multi-PDF support: per-file cached indexes, cross-document retrieval fusion, and per-file/page citations
- Added hybrid BM25 + vector retrieval with RRF fusion and cross-encoder reranking
- Added local OCR fallback (`pypdfium2` + RapidOCR) so scanned/image-only PDFs can be indexed too
- Added CPU speed optimizations: capped Ollama `num_ctx`, answer-token cap, keep-alive, tighter follow-up detection, and an answer cache
- Added feedback/regenerate controls and a native dual light/dark Streamlit theme
- Extracted testable RAG logic into `src/rag_utils.py`, added unit tests, ruff linting, and GitHub Actions CI
- Added a retrieval/answer evaluation harness with a sample golden set for `docs/dspy.pdf`
- Rewrote documentation for clearer local setup and portfolio presentation

## Attribution

Original inspiration/upstream reference:
- [patchy631/ai-engineering-hub](https://github.com/patchy631/ai-engineering-hub) (`document-chat-rag`)

If you fork or reuse this project, keep attribution and verify upstream license/credit requirements before publishing.

## License

MIT — see [`LICENSE`](LICENSE). Upstream portions are copyright (c) 2024 [patchy631](https://github.com/patchy631/ai-engineering-hub) under the MIT License; refactoring, new features, and documentation are copyright (c) 2026 Zine-eddine.