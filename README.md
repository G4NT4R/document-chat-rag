# Document Chat RAG (Local)

A local **chat-with-your-PDF** app built with **Streamlit + LlamaIndex + Ollama**.  
Upload a PDF, index it locally, and ask grounded questions with source snippets.

This project is a customized/refactored version I prepared for my AI engineering portfolio, focused on clean local setup, practical RAG UX, and transparent answers.

**Author:** Zine-eddine ([G4NT4R](https://github.com/G4NT4R))

## Why this project

This project demonstrates a practical Retrieval-Augmented Generation (RAG) workflow:

1. Load and chunk a PDF document
2. Create embeddings locally (`BAAI/bge-large-en-v1.5`)
3. Retrieve the most relevant chunks for a user question
4. Generate a grounded answer with a local LLM via Ollama
5. Show source snippets used for the answer

## Features

- **Local LLM inference** via Ollama (no cloud API key required)
- **PDF upload + chat UI** in Streamlit with a light/dark theme toggle
- **Dynamic Ollama model picker** populated from your locally pulled models
- **Streaming responses** for better UX
- **Inline citations** (`[S1]`, `[S2]`, ...) mapped to numbered source snippets with page labels
- **Overview-aware retrieval** — summary questions pull evenly sampled chunks across the whole document
- **Conversation memory** — short follow-up questions are rewritten using recent chat turns
- **Relevance threshold + Top-K controls** to tune grounding strictness
- **Configurable RAG settings** in the UI (model, top-k, relevance threshold, temperature)
- **Ollama connection status check** in the sidebar
- **Persistent local index cache** (reuses a saved index for the same PDF + embedding model)
- **Session caching** to avoid rebuilding/reloading unnecessarily during a session
- **Feedback (thumbs up/down) and Regenerate** on answers
- **Quick-start prompt chips** and basic document stats (pages/chunks)

## Tech stack

- Python
- Streamlit
- LlamaIndex
- Ollama
- Hugging Face embeddings (`BAAI/bge-large-en-v1.5`)

## Project structure

```text
.
├── app.py                          # Main Streamlit RAG app
├── requirements.txt                # Python dependencies
├── .env.example                    # Optional environment variable template
├── .gitignore
├── LICENSE
├── README.md
├── docs/                           # Sample PDFs
├── resources/                      # Images/assets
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
- `EMBED_MODEL` (default: `BAAI/bge-large-en-v1.5`)
- `RAG_TOP_K` (default: `5`)
- `RAG_SCORE_THRESHOLD` (default: `0.35`, minimum similarity score for retrieved chunks)
- `RAG_PERSIST_INDEX` (default: `1`, set to `0` to disable disk persistence)
- `RAG_PERSIST_DIR` (default: `.cache/rag_indexes`)

See `.env.example` for a template.

Example (PowerShell):

```powershell
$env:OLLAMA_MODEL="llama3.2"
$env:RAG_TOP_K="5"
$env:RAG_SCORE_THRESHOLD="0.35"
$env:OLLAMA_TEMPERATURE="0.1"
streamlit run app.py
```

## How it works (RAG flow)

- **Ingestion:** `SimpleDirectoryReader` loads the uploaded PDF.
- **Indexing:** `VectorStoreIndex` builds an index from document chunks.
- **Persistence (local):** the index is saved to disk (by file signature + embedding model) so the same PDF can be reused faster next time.
- **Query rewriting:** short follow-up questions are condensed into standalone queries using recent chat history.
- **Retrieval:** top-k similar chunks are selected and low-scoring chunks are filtered by the relevance threshold. Summary/overview questions also receive evenly sampled chunks across the document.
- **Grounding:** each context block is tagged (`[S1 | file.pdf, page 4]`) so the prompt can enforce inline citations.
- **Generation:** Ollama LLM answers using a prompt constrained to retrieved context.
- **Transparency:** the UI displays numbered source snippets (and page labels when available) matching the inline tags.

## Notes and limitations

- The app is designed for **one active PDF at a time** (single-document chat workflow).
- A local on-disk index cache is enabled by default for faster reloads, but this is still a lightweight demo (not a multi-user DB setup).
- Scanned PDFs/image-only PDFs may not extract text well (no OCR in this version).
- Answer quality depends on the local model, chunking, and retrieval settings.
- This is a learning/portfolio project, not production-hardened.

## Recommended next improvements (roadmap)

- [x] Local persistent index cache for faster reloads
- [x] Source snippets with page labels (when available)
- [x] Inline citations (`[S1]`) mapped to numbered source snippets
- [x] Overview-aware retrieval and follow-up question rewriting
- [x] Feedback + regenerate controls and dual light/dark theme
- [ ] Multi-document indexing and document management
- [ ] Reranker / hybrid (BM25 + vector) retrieval
- [ ] OCR support for scanned PDFs
- [ ] Evaluation (retrieval quality + answer faithfulness)
- [ ] Basic tests and CI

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
- Added feedback/regenerate controls and a native dual light/dark Streamlit theme
- Rewrote documentation for clearer local setup and portfolio presentation

## Attribution

Original inspiration/upstream reference:
- [patchy631/ai-engineering-hub](https://github.com/patchy631/ai-engineering-hub) (`document-chat-rag`)

If you fork or reuse this project, keep attribution and verify upstream license/credit requirements before publishing.

## License

MIT — see [`LICENSE`](LICENSE). Upstream portions are copyright (c) 2024 [patchy631](https://github.com/patchy631/ai-engineering-hub) under the MIT License; refactoring, new features, and documentation are copyright (c) 2026 Zine-eddine.