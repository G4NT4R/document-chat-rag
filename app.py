"""
Streamlit RAG app: chat with a PDF using a local Ollama model + LlamaIndex.

Run:
    streamlit run app.py
"""

import base64
import gc
import json
import os
import shutil
import tempfile
import time
import uuid
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st
from llama_index.core import (
    Settings,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama
from llama_index.retrievers.bm25 import BM25Retriever

from src.pdf_loader import load_pdf_documents, ocr_available
from src.rag_utils import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_RERANK_MODEL,
    AnswerCache,
    CitationPostprocessor,
    CrossEncoderReranker,
    HybridRetriever,
    MultiFileRetriever,
    ThresholdRetriever,
    answer_cache_key,
    build_doc_stats,
    build_qa_prompt,
    build_source_payload,
    condense_question,
    file_signature,
    get_persist_dir,
    is_overview_query,
    needs_history,
    pick_default_model_index,
    retrieve_grounding_nodes,
)

# -----------------------------
# App config
# -----------------------------
APP_TITLE = os.getenv("APP_TITLE", "Chat with your PDF")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
DEFAULT_REQUEST_TIMEOUT = float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "300"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "6"))
DEFAULT_SCORE_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.35"))
DEFAULT_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
DEFAULT_PERSIST_DIR = os.getenv("RAG_PERSIST_DIR", ".cache/rag_indexes")
DEFAULT_PERSIST_INDEX = os.getenv("RAG_PERSIST_INDEX", "1").lower() not in {"0", "false", "no"}
DEFAULT_RETRIEVAL_MODE = os.getenv("RAG_RETRIEVAL_MODE", "hybrid").strip().lower()
DEFAULT_RERANK = os.getenv("RAG_RERANK", "1").lower() not in {"0", "false", "no"}
RERANK_MODEL_NAME = os.getenv("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL)
# Keep num_ctx modest: LlamaIndex otherwise sends the model's max context (e.g. 131072),
# which makes prompt evaluation many times slower on CPU.
DEFAULT_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
DEFAULT_MAX_TOKENS = int(os.getenv("OLLAMA_MAX_TOKENS", "512"))
DEFAULT_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
# 0 = let Ollama auto-detect threads; set to logical core count (e.g. 12) to try faster CPU eval.
DEFAULT_NUM_THREAD = int(os.getenv("OLLAMA_NUM_THREAD", "0"))
DEFAULT_CHUNK_SIZE = int(os.getenv("RAG_CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)))
DEFAULT_CHUNK_OVERLAP = int(os.getenv("RAG_CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))

st.set_page_config(page_title=APP_TITLE, page_icon="📄", layout="wide")


# -----------------------------
# Cached resources
# -----------------------------
@st.cache_resource(show_spinner=False)
def load_llm(
    model_name: str,
    request_timeout: float,
    base_url: str,
    temperature: float,
    num_ctx: int,
    max_tokens: int,
    keep_alive: str,
    num_thread: int,
) -> Ollama:
    additional_kwargs: dict[str, Any] = {}
    if max_tokens > 0:
        additional_kwargs["num_predict"] = max_tokens
    if num_thread > 0:
        additional_kwargs["num_thread"] = num_thread
    return Ollama(
        model=model_name,
        request_timeout=request_timeout,
        base_url=base_url,
        temperature=temperature,
        context_window=num_ctx,
        keep_alive=keep_alive,
        additional_kwargs=additional_kwargs,
    )


@st.cache_resource(show_spinner=False)
def load_embed_model(model_name: str) -> HuggingFaceEmbedding:
    # trust_remote_code is needed for some HF embedding models; safe for BGE models.
    return HuggingFaceEmbedding(model_name=model_name, trust_remote_code=True)


@st.cache_resource(show_spinner=False)
def load_reranker(model_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(model_name)


# -----------------------------
# Helpers
# -----------------------------
def reset_chat() -> None:
    st.session_state.messages = []
    gc.collect()


def clear_documents() -> None:
    for key in (
        "documents",
        "retriever",
        "retriever_sig",
        "bm25_retrievers",
        "llm",
        "index_cache",
        "docs_cache",
        "answer_cache",
    ):
        st.session_state.pop(key, None)
    st.session_state.setdefault("documents", {})
    st.session_state.setdefault("index_cache", {})
    st.session_state.setdefault("docs_cache", {})
    st.session_state.setdefault("answer_cache", AnswerCache())
    st.session_state["uploader_key"] = st.session_state.get("uploader_key", 0) + 1
    reset_chat()


def display_pdf(file) -> None:
    """Render an uploaded PDF in the sidebar."""
    st.markdown("### PDF preview")
    file.seek(0)
    pdf_bytes = file.read()
    try:
        # Native PDF viewer (Streamlit 1.51+; may require streamlit-pdf extra).
        st.pdf(pdf_bytes, height=560, alt=f"Preview of {file.name}")
    except Exception:
        # Fallback for environments where st.pdf is unavailable.
        base64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")
        pdf_display = f"""
            <iframe
                src="data:application/pdf;base64,{base64_pdf}"
                width="100%"
                height="560"
                type="application/pdf"
                style="border: 1px solid #ddd; border-radius: 8px;"
            ></iframe>
        """
        st.markdown(pdf_display, unsafe_allow_html=True)


@st.cache_data(ttl=30, show_spinner=False)
def get_ollama_models(base_url: str) -> list[str]:
    """List locally pulled Ollama models (empty when Ollama is unreachable)."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urlopen(url, timeout=2) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names = {m["name"] for m in models if isinstance(m, dict) and m.get("name")}
        return sorted(names)
    except Exception:
        return []


@st.cache_data(ttl=30, show_spinner=False)
def check_ollama_status(base_url: str) -> tuple[bool, str]:
    """Lightweight connectivity check for local Ollama server."""
    url = base_url.rstrip("/") + "/api/tags"
    try:
        with urlopen(url, timeout=2) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        models = payload.get("models", []) if isinstance(payload, dict) else []
        names = [m.get("name") for m in models if isinstance(m, dict) and m.get("name")]
        if names:
            preview = ", ".join(names[:3])
            more = f" (+{len(names) - 3} more)" if len(names) > 3 else ""
            return True, f"Connected. Models: {preview}{more}"
        return True, "Connected (no local models listed yet)."
    except URLError as e:
        return False, f"Cannot reach Ollama at {base_url} ({e})"
    except Exception as e:
        return False, f"Ollama check failed: {e}"


def get_index_for_file(
    *,
    file_sig: str,
    docs=None,
    embed_model_name: str,
    persist_index: bool = DEFAULT_PERSIST_INDEX,
):
    """Build, load, or reuse a vector index for the uploaded document."""
    cache = st.session_state.setdefault("index_cache", {})
    chunk_sig = f"c{DEFAULT_CHUNK_SIZE}-o{DEFAULT_CHUNK_OVERLAP}"
    index_key = f"{file_sig}::{embed_model_name}::{int(persist_index)}::{chunk_sig}"
    if index_key in cache:
        return cache[index_key], False

    embed_model = load_embed_model(embed_model_name)
    Settings.embed_model = embed_model
    Settings.chunk_size = DEFAULT_CHUNK_SIZE
    Settings.chunk_overlap = DEFAULT_CHUNK_OVERLAP

    persist_dir = get_persist_dir(
        file_sig=file_sig,
        embed_model_name=embed_model_name,
        base_dir=DEFAULT_PERSIST_DIR,
        chunk_sig=chunk_sig,
    )
    loaded_from_disk = False

    if persist_index and persist_dir.exists():
        try:
            storage_context = StorageContext.from_defaults(persist_dir=str(persist_dir))
            try:
                index = load_index_from_storage(storage_context, embed_model=embed_model)
            except TypeError:
                index = load_index_from_storage(storage_context)
            loaded_from_disk = True
            cache[index_key] = index
            return index, loaded_from_disk
        except Exception:
            # Fall back to rebuilding if persisted index is incompatible/corrupt.
            shutil.rmtree(persist_dir, ignore_errors=True)

    if docs is None:
        raise ValueError("Document content is required to build a new index.")

    index = VectorStoreIndex.from_documents(docs, show_progress=False)

    if persist_index:
        persist_dir.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(persist_dir))

    cache[index_key] = index
    return index, loaded_from_disk


def _new_message(role: str, content: str, **extra: Any) -> dict:
    return {"id": uuid.uuid4().hex, "role": role, "content": content, **extra}


def ensure_retrievers(
    *, documents: dict, top_k: int, retrieval_mode: str, score_threshold: float
) -> None:
    """Build (and cache) one retriever per uploaded document for the current settings."""
    candidate_k = max(top_k * 3, top_k)
    docs_key = "|".join(sorted(documents.keys()))
    sig = (
        f"{docs_key}|mode={retrieval_mode}|k={top_k}|"
        f"thr={score_threshold if retrieval_mode == 'hybrid' else 'n/a'}"
    )
    if st.session_state.get("retriever_sig") == sig:
        return

    bm25_cache = st.session_state.setdefault("bm25_retrievers", {})
    bm25_k = max(candidate_k, 10)
    per_file = []
    ordered = sorted(documents.items(), key=lambda item: item[1]["name"].lower())
    for file_sig, entry in ordered:
        index = entry["index"]
        vector_retriever = index.as_retriever(similarity_top_k=candidate_k)
        if retrieval_mode == "hybrid":
            bm25_key = f"{file_sig}|k={bm25_k}"
            if bm25_key not in bm25_cache:
                bm25_cache[bm25_key] = BM25Retriever.from_defaults(
                    docstore=index.docstore, similarity_top_k=bm25_k
                )
            per_file.append(
                HybridRetriever(
                    vector_retriever,
                    bm25_cache[bm25_key],
                    score_threshold=score_threshold,
                    top_k=top_k,
                    candidate_k=candidate_k,
                )
            )
        else:
            per_file.append(
                ThresholdRetriever(vector_retriever, score_threshold=score_threshold)
            )

    if len(per_file) == 1:
        st.session_state.retriever = per_file[0]
    else:
        st.session_state.retriever = MultiFileRetriever(per_file)
    st.session_state.retriever_sig = sig


# -----------------------------
# Session state
# -----------------------------
if "id" not in st.session_state:
    st.session_state.id = str(uuid.uuid4())
    st.session_state.file_cache = {}
    st.session_state.index_cache = {}
    st.session_state.docs_cache = {}
    st.session_state.pdf_preview_cache = {}
    st.session_state.uploader_key = 0

if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

st.session_state.setdefault("file_cache", {})
st.session_state.setdefault("index_cache", {})
st.session_state.setdefault("docs_cache", {})
st.session_state.setdefault("pdf_preview_cache", {})
st.session_state.setdefault("documents", {})
st.session_state.setdefault("bm25_retrievers", {})
st.session_state.setdefault("answer_cache", AnswerCache())

if "messages" not in st.session_state:
    reset_chat()

session_id = st.session_state.id


# -----------------------------
# Sidebar: upload + settings
# -----------------------------
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload PDFs",
        type="pdf",
        accept_multiple_files=True,
        key=f"pdf_uploader_{st.session_state.uploader_key}",
        help="Upload one or more PDFs. Questions are answered across all active documents.",
    ) or []

    st.divider()
    st.subheader("Settings")

    ollama_models = get_ollama_models(DEFAULT_OLLAMA_BASE_URL)
    if ollama_models:
        llm_model = st.selectbox(
            "Ollama model",
            options=ollama_models,
            index=pick_default_model_index(ollama_models, DEFAULT_OLLAMA_MODEL),
            key="llm_model_select",
            help="Locally pulled Ollama models. Run `ollama pull <model>` to add more.",
        )
    else:
        llm_model = st.text_input(
            "Ollama model",
            value=DEFAULT_OLLAMA_MODEL,
            key="llm_model_input",
            help="Ollama is offline or has no pulled models. Enter a model name to use once available.",
        )

    top_k = st.slider("Top-K retrieved chunks", min_value=1, max_value=10, value=DEFAULT_TOP_K)
    retrieval_mode_label = st.selectbox(
        "Retrieval mode",
        options=["Hybrid (BM25 + vector)", "Vector only"],
        index=0 if DEFAULT_RETRIEVAL_MODE != "vector" else 1,
        help=(
            "Hybrid fuses keyword (BM25) and semantic (vector) search, which usually "
            "finds exact terms and names better. Vector-only uses embeddings alone."
        ),
    )
    retrieval_mode = "hybrid" if retrieval_mode_label.startswith("Hybrid") else "vector"
    rerank = st.checkbox(
        "Rerank with cross-encoder",
        value=DEFAULT_RERANK,
        help=(
            "Reranks the top candidates with a local cross-encoder model "
            f"(`{RERANK_MODEL_NAME}`) for better ordering. The model downloads once."
        ),
    )
    score_threshold = st.slider(
        "Relevance threshold",
        min_value=0.0,
        max_value=0.9,
        value=DEFAULT_SCORE_THRESHOLD,
        step=0.05,
        help=(
            "Chunks with a similarity score below this value are ignored. "
            "Raise it for stricter grounding, lower it if valid answers are being skipped."
        ),
    )
    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=DEFAULT_TEMPERATURE,
        step=0.05,
        help="Lower values are more focused; higher values are more creative.",
    )
    show_sources = st.checkbox("Show sources", value=True)

    st.caption(f"Embedding model: `{DEFAULT_EMBED_MODEL}`")
    st.caption(f"Ollama URL: `{DEFAULT_OLLAMA_BASE_URL}`")
    st.caption(f"Persistent index: {'on' if DEFAULT_PERSIST_INDEX else 'off'}")
    st.caption(f"Scanned-PDF OCR: {'available' if ocr_available() else 'not installed'}")
    st.caption(
        f"LLM context: {DEFAULT_NUM_CTX} tokens | max answer: {DEFAULT_MAX_TOKENS} tokens"
    )
    st.caption(
        f"Chunking: {DEFAULT_CHUNK_SIZE} tokens (overlap {DEFAULT_CHUNK_OVERLAP})"
    )

    ollama_ok, ollama_msg = check_ollama_status(DEFAULT_OLLAMA_BASE_URL)
    if ollama_ok:
        st.success(ollama_msg)
    else:
        st.warning(ollama_msg)

    selected_model = (llm_model or "").strip() or DEFAULT_OLLAMA_MODEL
    llm = load_llm(
        selected_model,
        DEFAULT_REQUEST_TIMEOUT,
        DEFAULT_OLLAMA_BASE_URL,
        temperature,
        DEFAULT_NUM_CTX,
        DEFAULT_MAX_TOKENS,
        DEFAULT_KEEP_ALIVE,
        DEFAULT_NUM_THREAD,
    )
    Settings.llm = llm
    st.session_state.llm = llm

    documents: dict = st.session_state.setdefault("documents", {})
    if uploaded_files:
        docs_cache = st.session_state.setdefault("docs_cache", {})
        current_entries = []
        for uploaded_file in uploaded_files:
            file_bytes = uploaded_file.getvalue()
            current_entries.append(
                (file_signature(uploaded_file.name, file_bytes), uploaded_file, file_bytes)
            )
        current_ids = {sig for sig, _, _ in current_entries}

        # Drop documents the user removed from the uploader.
        for stale_sig in [sig for sig in documents if sig not in current_ids]:
            documents.pop(stale_sig, None)
            st.session_state.retriever_sig = None

        newly_loaded: list[tuple[str, str]] = []
        for file_sig, uploaded_file, file_bytes in current_entries:
            if file_sig in documents:
                continue
            try:
                docs = docs_cache.get(file_sig)
                index = None
                loaded_from_disk = False

                # Fast path: reuse a persisted index for the same file+embedding model.
                if docs is None and DEFAULT_PERSIST_INDEX:
                    try:
                        index, loaded_from_disk = get_index_for_file(
                            file_sig=file_sig,
                            docs=None,
                            embed_model_name=DEFAULT_EMBED_MODEL,
                            persist_index=True,
                        )
                    except ValueError:
                        index = None

                if index is None:
                    if docs is None:
                        with tempfile.TemporaryDirectory() as temp_dir:
                            file_path = os.path.join(temp_dir, uploaded_file.name)
                            with open(file_path, "wb") as f:
                                f.write(file_bytes)

                            with st.spinner(
                                f"Reading {uploaded_file.name} (OCR runs automatically on scanned pages)..."
                            ):
                                docs = load_pdf_documents(
                                    file_path, file_name=uploaded_file.name
                                )
                        if not docs:
                            st.error(
                                f"Could not read any content from {uploaded_file.name}. "
                                "If it is a scanned PDF, make sure OCR dependencies are installed."
                            )
                            continue
                        docs_cache[file_sig] = docs

                    with st.spinner(
                        f"Indexing {uploaded_file.name} (first run may download the embedding model)..."
                    ):
                        index, loaded_from_disk = get_index_for_file(
                            file_sig=file_sig,
                            docs=docs,
                            embed_model_name=DEFAULT_EMBED_MODEL,
                            persist_index=DEFAULT_PERSIST_INDEX,
                        )

                documents[file_sig] = {
                    "name": uploaded_file.name,
                    "index": index,
                    "docstore": index.docstore,
                    "stats": build_doc_stats(docs, index=index),
                    "source": "disk cache" if loaded_from_disk else "built now",
                }
                st.session_state.retriever_sig = None
                newly_loaded.append((uploaded_file.name, documents[file_sig]["source"]))
            except Exception as e:
                st.error(f"Failed to index {uploaded_file.name}: {e}")

        if newly_loaded:
            all_cached = all(source == "disk cache" for _, source in newly_loaded)
            if all_cached:
                label = (
                    "Loaded cached index"
                    if len(newly_loaded) == 1
                    else f"Loaded {len(newly_loaded)} cached indexes"
                )
                st.success(f"{label}. Ready to chat.")
            else:
                st.success(f"Indexed {len(newly_loaded)} document(s). Ready to chat.")

    if documents:
        names = [entry["name"] for entry in documents.values()]
        st.info(f"Active documents ({len(names)}): " + ", ".join(names))
        stats_list = [entry["stats"] for entry in documents.values()]
        meta = []
        if all(stats.get("pages") is not None for stats in stats_list):
            meta.append(f"Pages: {sum(stats['pages'] for stats in stats_list)}")
        total_chunks = sum((stats.get("chunks") or 0) for stats in stats_list)
        if total_chunks:
            meta.append(f"Chunks: {total_chunks}")
        if meta:
            st.caption(" | ".join(meta))
        sources = {entry["source"] for entry in documents.values()}
        if len(sources) == 1:
            st.caption(f"Index source: {sources.pop()}")
        if st.button("Remove all documents", width="stretch"):
            clear_documents()
            st.rerun()

    if uploaded_files:
        if len(uploaded_files) > 1:
            by_name = {f.name: f for f in uploaded_files}
            preview_name = st.selectbox(
                "Preview PDF", options=list(by_name), key="preview_pdf_select"
            )
            display_pdf(by_name[preview_name])
        else:
            display_pdf(uploaded_files[0])

    if documents:
        ensure_retrievers(
            documents=documents,
            top_k=top_k,
            retrieval_mode=retrieval_mode,
            score_threshold=score_threshold,
        )


# -----------------------------
# Main chat UI
# -----------------------------
hero_left, hero_right = st.columns([6, 1], vertical_alignment="bottom")
with hero_left:
    st.title(f":material/description: {APP_TITLE}")
    st.caption(
        "Local RAG demo powered by LlamaIndex + Ollama. Answers are grounded in your uploaded PDFs."
    )
    with st.container(horizontal=True, gap="small"):
        st.badge("Local", icon=":material/lock:", color="green")
        st.badge("RAG", icon=":material/find_in_page:", color="blue")
        active_documents = st.session_state.get("documents") or {}
        if active_documents:
            label = "Document ready" if len(active_documents) == 1 else f"{len(active_documents)} docs ready"
            st.badge(label, icon=":material/check_circle:", color="green")
        else:
            st.badge("No document", icon=":material/upload:", color="orange")
with hero_right:
    st.button("Clear chat", on_click=reset_chat, width="stretch", icon=":material/refresh:")

document_ready = "retriever" in st.session_state

if not document_ready and not st.session_state.messages:
    st.info(
        "Upload one or more PDFs in the sidebar to get started. Once indexed, ask questions across all of them.",
        icon=":material/upload_file:",
    )
    st.markdown("**Example questions**")
    st.markdown("- What is this document about?\n- Summarize the key points.\n- What does it say about [topic]?")

quick_prompt = None
if document_ready and not st.session_state.messages:
    suggestions = [
        "Summarize this document in 5 bullet points.",
        "What are the main topics covered?",
        "What are the most important takeaways?",
    ]
    quick_prompt = st.pills("Try a quick question", suggestions)

# Display chat history
for idx, message in enumerate(st.session_state.messages):
    message.setdefault("id", uuid.uuid4().hex)
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            if message.get("rewritten_query"):
                st.caption(f"Searched as: {message['rewritten_query']}")
            if show_sources and message.get("sources"):
                with st.expander(f"Sources used ({len(message['sources'])})"):
                    st.caption("Inline tags like [S1] refer to the numbered sources below.")
                    for i, src in enumerate(message["sources"], start=1):
                        st.markdown(f"**{i}. {src['name']}{src.get('score', '')}**")
                        st.caption(src["preview"])

            if message.get("cached"):
                st.caption("Cached answer")
            elif message.get("elapsed") is not None:
                st.caption(f"Generated in {message['elapsed']:.1f} s")

            is_last = idx == len(st.session_state.messages) - 1
            with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                st.feedback(
                    "thumbs",
                    key=f"feedback_{message['id']}",
                    persist_state="session",
                )
                if is_last and st.button(
                    "Regenerate",
                    key=f"regen_{message['id']}",
                    icon=":material/refresh:",
                ):
                    st.session_state["skip_cache"] = True
                    st.session_state.messages.pop()
                    if (
                        st.session_state.messages
                        and st.session_state.messages[-1]["role"] == "user"
                    ):
                        previous = st.session_state.messages.pop()
                        st.session_state["pending_prompt"] = previous["content"]
                    st.rerun()


# Chat input
prompt = st.chat_input("Ask a question about your document...")
if not prompt:
    prompt = st.session_state.pop("pending_prompt", None) or quick_prompt

if prompt:
    if "retriever" not in st.session_state:
        st.warning("Upload and index a PDF in the sidebar first.")
        st.stop()

    t_start = time.perf_counter()
    skip_cache = bool(st.session_state.pop("skip_cache", False))
    history_before = list(st.session_state.messages)
    st.session_state.messages.append(_new_message("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    active_docs = st.session_state.get("documents") or {}
    docs_sig = "|".join(sorted(active_docs.keys()))
    use_history = bool(history_before) and needs_history(prompt)
    history_sig = (
        " ".join(
            f"{m.get('role')}:{' '.join(str(m.get('content', '')).split())[:200]}"
            for m in history_before[-2:]
        )
        if use_history
        else ""
    )
    cache_key = answer_cache_key(
        documents_sig=f"{docs_sig}|embed={DEFAULT_EMBED_MODEL}",
        question=prompt,
        history_sig=history_sig,
        model=str(getattr(st.session_state.get("llm"), "model", "")),
        temperature=temperature,
        top_k=top_k,
        retrieval_mode=retrieval_mode,
        rerank=rerank,
        rerank_model=RERANK_MODEL_NAME,
        score_threshold=score_threshold,
    )
    answer_cache: AnswerCache = st.session_state.setdefault("answer_cache", AnswerCache())
    cached = None if skip_cache else answer_cache.get(cache_key)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        source_payload: list[dict] = []
        search_query = prompt
        cached_hit = cached is not None
        elapsed: float | None = None

        if cached is not None:
            full_response = cached["content"]
            source_payload = cached.get("sources", [])
            search_query = cached.get("search_query", prompt)
            message_placeholder.markdown(full_response)
        else:
            try:
                llm = st.session_state.llm
                if use_history:
                    search_query = condense_question(prompt, history_before, llm)

                overview = is_overview_query(search_query)
                reranker = None
                if rerank and not overview:
                    try:
                        reranker = load_reranker(RERANK_MODEL_NAME)
                    except Exception as rerank_error:
                        st.warning(
                            f"Reranker unavailable ({rerank_error}); using retrieval order instead."
                        )
                docstores = [entry["docstore"] for entry in active_docs.values()]
                selected_nodes = retrieve_grounding_nodes(
                    retriever=st.session_state.retriever,
                    docstore=docstores,
                    question=search_query,
                    score_threshold=score_threshold,
                    overview=overview,
                    # Every retriever already applied the relevance threshold.
                    apply_threshold=False,
                    reranker=reranker,
                    final_k=None if overview else top_k,
                )

                if not selected_nodes:
                    full_response = (
                        "I couldn't find relevant information in the uploaded document for this question. "
                        "Try rephrasing it, asking about a more specific topic, or lowering the relevance threshold."
                    )
                    message_placeholder.markdown(full_response)
                else:
                    tagged_nodes = CitationPostprocessor().postprocess_nodes(selected_nodes)
                    synthesizer = get_response_synthesizer(
                        llm=llm,
                        streaming=True,
                        text_qa_template=build_qa_prompt(),
                    )
                    streaming_response = synthesizer.synthesize(search_query, nodes=tagged_nodes)
                    for chunk in streaming_response.response_gen:
                        full_response += chunk
                        message_placeholder.markdown(full_response + "▌")
                    message_placeholder.markdown(full_response or "_No response generated._")
                    source_payload = build_source_payload(selected_nodes)

            except Exception as e:
                error_msg = (
                    f"Error while generating a response: {e}\n\n"
                    "Tips: make sure Ollama is running and the selected model is pulled "
                    "(e.g. `ollama pull llama3.2`)."
                )
                message_placeholder.error(error_msg)
                full_response = error_msg

            elapsed = time.perf_counter() - t_start
            if full_response and not full_response.startswith("Error while generating"):
                answer_cache.put(
                    cache_key,
                    {
                        "content": full_response,
                        "sources": source_payload,
                        "search_query": search_query,
                        "elapsed": elapsed,
                    },
                )

    st.session_state.messages.append(
        _new_message(
            "assistant",
            full_response,
            sources=source_payload,
            rewritten_query=search_query if search_query != prompt else None,
            elapsed=elapsed,
            cached=cached_hit,
        )
    )
    st.rerun()
