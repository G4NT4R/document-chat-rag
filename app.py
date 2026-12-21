"""
Streamlit RAG app: chat with a PDF using a local Ollama model + LlamaIndex.

Run:
    streamlit run app.py
"""

import base64
import gc
import hashlib
import json
import os
import re
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

import streamlit as st
from llama_index.core import (
    PromptTemplate,
    Settings,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
    load_index_from_storage,
)
try:
    from llama_index.core import SimpleDirectoryReader
except Exception:  # pragma: no cover - compatibility fallback
    from llama_index.readers.file import SimpleDirectoryReader  # type: ignore

from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, TextNode
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.ollama import Ollama

# -----------------------------
# App config
# -----------------------------
APP_TITLE = os.getenv("APP_TITLE", "Chat with your PDF")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")
DEFAULT_OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5")
DEFAULT_REQUEST_TIMEOUT = float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "300"))
DEFAULT_TOP_K = int(os.getenv("RAG_TOP_K", "5"))
DEFAULT_SCORE_THRESHOLD = float(os.getenv("RAG_SCORE_THRESHOLD", "0.35"))
DEFAULT_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.1"))
DEFAULT_PERSIST_DIR = os.getenv("RAG_PERSIST_DIR", ".cache/rag_indexes")
DEFAULT_PERSIST_INDEX = os.getenv("RAG_PERSIST_INDEX", "1").lower() not in {"0", "false", "no"}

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
) -> Ollama:
    return Ollama(
        model=model_name,
        request_timeout=request_timeout,
        base_url=base_url,
        temperature=temperature,
    )


@st.cache_resource(show_spinner=False)
def load_embed_model(model_name: str) -> HuggingFaceEmbedding:
    # trust_remote_code is needed for some HF embedding models; safe for BGE models.
    return HuggingFaceEmbedding(model_name=model_name, trust_remote_code=True)


# -----------------------------
# Helpers
# -----------------------------
def reset_chat() -> None:
    st.session_state.messages = []
    gc.collect()


def clear_document() -> None:
    for key in (
        "retriever",
        "docstore",
        "llm",
        "active_file",
        "indexed_sig",
        "doc_stats",
        "index_source",
    ):
        st.session_state.pop(key, None)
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


def pick_default_model_index(models: list[str], preferred: str) -> int:
    if preferred in models:
        return models.index(preferred)
    for i, name in enumerate(models):
        if name.split(":")[0] == preferred:
            return i
    return 0


def _safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-") or "model"


def get_persist_dir(*, file_sig: str, embed_model_name: str) -> Path:
    digest = hashlib.sha256(f"{file_sig}::{embed_model_name}".encode("utf-8")).hexdigest()[:16]
    model_slug = _safe_slug(embed_model_name)
    return Path(DEFAULT_PERSIST_DIR) / f"{digest}-{model_slug}"


def get_index_for_file(
    *,
    file_sig: str,
    docs=None,
    embed_model_name: str,
    persist_index: bool = DEFAULT_PERSIST_INDEX,
):
    """Build, load, or reuse a vector index for the uploaded document."""
    cache = st.session_state.setdefault("index_cache", {})
    index_key = f"{file_sig}::{embed_model_name}::{int(persist_index)}"
    if index_key in cache:
        return cache[index_key], False

    embed_model = load_embed_model(embed_model_name)
    Settings.embed_model = embed_model
    Settings.chunk_size = 1024
    Settings.chunk_overlap = 128

    persist_dir = get_persist_dir(file_sig=file_sig, embed_model_name=embed_model_name)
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


def build_qa_prompt() -> PromptTemplate:
    qa_prompt_tmpl_str = (
        "You are a helpful assistant answering questions about an uploaded document.\n"
        "Use only the context below. If the context does not contain enough information to "
        "answer, reply with exactly: \"I don't know based on the uploaded document.\"\n"
        "Each context block starts with a citation tag like [S1 | file.pdf, page 4]. "
        "You must cite the blocks you use inline with their short tag, for example:\n"
        "\"DSPy is a framework for programming LLM pipelines [S1]. It introduces signatures, "
        "modules, and teleprompters [S2].\"\n"
        "Mention page numbers in prose when useful (e.g., \"on page 4 [S1]\").\n"
        "For overview or summary questions, synthesize the main themes across all "
        "provided context blocks instead of focusing on a single one.\n\n"
        "Context:\n"
        "---------------------\n"
        "{context_str}\n"
        "---------------------\n"
        "Question: {query_str}\n"
        "Answer (concise, grounded, with inline [S#] citations): "
    )
    return PromptTemplate(qa_prompt_tmpl_str)


def _node_id(node) -> str:
    return str(getattr(node, "node_id", None) or getattr(node, "id_", None) or id(node))


def _page_sort_value(metadata: dict) -> int:
    page = metadata.get("page_label") or metadata.get("page_number") or 0
    match = re.search(r"\d+", str(page))
    return int(match.group()) if match else 0


def sample_overview_nodes(docstore, max_chunks: int = 6) -> list[NodeWithScore]:
    """Pick evenly spaced chunks across the document to ground summaries."""
    if docstore is None:
        return []
    try:
        docs = list(docstore.docs.values())
    except Exception:
        return []
    if not docs:
        return []

    docs.sort(key=lambda d: _page_sort_value(getattr(d, "metadata", None) or {}))
    if len(docs) <= max_chunks:
        picked = docs
    else:
        step = (len(docs) - 1) / (max_chunks - 1)
        picked = [docs[round(i * step)] for i in range(max_chunks)]
    return [NodeWithScore(node=d, score=None) for d in picked]


class CitationPostprocessor(BaseNodePostprocessor):
    """Prefix each context block with an [S{n} | source, page] tag (without mutating the docstore)."""

    def _postprocess_nodes(self, nodes, query_bundle=None) -> list[NodeWithScore]:
        tagged: list[NodeWithScore] = []
        for i, node_with_score in enumerate(nodes, start=1):
            node = node_with_score.node
            metadata = dict(getattr(node, "metadata", None) or {})
            source = metadata.get("file_name") or metadata.get("source") or "document"
            page = metadata.get("page_label") or metadata.get("page_number")
            location = f"{source}, page {page}" if page else str(source)
            text = node.get_content() if hasattr(node, "get_content") else str(node)
            clone = TextNode(text=f"[S{i} | {location}] {text}", metadata=metadata)
            tagged.append(NodeWithScore(node=clone, score=node_with_score.score))
        return tagged


SUMMARY_PATTERN = re.compile(
    r"\b(summar(?:y|ize|ise|izing)|overview|main topics?|key points?|takeaways?|"
    r"what is (?:this|the) (?:document|pdf|paper) about|what'?s (?:this|the) (?:document|pdf|paper) about|"
    r"tl;?dr|outline|what does (?:this|the) (?:document|pdf|paper) cover)\b",
    re.IGNORECASE,
)

FOLLOWUP_PATTERN = re.compile(
    r"\b(it|its|it's|they|them|their|this|that|these|those|he|she|his|her|"
    r"also|too|else|more|what about|how about|and|but|why|elaborate|continue)\b",
    re.IGNORECASE,
)


def is_overview_query(question: str) -> bool:
    return bool(SUMMARY_PATTERN.search(question or ""))


def needs_history(question: str) -> bool:
    """Heuristic: should this question be rewritten using the chat history?"""
    q = (question or "").strip()
    if not q:
        return False
    words = re.findall(r"\w+", q)
    if len(words) <= 5:
        return True
    return len(words) <= 18 and bool(FOLLOWUP_PATTERN.search(q.lower()))


def condense_question(question: str, history: list[dict], llm: Ollama) -> str:
    """Rewrite a follow-up question into a standalone search query using recent chat turns."""
    relevant = [
        m
        for m in history
        if m.get("role") in ("user", "assistant")
        and not (
            m.get("role") == "assistant"
            and str(m.get("content", "")).startswith("Error")
        )
    ]
    recent = relevant[-6:]
    if not recent:
        return question
    lines = []
    for m in recent:
        role = "User" if m["role"] == "user" else "Assistant"
        text = " ".join(str(m.get("content", "")).split())
        if len(text) > 400:
            text = text[:400] + "..."
        lines.append(f"{role}: {text}")
    prompt = (
        "Rewrite the user's latest question as a standalone search query using the conversation "
        "for context. Resolve pronouns like 'it' or 'its' using the most recent user question and "
        "answer. Keep it short, preserve names and technical terms, and return only the rewritten "
        "question on a single line.\n\n"
        f"Conversation:\n{chr(10).join(lines)}\n\n"
        f"Latest question: {question}\nStandalone question:"
    )
    try:
        raw = str(llm.complete(prompt)).strip()
        first = raw.splitlines()[0].strip().strip("\"' ") if raw else ""
        lower = first.lower()
        for prefix in ("standalone question:", "search query:", "query:"):
            if lower.startswith(prefix):
                first = first.split(":", 1)[1].strip()
                break
        return first or question
    except Exception:
        return question


def retrieve_grounding_nodes(
    *,
    retriever,
    docstore,
    question: str,
    score_threshold: float,
    overview: bool,
) -> list[NodeWithScore]:
    """Retrieve top-k chunks, filter by relevance, and add document-wide context for summaries."""
    retrieved = retriever.retrieve(question)
    if score_threshold > 0:
        selected = SimilarityPostprocessor(similarity_cutoff=score_threshold).postprocess_nodes(retrieved)
    else:
        selected = list(retrieved)

    if overview:
        seen: set[str] = set()
        combined: list[NodeWithScore] = []
        # Keep the best few vector hits plus a small document-wide sample so the
        # prompt stays inside one context window on local CPU models.
        for node in list(selected)[:2] + sample_overview_nodes(docstore, max_chunks=4):
            key = _node_id(node.node)
            if key not in seen:
                combined.append(node)
                seen.add(key)
        return combined[:6]
    return selected


def build_doc_stats(docs=None, index=None) -> dict:
    pages = len(docs) if docs is not None else None
    chunks = None
    try:
        if index is not None:
            chunks = len(index.docstore.docs)
    except Exception:
        chunks = None
    total_chars = 0
    if docs is not None:
        for d in docs:
            try:
                total_chars += len(d.get_content() or "")
            except Exception:
                pass
    return {"pages": pages, "chunks": chunks, "chars": total_chars}


def build_source_payload(source_nodes) -> list[dict]:
    """Normalize source nodes for display and chat history."""
    source_payload = []
    for node in source_nodes or []:
        score = getattr(node, "score", None)
        score_str = f" (score: {score:.3f})" if isinstance(score, (float, int)) else ""
        source_name = "document"
        page_label = None
        try:
            metadata = node.metadata or {}
            source_name = metadata.get("file_name") or metadata.get("source") or source_name
            page_label = metadata.get("page_label") or metadata.get("page_number")
        except Exception:
            pass
        if page_label:
            source_name = f"{source_name} (page {page_label})"
        text = node.get_content() if hasattr(node, "get_content") else str(node)
        preview = " ".join(str(text).strip().split())
        if len(preview) > 500:
            preview = preview[:500] + "..."
        source_payload.append({"name": source_name, "score": score_str, "preview": preview})
    return source_payload


def _new_message(role: str, content: str, **extra: Any) -> dict:
    return {"id": uuid.uuid4().hex, "role": role, "content": content, **extra}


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

if "messages" not in st.session_state:
    reset_chat()

session_id = st.session_state.id


# -----------------------------
# Sidebar: upload + settings
# -----------------------------
with st.sidebar:
    st.header("Document")
    uploaded_file = st.file_uploader(
        "Upload a PDF",
        type="pdf",
        key=f"pdf_uploader_{st.session_state.uploader_key}",
    )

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

    ollama_ok, ollama_msg = check_ollama_status(DEFAULT_OLLAMA_BASE_URL)
    if ollama_ok:
        st.success(ollama_msg)
    else:
        st.warning(ollama_msg)

    if st.session_state.get("active_file"):
        st.info(f"Active document: {st.session_state['active_file']}")
        stats = st.session_state.get("doc_stats") or {}
        if stats:
            meta = []
            if stats.get("pages") is not None:
                meta.append(f"Pages: {stats.get('pages')}")
            if stats.get("chunks") is not None:
                meta.append(f"Chunks: {stats['chunks']}")
            if meta:
                st.caption(" | ".join(meta))
        if st.session_state.get("index_source"):
            st.caption(f"Index source: {st.session_state['index_source']}")
        if st.button("Remove document", width="stretch"):
            clear_document()
            st.rerun()

    if uploaded_file:
        file_bytes = uploaded_file.getvalue()
        file_hash = hashlib.sha256(file_bytes).hexdigest()[:16]
        file_sig = f"{uploaded_file.name}:{uploaded_file.size}:{file_hash}"
        selected_model = (llm_model or "").strip() or DEFAULT_OLLAMA_MODEL
        settings_sig = (
            f"{file_sig}|model={selected_model}|embed={DEFAULT_EMBED_MODEL}|top_k={top_k}|"
            f"base={DEFAULT_OLLAMA_BASE_URL}|temp={temperature}|persist={int(DEFAULT_PERSIST_INDEX)}"
        )

        if st.session_state.get("indexed_sig") != settings_sig:
            try:
                docs_cache = st.session_state.setdefault("docs_cache", {})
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

                            with st.spinner("Reading PDF..."):
                                loader = SimpleDirectoryReader(
                                    input_dir=temp_dir, required_exts=[".pdf"], recursive=False
                                )
                                docs = loader.load_data()
                        if not docs:
                            st.error(
                                "Could not read any content from the uploaded PDF. "
                                "If this is a scanned PDF, OCR is not supported in this demo."
                            )
                            st.stop()
                        docs_cache[file_sig] = docs

                    with st.spinner("Indexing document (first run may download the embedding model)..."):
                        index, loaded_from_disk = get_index_for_file(
                            file_sig=file_sig,
                            docs=docs,
                            embed_model_name=DEFAULT_EMBED_MODEL,
                            persist_index=DEFAULT_PERSIST_INDEX,
                        )

                Settings.embed_model = load_embed_model(DEFAULT_EMBED_MODEL)
                llm = load_llm(
                    selected_model,
                    DEFAULT_REQUEST_TIMEOUT,
                    DEFAULT_OLLAMA_BASE_URL,
                    temperature,
                )
                Settings.llm = llm

                st.session_state.retriever = index.as_retriever(similarity_top_k=top_k)
                st.session_state.docstore = index.docstore
                st.session_state.llm = llm
                st.session_state.active_file = uploaded_file.name
                st.session_state.indexed_sig = settings_sig
                st.session_state.doc_stats = build_doc_stats(docs, index=index)
                st.session_state.index_source = "disk cache" if loaded_from_disk else "built now"
                st.success(
                    "Loaded cached index. Ready to chat." if loaded_from_disk else "Document indexed. Ready to chat."
                )
            except Exception as e:
                st.error(f"Failed to index document: {e}")
                st.stop()

        display_pdf(uploaded_file)


# -----------------------------
# Main chat UI
# -----------------------------
hero_left, hero_right = st.columns([6, 1], vertical_alignment="bottom")
with hero_left:
    st.title(f":material/description: {APP_TITLE}")
    st.caption(
        "Local RAG demo powered by LlamaIndex + Ollama. Answers are grounded in the uploaded document."
    )
    with st.container(horizontal=True, gap="small"):
        st.badge("Local", icon=":material/lock:", color="green")
        st.badge("RAG", icon=":material/find_in_page:", color="blue")
        if st.session_state.get("active_file"):
            st.badge("Document ready", icon=":material/check_circle:", color="green")
        else:
            st.badge("No document", icon=":material/upload:", color="orange")
with hero_right:
    st.button("Clear chat", on_click=reset_chat, width="stretch", icon=":material/refresh:")

document_ready = "retriever" in st.session_state

if not document_ready and not st.session_state.messages:
    st.info(
        "Upload a PDF in the sidebar to get started. Once indexed, ask questions about its content.",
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

    history_before = list(st.session_state.messages)
    st.session_state.messages.append(_new_message("user", prompt))
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        source_payload: list[dict] = []
        search_query = prompt

        try:
            llm = st.session_state.llm
            if history_before and needs_history(prompt):
                search_query = condense_question(prompt, history_before, llm)

            overview = is_overview_query(search_query)
            selected_nodes = retrieve_grounding_nodes(
                retriever=st.session_state.retriever,
                docstore=st.session_state.get("docstore"),
                question=search_query,
                score_threshold=score_threshold,
                overview=overview,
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

    st.session_state.messages.append(
        _new_message(
            "assistant",
            full_response,
            sources=source_payload,
            rewritten_query=search_query if search_query != prompt else None,
        )
    )
    st.rerun()
