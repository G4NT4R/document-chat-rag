"""UI-independent RAG helpers: prompting, retrieval post-processing, and query rewriting.

Kept free of Streamlit imports so the logic can be unit-tested and reused by scripts.
"""

import hashlib
import re
from pathlib import Path
from typing import Any

from llama_index.core import PromptTemplate
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, TextNode

MAX_OVERVIEW_VECTOR_HITS = 2
MAX_OVERVIEW_SAMPLE = 4
MAX_OVERVIEW_CHUNKS = 6


def file_signature(name: str, data: bytes) -> str:
    """Stable identifier for an uploaded file: name + size + short content hash."""
    file_hash = hashlib.sha256(data).hexdigest()[:16]
    return f"{name}:{len(data)}:{file_hash}"


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-") or "model"


def get_persist_dir(
    *, file_sig: str, embed_model_name: str, base_dir: str = ".cache/rag_indexes"
) -> Path:
    """Directory used to persist the vector index for a file + embedding model pair."""
    digest = hashlib.sha256(f"{file_sig}::{embed_model_name}".encode()).hexdigest()[:16]
    return Path(base_dir) / f"{digest}-{safe_slug(embed_model_name)}"


def pick_default_model_index(models: list[str], preferred: str) -> int:
    """Index of the preferred model in ``models``, matching ``name`` or ``name:tag``."""
    if preferred in models:
        return models.index(preferred)
    for i, name in enumerate(models):
        if name.split(":")[0] == preferred:
            return i
    return 0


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
    """True for summary/overview questions that need document-wide context."""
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


def condense_question(question: str, history: list[dict], llm: Any) -> str:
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
        for node in list(selected)[:MAX_OVERVIEW_VECTOR_HITS] + sample_overview_nodes(
            docstore, max_chunks=MAX_OVERVIEW_SAMPLE
        ):
            key = _node_id(node.node)
            if key not in seen:
                combined.append(node)
                seen.add(key)
        return combined[:MAX_OVERVIEW_CHUNKS]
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
