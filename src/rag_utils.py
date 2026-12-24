"""UI-independent RAG helpers: prompting, retrieval post-processing, and query rewriting.

Kept free of Streamlit imports so the logic can be unit-tested and reused by scripts.
"""

import hashlib
import math
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

from llama_index.core import PromptTemplate
from llama_index.core.postprocessor import SimilarityPostprocessor
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

MAX_OVERVIEW_VECTOR_HITS = 2
# Keep these in sync with the overview cap in retrieve_grounding_nodes.
MAX_OVERVIEW_SAMPLE = 4
MAX_OVERVIEW_CHUNKS = 6
DEFAULT_RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# 512-token chunks keep a top-5 prompt inside a 4096-token window (one LLM call).
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 64


def file_signature(name: str, data: bytes) -> str:
    """Stable identifier for an uploaded file: name + size + short content hash."""
    file_hash = hashlib.sha256(data).hexdigest()[:16]
    return f"{name}:{len(data)}:{file_hash}"


def safe_slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", value).strip("-") or "model"


def get_persist_dir(
    *,
    file_sig: str,
    embed_model_name: str,
    base_dir: str = ".cache/rag_indexes",
    chunk_sig: str = "",
) -> Path:
    """Directory used to persist the vector index for a file + embedding model + chunking."""
    digest = hashlib.sha256(
        f"{file_sig}::{embed_model_name}::{chunk_sig}".encode()
    ).hexdigest()[:16]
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


def reciprocal_rank_fusion(
    result_lists: list[list[NodeWithScore]], rrf_k: int = 60, normalize: bool = True
) -> list[NodeWithScore]:
    """Fuse several ranked result lists with Reciprocal Rank Fusion.

    RRF combines rankings (not raw scores), so BM25 and cosine similarity can be
    mixed safely. Scores are normalized to 0..1 by default for display.
    """
    fused_scores: dict[str, float] = {}
    node_map: dict[str, Any] = {}
    for results in result_lists:
        for rank, node_with_score in enumerate(results or [], start=1):
            key = _node_id(node_with_score.node)
            node_map[key] = node_with_score.node
            fused_scores[key] = fused_scores.get(key, 0.0) + 1.0 / (rrf_k + rank)
    if not fused_scores:
        return []

    ordered = sorted(fused_scores.items(), key=lambda item: item[1], reverse=True)
    top_score = ordered[0][1] or 1.0
    return [
        NodeWithScore(node=node_map[key], score=(score / top_score) if normalize else score)
        for key, score in ordered
    ]


class ThresholdRetriever:
    """Wrap a retriever and drop hits below a similarity score threshold."""

    def __init__(self, retriever, *, score_threshold: float = 0.35) -> None:
        self.retriever = retriever
        self.score_threshold = score_threshold

    def retrieve(self, question: str) -> list[NodeWithScore]:
        nodes = self.retriever.retrieve(question)
        if self.score_threshold > 0:
            nodes = SimilarityPostprocessor(
                similarity_cutoff=self.score_threshold
            ).postprocess_nodes(nodes)
        return list(nodes)


class MultiFileRetriever:
    """Query one retriever per uploaded document and fuse all hits with RRF."""

    def __init__(self, retrievers: list) -> None:
        self.retrievers = list(retrievers)

    def retrieve(self, question: str) -> list[NodeWithScore]:
        result_lists: list[list[NodeWithScore]] = []
        for retriever in self.retrievers:
            try:
                hits = retriever.retrieve(question)
            except Exception:
                continue
            if hits:
                result_lists.append(list(hits))
        return reciprocal_rank_fusion(result_lists)


class HybridRetriever:
    """Vector + BM25 retrieval fused with RRF.

    The relevance threshold is applied to the vector hits before fusion, so a
    question with no relevant vector match still returns nothing (keeping the
    "couldn't find relevant information" guardrail meaningful).
    """

    def __init__(
        self,
        vector_retriever,
        bm25_retriever,
        *,
        score_threshold: float = 0.35,
        top_k: int = 5,
        candidate_k: int | None = None,
        rrf_k: int = 60,
    ) -> None:
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.score_threshold = score_threshold
        self.top_k = top_k
        self.candidate_k = candidate_k or max(top_k * 3, top_k)
        self.rrf_k = rrf_k

    def retrieve(self, question: str) -> list[NodeWithScore]:
        vector_nodes = self.vector_retriever.retrieve(question)
        if self.score_threshold > 0:
            vector_nodes = SimilarityPostprocessor(
                similarity_cutoff=self.score_threshold
            ).postprocess_nodes(vector_nodes)
        if not vector_nodes:
            return []
        bm25_nodes = self.bm25_retriever.retrieve(question)
        fused = reciprocal_rank_fusion([vector_nodes, bm25_nodes], rrf_k=self.rrf_k)
        return fused[: self.candidate_k]


class CrossEncoderReranker:
    """Rerank candidate chunks with a local sentence-transformers cross-encoder."""

    def __init__(self, model_name: str = DEFAULT_RERANK_MODEL) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name)

    def postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: QueryBundle | None = None
    ) -> list[NodeWithScore]:
        nodes = list(nodes or [])
        if not nodes:
            return []
        query = getattr(query_bundle, "query_str", "") or ""
        pairs = [
            (
                query,
                n.node.get_content() if hasattr(n.node, "get_content") else str(n.node),
            )
            for n in nodes
        ]
        scores = self._model.predict(pairs)
        reranked = sorted(
            zip(nodes, scores, strict=False), key=lambda pair: float(pair[1]), reverse=True
        )
        # Cross-encoders output raw logits; squash them to 0..1 for readable UI scores.
        return [
            NodeWithScore(node=node.node, score=1.0 / (1.0 + math.exp(-float(score))))
            for node, score in reranked
        ]


SUMMARY_PATTERN = re.compile(
    r"\b(summar(?:y|ize|ise|izing)|overview|main topics?|key points?|takeaways?|"
    r"what is (?:this|the) (?:document|pdf|paper) about|what'?s (?:this|the) (?:document|pdf|paper) about|"
    r"tl;?dr|outline|what does (?:this|the) (?:document|pdf|paper) cover)\b",
    re.IGNORECASE,
)

FOLLOWUP_PATTERN = re.compile(
    r"^\s*(and|but|so|also|why|how so|what about|how about|what else|anything else|"
    r"elaborate|continue|go on|tell me more|explain more|more)\b"
    r"|\b(what about|how about|what else|anything else|tell me more|explain more|"
    r"go on|elaborate|continue)\b",
    re.IGNORECASE,
)

ANAPHORA_PATTERN = re.compile(
    r"\b(it|its|it's|they|them|their|this|that|these|those|he|she|his|her)\b",
    re.IGNORECASE,
)


def is_overview_query(question: str) -> bool:
    """True for summary/overview questions that need document-wide context."""
    return bool(SUMMARY_PATTERN.search(question or ""))


def needs_history(question: str) -> bool:
    """Heuristic: should this question be rewritten using the chat history?

    Errs on the side of standalone questions (e.g. "What is DSPy and what are its
    core abstractions?") to avoid an extra slow LLM call before every retrieval.
    """
    q = (question or "").strip()
    if not q:
        return False
    # Summary/overview requests are self-contained and need document-wide retrieval;
    # rewriting them from chat history can turn them into an unrelated question.
    if is_overview_query(q):
        return False
    words = re.findall(r"\w+", q)
    if FOLLOWUP_PATTERN.search(q):
        return True
    if len(words) <= 4:
        return True
    return len(words) <= 8 and bool(ANAPHORA_PATTERN.search(q))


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
    apply_threshold: bool = True,
    reranker=None,
    final_k: int | None = None,
) -> list[NodeWithScore]:
    """Retrieve top-k chunks, filter by relevance, optionally rerank, and add document-wide context for summaries."""
    retrieved = retriever.retrieve(question)
    if apply_threshold and score_threshold > 0:
        selected = SimilarityPostprocessor(similarity_cutoff=score_threshold).postprocess_nodes(retrieved)
    else:
        selected = list(retrieved)

    if reranker is not None and selected:
        selected = reranker.postprocess_nodes(selected, query_bundle=QueryBundle(query_str=question))

    if final_k is not None:
        selected = list(selected)[:final_k]

    if overview:
        docstores = (
            [store for store in docstore if store is not None]
            if isinstance(docstore, (list, tuple))
            else ([docstore] if docstore is not None else [])
        )
        # Split the document-wide sample across uploaded files so the prompt
        # stays inside one context window on local CPU models.
        per_store = max(1, MAX_OVERVIEW_SAMPLE // max(1, len(docstores))) if docstores else 0
        sampled: list[NodeWithScore] = []
        for store in docstores:
            sampled.extend(sample_overview_nodes(store, max_chunks=per_store))

        seen: set[str] = set()
        combined: list[NodeWithScore] = []
        # Keep the best few vector hits plus a small document-wide sample so the
        # prompt stays inside one context window on local CPU models.
        for node in list(selected)[:MAX_OVERVIEW_VECTOR_HITS] + sampled:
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


class AnswerCache:
    """Small in-memory LRU cache for generated answers keyed by question + settings."""

    def __init__(self, max_entries: int = 64) -> None:
        self.max_entries = max_entries
        self._items: OrderedDict[str, dict] = OrderedDict()

    def get(self, key: str):
        value = self._items.get(key)
        if value is not None:
            self._items.move_to_end(key)
        return value

    def put(self, key: str, value: dict) -> None:
        if self.max_entries <= 0:
            return
        self._items[key] = value
        self._items.move_to_end(key)
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()

    def __len__(self) -> int:
        return len(self._items)

    def __contains__(self, key: str) -> bool:
        return key in self._items


def answer_cache_key(
    *,
    documents_sig: str,
    question: str,
    model: str = "",
    history_sig: str = "",
    temperature: float = 0.0,
    top_k: int = 5,
    retrieval_mode: str = "hybrid",
    rerank: bool = False,
    rerank_model: str = "",
    score_threshold: float = 0.35,
) -> str:
    """Deterministic cache key that changes with documents, question, history, and settings."""
    parts = [
        f"docs={documents_sig}",
        f"q={' '.join((question or '').split()).lower()}",
        f"hist={history_sig}",
        f"model={model}",
        f"temp={temperature}",
        f"k={top_k}",
        f"mode={retrieval_mode}",
        f"rerank={int(bool(rerank))}:{rerank_model}",
        f"thr={score_threshold}",
    ]
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
