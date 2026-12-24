"""Retrieval (and optionally answer) evaluation harness for the local PDF RAG app.

Examples:
    python scripts/evaluate_rag.py
    python scripts/evaluate_rag.py --top-k 6 --threshold 0.35
    python scripts/evaluate_rag.py --generate --model llama3.2 --json eval/results.json

Retrieval-only mode is fast (no LLM calls). Pass --generate to also score answers for
keyword recall and inline [S#] citation compliance with a local Ollama model.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llama_index.core import (  # noqa: E402
    Settings,
    StorageContext,
    VectorStoreIndex,
    get_response_synthesizer,
    load_index_from_storage,
)
from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # noqa: E402
from llama_index.llms.ollama import Ollama  # noqa: E402
from llama_index.retrievers.bm25 import BM25Retriever  # noqa: E402

from src.pdf_loader import load_pdf_documents  # noqa: E402
from src.rag_utils import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_RERANK_MODEL,
    CitationPostprocessor,
    CrossEncoderReranker,
    HybridRetriever,
    build_qa_prompt,
    file_signature,
    get_persist_dir,
    is_overview_query,
    retrieve_grounding_nodes,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate retrieval and answers for the PDF RAG app.")
    parser.add_argument("--pdf", type=Path, default=ROOT / "docs" / "dspy.pdf", help="PDF to evaluate on.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "eval" / "dspy_golden.json",
        help="JSON list of {question, expected_pages, expected_keywords}.",
    )
    parser.add_argument("--top-k", type=int, default=int(os.getenv("RAG_TOP_K", "6")))
    parser.add_argument(
        "--threshold", type=float, default=float(os.getenv("RAG_SCORE_THRESHOLD", "0.35"))
    )
    parser.add_argument(
        "--embed-model",
        default=os.getenv("EMBED_MODEL", "BAAI/bge-large-en-v1.5"),
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["vector", "hybrid"],
        default=os.getenv("RAG_RETRIEVAL_MODE", "hybrid").strip().lower(),
        help="Vector-only retrieval or hybrid BM25 + vector fusion.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Rerank candidates with a local cross-encoder (downloads the model once).",
    )
    parser.add_argument(
        "--rerank-model",
        default=os.getenv("RAG_RERANK_MODEL", DEFAULT_RERANK_MODEL),
        help="Sentence-transformers cross-encoder used for reranking.",
    )
    parser.add_argument(
        "--persist-dir",
        default=os.getenv("RAG_PERSIST_DIR", ".cache/rag_indexes"),
        help="Local index cache directory (shared with the app).",
    )
    parser.add_argument("--no-persist", action="store_true", help="Do not read/write the local index cache.")
    parser.add_argument(
        "--generate",
        action="store_true",
        help="Also generate answers with Ollama and score keyword recall + citation compliance.",
    )
    parser.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "llama3.2"))
    parser.add_argument(
        "--base-url", default=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    )
    parser.add_argument(
        "--timeout", type=float, default=float(os.getenv("OLLAMA_REQUEST_TIMEOUT", "300"))
    )
    parser.add_argument("--json", type=Path, default=None, help="Optional path to write results as JSON.")
    return parser.parse_args()


def load_or_build_index(
    pdf_path: Path, embed_model_name: str, persist_dir: str, persist: bool
):
    data = pdf_path.read_bytes()
    file_sig = file_signature(pdf_path.name, data)
    chunk_size = int(os.getenv("RAG_CHUNK_SIZE", str(DEFAULT_CHUNK_SIZE)))
    chunk_overlap = int(os.getenv("RAG_CHUNK_OVERLAP", str(DEFAULT_CHUNK_OVERLAP)))
    chunk_sig = f"c{chunk_size}-o{chunk_overlap}"
    persist_path = get_persist_dir(
        file_sig=file_sig,
        embed_model_name=embed_model_name,
        base_dir=persist_dir,
        chunk_sig=chunk_sig,
    )

    embed_model = HuggingFaceEmbedding(model_name=embed_model_name, trust_remote_code=True)
    Settings.embed_model = embed_model
    Settings.chunk_size = chunk_size
    Settings.chunk_overlap = chunk_overlap

    if persist and persist_path.exists():
        storage_context = StorageContext.from_defaults(persist_dir=str(persist_path))
        try:
            index = load_index_from_storage(storage_context, embed_model=embed_model)
        except TypeError:
            index = load_index_from_storage(storage_context)
        return index, "disk cache"

    docs = load_pdf_documents(pdf_path)
    index = VectorStoreIndex.from_documents(docs, show_progress=False)
    if persist:
        persist_path.mkdir(parents=True, exist_ok=True)
        index.storage_context.persist(persist_dir=str(persist_path))
    return index, "built now"


def normalize_page(value) -> int | None:
    match = re.search(r"\d+", str(value or ""))
    return int(match.group()) if match else None


def keyword_recall(text: str, keywords: list[str]) -> tuple[float, list[str]]:
    if not keywords:
        return 1.0, []
    lowered = text.lower()
    missing = [kw for kw in keywords if kw.lower() not in lowered]
    return (len(keywords) - len(missing)) / len(keywords), missing


def main() -> int:
    args = parse_args()
    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    if not questions:
        print("No questions found in", args.questions)
        return 1

    index, index_source = load_or_build_index(
        args.pdf, args.embed_model, args.persist_dir, persist=not args.no_persist
    )
    candidate_k = max(args.top_k * 3, args.top_k)
    vector_retriever = index.as_retriever(similarity_top_k=candidate_k)
    if args.retrieval_mode == "hybrid":
        bm25_retriever = BM25Retriever.from_defaults(
            docstore=index.docstore, similarity_top_k=max(candidate_k, 10)
        )
        retriever = HybridRetriever(
            vector_retriever,
            bm25_retriever,
            score_threshold=args.threshold,
            top_k=args.top_k,
            candidate_k=candidate_k,
        )
    else:
        retriever = vector_retriever

    reranker = CrossEncoderReranker(args.rerank_model) if args.rerank else None

    llm = None
    if args.generate:
        llm = Ollama(
            model=args.model,
            base_url=args.base_url,
            request_timeout=args.timeout,
            temperature=0.1,
        )

    print(
        f"PDF: {args.pdf.name} | index: {index_source} | chunks: {len(index.docstore.docs)} | "
        f"top_k={args.top_k} threshold={args.threshold} mode={args.retrieval_mode} "
        f"rerank={'on' if args.rerank else 'off'} overview_aware=on"
    )
    if args.rerank:
        print(f"Rerank model: {args.rerank_model}")
    if args.generate:
        print(f"Generation enabled with Ollama model '{args.model}' at {args.base_url}")
    print()

    header = (
        f"{'#':>2}  {'overview':>8}  {'page_hit':>8}  {'kw_recall':>9}  {'chunks':>6}  "
        f"{'ms':>7}"
    )
    if args.generate:
        header += f"  {'ans_kw':>6}  {'cited':>5}  {'gen_ms':>8}"
    print(header)
    print("-" * len(header))

    results = []
    for i, item in enumerate(questions, start=1):
        question = item["question"]
        expected_pages = item.get("expected_pages") or []
        expected_keywords = item.get("expected_keywords") or []
        overview = is_overview_query(question)

        t0 = time.perf_counter()
        nodes = retrieve_grounding_nodes(
            retriever=retriever,
            docstore=index.docstore,
            question=question,
            score_threshold=args.threshold,
            overview=overview,
            apply_threshold=args.retrieval_mode != "hybrid",
            reranker=reranker if not overview else None,
            final_k=None if overview else args.top_k,
        )
        retrieval_ms = (time.perf_counter() - t0) * 1000

        pages: list[int] = []
        for node_with_score in nodes:
            metadata = getattr(node_with_score.node, "metadata", None) or {}
            page = normalize_page(metadata.get("page_label") or metadata.get("page_number"))
            if page is not None and page not in pages:
                pages.append(page)

        context_text = " ".join(
            n.node.get_content() if hasattr(n.node, "get_content") else str(n.node) for n in nodes
        )
        kw_recall, missing_keywords = keyword_recall(context_text, expected_keywords)
        page_hit = (
            any(page in expected_pages for page in pages) if expected_pages else None
        )

        row = {
            "question": question,
            "overview_query": overview,
            "expected_pages": expected_pages,
            "retrieved_pages": sorted(pages),
            "page_hit": page_hit,
            "keyword_recall": round(kw_recall, 3),
            "missing_keywords": missing_keywords,
            "chunks_retrieved": len(nodes),
            "retrieval_ms": round(retrieval_ms, 1),
        }

        line = (
            f"{i:>2}  {str(overview):>8}  "
            f"{(str(page_hit) if page_hit is not None else 'n/a'):>8}  "
            f"{kw_recall:>9.2f}  {len(nodes):>6}  {retrieval_ms:>7.1f}"
        )

        if args.generate and llm is not None:
            if not nodes:
                answer = ""
                gen_ms = 0.0
            else:
                tagged = CitationPostprocessor().postprocess_nodes(nodes)
                synthesizer = get_response_synthesizer(
                    llm=llm, streaming=False, text_qa_template=build_qa_prompt()
                )
                g0 = time.perf_counter()
                response = synthesizer.synthesize(question, nodes=tagged)
                gen_ms = (time.perf_counter() - g0) * 1000
                answer = str(response)

            answer_kw_recall, _ = keyword_recall(answer, expected_keywords)
            has_citation = bool(re.search(r"\[S\d+", answer)) if answer else False
            row.update(
                {
                    "answer": answer,
                    "answer_keyword_recall": round(answer_kw_recall, 3),
                    "has_inline_citation": has_citation,
                    "generation_ms": round(gen_ms, 1),
                }
            )
            line += f"  {answer_kw_recall:>6.2f}  {str(has_citation):>5}  {gen_ms:>8.1f}"

        print(line)
        results.append(row)

    scored = [r for r in results if r["page_hit"] is not None]
    page_hit_rate = (sum(1 for r in scored if r["page_hit"]) / len(scored)) if scored else 0.0
    mean_kw_recall = sum(r["keyword_recall"] for r in results) / len(results)
    mean_retrieval_ms = sum(r["retrieval_ms"] for r in results) / len(results)
    zero_context_rate = sum(1 for r in results if r["chunks_retrieved"] == 0) / len(results)

    summary = {
        "questions": len(results),
        "page_hit_rate_at_k": round(page_hit_rate, 3),
        "page_scored_questions": len(scored),
        "mean_keyword_recall": round(mean_kw_recall, 3),
        "mean_retrieval_ms": round(mean_retrieval_ms, 1),
        "zero_context_rate": round(zero_context_rate, 3),
    }
    if args.generate:
        gen_rows = [r for r in results if "answer" in r]
        if gen_rows:
            summary["mean_answer_keyword_recall"] = round(
                sum(r["answer_keyword_recall"] for r in gen_rows) / len(gen_rows), 3
            )
            summary["citation_compliance_rate"] = round(
                sum(1 for r in gen_rows if r["has_inline_citation"]) / len(gen_rows), 3
            )
            summary["mean_generation_ms"] = round(
                sum(r["generation_ms"] for r in gen_rows) / len(gen_rows), 1
            )

    print()
    print("Summary")
    print(f"  page hit rate @ {args.top_k}:    {summary['page_hit_rate_at_k']:.1%} "
          f"({sum(1 for r in scored if r['page_hit'])}/{len(scored)} page-scored questions)")
    print(f"  mean keyword recall:   {summary['mean_keyword_recall']:.1%}")
    print(f"  zero-context rate:     {summary['zero_context_rate']:.1%}")
    print(f"  mean retrieval time:   {summary['mean_retrieval_ms']:.1f} ms")
    if "mean_answer_keyword_recall" in summary:
        print(f"  answer keyword recall: {summary['mean_answer_keyword_recall']:.1%}")
        print(f"  citation compliance:   {summary['citation_compliance_rate']:.1%}")
        print(f"  mean generation time:  {summary['mean_generation_ms']:.1f} ms")

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": {
                "pdf": str(args.pdf),
                "questions": str(args.questions),
                "index_source": index_source,
                "embed_model": args.embed_model,
                "top_k": args.top_k,
                "score_threshold": args.threshold,
                "retrieval_mode": args.retrieval_mode,
                "rerank": args.rerank,
                "rerank_model": args.rerank_model if args.rerank else None,
                "generate": args.generate,
                "model": args.model if args.generate else None,
            },
            "summary": summary,
            "results": results,
        }
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"\nWrote JSON results to {args.json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
