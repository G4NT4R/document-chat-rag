"""Unit tests for the UI-independent RAG helpers in src/rag_utils.py."""

import math
from pathlib import Path

import pytest
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from src.rag_utils import (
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
    reciprocal_rank_fusion,
    retrieve_grounding_nodes,
    sample_overview_nodes,
)


def make_node(text="content", page=None, score=0.8, node_id=None, file_name="paper.pdf"):
    metadata = {"file_name": file_name}
    if page is not None:
        metadata["page_label"] = str(page)
    kwargs = {"id_": node_id} if node_id else {}
    node = TextNode(text=text, metadata=metadata, **kwargs)
    return NodeWithScore(node=node, score=score)


class FakeDocstore:
    def __init__(self, nodes):
        base_nodes = [n.node if isinstance(n, NodeWithScore) else n for n in nodes]
        self.docs = {n.node_id: n for n in base_nodes}


class FakeRetriever:
    def __init__(self, nodes):
        self.nodes = nodes
        self.queries = []

    def retrieve(self, question):
        self.queries.append(question)
        return list(self.nodes)


class FakeLLM:
    def __init__(self, response="", error=None):
        self.response = response
        self.error = error
        self.prompts = []

    def complete(self, prompt):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return self.response


class FakeReranker:
    def __init__(self, scores):
        self.scores = scores
        self.queries = []

    def postprocess_nodes(self, nodes, query_bundle=None):
        self.queries.append(getattr(query_bundle, "query_str", None))
        ordered = sorted(
            nodes,
            key=lambda n: self.scores.get(n.node.get_content(), 0.0),
            reverse=True,
        )
        return [
            NodeWithScore(node=n.node, score=self.scores.get(n.node.get_content(), 0.0))
            for n in ordered
        ]


class FakeCrossEncoder:
    def __init__(self, scores_by_pair):
        self.scores_by_pair = scores_by_pair
        self.calls = []

    def predict(self, pairs):
        self.calls.append(pairs)
        return [self.scores_by_pair.get(text, 0.0) for _, text in pairs]


def test_pick_default_model_index_exact_tag_and_fallback():
    models = ["llama3.2:latest", "qwen2.5:7b"]
    assert pick_default_model_index(models, "llama3.2:latest") == 0
    assert pick_default_model_index(models, "llama3.2") == 0
    assert pick_default_model_index(models, "qwen2.5") == 1
    assert pick_default_model_index(models, "missing-model") == 0


def test_file_signature_is_deterministic_and_content_sensitive():
    sig_a = file_signature("paper.pdf", b"same bytes")
    sig_b = file_signature("paper.pdf", b"same bytes")
    sig_c = file_signature("paper.pdf", b"other bytes")
    sig_d = file_signature("other.pdf", b"same bytes")
    assert sig_a == sig_b
    assert sig_a != sig_c
    assert sig_a != sig_d
    assert sig_a.startswith("paper.pdf:10:")


def test_get_persist_dir_is_stable_and_model_specific(tmp_path):
    sig = file_signature("paper.pdf", b"hello")
    dir_a = get_persist_dir(file_sig=sig, embed_model_name="BAAI/bge-large-en-v1.5", base_dir=str(tmp_path))
    dir_b = get_persist_dir(file_sig=sig, embed_model_name="BAAI/bge-large-en-v1.5", base_dir=str(tmp_path))
    dir_c = get_persist_dir(file_sig=sig, embed_model_name="other/model", base_dir=str(tmp_path))
    dir_chunked = get_persist_dir(
        file_sig=sig,
        embed_model_name="BAAI/bge-large-en-v1.5",
        base_dir=str(tmp_path),
        chunk_sig="c512-o64",
    )
    assert dir_chunked != dir_a
    assert dir_a == dir_b
    assert dir_a != dir_c
    assert dir_a.parent == tmp_path
    assert Path(dir_a).name.endswith("-BAAI-bge-large-en-v1.5")
    assert "/" not in dir_a.name


def test_is_overview_query_detects_summary_questions():
    assert is_overview_query("Summarize this document in 5 bullet points.")
    assert is_overview_query("What is this PDF about?")
    assert is_overview_query("Give me the main topics covered")
    assert is_overview_query("TL;DR")
    assert not is_overview_query("What is DSPy?")
    assert not is_overview_query("Define natural language signatures.")
    assert not is_overview_query("")


def test_needs_history_heuristics():
    assert needs_history("What about its limitations?")
    assert needs_history("Why?")
    assert needs_history("And how does it compile?")
    assert needs_history("How does it work?")
    assert not needs_history("")
    assert not needs_history("What is DSPy and what are its core abstractions?")
    assert not needs_history("Explain bootstrapping optimizers in detail")
    assert not needs_history("Summarize this document in 3 bullet points.")
    assert not needs_history("What is this document about?")
    assert not needs_history(
        "Describe the GSM8K math word problem experiments reported in section five of the paper."
    )


def test_condense_question_rewrites_and_skips_error_turns():
    history = [
        {"role": "user", "content": "What is DSPy?"},
        {"role": "assistant", "content": "Error while generating a response: timed out"},
        {"role": "assistant", "content": "DSPy is a programming model for LM pipelines."},
    ]
    llm = FakeLLM(response="Standalone question: What are DSPy's limitations?\n")
    result = condense_question("What about its limitations?", history, llm)
    assert result == "What are DSPy's limitations?"
    assert len(llm.prompts) == 1
    prompt = llm.prompts[0]
    assert "What is DSPy?" in prompt
    assert "DSPy is a programming model" in prompt
    assert "Error while generating" not in prompt


def test_condense_question_falls_back_to_original_on_error_or_no_history():
    history = [{"role": "user", "content": "What is DSPy?"}]
    failing = FakeLLM(error=RuntimeError("ollama offline"))
    assert condense_question("What about its limitations?", history, failing) == "What about its limitations?"

    unused = FakeLLM(response="should not be called")
    assert condense_question("What about its limitations?", [], unused) == "What about its limitations?"
    assert unused.prompts == []


def test_citation_postprocessor_tags_without_mutating_original_node():
    original = make_node(text="DSPy introduces modules.", page=4, score=0.75)
    result = CitationPostprocessor().postprocess_nodes([original, make_node(text="No page")])
    assert result[0].node.get_content() == "[S1 | paper.pdf, page 4] DSPy introduces modules."
    assert result[0].score == 0.75
    assert result[0].node.metadata["page_label"] == "4"
    assert result[1].node.get_content() == "[S2 | paper.pdf] No page"
    assert original.node.get_content() == "DSPy introduces modules."


def test_sample_overview_nodes_sorts_and_samples_evenly():
    pages = [5, 1, 9, 4, 2, 10, 7, 3, 8, 6]
    nodes = [make_node(text=f"page {p}", page=p, node_id=f"p{p}") for p in pages]
    picked = sample_overview_nodes(FakeDocstore(nodes), max_chunks=4)
    picked_pages = [n.metadata["page_label"] for n in picked]
    assert picked_pages == ["1", "4", "7", "10"]
    assert all(n.score is None for n in picked)


def test_sample_overview_nodes_handles_missing_or_small_docstores():
    assert sample_overview_nodes(None) == []
    nodes = [make_node(page=2, node_id="b"), make_node(page=1, node_id="a")]
    picked = sample_overview_nodes(FakeDocstore(nodes), max_chunks=6)
    assert [n.metadata["page_label"] for n in picked] == ["1", "2"]


def test_retrieve_grounding_nodes_applies_score_threshold():
    retriever = FakeRetriever(
        [
            make_node(text="high", score=0.8, node_id="a"),
            make_node(text="low", score=0.2, node_id="b"),
            make_node(text="mid", score=0.5, node_id="c"),
        ]
    )
    selected = retrieve_grounding_nodes(
        retriever=retriever, docstore=None, question="q", score_threshold=0.35, overview=False
    )
    assert [n.node.node_id for n in selected] == ["a", "c"]

    unfiltered = retrieve_grounding_nodes(
        retriever=retriever, docstore=None, question="q", score_threshold=0.0, overview=False
    )
    assert len(unfiltered) == 3


def test_retrieve_grounding_nodes_overview_combines_and_dedupes():
    vector_nodes = [
        make_node(text=f"hit {i}", page=20 + i, score=0.9 - i * 0.05, node_id=f"v{i}")
        for i in range(5)
    ]
    doc_nodes = [make_node(text=f"page {p}", page=p, node_id=f"d{p}") for p in range(1, 11)]
    docstore = FakeDocstore(doc_nodes + [n.node for n in vector_nodes])
    retriever = FakeRetriever(vector_nodes)

    selected = retrieve_grounding_nodes(
        retriever=retriever, docstore=docstore, question="Summarize", score_threshold=0.35, overview=True
    )
    ids = [n.node.node_id for n in selected]
    assert len(ids) == 6
    assert len(ids) == len(set(ids))
    assert ids[:2] == ["v0", "v1"]
    # Docstore has 15 pages (1-10 and 20-24), so the 4 evenly spaced samples are
    # pages 1, 6, 10, and 24 (the last one is v4, already excluded from the first two hits).
    assert set(ids[2:]) == {"d1", "d6", "d10", "v4"}


def test_retrieve_grounding_nodes_overview_keeps_sample_when_threshold_filters_all():
    vector_nodes = [make_node(text="weak", page=20, score=0.1, node_id="v0")]
    doc_nodes = [make_node(text=f"page {p}", page=p, node_id=f"d{p}") for p in range(1, 11)]
    selected = retrieve_grounding_nodes(
        retriever=FakeRetriever(vector_nodes),
        docstore=FakeDocstore(doc_nodes),
        question="Summarize",
        score_threshold=0.35,
        overview=True,
    )
    assert {n.node.node_id for n in selected} == {"d1", "d4", "d7", "d10"}


def test_build_source_payload_formats_name_score_and_preview():
    node = make_node(text="  hello \n  world  ", page=7, score=0.8)
    payload = build_source_payload([node])
    assert payload == [
        {"name": "paper.pdf (page 7)", "score": " (score: 0.800)", "preview": "hello world"}
    ]

    long_node = make_node(text="x" * 600, page=None, score=None)
    long_node.node.metadata.pop("file_name", None)
    long_payload = build_source_payload([long_node])[0]
    assert long_payload["name"] == "document"
    assert long_payload["score"] == ""
    assert long_payload["preview"].endswith("...")
    assert len(long_payload["preview"]) == 503


def test_build_source_payload_handles_empty_input():
    assert build_source_payload(None) == []
    assert build_source_payload([]) == []


def test_build_doc_stats():
    class FakeDoc:
        def __init__(self, text):
            self.text = text

        def get_content(self):
            return self.text

    class FakeIndex:
        def __init__(self):
            self.docstore = FakeDocstore([make_node(node_id=f"n{i}") for i in range(3)])

    stats = build_doc_stats(docs=[FakeDoc("abcd"), FakeDoc("efg")], index=FakeIndex())
    assert stats == {"pages": 2, "chunks": 3, "chars": 7}

    assert build_doc_stats() == {"pages": None, "chunks": None, "chars": 0}


def test_build_qa_prompt_has_expected_placeholders_and_citation_rules():
    template = build_qa_prompt().get_template()
    assert "{context_str}" in template
    assert "{query_str}" in template
    assert "[S1" in template
    assert "I don't know based on the uploaded document." in template


def test_reciprocal_rank_fusion_merges_and_normalizes():
    first = [make_node(text="a", node_id="a"), make_node(text="b", node_id="b")]
    second = [make_node(text="b", node_id="b"), make_node(text="c", node_id="c")]
    fused = reciprocal_rank_fusion([first, second], rrf_k=60)

    ids = [n.node.node_id for n in fused]
    assert ids == ["b", "a", "c"]
    assert fused[0].score == 1.0
    assert fused[0].score > fused[1].score > fused[2].score
    assert reciprocal_rank_fusion([]) == []


def test_reciprocal_rank_fusion_can_keep_raw_scores():
    first = [make_node(node_id="a"), make_node(node_id="b")]
    fused = reciprocal_rank_fusion([first], rrf_k=60, normalize=False)
    assert fused[0].score == 1 / 61
    assert fused[1].score == 1 / 62


def test_hybrid_retriever_fuses_vector_and_bm25_hits():
    vector = FakeRetriever(
        [
            make_node(text="v", score=0.8, node_id="v"),
            make_node(text="w", score=0.6, node_id="w"),
        ]
    )
    bm25 = FakeRetriever(
        [
            make_node(text="w", score=1.0, node_id="w"),
            make_node(text="x", score=0.5, node_id="x"),
        ]
    )
    retriever = HybridRetriever(vector, bm25, score_threshold=0.35, top_k=3, candidate_k=10)

    result = retriever.retrieve("question")

    assert [n.node.node_id for n in result][0] == "w"
    assert {n.node.node_id for n in result} == {"v", "w", "x"}
    assert result[0].score == 1.0
    assert vector.queries == ["question"]
    assert bm25.queries == ["question"]


def test_hybrid_retriever_returns_nothing_when_vector_hits_are_weak():
    vector = FakeRetriever([make_node(text="weak", score=0.1, node_id="v")])
    bm25 = FakeRetriever([make_node(text="exact", score=1.0, node_id="x")])
    retriever = HybridRetriever(vector, bm25, score_threshold=0.35, top_k=3)

    assert retriever.retrieve("question") == []
    assert bm25.queries == []


def test_hybrid_retriever_caps_candidates_at_three_times_top_k():
    vector = FakeRetriever([make_node(node_id=f"v{i}", score=0.9) for i in range(4)])
    bm25 = FakeRetriever([make_node(node_id=f"b{i}") for i in range(4)])
    retriever = HybridRetriever(vector, bm25, score_threshold=0.0, top_k=2)

    assert len(retriever.retrieve("question")) == 6


def test_cross_encoder_reranker_orders_by_predicted_score():
    reranker = CrossEncoderReranker.__new__(CrossEncoderReranker)
    reranker.model_name = "fake"
    reranker._model = FakeCrossEncoder({"low": 0.1, "high": 0.9, "mid": 0.5})
    nodes = [
        make_node(text="low", node_id="l"),
        make_node(text="high", node_id="h"),
        make_node(text="mid", node_id="m"),
    ]

    result = reranker.postprocess_nodes(nodes, query_bundle=QueryBundle(query_str="q"))

    assert [n.node.node_id for n in result] == ["h", "m", "l"]
    assert [n.score for n in result] == pytest.approx(
        [1 / (1 + math.exp(-s)) for s in (0.9, 0.5, 0.1)]
    )
    assert reranker._model.calls == [[("q", "low"), ("q", "high"), ("q", "mid")]]
    assert reranker.postprocess_nodes([], None) == []


def test_retrieve_grounding_nodes_reranks_then_cuts_to_final_k():
    retriever = FakeRetriever(
        [
            make_node(text="a", score=0.9, node_id="a"),
            make_node(text="b", score=0.8, node_id="b"),
            make_node(text="c", score=0.7, node_id="c"),
        ]
    )
    reranker = FakeReranker({"a": 0.2, "b": 0.9, "c": 0.5})

    selected = retrieve_grounding_nodes(
        retriever=retriever,
        docstore=None,
        question="q",
        score_threshold=0.35,
        overview=False,
        reranker=reranker,
        final_k=2,
    )

    assert [n.node.node_id for n in selected] == ["b", "c"]
    assert reranker.queries == ["q"]


def test_retrieve_grounding_nodes_can_skip_threshold_for_prefiltered_hybrid():
    retriever = FakeRetriever([make_node(text="fused", score=0.02, node_id="a")])

    selected = retrieve_grounding_nodes(
        retriever=retriever,
        docstore=None,
        question="q",
        score_threshold=0.35,
        overview=False,
        apply_threshold=False,
        final_k=5,
    )

    assert [n.node.node_id for n in selected] == ["a"]


class FlakyRetriever:
    def retrieve(self, question):
        raise RuntimeError("retriever failed")


def test_threshold_retriever_filters_low_scores_and_zero_disables_filter():
    base = FakeRetriever(
        [make_node(score=0.8, node_id="a"), make_node(score=0.2, node_id="b")]
    )

    assert [n.node.node_id for n in ThresholdRetriever(base, score_threshold=0.35).retrieve("q")] == ["a"]
    assert len(ThresholdRetriever(base, score_threshold=0.0).retrieve("q")) == 2


def test_multi_file_retriever_fuses_hits_and_skips_failures():
    first = FakeRetriever([make_node(text="first", score=0.9, node_id="a")])
    second = FakeRetriever(
        [
            make_node(text="shared", score=0.8, node_id="s1"),
            make_node(text="second", score=0.7, node_id="b"),
        ]
    )
    third = FakeRetriever([make_node(text="shared too", score=0.8, node_id="s2")])
    retriever = MultiFileRetriever([first, FlakyRetriever(), second, third, FakeRetriever([])])

    hits = retriever.retrieve("question")

    assert {n.node.node_id for n in hits} == {"a", "b", "s1", "s2"}
    assert hits[0].score == 1.0
    assert all(0 < n.score <= 1.0 for n in hits)
    assert MultiFileRetriever([]).retrieve("q") == []


def test_retrieve_grounding_nodes_overview_samples_each_docstore():
    store_a = FakeDocstore(
        [make_node(text=f"a{p}", page=p, node_id=f"a{p}", file_name="a.pdf") for p in range(1, 11)]
    )
    store_b = FakeDocstore(
        [make_node(text=f"b{p}", page=p, node_id=f"b{p}", file_name="b.pdf") for p in range(1, 11)]
    )
    vector_nodes = [make_node(text="hit", page=3, score=0.9, node_id="va", file_name="a.pdf")]

    selected = retrieve_grounding_nodes(
        retriever=FakeRetriever(vector_nodes),
        docstore=[store_a, store_b],
        question="Summarize both documents",
        score_threshold=0.35,
        overview=True,
    )

    ids = [n.node.node_id for n in selected]
    assert len(ids) == 5
    assert len(ids) == len(set(ids))
    assert "va" in ids
    assert "a1" in ids and "a10" in ids
    assert "b1" in ids and "b10" in ids


def test_answer_cache_key_changes_with_settings_and_normalizes_question():
    base = dict(
        documents_sig="a.pdf:1:abc",
        question="What is DSPy?",
        model="llama3.2",
        history_sig="",
        temperature=0.1,
        top_k=5,
        retrieval_mode="hybrid",
        rerank=True,
        rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
        score_threshold=0.35,
    )
    key = answer_cache_key(**base)
    assert key == answer_cache_key(**{**base, "question": "  what   is dspy? "})
    assert key == answer_cache_key(**base)
    for field, value in [
        ("question", "What is Lance?"),
        ("top_k", 6),
        ("rerank", False),
        ("retrieval_mode", "vector"),
        ("model", "llama3.1"),
        ("documents_sig", "b.pdf:1:def"),
        ("history_sig", "user:hi"),
        ("score_threshold", 0.5),
    ]:
        assert answer_cache_key(**{**base, field: value}) != key


def test_answer_cache_is_lru_bounded_and_can_be_cleared():
    cache = AnswerCache(max_entries=2)
    cache.put("a", {"content": "A"})
    cache.put("b", {"content": "B"})
    assert cache.get("a") == {"content": "A"}  # "a" becomes most recently used
    cache.put("c", {"content": "C"})

    assert "b" not in cache
    assert cache.get("b") is None
    assert len(cache) == 2
    assert cache.get("a") == {"content": "A"}
    assert cache.get("c") == {"content": "C"}

    cache.clear()
    assert len(cache) == 0
    assert AnswerCache(max_entries=0).get("x") is None
    empty = AnswerCache(max_entries=0)
    empty.put("x", {"content": "X"})
    assert len(empty) == 0


def test_ollama_llm_uses_configured_context_window_and_options():
    pytest.importorskip("llama_index.llms.ollama")
    from llama_index.llms.ollama import Ollama

    llm = Ollama(
        model="llama3.2",
        context_window=4096,
        keep_alive="30m",
        additional_kwargs={"num_predict": 512},
    )
    options = llm._model_kwargs
    assert options["num_ctx"] == 4096
    assert options["num_predict"] == 512
    assert llm.keep_alive == "30m"
