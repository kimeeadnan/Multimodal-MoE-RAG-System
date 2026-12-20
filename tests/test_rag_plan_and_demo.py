"""Tests for RetrievalPlan building, Weaviate enrichment fallbacks and the CPU demo service."""

from __future__ import annotations

from m3docrag.retrieval.weaviate_mmqa import chunk_text
from m3docrag.routing import rag_plan
from m3docrag.routing.rag_plan import (
    build_retrieval_plan,
    enrich_plan_with_weaviate_doc_ids,
)
from m3docrag.serve.demo_service import DemoConfig, DemoM3DocVQAService


def test_visual_plan_is_never_filtered():
    plan = build_retrieval_plan("What is shown in the figure on page 2?")
    assert plan.expert == "visual"
    assert enrich_plan_with_weaviate_doc_ids(plan, "q", object(), None) is plan


def test_keyword_plan_gets_doc_filter(monkeypatch):
    import m3docrag.retrieval.weaviate_mmqa as w

    monkeypatch.setattr(
        w, "search_bm25", lambda c, q, limit: [{"doc_id": d} for d in ["a", "a", "b", "c"]]
    )
    plan = build_retrieval_plan("Who played Mr. Simms?")
    out = enrich_plan_with_weaviate_doc_ids(plan, "Who played Mr. Simms?", object(), None, top_k_docs=2)
    assert out.doc_ids_filter == ["a", "b"]


def test_weaviate_error_falls_back_to_no_filter(monkeypatch):
    import m3docrag.retrieval.weaviate_mmqa as w

    def boom(*a, **k):
        raise RuntimeError("down")

    monkeypatch.setattr(w, "search_bm25", boom)
    plan = build_retrieval_plan("Who played Mr. Simms?")
    out = enrich_plan_with_weaviate_doc_ids(plan, "x", object(), None)
    assert out.doc_ids_filter is None and out.reason.endswith("weaviate_error")


def test_too_few_docs_falls_back(monkeypatch):
    import m3docrag.retrieval.weaviate_mmqa as w

    monkeypatch.setattr(w, "search_bm25", lambda c, q, limit: [{"doc_id": "only"}])
    plan = build_retrieval_plan("Who played Mr. Simms?")
    out = enrich_plan_with_weaviate_doc_ids(plan, "x", object(), None)
    assert out.doc_ids_filter is None
    assert rag_plan.MIN_DOCS_FOR_FILTER > 1


def test_chunk_text_covers_input():
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = chunk_text(text, max_chars=200, overlap=20)
    assert all(len(c) <= 200 for c in chunks)
    assert chunks[0].startswith("w0") and chunks[-1].endswith("w999")


def test_demo_service_output_shape():
    svc = DemoM3DocVQAService(DemoConfig(n_retrieval_pages_default=3))
    out = svc.answer("Who directed Jaws?")
    assert out["router_expert"] == "keyword"
    assert len(out["page_retrieval_results"]) == 3
    assert len(out["page_images"]) == 3
    assert set(d for d, _, _ in out["page_retrieval_results_raw"]) <= set(out["router_doc_ids_filter"])
    assert abs(sum(out["router_features"]["gate_scores"].values()) - 1) < 1e-3
