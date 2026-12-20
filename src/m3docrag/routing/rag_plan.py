"""Turn a router decision into a retrieval plan (optionally narrowed by Weaviate)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, List, Optional

from loguru import logger

from .moe_router import RouterFeatures, decide_route

# If Weaviate returns fewer docs than this, the allow-list is too narrow to
# trust: fall back to unfiltered visual retrieval (avoids recall collapse).
MIN_DOCS_FOR_FILTER = 2


@dataclass(frozen=True)
class RetrievalPlan:
    expert: str
    reason: str
    features: RouterFeatures
    doc_ids_filter: Optional[List[str]] = None


def build_retrieval_plan(query: str) -> RetrievalPlan:
    expert, reason, features = decide_route(query)
    return RetrievalPlan(expert=expert, reason=reason, features=features)


def enrich_plan_with_weaviate_doc_ids(
    plan: RetrievalPlan,
    query: str,
    weaviate_client: Any,
    embed_model: Any,
    *,
    top_k_docs: int = 20,
    chunk_limit_multiplier: int = 3,
) -> RetrievalPlan:
    """For ``text`` / ``keyword`` routes, ask Weaviate for candidate doc_ids.

    ``visual`` routes and any failure leave the plan untouched (no filter).
    """
    if plan.expert == "visual" or weaviate_client is None:
        return plan

    from m3docrag.retrieval.weaviate_mmqa import search_bm25, search_dense

    limit = max(top_k_docs * chunk_limit_multiplier, top_k_docs)
    try:
        if plan.expert == "keyword":
            hits = search_bm25(weaviate_client, query, limit=limit)
        else:
            if embed_model is None:
                return plan
            hits = search_dense(weaviate_client, embed_model, query, limit=limit)
    except Exception as e:  # network / schema errors must not kill the QA loop
        logger.warning(f"Weaviate search failed ({plan.expert}); no doc filter: {e}")
        return replace(plan, reason=plan.reason + "|weaviate_error")

    doc_ids: List[str] = []
    seen = set()
    for h in hits:
        d = h.get("doc_id")
        if d and d not in seen:
            seen.add(d)
            doc_ids.append(d)
        if len(doc_ids) >= top_k_docs:
            break

    if len(doc_ids) < MIN_DOCS_FOR_FILTER:
        return replace(plan, reason=plan.reason + "|weaviate_too_few_docs")
    return replace(plan, doc_ids_filter=doc_ids)
