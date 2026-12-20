"""CPU-only demo backend for the Streamlit UI.

Runs the *real* MoE router, but replaces ColPali/FAISS retrieval and Qwen2-VL
generation with deterministic mock results and rendered placeholder page images.
Returns the same dict shape as ``SingleQueryM3DocVQAService.answer``.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from m3docrag.routing.moe_router import features_to_dict
from m3docrag.routing.rag_plan import build_retrieval_plan

DEMO_DOC_IDS = [f"demo_doc_{i:03d}" for i in range(40)]

SAMPLE_EXAMPLES: List[Dict[str, Any]] = [
    {
        "qid": "demo-1",
        "question": "Who directed the film that won Best Picture in 1998?",
        "answers": [{"answer": "James Cameron"}],
        "supporting_context": [{"doc_id": "demo_doc_007"}],
    },
    {
        "qid": "demo-2",
        "question": "What color is the logo shown in the image on the team's page?",
        "answers": [{"answer": "blue"}],
        "supporting_context": [{"doc_id": "demo_doc_013"}],
    },
    {
        "qid": "demo-3",
        "question": "Table 2: which quarter had the highest revenue?",
        "answers": [{"answer": "Q4"}],
        "supporting_context": [{"doc_id": "demo_doc_021"}],
    },
    {
        "qid": "demo-4",
        "question": "Describe why the treaty was considered a turning point for the region",
        "answers": [{"answer": "it ended the war"}],
        "supporting_context": [{"doc_id": "demo_doc_002"}],
    },
]


def _h(*parts: Any) -> int:
    return int(hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest(), 16)


@dataclass(frozen=True)
class DemoConfig:
    n_retrieval_pages_default: int = 3
    use_weaviate_router: bool = True
    weaviate_top_k_docs: int = 20


class DemoM3DocVQAService:
    is_demo = True

    def __init__(self, config: DemoConfig):
        self.config = config

    def _mock_doc_filter(self, query: str, expert: str) -> Optional[List[str]]:
        if not self.config.use_weaviate_router or expert == "visual":
            return None
        k = min(self.config.weaviate_top_k_docs, len(DEMO_DOC_IDS))
        ranked = sorted(DEMO_DOC_IDS, key=lambda d: _h(expert, query, d))
        return ranked[:k]

    def _mock_retrieve(self, query: str, n: int, allowed: Optional[List[str]]):
        pool = allowed or DEMO_DOC_IDS
        cands = []
        for d in pool:
            for p in range(4):
                cands.append((d, p, 18.0 + (_h(query, d, p) % 1000) / 100.0))
        cands.sort(key=lambda x: x[2], reverse=True)
        return [(d, p, round(s, 3)) for d, p, s in cands[:n]]

    @staticmethod
    def render_page(doc_id: str, page_idx: int, rank: int, score: float):
        from PIL import Image, ImageDraw

        w, h = 420, 560
        img = Image.new("RGB", (w, h), "white")
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, w - 1, h - 1], outline=(200, 200, 200))
        d.rectangle([24, 24, w - 24, 70], fill=(30, 64, 120))
        d.text((34, 38), f"{doc_id}  ·  page {page_idx}", fill="white")
        seed = _h(doc_id, page_idx)
        y = 92
        for i in range(14):
            line_w = 140 + (seed >> i) % 220
            d.rectangle([34, y, 34 + line_w, y + 7], fill=(215, 215, 215))
            y += 18
        if seed % 2:
            d.rectangle([34, y + 8, w - 34, y + 150], outline=(120, 120, 120))
            for j in range(5):
                bh = 20 + (seed >> (j * 3)) % 110
                d.rectangle([60 + j * 64, y + 150 - bh, 100 + j * 64, y + 148], fill=(90, 140, 200))
        d.text((34, h - 40), f"rank #{rank}   score {score:.2f}   (mock page)", fill=(120, 120, 120))
        return img

    def answer(self, query: str, *, n_retrieval_pages: Optional[int] = None) -> Dict[str, Any]:
        n = n_retrieval_pages or self.config.n_retrieval_pages_default
        plan = build_retrieval_plan(query)
        doc_filter = self._mock_doc_filter(query, plan.expert)

        t0 = time.perf_counter()
        results = self._mock_retrieve(query, n, doc_filter)
        t_ret = time.perf_counter() - t0

        pred = f"[demo] mock answer — real answer needs Qwen2-VL on GPU ({len(results)} page(s) retrieved)"
        return {
            "router_expert": plan.expert,
            "router_reason": plan.reason,
            "router_features": features_to_dict(plan.features),
            "router_doc_ids_filter": doc_filter,
            "page_retrieval_results_raw": results,
            "page_retrieval_results": [
                {"doc_id": d, "page_idx": p, "score": s} for d, p, s in results
            ],
            "page_images": [
                self.render_page(d, p, i + 1, s) for i, (d, p, s) in enumerate(results)
            ],
            "pred_answer": pred,
            "time_retrieval": t_ret,
            "time_qa": 0.0,
        }
