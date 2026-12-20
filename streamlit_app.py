"""Streamlit UI for the Multimodal MoE-RAG system (M3DocVQA).

Two backends:
- Demo (CPU): real MoE router + mock retrieval/generation. Runs anywhere.
- Full pipeline (GPU): ColPali + FAISS + Weaviate + Qwen2-VL.

    streamlit run streamlit_app.py
"""

import os
from pathlib import Path

import jsonlines
import pandas as pd
import streamlit as st

from m3docrag.routing.moe_router import (
    EXPERTS,
    decide_route,
    example_routing_cases,
    features_to_dict,
)
from m3docrag.serve.demo_service import SAMPLE_EXAMPLES, DemoConfig, DemoM3DocVQAService
from m3docrag.utils.paths import LOCAL_DATA_DIR

st.set_page_config(page_title="Multimodal MoE-RAG", page_icon="📄", layout="wide")

EXPERT_COLOR = {"visual": "#7c3aed", "text": "#0ea5e9", "keyword": "#f59e0b"}
EXPERT_DESC = {
    "visual": "ColPali + FAISS over all page images (no narrowing)",
    "text": "Weaviate dense (BGE-small) → doc allow-list → ColPali",
    "keyword": "Weaviate BM25 → doc allow-list → ColPali",
}


def _gpu_available() -> bool:
    try:
        import torch

        return torch.cuda.is_available()
    except Exception:
        return False


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Backend")
    default_mode = os.getenv("M3DOCRAG_MODE", "gpu" if _gpu_available() else "demo")
    mode = st.radio(
        "Mode",
        ["Demo (CPU, mock models)", "Full pipeline (GPU)"],
        index=0 if default_mode == "demo" else 1,
    )
    demo_mode = mode.startswith("Demo")

    st.header("Retrieval")
    n_pages = st.slider("Pages passed to VLM", 1, 6, 3)
    use_weaviate_router = st.checkbox("Weaviate narrowing for text/keyword", value=True)
    weaviate_top_k_docs = st.slider("Weaviate top-k docs", 5, 50, 20)

    with st.expander("GPU pipeline settings", expanded=not demo_mode):
        model_name = st.text_input("VQA model", value="Qwen2-VL-7B-Instruct")
        retrieval_adapter = st.text_input("ColPali adapter", value="colpali-v1.2")
        retrieval_backbone = st.text_input("ColPali backbone", value="colpaligemma-3b-pt-448-base")
        bits = st.selectbox("VQA bits", options=[4, 16], index=0)
        faiss_index_type = st.selectbox("FAISS index", ["ivfflat", "flatip", "ivfpq"], index=0)
        faiss_nprobe = st.slider("FAISS nprobe", 1, 64, 16)
        embedding_name = st.text_input("Embedding name", value="colpali_m3docvqa_dev")
        split = st.selectbox("Dataset split", ["dev", "train"], index=0)

    st.header("Ground truth")
    use_gold_question = st.checkbox("Pick a gold question (enables metrics)", value=True)
    gold_load_limit = st.number_input("Max gold examples", 1, 10000, 300, step=50)


@st.cache_resource(show_spinner="Loading ColPali, FAISS and Qwen2-VL…")
def get_gpu_service(**kw):
    from m3docrag.serve.single_query_service import (
        SingleQueryConfig,
        SingleQueryM3DocVQAService,
    )

    return SingleQueryM3DocVQAService(SingleQueryConfig(**kw))


def get_service():
    if demo_mode:
        return DemoM3DocVQAService(
            DemoConfig(
                n_retrieval_pages_default=n_pages,
                use_weaviate_router=use_weaviate_router,
                weaviate_top_k_docs=weaviate_top_k_docs,
            )
        )
    return get_gpu_service(
        split=split,
        embedding_name=embedding_name,
        faiss_index_type=faiss_index_type,
        n_retrieval_pages_default=n_pages,
        faiss_nprobe=faiss_nprobe,
        use_weaviate_router=use_weaviate_router,
        weaviate_top_k_docs=weaviate_top_k_docs,
        model_name_or_path=model_name,
        retrieval_backbone_name_or_path=retrieval_backbone,
        retrieval_adapter_name_or_path=retrieval_adapter,
        bits=bits,
    )


@st.cache_data(show_spinner=False)
def load_gold_examples(split: str, limit: int):
    path = Path(LOCAL_DATA_DIR) / "m3-docvqa" / "multimodalqa" / f"MMQA_{split}.jsonl"
    if not path.is_file():
        return SAMPLE_EXAMPLES, None
    out = []
    with jsonlines.open(path) as reader:
        for i, obj in enumerate(reader):
            out.append(obj)
            if i + 1 >= limit:
                break
    return out, str(path)


# ---------------------------------------------------------------- header
st.title("📄 Multimodal MoE-RAG over documents")
st.caption("MoE router (visual / text / keyword) → ColPali + FAISS page retrieval → Qwen2-VL answer")

if demo_mode:
    st.info(
        "**Demo mode** — the MoE router is real; page retrieval, page images and the answer "
        "are mocked so the UI runs without a GPU, model weights or the dataset.",
        icon="🧪",
    )

cols = st.columns(3)
for c, e in zip(cols, EXPERTS):
    c.markdown(
        f"<div style='border-left:4px solid {EXPERT_COLOR[e]};padding:4px 10px'>"
        f"<b>{e}</b><br><span style='font-size:0.85em;opacity:0.75'>{EXPERT_DESC[e]}</span></div>",
        unsafe_allow_html=True,
    )
st.write("")

tab_ask, tab_router, tab_results = st.tabs(["Ask", "Router playground", "Benchmark results"])

# ---------------------------------------------------------------- ask tab
with tab_ask:
    gold_examples, gold_path = load_gold_examples(split, int(gold_load_limit))
    selected_gold = None
    if use_gold_question and gold_examples:
        if gold_path is None:
            st.caption("MMQA gold file not found — using built-in sample questions.")
        labels = [f"{i}: {ex['question'][:90]}" for i, ex in enumerate(gold_examples)]
        idx = st.selectbox("Gold question", range(len(labels)), format_func=lambda i: labels[i])
        selected_gold = gold_examples[idx]

    question = st.text_area(
        "Question",
        height=90,
        placeholder="Ask about the M3DocVQA documents…",
        value=selected_gold["question"] if selected_gold else "",
        disabled=selected_gold is not None,
        key=f"q_{selected_gold['qid'] if selected_gold else 'free'}",
    )

    if st.button("Answer", type="primary"):
        if not question.strip():
            st.warning("Type a question first.")
            st.stop()
        try:
            with st.spinner("Routing → retrieving → generating…"):
                out = get_service().answer(question, n_retrieval_pages=n_pages)
        except Exception as e:
            st.error(f"Pipeline failed to load/run: {e}")
            st.caption("No GPU / weights here? Switch to **Demo** mode in the sidebar.")
            st.stop()

        expert = out["router_expert"]
        a, b, c = st.columns([2, 1, 1])
        with a:
            st.subheader("Answer")
            st.markdown(f"#### {out['pred_answer']}")
        b.metric("Routed to", expert)
        b.caption(out["router_reason"])
        c.metric("Retrieval", f"{out['time_retrieval']:.2f}s")
        c.metric("Generation", f"{out['time_qa']:.2f}s")

        gates = out["router_features"].get("gate_scores") or {}
        if gates:
            st.markdown("**Gate scores**")
            st.bar_chart(pd.DataFrame({"gate": gates}), horizontal=True, height=150)

        st.subheader("Retrieved pages")
        imgs = out.get("page_images") or []
        if imgs:
            pcols = st.columns(len(imgs))
            for i, (pc, img, r) in enumerate(zip(pcols, imgs, out["page_retrieval_results"])):
                pc.image(img, caption=f"#{i+1} {r['doc_id']} p{r['page_idx']} · {r['score']:.2f}",
                         width="stretch")
        st.dataframe(pd.DataFrame(out["page_retrieval_results"]), hide_index=True)

        if selected_gold is not None:
            st.subheader("Gold & metrics")
            gold_answers = [str(x["answer"]) for x in selected_gold["answers"]]
            gold_docs = {s["doc_id"] for s in selected_gold.get("supporting_context", [])}
            m1, m2, m3 = st.columns(3)
            m1.markdown("**Gold answer(s)**")
            m1.write(gold_answers)
            try:
                from m3docrag.datasets.m3_docvqa.evaluate import (
                    eval_retrieval,
                    evaluate_predictions,
                )

                qid = selected_gold["qid"]
                gen, _ = evaluate_predictions({qid: out["pred_answer"].strip()}, {qid: gold_answers})
                m2.metric("list EM", f"{gen.get('list_em', 0):.2f}")
                m2.metric("list F1", f"{gen.get('list_f1', 0):.2f}")
                rec = eval_retrieval(
                    {qid: [list(r) for r in out["page_retrieval_results_raw"]]},
                    [selected_gold],
                    recall_levels=[1, 2, 4, 5, 10],
                )["average_recall_at_k"]
                m3.markdown("**Recall@k (doc-level)**")
                m3.json(rec)
            except Exception as e:
                m2.warning(f"Metrics unavailable: {e}")
            hit = [r["doc_id"] in gold_docs for r in out["page_retrieval_results"]]
            st.caption(f"Gold supporting docs: {sorted(gold_docs)} — retrieved hits: {hit}")

        with st.expander("Router diagnostics (raw)"):
            st.json(
                {
                    "router_expert": out["router_expert"],
                    "router_reason": out["router_reason"],
                    "router_doc_ids_filter": out["router_doc_ids_filter"],
                    "router_features": out["router_features"],
                }
            )

# ---------------------------------------------------------------- router tab
with tab_router:
    st.write("Type any question to see which expert the router picks and why (instant, no models).")
    q = st.text_input("Query", value="In the figure on page 3, how many bars are there?")
    if q.strip():
        e, reason, f = decide_route(q)
        st.markdown(
            f"→ <b style='color:{EXPERT_COLOR[e]}'>{e}</b> &nbsp; <code>{reason}</code>",
            unsafe_allow_html=True,
        )
        st.bar_chart(pd.DataFrame({"gate": f.gate_scores}), horizontal=True, height=150)
        st.json(features_to_dict(f))
    st.markdown("**Reference cases**")
    rows = []
    for case in example_routing_cases():
        e, reason, _ = decide_route(case["query"])
        rows.append({"query": case["query"], "expected": case["expected"], "routed": e,
                     "reason": reason, "ok": "✅" if e == case["expected"] else "❌"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------- results tab
with tab_results:
    st.write("Full M3DocVQA dev split (2,441 questions), ColPali v1.2 + FAISS ivfflat + Qwen2-VL-7B (4-bit), router on.")
    overall = pd.DataFrame(
        [
            {"run": "top-1 page", "list EM": 21.63, "list F1": 25.38, "R@1": 49.99, "R@2": 49.99, "R@4": 49.99},
            {"run": "top-3 pages", "list EM": 24.78, "list F1": 29.35, "R@1": 54.79, "R@2": 62.60, "R@4": 66.50},
        ]
    ).set_index("run")
    st.dataframe(overall)
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**F1 by modality (%)**")
        st.bar_chart(
            pd.DataFrame(
                {"top-1": [17.45, 21.17, 32.85], "top-3": [20.28, 24.33, 38.08]},
                index=["image", "table", "text"],
            ),
            stack=False,
        )
    with c2:
        st.markdown("**F1 by hop type (%)**")
        st.bar_chart(
            pd.DataFrame(
                {"top-1": [18.85, 29.75], "top-3": [20.99, 34.95]},
                index=["multi-hop", "single-hop"],
            ),
            stack=False,
        )
    st.caption("Source: PROGRESS_REPORT.md §10.")
