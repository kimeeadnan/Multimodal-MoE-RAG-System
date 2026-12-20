"""Streamlit UI for the Multimodal MoE-RAG system (M3DocVQA).

Pipeline: MoE router -> (Weaviate narrowing) -> ColPali + FAISS -> Qwen2-VL.
Answering needs a GPU + weights; the rest of the UI loads anywhere.

    streamlit run streamlit_app.py
"""

import re
from pathlib import Path

import jsonlines
import pandas as pd
import streamlit as st

from m3docrag.routing.moe_router import (
    decide_route,
    example_routing_cases,
    features_to_dict,
)
from m3docrag.utils.paths import LOCAL_DATA_DIR

st.set_page_config(page_title="Multimodal MoE-RAG", page_icon="📄", layout="wide")

EXPERT_COLOR = {"visual": "#7c3aed", "text": "#0ea5e9", "keyword": "#f59e0b"}


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Retrieval")
    n_pages = st.slider("Pages passed to VLM", 1, 6, 3)
    use_weaviate_router = st.checkbox("Weaviate narrowing for text/keyword", value=True)
    weaviate_top_k_docs = st.slider("Weaviate top-k docs", 5, 50, 20)

    with st.expander("Model & index settings", expanded=False):
        model_name = st.text_input("VQA model", value="Qwen2-VL-7B-Instruct")
        retrieval_adapter = st.text_input("ColPali adapter", value="colpali-v1.2")
        retrieval_backbone = st.text_input("ColPali backbone", value="colpaligemma-3b-pt-448-base")
        bits = st.selectbox("VQA bits", options=[4, 16], index=0)
        faiss_index_type = st.selectbox("FAISS index", ["ivfflat", "flatip", "ivfpq"], index=0)
        faiss_nprobe = st.slider("FAISS nprobe", 1, 64, 16)
        embedding_name = st.text_input("Embedding name", value="colpali_m3docvqa_dev")
        split = st.selectbox("Dataset split", ["dev", "train"], index=0)
        retrieval_device = st.selectbox(
            "ColPali device", ["cpu", "cuda"], index=0,
            help="cuda indexes uploads much faster but needs extra VRAM next to Qwen2-VL.",
        )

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
        retrieval_device=retrieval_device,
    )


@st.cache_data(show_spinner="Rendering pages…", max_entries=64)
def render_upload(name: str, data: bytes):
    from m3docrag.utils.pdf_render import render_image_file, render_pdf_pages

    if name.lower().endswith(".pdf"):
        return render_pdf_pages(data)
    return render_image_file(data)


def upload_doc_id(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).stem) or "document"


@st.cache_data(show_spinner=False)
def load_gold_examples(split: str, limit: int):
    path = Path(LOCAL_DATA_DIR) / "m3-docvqa" / "multimodalqa" / f"MMQA_{split}.jsonl"
    if not path.is_file():
        return [], None
    out = []
    with jsonlines.open(path) as reader:
        for i, obj in enumerate(reader):
            out.append(obj)
            if i + 1 >= limit:
                break
    return out, str(path)


# ---------------------------------------------------------------- header
st.title("📄 Multimodal MoE-RAG over documents")


tab_ask, tab_router, tab_results = st.tabs(["Ask", "Router playground", "Benchmark results"])

# ---------------------------------------------------------------- ask tab
with tab_ask:
    source_label = st.radio(
        "Search in", ["My documents", "M3DocVQA corpus"], horizontal=True, label_visibility="collapsed"
    )
    source = "uploaded" if source_label == "My documents" else "corpus"
    indexed = st.session_state.setdefault("indexed_docs", {})  # doc_id -> n_pages

    selected_gold = None
    if source == "uploaded":
        files = st.file_uploader(
            "Upload documents (PDF or images)",
            type=["pdf", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
        )
        docs = {}
        for f in files or []:
            try:
                docs[upload_doc_id(f.name)] = (f.name, render_upload(f.name, f.getvalue()))
            except Exception as e:
                st.error(f"Could not read {f.name}: {e}")

        # Forget documents the user removed from the uploader.
        for doc_id in [d for d in indexed if d not in docs]:
            indexed.pop(doc_id)
            svc = st.session_state.get("svc")
            if svc is not None:
                svc.remove_document(doc_id)

        if docs:
            for doc_id, (fname, pages) in docs.items():
                status = "✅ indexed" if doc_id in indexed else "⏳ not indexed"
                with st.expander(f"{fname} — {len(pages)} page(s) · {status}"):
                    thumbs = st.columns(min(len(pages), 6))
                    for i, img in enumerate(pages[:12]):
                        thumbs[i % len(thumbs)].image(img, caption=f"p{i}", width="stretch")
                    if len(pages) > 12:
                        st.caption(f"+{len(pages) - 12} more pages")

            pending = [d for d in docs if d not in indexed]
            if st.button(
                f"Index {len(pending)} document(s)" if pending else "All documents indexed",
                disabled=not pending,
            ):
                try:
                    with st.spinner("Loading models…"):
                        svc = get_service()
                    st.session_state["svc"] = svc
                    bar = st.progress(0.0, text="Embedding pages with ColPali…")
                    for i, doc_id in enumerate(pending):
                        svc.add_document(doc_id, docs[doc_id][1])
                        indexed[doc_id] = len(docs[doc_id][1])
                        bar.progress((i + 1) / len(pending), text=f"Indexed {doc_id}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Indexing failed: {e}")
        else:
            st.caption("Upload PDFs or page images, index them, then ask a question.")
        gold_examples = []
    else:
        gold_examples, gold_path = load_gold_examples(split, int(gold_load_limit))
        if use_gold_question and not gold_examples:
            st.caption("MMQA gold file not found (set LOCAL_DATA_DIR) — type a question instead.")
    if source == "corpus" and use_gold_question and gold_examples:
        labels = [f"{i}: {ex['question'][:90]}" for i, ex in enumerate(gold_examples)]
        idx = st.selectbox("Gold question", range(len(labels)), format_func=lambda i: labels[i])
        selected_gold = gold_examples[idx]

    question = st.text_area(
        "Question",
        height=90,
        placeholder="Ask a question about your documents…",
        value=selected_gold["question"] if selected_gold else "",
        disabled=selected_gold is not None,
        key=f"q_{selected_gold['qid'] if selected_gold else 'free'}",
    )

    if st.button("Answer", type="primary"):
        if not question.strip():
            st.warning("Type a question first.")
            st.stop()
        if source == "uploaded" and not indexed:
            st.warning("Upload and index at least one document first.")
            st.stop()
        try:
            with st.spinner("Routing → retrieving → generating…"):
                svc = get_service()
                st.session_state["svc"] = svc
                if source == "uploaded":
                    # Settings change -> new service instance: re-embed indexed docs into it.
                    for doc_id in indexed:
                        if doc_id not in svc.user_docid2embs and doc_id in docs:
                            svc.add_document(doc_id, docs[doc_id][1])
                out = svc.answer(question, n_retrieval_pages=n_pages, source=source)
        except Exception as e:
            st.error(f"Pipeline failed to load/run: {e}")
            st.caption(
                "Needs a CUDA GPU and model weights in LOCAL_MODEL_DIR"
                + (" (and the FAISS index for the corpus)." if source == "corpus" else ".")
            )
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
