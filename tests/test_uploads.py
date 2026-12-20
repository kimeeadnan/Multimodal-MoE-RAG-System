"""Uploaded-document path: PDF rendering and retrieval over user docs (fake models, no GPU)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from m3docrag.utils.pdf_render import render_image_file, render_pdf_pages


def _make_pdf(n_pages: int) -> bytes:
    pages = [Image.new("RGB", (200, 260), (i * 60 % 255, 120, 200)) for i in range(n_pages)]
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", save_all=True, append_images=pages[1:])
    return buf.getvalue()


def test_render_pdf_pages():
    imgs = render_pdf_pages(_make_pdf(3), dpi=72)
    assert len(imgs) == 3 and all(im.mode == "RGB" for im in imgs)


def test_render_image_file():
    buf = io.BytesIO()
    Image.new("RGB", (10, 10)).save(buf, format="PNG")
    assert render_image_file(buf.getvalue())[0].size == (10, 10)


def test_upload_index_and_answer():
    torch = pytest.importorskip("torch")
    from m3docrag.rag.multimodal import MultimodalRAGModel
    from m3docrag.serve.single_query_service import (
        SingleQueryConfig,
        SingleQueryM3DocVQAService,
    )

    class FakeRetrieval:
        """Each page embeds to 4 tokens of one-hot dim = page colour bucket."""

        model = torch.nn.Identity()

        def encode_images(self, images, batch_size=4, to_cpu=False, **_):
            out = []
            for im in images:
                v = torch.zeros(4, 8)
                v[:, im.getpixel((0, 0))[0] % 8] = 1.0
                out.append(v)
            return out

        def encode_queries(self, queries):
            q = torch.zeros(1, 2, 8)
            q[0, :, 4] = 1.0  # matches pages whose red channel % 8 == 4
            return q

        def retrieve(self, query, doc_embeds, doc_lens=None, to_cpu=True, return_top_1=False):
            q = self.encode_queries([query])[0]
            # MaxSim per page: [n_pages]
            return torch.einsum("qd,ptd->pqt", q, doc_embeds).max(-1).values.sum(-1)

    class FakeVQA:
        model = torch.nn.Identity()

        def generate(self, images, question):
            return f"{len(images)} pages"

    svc = SingleQueryM3DocVQAService.__new__(SingleQueryM3DocVQAService)
    svc.config = SingleQueryConfig(model_name_or_path="Qwen2-VL-7B-Instruct")
    svc.user_docid2embs, svc.user_doc_images = {}, {}
    svc.faiss_index = None
    svc.rag_model = MultimodalRAGModel(retrieval_model=FakeRetrieval(), vqa_model=FakeVQA())

    pages = [Image.new("RGB", (8, 8), (r, 0, 0)) for r in (1, 2, 4, 3)]  # page 2 matches
    assert svc.add_document("report", pages) == 4
    out = svc.answer("What is in the figure?", n_retrieval_pages=2, source="uploaded")
    assert out["page_retrieval_results_raw"][0][:2] == ("report", 2)
    assert out["pred_answer"] == "2 pages" and len(out["page_images"]) == 2
    assert out["router_expert"] == "visual"

    with pytest.raises(RuntimeError):
        svc.answer("x", source="corpus")
    svc.remove_document("report")
    with pytest.raises(RuntimeError):
        svc.answer("x", source="uploaded")
