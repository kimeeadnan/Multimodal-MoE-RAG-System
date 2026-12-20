"""Eval exporter: per hop-type / question-type entries must carry their own scores."""

from __future__ import annotations

import json

from m3docrag.datasets.m3_docvqa.evaluate import evaluate_prediction_file


def test_per_type_scores_are_not_duplicated(tmp_path, capsys):
    gold = [
        {"qid": "a", "answers": [{"answer": "Paris", "modality": "text"}],
         "metadata": {"type": "TextQ"}, "supporting_context": [{"doc_id": "d1"}]},
        {"qid": "b", "answers": [{"answer": "blue", "modality": "image"}],
         "metadata": {"type": "Compose(ImageQ,TableQ)"}, "supporting_context": [{"doc_id": "d2"}]},
    ]
    gold_path = tmp_path / "gold.jsonl"
    gold_path.write_text("\n".join(json.dumps(g) for g in gold))
    preds = {
        "a": {"pred_answer": "Paris", "page_retrieval_results": [["d1", 0, 1.0]]},
        "b": {"pred_answer": "red", "page_retrieval_results": [["d9", 0, 1.0]]},
    }
    scores = evaluate_prediction_file(preds, str(gold_path))
    assert scores["q_types"]["TextQ"]["list_em"] == 100.0
    assert scores["q_types"]["Compose(ImageQ,TableQ)"]["list_em"] == 0.0
    assert scores["hop_types"]["Single-hop"]["list_f1"] == 100.0
    assert scores["hop_types"]["Multi-hop"]["list_f1"] == 0.0
    assert scores["q_types"]["TextQ"]["count"] == 1
