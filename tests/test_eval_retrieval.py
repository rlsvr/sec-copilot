import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

from langchain_core.documents import Document

_SPEC = importlib.util.spec_from_file_location(
    "eval_retrieval", Path(__file__).resolve().parent.parent / "scripts" / "eval_retrieval.py"
)
eval_retrieval = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(eval_retrieval)


def test_documented_record_shape_is_scored(monkeypatch, tmp_path, capsys):
    questions = tmp_path / "questions.jsonl"
    questions.write_text(
        json.dumps(
            {
                "question": "What are the risks?",
                "expected_document_id": "nvidia-risk",
                "ticker": "NVDA",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    calls = {}

    class Store:
        def similarity_search_with_score(self, question, k, filter):
            calls.update(question=question, k=k, filter=filter)
            return [(Document(page_content="risk", metadata={"document_id": "nvidia-risk"}), 0.2)]

    monkeypatch.setattr(
        eval_retrieval,
        "get_settings",
        lambda: SimpleNamespace(retrieval_top_k=4, retrieval_score_threshold=0.25),
    )
    monkeypatch.setattr(eval_retrieval, "build_models", lambda settings: (None, object()))
    monkeypatch.setattr(eval_retrieval, "build_vector_store", lambda settings, embeddings: Store())
    monkeypatch.setattr(sys, "argv", ["eval_retrieval.py", "--questions", str(questions)])

    eval_retrieval.main()

    assert "recall@4: 1/1 = 1.00" in capsys.readouterr().out
    assert calls == {"question": "What are the risks?", "k": 4, "filter": {"ticker": "NVDA"}}
