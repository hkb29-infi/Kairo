import numpy as np
import pytest
from langchain_core.documents import Document

from benchmark import reciprocal_rank, relative_change, run_benchmark


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b"], "b") == 0.5
    assert reciprocal_rank(["a", "b"], "c") == 0.0


def test_relative_change_brackets_the_estimate() -> None:
    change = relative_change(np.array([1.0, 0.0] * 50), np.array([1.0, 0.5] * 50))
    low, high = change["ci95"]
    assert change["percent"] == pytest.approx(50)
    assert low < 50 < high


def test_benchmark_scores_every_mode() -> None:
    class FakeService:
        def retrieve(self, question: str, mode: str, k: int) -> list[Document]:
            sources = ["other", "right"] if mode == "similarity" else ["right"]
            return [
                Document(page_content="", metadata={"source": source})
                for source in sources
            ]

    report = run_benchmark(FakeService(), [{"question": "q", "source": "right"}])

    assert report["variants"]["similarity"]["hit@1"] == 0
    assert report["variants"]["similarity"]["hit@3"] == 1
    assert report["variants"]["hybrid"]["mrr@10"] == 1
    assert report["change_vs_similarity"]["mmr"]["mrr@10"]["percent"] == 100
