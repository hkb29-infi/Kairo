from pathlib import Path

import pytest
from langchain_core.documents import Document

from ingest import ingest_documents
from keyword_search import reciprocal_rank_fusion
from rag import create_rag_service


def _document(name: str) -> Document:
    return Document(id=name, page_content=name)


def test_fusion_prefers_documents_found_by_both_searches() -> None:
    a, b, c = (_document(name) for name in "abc")
    fused = reciprocal_rank_fusion([[a, b], [c, b]], k=2)
    assert fused[0].id == "b"
    assert len(fused) == 2


def test_hybrid_search_returns_sources_and_timings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KAIRO_LOCAL_DB", str(tmp_path / "chroma"))
    data = tmp_path / "data"
    data.mkdir()
    (data / "leave.txt").write_text("Managers approve leave.", encoding="utf-8")
    (data / "error.txt").write_text(
        "Code ZX-4471 means the disk is full.", encoding="utf-8"
    )
    service = create_rag_service()
    assert service.ask("ZX-4471", "hybrid").contexts == []  # nothing indexed yet
    ingest_documents(data)

    result = service.ask('What is "ZX-4471"?', "hybrid", k=1)

    assert result.sources == ["error.txt"]
    assert "disk is full" in result.answer
    assert 0 < result.retrieval_ms <= result.latency_ms
    # Only stop words: keyword search has nothing to match, vectors still work.
    assert service.ask("What is it?", "hybrid", k=1).contexts
