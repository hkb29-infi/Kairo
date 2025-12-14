"""BM25 keyword search over the chunks stored in Chroma.

The index lives in memory and is built from Chroma on first use, so API
workers share no extra state. Restart them after ingesting new documents.
"""

import re
import sqlite3
from threading import Lock

from langchain_chroma import Chroma
from langchain_core.documents import Document

from ingest import READ_PAGE_SIZE

TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)
STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "me", "of", "on",
    "or", "our", "the", "this", "to", "us", "was", "what", "when",
    "where", "which", "who", "why", "with", "you", "your",
}


class KeywordIndex:
    def __init__(self, vector_store: Chroma) -> None:
        self._vector_store = vector_store
        self._lock = Lock()
        self._connection: sqlite3.Connection | None = None
        self._documents: list[Document] = []

    def search(self, question: str, k: int) -> list[Document]:
        terms = dict.fromkeys(
            token
            for token in TOKEN_PATTERN.findall(question.casefold())
            if token not in STOP_WORDS
        )
        if not terms:
            return []
        expression = " OR ".join(f'"{term}"' for term in terms)
        with self._lock:
            if not self._documents:
                self._connection = self._build()
            rows = self._connection.execute(
                "SELECT rowid FROM chunks WHERE chunks MATCH ? "
                "ORDER BY rank LIMIT ?",
                (expression, k),
            ).fetchall()
        return [self._documents[row_id] for (row_id,) in rows]

    def _build(self) -> sqlite3.Connection:
        documents: list[Document] = []
        while True:
            page = self._vector_store.get(
                include=["documents", "metadatas"],
                limit=READ_PAGE_SIZE,
                offset=len(documents),
            )
            if not page["ids"]:
                break
            documents.extend(
                Document(id=chunk_id, page_content=text, metadata=metadata or {})
                for chunk_id, text, metadata in zip(
                    page["ids"], page["documents"], page["metadatas"]
                )
            )
        # The lock above makes sharing one connection across threads safe.
        connection = sqlite3.connect(":memory:", check_same_thread=False)
        connection.execute(
            "CREATE VIRTUAL TABLE chunks USING fts5"
            "(content, tokenize='porter unicode61')"
        )
        connection.executemany(
            "INSERT INTO chunks (rowid, content) VALUES (?, ?)",
            ((row_id, doc.page_content) for row_id, doc in enumerate(documents)),
        )
        self._documents = documents
        return connection


def reciprocal_rank_fusion(
    rankings: list[list[Document]], k: int, smoothing: int = 60
) -> list[Document]:
    """Merge rankings by rank alone, because their scores aren't comparable."""
    scores: dict[str, float] = {}
    documents: dict[str, Document] = {}
    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            scores[document.id] = scores.get(document.id, 0.0) + 1 / (smoothing + rank)
            documents[document.id] = document
    ordered = sorted(scores, key=scores.__getitem__, reverse=True)
    return [documents[document_id] for document_id in ordered[:k]]
