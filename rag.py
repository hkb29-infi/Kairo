import os
import re
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal, get_args

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models import BaseLanguageModel

from ingest import StorageMode, get_storage_mode, setup_vector_store
from keyword_search import (
    STOP_WORDS,
    TOKEN_PATTERN,
    KeywordIndex,
    reciprocal_rank_fusion,
)

# the RAG pipeline to make the retrieved answers better match the grounded truth we provide
RetrievalMode = Literal["similarity", "mmr", "hybrid"]
HYBRID_CANDIDATES = 50

SYSTEM_PROMPT = """You are a helpful AI assistant. Answer using only the
provided context. If the context does not contain the answer, say that you
don't know. Do not invent facts.

Context:
{context}

Question: {question}

Answer:"""


@dataclass(frozen=True)
class RAGResponse:
    answer: str
    contexts: list[str]
    latency_ms: float
    retrieval_mode: RetrievalMode
    retrieval_ms: float = 0.0
    sources: list[str] = field(default_factory=list)  # one per context


class RAGService:
    def __init__(
        self, llm: BaseLanguageModel | None, vector_store: Chroma
    ) -> None:
        self._llm = llm
        self._vector_store = vector_store
        self._keyword_index = KeywordIndex(vector_store)

    def retrieve(
        self, question: str, retrieval_mode: RetrievalMode = "mmr", k: int = 3
    ) -> list[Document]:
        """Find the k best chunks without generating an answer."""
        if retrieval_mode == "hybrid":
            candidates = max(k, HYBRID_CANDIDATES)
            return reciprocal_rank_fusion(
                [
                    self._vector_search(question, "similarity", candidates),
                    self._keyword_index.search(question, candidates),
                ],
                k,
            )
        return self._vector_search(question, retrieval_mode, k)

    def _vector_search(
        self, question: str, search_type: str, k: int
    ) -> list[Document]:
        retriever = self._vector_store.as_retriever(
            search_type=search_type,
            search_kwargs={"k": k},
        )
        return retriever.invoke(question)

    def ask(
        self,
        question: str,
        retrieval_mode: RetrievalMode = "mmr",
        k: int = 3,
    ) -> RAGResponse:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        if retrieval_mode not in get_args(RetrievalMode):
            raise ValueError(f"Unsupported retrieval mode: {retrieval_mode}")
        if k < 1:
            raise ValueError("k must be at least 1.")

        started_at = perf_counter()
        documents = self.retrieve(question, retrieval_mode, k)
        retrieval_ms = (perf_counter() - started_at) * 1000
        contexts = [document.page_content for document in documents]
        if self._llm is None:
            answer = _extractive_answer(question, contexts)
        else:
            response = self._llm.invoke(
                SYSTEM_PROMPT.format(
                    context="\n\n".join(contexts), question=question
                )
            )
            answer = _response_text(response.content)
        return RAGResponse(
            answer=answer,
            contexts=contexts,
            latency_ms=(perf_counter() - started_at) * 1000,
            retrieval_mode=retrieval_mode,
            retrieval_ms=retrieval_ms,
            sources=[
                str(document.metadata.get("source", "unknown"))
                for document in documents
            ],
        )


def _extractive_answer(question: str, contexts: list[str]) -> str:
    query_terms = {
        token
        for token in TOKEN_PATTERN.findall(question.casefold())
        if token not in STOP_WORDS
    }
    if not query_terms:
        return "I couldn't find a supported answer in the indexed documents."

    ranked_sentences: list[tuple[int, str]] = []
    for context in contexts:
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", context):
            sentence = sentence.strip()
            if not sentence:
                continue
            sentence_terms = set(TOKEN_PATTERN.findall(sentence.casefold()))
            overlap = len(query_terms & sentence_terms)
            if overlap:
                ranked_sentences.append((overlap, sentence))

    if not ranked_sentences:
        return "I couldn't find a supported answer in the retrieved documents."
    ranked_sentences.sort(key=lambda item: item[0], reverse=True)
    selected = [sentence for _, sentence in ranked_sentences[:3]]
    return " ".join(dict.fromkeys(selected))


def _create_llm(mode: StorageMode) -> BaseLanguageModel | None:
    """Gemini when selected; None means quoting sentences from the documents."""
    default = "gemini" if mode == "cloud" else "extractive"
    answerer = os.getenv("KAIRO_ANSWERER", default).strip().lower()
    if answerer == "extractive":
        return None
    if answerer != "gemini":
        raise ValueError("KAIRO_ANSWERER must be either 'extractive' or 'gemini'.")
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
        temperature=0,
        api_key=os.environ["GOOGLE_API_KEY"],
    )


def _response_text(content: str | list[str | dict]) -> str:
    """Newer Gemini models return a list of content blocks, not a string."""
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
    )


def create_rag_service() -> RAGService:
    mode = get_storage_mode()
    return RAGService(_create_llm(mode), setup_vector_store(mode))
