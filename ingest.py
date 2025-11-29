"""Split local text files into chunks and index them in ChromaDB.

KAIRO_MODE selects where vectors live (a local folder, a shared Chroma server,
or Chroma Cloud) and KAIRO_EMBEDDINGS selects the model that creates them.
"""

import argparse
import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from dotenv import load_dotenv

from local_embeddings import LocalHashEmbeddings, MiniLMEmbeddings

load_dotenv()

collection_name = "my-rag-collection"
StorageMode = Literal["local", "server", "cloud"]
EmbeddingName = Literal["hash", "minilm", "gemini"]
DEFAULT_CHUNK_SIZE = 1000
DEFAULT_CHUNK_OVERLAP = 150
READ_PAGE_SIZE = 300  # Chroma Cloud's limit per request
# Preferred chunk boundaries, strongest first.
BOUNDARY_PATTERNS = (
    re.compile(r"\n\s*\n"),
    re.compile(r"[.!?][\"')\]]*\s+"),
    re.compile(r"\s+"),
)


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    added: int
    deleted: int


def get_storage_mode(mode: StorageMode | None = None) -> StorageMode:
    selected_mode = mode or os.getenv("KAIRO_MODE", "local").strip().lower()
    if selected_mode not in ("local", "server", "cloud"):
        raise ValueError("KAIRO_MODE must be either 'local', 'server' or 'cloud'.")
    return selected_mode


def get_embedding_name(mode: StorageMode) -> EmbeddingName:
    if mode == "cloud":
        return "gemini"
    name = os.getenv("KAIRO_EMBEDDINGS", "hash").strip().lower()
    if name not in ("hash", "minilm", "gemini"):
        raise ValueError(
            "KAIRO_EMBEDDINGS must be either 'hash', 'minilm' or 'gemini'."
        )
    return name


def create_embeddings(name: EmbeddingName) -> Embeddings:
    if name == "hash":
        return LocalHashEmbeddings()
    if name == "minilm":
        return MiniLMEmbeddings()
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    return GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.environ["GOOGLE_API_KEY"],
    )


def get_collection_name(mode: StorageMode, embedding_name: EmbeddingName) -> str:
    """Keep vectors from different embedding models in separate collections."""
    if mode == "cloud" or embedding_name == "hash":
        return collection_name
    return f"{collection_name}-{embedding_name}"


def create_chroma_client(mode: StorageMode) -> chromadb.ClientAPI:
    if mode == "cloud":
        return chromadb.CloudClient(
            api_key=os.environ["CHROMADB_API_KEY"],
            tenant=os.environ["TENANT_ID"],
            database=os.environ["DATABASE_ID"],
        )
    if mode == "server":
        return chromadb.HttpClient(
            host=os.getenv("KAIRO_CHROMA_HOST", "127.0.0.1"),
            port=int(os.getenv("KAIRO_CHROMA_PORT", "8001")),
        )
    persist_directory = Path(
        os.getenv("KAIRO_LOCAL_DB", ".kairo/chroma")
    ).expanduser()
    persist_directory.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(persist_directory.resolve()))


def setup_vector_store(mode: StorageMode | None = None) -> Chroma:
    selected_mode = get_storage_mode(mode)
    embedding_name = get_embedding_name(selected_mode)
    return Chroma(
        collection_name=get_collection_name(selected_mode, embedding_name),
        embedding_function=create_embeddings(embedding_name),
        client=create_chroma_client(selected_mode),
    )


def _document_id(document: Document, chunk_index: int) -> str:
    source = str(document.metadata["source"]).replace("\\", "/")
    identity = (
        f"{source}\0{chunk_index}\0{document.page_content}".encode("utf-8")
    )
    return hashlib.sha256(identity).hexdigest()


def _split_point(text: str, start: int, limit: int) -> int:
    """Best place to end a chunk: paragraph, then sentence, then word."""
    window_start = start + (limit - start) // 2
    for pattern in BOUNDARY_PATTERNS:
        matches = list(pattern.finditer(text, window_start, limit))
        if matches:
            return matches[-1].end()
    return limit


def _overlap_start(text: str, start: int, end: int) -> int:
    """Move an overlap that begins mid-word forward to the next word."""
    if start == 0 or text[start - 1].isspace():
        return start
    next_space = re.compile(r"\s+").search(text, start, end)
    return next_space.end() if next_space else start


def _chunk_text(
    text: str,
    *,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1.")

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            end = _split_point(text, start, end)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, _overlap_start(text, end - chunk_overlap, end))
    return chunks


def _stored_chunk_sources(collection: Chroma) -> dict[str, str]:
    """Return {chunk id: source file} for everything already indexed."""
    stored: dict[str, str] = {}
    while True:
        page = collection.get(
            include=["metadatas"], limit=READ_PAGE_SIZE, offset=len(stored)
        )
        if not page["ids"]:
            return stored
        for chunk_id, metadata in zip(page["ids"], page["metadatas"]):
            stored[chunk_id] = str((metadata or {}).get("source", ""))


def sync_documents(
    data_directory: str | Path = "./data",
    batch_size: int = 100,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    prune: bool = False,
) -> IngestReport:
    """Make the Chroma collection match the local TXT files.

    Only new or changed chunks are embedded. Outdated chunks of files that
    were read are deleted. Chunks of files that no longer exist are kept
    unless prune is set, so that separate directories can share a collection.
    """
    root = Path(data_directory).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Document directory does not exist: {root}")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be between 0 and chunk_size - 1.")

    collection = setup_vector_store()
    stored = _stored_chunk_sources(collection)
    batch: list[Document] = []
    ids: list[str] = []
    current_ids: set[str] = set()
    seen_sources: set[str] = set()
    document_count = 0
    added = 0
    for source_path in sorted(root.rglob("*.txt")):
        relative_source = source_path.relative_to(root).as_posix()
        seen_sources.add(relative_source)
        chunks = _chunk_text(
            source_path.read_text(encoding="utf-8"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        document_count += bool(chunks)
        for chunk_index, chunk in enumerate(chunks):
            document = Document(
                page_content=chunk,
                metadata={"source": relative_source, "chunk_index": chunk_index},
            )
            chunk_id = _document_id(document, chunk_index)
            current_ids.add(chunk_id)
            if chunk_id in stored:
                continue
            batch.append(document)
            ids.append(chunk_id)
            if len(batch) >= batch_size:
                collection.add_documents(batch, ids=ids)
                added += len(batch)
                batch, ids = [], []

    if batch:
        collection.add_documents(batch, ids=ids)
        added += len(batch)
    if not current_ids:
        raise FileNotFoundError(f"No non-empty .txt documents found in {root}")

    # Delete last, so an interrupted run never loses indexed content.
    outdated = [
        chunk_id
        for chunk_id, source in stored.items()
        if chunk_id not in current_ids and (prune or source in seen_sources)
    ]
    for start in range(0, len(outdated), batch_size):
        collection.delete(ids=outdated[start:start + batch_size])
    return IngestReport(
        documents=document_count,
        chunks=len(current_ids),
        added=added,
        deleted=len(outdated),
    )


def ingest_documents(
    data_directory: str | Path = "./data",
    batch_size: int = 100,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> int:
    """Index local TXT files and return how many chunks they contain."""
    return sync_documents(
        data_directory, batch_size, chunk_size, chunk_overlap
    ).chunks


def main() -> None:
    parser = argparse.ArgumentParser(description="Index .txt files into Chroma.")
    parser.add_argument("--data", default="./data", help="Document directory.")
    parser.add_argument(
        "--prune",
        action="store_true",
        help="Also delete chunks of files that are not in the directory.",
    )
    args = parser.parse_args()
    report = sync_documents(args.data, prune=args.prune)
    print(
        f"Indexed {report.documents} documents as {report.chunks} chunks "
        f"({report.added} added, {report.chunks - report.added} unchanged, "
        f"{report.deleted} deleted) in {get_storage_mode()} mode."
    )


if __name__ == "__main__":
    main()
