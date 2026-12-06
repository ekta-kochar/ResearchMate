"""Chunk-based RAG index backed by persistent ChromaDB collections."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Callable

from .domains import DOMAIN_COLLECTIONS, get_domain_collections
from .ranking import rank_search_results
from .vector_store import DEFAULT_PERSIST_DIRECTORY, ChromaPaperStore, _paper_id

DOMAIN_CHUNK_COLLECTIONS: dict[str, str] = {
    domain: f"{collection_name}_chunks"
    for domain, collection_name in DOMAIN_COLLECTIONS.items()
}

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 100


def _split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks without breaking words mid-token."""
    cleaned = re.sub(r"\s+", " ", text or "").strip()
    if not cleaned:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)
    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer a sentence boundary or whitespace near the end of the window.
            sentence_break = max(
                cleaned.rfind(". ", start + chunk_size // 2, end),
                cleaned.rfind("? ", start + chunk_size // 2, end),
                cleaned.rfind("! ", start + chunk_size // 2, end),
            )
            if sentence_break != -1:
                end = sentence_break + 1
            else:
                space_break = cleaned.rfind(" ", start + chunk_size // 2, end)
                if space_break != -1:
                    end = space_break
        chunk = cleaned[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= text_len:
            break
        next_start = max(start + 1, end - chunk_overlap)
        if next_start < text_len and cleaned[next_start - 1] != " ":
            next_space = cleaned.find(" ", next_start)
            if next_space != -1 and next_space < end:
                next_start = next_space + 1
        start = next_start
    return chunks


def chunk_paper_record(
    record: dict[str, Any],
    domain: str | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[dict[str, Any]]:
    """Build chunk payloads from a paper's title and abstract."""
    paper_id = _paper_id(record)
    title = str(record.get("title") or "").strip()
    abstract = str(record.get("abstract") or "").strip()
    resolved_domain = str(domain or record.get("domain") or "").strip()

    parts = []
    if title:
        parts.append(f"Title: {title}")
    if abstract:
        parts.append(f"Abstract: {abstract}")
    source_text = "\n".join(parts).strip()
    if not source_text:
        return []

    text_chunks = _split_text(
        source_text,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    authors = "; ".join(record.get("authors") or [])
    keywords = " ".join(record.get("keywords") or [])
    total = len(text_chunks)
    payloads: list[dict[str, Any]] = []
    for index, chunk_text in enumerate(text_chunks):
        payloads.append(
            {
                "chunk_id": f"{paper_id}::chunk::{index}",
                "paper_id": paper_id,
                "chunk_index": index,
                "chunk_count": total,
                "chunk_text": chunk_text,
                "domain": resolved_domain,
                "title": title,
                "url": str(record.get("url") or ""),
                "doi": str(record.get("doi") or ""),
                "year": str(record.get("year") or ""),
                "source": str(record.get("source") or ""),
                "authors": authors,
                "keywords": keywords,
            }
        )
    return payloads


def get_domain_chunk_collections(
    domains_path: str | Path | None = None,
) -> dict[str, str]:
    """Return dynamic domain -> chunk collection name mappings."""
    return {
        domain: f"{collection_name}_chunks"
        for domain, collection_name in get_domain_collections(domains_path).items()
    }


def get_chunk_collection_name(
    domain: str,
    domains_path: str | Path | None = None,
) -> str:
    """Return the Chroma chunk collection name for a configured domain."""
    chunk_collections = get_domain_chunk_collections(domains_path)
    if domain not in chunk_collections:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {', '.join(chunk_collections)}"
        )
    return chunk_collections[domain]


class ChromaChunkIndex:
    """Persistent chunk-level vector index for a domain paper collection."""

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        collection_name: str = DOMAIN_CHUNK_COLLECTIONS["Biomedical AI"],
        embedding_function: Callable[..., Any] | None = None,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    ) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise ImportError(
                "ChromaDB is required for persistent RAG indexing. Install it with "
                "'python -m pip install -r requirements.txt'."
            ) from exc

        base_dir = DEFAULT_PERSIST_DIRECTORY if persist_directory is None else persist_directory
        self.persist_directory = Path(base_dir).expanduser().resolve()
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.collection_name = collection_name
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.client = chromadb.PersistentClient(path=str(self.persist_directory))
        options: dict[str, Any] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine", "researchmate_chunk_schema": "1"},
        }
        if embedding_function is not None:
            options["embedding_function"] = embedding_function
        self.collection = self.client.get_or_create_collection(**options)

    def close(self) -> None:
        close_client = getattr(self.client, "close", None)
        if callable(close_client):
            close_client()

    def __enter__(self) -> "ChromaChunkIndex":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    def count(self) -> int:
        return int(self.collection.count())

    def index_papers(
        self,
        records: list[dict[str, Any]],
        domain: str | None = None,
    ) -> int:
        """Chunk papers by title/abstract and upsert embeddings into ChromaDB."""
        all_chunks: list[dict[str, Any]] = []
        for record in records:
            all_chunks.extend(
                chunk_paper_record(
                    record,
                    domain=domain,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
            )
        if not all_chunks:
            return 0

        ids = [item["chunk_id"] for item in all_chunks]
        documents = [item["chunk_text"] for item in all_chunks]
        metadatas = [
            {
                "paper_id": item["paper_id"],
                "chunk_index": item["chunk_index"],
                "chunk_count": item["chunk_count"],
                "chunk_text": item["chunk_text"],
                "domain": item["domain"],
                "title": item["title"],
                "url": item["url"],
                "doi": item["doi"],
                "year": item["year"],
                "source": item["source"],
                "authors": item["authors"],
                "keywords": item["keywords"],
            }
            for item in all_chunks
        ]
        get_batch_size = getattr(self.client, "get_max_batch_size", None)
        batch_size = get_batch_size() if callable(get_batch_size) else len(all_chunks)
        batch_size = max(1, int(batch_size))
        for start in range(0, len(all_chunks), batch_size):
            stop = start + batch_size
            self.collection.upsert(
                ids=ids[start:stop],
                documents=documents[start:stop],
                metadatas=metadatas[start:stop],
            )
        return len(all_chunks)

    def sync_from_paper_store(
        self,
        paper_store: ChromaPaperStore,
        domain: str,
    ) -> dict[str, int]:
        """Index all papers currently stored in a domain paper store."""
        records = paper_store.get_records()
        chunks_indexed = self.index_papers(records, domain=domain)
        return {
            "papers": len(records),
            "chunks_upserted": chunks_indexed,
            "total_chunks": self.count(),
        }

    def search_chunks(
        self,
        query: str,
        n_results: int = 5,
        max_chunks_per_paper: int = 2,
    ) -> list[dict[str, Any]]:
        """Retrieve hybrid-ranked chunks with paper diversity and score metadata."""
        chunks, _ = self.search_ranked_chunks(query, n_results, max_chunks_per_paper)
        return chunks

    def search_ranked_chunks(
        self,
        query: str,
        n_results: int = 5,
        max_chunks_per_paper: int = 2,
    ) -> tuple[list[dict[str, Any]], float]:
        """Return ranked evidence and the strongest semantic candidate similarity."""
        if not query.strip():
            raise ValueError("Search query must not be empty.")
        total = self.count()
        if total == 0:
            return [], 0.0
        target = min(max(1, n_results), total)
        candidate_count = min(total, max(target * 3, 15))
        result = self.collection.query(
            query_texts=[query],
            n_results=candidate_count,
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        candidates: list[dict[str, Any]] = []
        for doc, meta, dist in zip(documents, metadatas, distances):
            metadata = meta or {}
            distance = float(dist)
            candidates.append(
                {
                    "paper_id": metadata.get("paper_id", ""),
                    "chunk_index": metadata.get("chunk_index", 0),
                    "chunk_count": metadata.get("chunk_count", 1),
                    "chunk_text": metadata.get("chunk_text") or doc or "",
                    "domain": metadata.get("domain", ""),
                    "title": metadata.get("title", ""),
                    "url": metadata.get("url", ""),
                    "doi": metadata.get("doi", ""),
                    "year": metadata.get("year", ""),
                    "source": metadata.get("source", ""),
                    "authors": metadata.get("authors", ""),
                    "keywords": metadata.get("keywords", ""),
                    "distance": distance,
                    "similarity_score": round(max(0.0, min(1.0, 1.0 - distance)), 4),
                }
            )

        top_similarity = max((chunk["similarity_score"] for chunk in candidates), default=0.0)
        ranked = rank_search_results(
            [
                {
                    **chunk,
                    "record": {
                        "title": chunk["title"],
                        "abstract": chunk["chunk_text"],
                        "keywords": chunk["keywords"].split(),
                        "year": chunk["year"],
                    },
                }
                for chunk in candidates
            ],
            query,
        )

        selected: list[dict[str, Any]] = []
        overflow: list[dict[str, Any]] = []
        per_paper_counts: dict[str, int] = {}
        for item in ranked:
            item.pop("record")
            pid = item["paper_id"] or item["title"]
            count_for_paper = per_paper_counts.get(pid, 0)
            if count_for_paper < max(1, max_chunks_per_paper):
                selected.append(item)
                per_paper_counts[pid] = count_for_paper + 1
            else:
                overflow.append(item)
            if len(selected) >= target:
                return selected, top_similarity

        for item in overflow:
            selected.append(item)
            if len(selected) >= target:
                break
        return selected, top_similarity


def build_all_domain_indexes(
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embedding_function: Callable[..., Any] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    domains_path: str | Path | None = None,
) -> dict[str, dict[str, int]]:
    """Build or refresh chunk RAG indexes for every configured domain."""
    summary: dict[str, dict[str, int]] = {}
    for domain, paper_collection in get_domain_collections(domains_path).items():
        chunk_collection = get_chunk_collection_name(domain, domains_path=domains_path)
        with ChromaPaperStore(
            persist_directory=persist_directory,
            collection_name=paper_collection,
            embedding_function=embedding_function,
        ) as paper_store, ChromaChunkIndex(
            persist_directory=persist_directory,
            collection_name=chunk_collection,
            embedding_function=embedding_function,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        ) as chunk_index:
            summary[domain] = chunk_index.sync_from_paper_store(
                paper_store, domain=domain
            )
    return summary
