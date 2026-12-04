"""Agent tools for local domain RAG search, academic API search, and DB updates."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re
from typing import Any, Callable

from .deduplication import deduplicate_paper_records
from .domains import get_domain_collections
from .normalization import standardize_paper_record, standardize_paper_records
from .pipeline_20 import SEARCHERS
from .rag_index import ChromaChunkIndex, get_chunk_collection_name
from .ranking import rank_search_results
from .schema import validate_paper_record
from .vector_store import DEFAULT_PERSIST_DIRECTORY, ChromaPaperStore


def _title_key(value: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (value or "").casefold()).strip()


def search_local_domain_index(
    query: str,
    domain: str,
    n_results: int = 5,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embedding_function: Callable[..., Any] | None = None,
    domains_path: str | Path | None = None,
) -> dict[str, Any]:
    """Search the selected domain's chunk RAG index and return top chunks."""
    collections = get_domain_collections(domains_path)
    if domain not in collections:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {', '.join(collections)}"
        )
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")

    paper_collection = collections[domain]
    chunk_collection = get_chunk_collection_name(domain, domains_path=domains_path)

    with ChromaPaperStore(
        persist_directory=persist_directory,
        collection_name=paper_collection,
        embedding_function=embedding_function,
    ) as paper_store, ChromaChunkIndex(
        persist_directory=persist_directory,
        collection_name=chunk_collection,
        embedding_function=embedding_function,
    ) as chunk_index:
        # Ensure existing domain papers are chunk-indexed before searching.
        if chunk_index.count() == 0 and paper_store.count() > 0:
            chunk_index.sync_from_paper_store(paper_store, domain=domain)
        total_papers = paper_store.count()
        total_chunks = chunk_index.count()
        chunks, top_similarity = chunk_index.search_ranked_chunks(query=query, n_results=n_results)

    return {
        "domain": domain,
        "query": query,
        "total_papers_in_domain": total_papers,
        "total_chunks_in_index": total_chunks,
        "top_similarity": top_similarity,
        "chunks": chunks,
    }


def update_domain_database(
    domain: str,
    records: list[dict[str, Any]],
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embedding_function: Callable[..., Any] | None = None,
    domains_path: str | Path | None = None,
) -> dict[str, Any]:
    """Add new papers to a domain DB and chunk index, skipping existing DOI/title."""
    collections = get_domain_collections(domains_path)
    if domain not in collections:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {', '.join(collections)}"
        )

    paper_collection = collections[domain]
    chunk_collection = get_chunk_collection_name(domain, domains_path=domains_path)

    with ChromaPaperStore(
        persist_directory=persist_directory,
        collection_name=paper_collection,
        embedding_function=embedding_function,
    ) as paper_store, ChromaChunkIndex(
        persist_directory=persist_directory,
        collection_name=chunk_collection,
        embedding_function=embedding_function,
    ) as chunk_index:
        existing_records = paper_store.get_records()
        existing_dois = {
            str(item["doi"]).strip().casefold()
            for item in existing_records
            if item.get("doi")
        }
        existing_titles = {
            key
            for item in existing_records
            if (key := _title_key(item.get("title")))
        }

        to_add: list[dict[str, Any]] = []
        skipped_titles: list[str] = []
        for raw_record in records:
            cleaned = standardize_paper_record(raw_record)
            cleaned["domain"] = domain
            validate_paper_record(cleaned)

            doi_key = (cleaned.get("doi") or "").strip().casefold()
            title_key = _title_key(cleaned.get("title"))

            is_duplicate = bool(
                (doi_key and doi_key in existing_dois)
                or (title_key and title_key in existing_titles)
            )
            if is_duplicate:
                skipped_titles.append(cleaned.get("title") or cleaned.get("doi") or "(untitled)")
                continue

            to_add.append(cleaned)
            if doi_key:
                existing_dois.add(doi_key)
            if title_key:
                existing_titles.add(title_key)

        added_papers = paper_store.upsert_records(to_add) if to_add else 0
        chunks_added = chunk_index.index_papers(to_add, domain=domain) if to_add else 0

        return {
            "domain": domain,
            "received_count": len(records),
            "added_count": added_papers,
            "skipped_count": len(skipped_titles),
            "chunks_added": chunks_added,
            "total_papers_in_domain": paper_store.count(),
            "total_chunks_in_domain": chunk_index.count(),
            "added_titles": [item.get("title") or "(untitled)" for item in to_add],
            "skipped_titles": skipped_titles,
        }


def format_api_paper(record: dict[str, Any]) -> dict[str, Any]:
    """Extract cleaned Part 1 fields returned to the agent."""
    return {
        "title": record.get("title") or "",
        "abstract": record.get("abstract") or "",
        "authors": list(record.get("authors") or []),
        "year": record.get("year") or "",
        "doi": record.get("doi") or "",
        "url": record.get("url") or "",
        "source": record.get("source") or "",
    }


def _parallel_academic_search(query: str, max_results: int = 3) -> list[dict[str, Any]]:
    """Query Part 1 academic APIs concurrently and return deduplicated Part 1 records."""
    all_results: list[dict[str, Any]] = []

    def _run_one(source_key: str, fn: Callable[..., list[dict[str, Any]]]) -> list[dict[str, Any]]:
        try:
            records = fn(query=query, max_results=max_results)
            return standardize_paper_records(records)
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=len(SEARCHERS)) as pool:
        futures = {
            pool.submit(_run_one, source_key, fn): source_key
            for source_key, fn in SEARCHERS.items()
        }
        for future in as_completed(futures):
            all_results.extend(future.result())

    return deduplicate_paper_records(all_results)


def search_academic_apis_tool(
    query: str,
    domain: str,
    max_results: int = 3,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embedding_function: Callable[..., Any] | None = None,
    searcher: Callable[..., list[dict[str, Any]]] | None = None,
    domains_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Part 1 academic API search, clean papers, and update the domain DB."""
    if not query or not query.strip():
        raise ValueError("Search query must not be empty.")
    collections = get_domain_collections(domains_path)
    if domain not in collections:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {', '.join(collections)}"
        )

    fetch = searcher or _parallel_academic_search
    raw_results = fetch(query=query, max_results=max_results)

    cleaned_records: list[dict[str, Any]] = []
    for item in raw_results:
        cleaned = standardize_paper_record(item)
        cleaned["domain"] = domain
        validate_paper_record(cleaned)
        cleaned_records.append(cleaned)

    db_update = update_domain_database(
        domain=domain,
        records=cleaned_records,
        persist_directory=persist_directory,
        embedding_function=embedding_function,
        domains_path=domains_path,
    )

    # API records have no Chroma distance. Rank them by keyword evidence and recency.
    ranked = rank_search_results([{"record": record} for record in cleaned_records], query)
    return {
        "query": query,
        "domain": domain,
        "papers": [format_api_paper(match["record"]) for match in ranked],
        "database_update": db_update,
    }
