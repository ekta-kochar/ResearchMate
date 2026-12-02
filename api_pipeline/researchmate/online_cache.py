"""Persistent exact-query cache for online literature searches."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any

CACHE_COLLECTION_NAME = "researchmate_online_query_cache"


def _normalized_query(query: str) -> str:
    return " ".join(query.casefold().split())


def _query_id(query: str, domain: str | None = None) -> str:
    normalized = _normalized_query(query)
    identity = f"{domain or ''}|{normalized}"
    return "online-query:" + hashlib.sha256(identity.encode("utf-8")).hexdigest()


def get_cached_online_search(
    client: Any, query: str, domain: str | None = None
) -> dict[str, Any] | None:
    """Return cached metadata for a successful exact query, if present."""
    collection = client.get_or_create_collection(
        name=CACHE_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "researchmate_cache": "online-query-v1"},
    )
    result = collection.get(ids=[_query_id(query, domain)], include=["metadatas"])
    metadatas = result.get("metadatas") or []
    return metadatas[0] if metadatas else None


def cache_online_search(
    client: Any, query: str, record_count: int, domain: str | None = None
) -> None:
    """Mark an exact query successful after its records were stored."""
    collection = client.get_or_create_collection(
        name=CACHE_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine", "researchmate_cache": "online-query-v1"},
    )
    normalized = _normalized_query(query)
    document = f"{domain or ''} {normalized}".strip()
    collection.upsert(
        ids=[_query_id(query, domain)],
        documents=[document],
        metadatas=[
            {
                "query": normalized,
                "domain": domain or "",
                "record_count": int(record_count),
                "searched_at": datetime.now(timezone.utc).isoformat(),
            }
        ],
    )
