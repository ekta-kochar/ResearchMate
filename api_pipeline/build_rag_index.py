"""Build or refresh chunk-based RAG indexes for all ResearchMate domains."""

from __future__ import annotations

import sys

from researchmate.rag_index import build_all_domain_indexes, get_domain_chunk_collections


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    summary = build_all_domain_indexes()
    chunk_collections = get_domain_chunk_collections()
    print("Built domain chunk indexes:")
    for domain, stats in summary.items():
        collection = chunk_collections[domain]
        print(
            f"  {domain} ({collection}): "
            f"{stats['papers']} paper(s) -> {stats['total_chunks']} chunk(s)"
        )


if __name__ == "__main__":
    main()
