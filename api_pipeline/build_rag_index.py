"""Build or refresh chunk-based RAG indexes for all ResearchMate domains."""

from __future__ import annotations

import sys

from researchmate.rag_index import DOMAIN_CHUNK_COLLECTIONS, build_all_domain_indexes


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    summary = build_all_domain_indexes()
    print("Built domain chunk indexes:")
    for domain, stats in summary.items():
        collection = DOMAIN_CHUNK_COLLECTIONS[domain]
        print(
            f"  {domain} ({collection}): "
            f"{stats['papers']} paper(s) -> {stats['total_chunks']} chunk(s)"
        )


if __name__ == "__main__":
    main()
