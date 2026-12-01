"""
ResearchMate - Part 2 / Task 7: Update the domain database.

    1. take the new papers returned by the API tool
    2. skip papers already stored (same DOI or same title)
    3. add the rest to the SELECTED domain database
    4. embed them and add them to that domain's RAG index
    5. they are available for the very next question

Main function (called by 19_agent.py):

    update_domain_database(papers, domain) -> {
        "domain", "received", "added", "duplicates",
        "chunks_added", "added_papers": [...], "index_error": ""
    }

Command line (uses the file written by 17_api_search_tool.py):
    python 18_update_domain_database.py nlp_llm
"""

import importlib.util
import json
import sys
from pathlib import Path

from domain_config import DOMAINS, domain_name, slug_from_name
from domain_store import connect, find_duplicate, insert_paper, make_paper_id

BASE_DIR = Path(__file__).resolve().parent
RESULT_FILE = BASE_DIR / "api_tool_results" / "api_search_results.json"


def _load_index_module():
    spec = importlib.util.spec_from_file_location(
        "researchmate_rag_index", BASE_DIR / "15_domain_rag_index.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def update_domain_database(papers, domain, update_index=True, model=None):
    """
    Add new API papers to the SELECTED domain (not to whatever domain
    the paper text happens to match) and to that domain's RAG index.
    """
    slug = slug_from_name(domain)
    if slug is None:
        raise ValueError(f"Unknown domain: {domain!r}")

    stats = {
        "domain": slug,
        "received": len(papers),
        "added": 0,
        "duplicates": 0,
        "chunks_added": 0,
        "added_papers": [],
        "index_error": "",
    }

    connection = connect(slug)
    try:
        for paper in papers:
            if not paper.get("title"):
                continue

            # same DOI or same (normalised) title -> skip
            if find_duplicate(connection, paper):
                stats["duplicates"] += 1
                continue

            if insert_paper(connection, paper, slug):
                stats["added"] += 1
                stored = dict(paper)
                stored["paper_id"] = make_paper_id(paper)
                stats["added_papers"].append(stored)
        connection.commit()
    finally:
        connection.close()

    # Embed ONLY the new papers and append them to the domain index.
    if update_index and stats["added_papers"]:
        try:
            index_module = _load_index_module()
            stats["chunks_added"] = index_module.add_papers_to_index(
                slug, stats["added_papers"], model=model
            )
        except Exception as error:      # DB is still updated
            stats["index_error"] = str(error)

    return stats


def main():
    if len(sys.argv) < 2 or slug_from_name(" ".join(sys.argv[1:])) is None:
        print("Usage: python 18_update_domain_database.py <domain>")
        print("Domains:", ", ".join(DOMAINS))
        return

    slug = slug_from_name(" ".join(sys.argv[1:]))

    if not RESULT_FILE.exists():
        print("API result file not found:", RESULT_FILE)
        print("Run 17_api_search_tool.py first.")
        return

    data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    stats = update_domain_database(data.get("papers", []), slug)

    print(f"\nDOMAIN DATABASE UPDATE: {domain_name(slug)}")
    print("  Received   :", stats["received"])
    print("  Added      :", stats["added"])
    print("  Duplicates :", stats["duplicates"])
    print("  Chunks indexed:", stats["chunks_added"])
    if stats["index_error"]:
        print("  Index error:", stats["index_error"])


if __name__ == "__main__":
    main()