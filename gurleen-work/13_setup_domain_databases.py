"""
ResearchMate - Part 2 / Task 1: Set up domain databases.

Input :  Backend_Pipeline/papers_deduplicated.json   (Part 1 output)
Output:  domain_db/<domain>.db   (one SQLite DB per domain, same Part 1
                                  fields + a `domain` column)
         domain_db/domain_assignment_report.csv
         domain_db/unassigned_papers.json   (papers no domain claimed)

Run:
    python 13_setup_domain_databases.py            # safe: adds only
    python 13_setup_domain_databases.py --reset    # wipe DBs, rebuild

The default no longer wipes the databases, so papers added later by the
API fallback (task 7) survive a re-run.
"""

import csv
import json
import sys
from pathlib import Path

from domain_config import DOMAINS, DOMAIN_DB_DIR, detect_domain, domain_name
from domain_store import clean_text, connect, count_papers, insert_paper

BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "papers_deduplicated.json"
REPORT_FILE = DOMAIN_DB_DIR / "domain_assignment_report.csv"
UNASSIGNED_FILE = DOMAIN_DB_DIR / "unassigned_papers.json"


def paper_text(paper):
    return " ".join(
        clean_text(paper.get(f))
        for f in ("title", "abstract", "keywords")
    )


def main():
    reset = "--reset" in sys.argv

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Run the Part 1 pipeline first."
        )

    papers = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    print(f"Part 1 papers loaded: {len(papers)}")

    connections = {slug: connect(slug) for slug in DOMAINS}

    if reset:
        for connection in connections.values():
            connection.execute("DELETE FROM papers")
            connection.commit()
        print("Databases reset (--reset).")

    added = {slug: 0 for slug in DOMAINS}
    skipped_existing = 0
    unassigned = []
    report = []

    for paper in papers:
        result = detect_domain(paper_text(paper))
        slug = result["domain"]

        row = {
            "paper_id": paper.get("paper_id", ""),
            "title": paper.get("title", ""),
            "assigned_domain": domain_name(slug) if slug else "Unassigned",
            "status": result["status"],
            "domain_score": result["score"],
            "matched_keywords": "; ".join(result["matches"]),
        }
        for s in DOMAINS:
            row[f"{domain_name(s)} score"] = result["scores"][s]
        report.append(row)

        if not slug:
            unassigned.append(paper)
            continue

        # Part 1 already removed duplicates, so here we only skip a paper
        # whose paper_id is already stored (this keeps a re-run safe).
        if insert_paper(connections[slug], paper, slug):
            added[slug] += 1
        else:
            skipped_existing += 1

    for connection in connections.values():
        connection.commit()
        connection.close()

    DOMAIN_DB_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = list(report[0].keys()) if report else []
    with open(REPORT_FILE, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(report)

    # Nothing is thrown away: papers that match no domain are kept here
    # and can be re-assigned after the keyword list is extended.
    UNASSIGNED_FILE.write_text(
        json.dumps(unassigned, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nDOMAIN DATABASE RESULTS")
    print("-" * 60)
    for slug in DOMAINS:
        print(
            f"{domain_name(slug):32} added {added[slug]:3} "
            f"| total {count_papers(slug):3}"
        )
    print(f"{'Already stored (skipped)':32} {skipped_existing}")
    print(f"{'Unassigned (saved to file)':32} {len(unassigned)}")
    print("\nReport :", REPORT_FILE)
    print("Next   : python 15_domain_rag_index.py")


if __name__ == "__main__":
    main()