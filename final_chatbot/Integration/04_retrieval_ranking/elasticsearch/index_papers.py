
"""Stage 4: Index verified Biology papers in Elasticsearch.

Uses:
    data/biology/papers_verified.jsonl

Creates:
    researchmate_biology_verified

The script can be run repeatedly without creating
duplicate documents because each paper uses a stable DOI-based ID.
"""

import json
from pathlib import Path
from urllib.parse import quote

import requests


# --------------------------------------------------
# 1. Project paths and configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    ROOT / "data" / "biology" / "papers_verified.jsonl"
)

ES_URL = "http://localhost:9200"

INDEX_NAME = "researchmate_biology_verified"


# --------------------------------------------------
# 2. Create Elasticsearch session
# --------------------------------------------------

session = requests.Session()

# Avoid routing localhost requests through a proxy.
session.trust_env = False


# --------------------------------------------------
# 3. Check Elasticsearch connection
# --------------------------------------------------

print("\nConnecting to Elasticsearch...", flush=True)

response = session.get(
    ES_URL,
    timeout=10
)

response.raise_for_status()

print("Elasticsearch connected successfully.", flush=True)


# --------------------------------------------------
# 4. Create verified Biology index
# --------------------------------------------------

mapping = {
    "mappings": {
        "properties": {
            "paper_id": {
                "type": "keyword"
            },
            "domain": {
                "type": "keyword"
            },
            "title": {
                "type": "text"
            },
            "abstract": {
                "type": "text"
            },
            "keywords": {
                "type": "text"
            },
            "mesh_terms": {
                "type": "text"
            },
            "full_text": {
                "type": "text"
            },
            "year": {
                "type": "integer"
            },
            "source": {
                "type": "keyword"
            },
            "doi": {
                "type": "keyword"
            },
            "authors": {
                "type": "text"
            },
            "url": {
                "type": "keyword",
                "ignore_above": 2048
            }
        }
    }
}


check = session.head(
    f"{ES_URL}/{INDEX_NAME}",
    timeout=10
)

if check.status_code == 404:

    response = session.put(
        f"{ES_URL}/{INDEX_NAME}",
        json=mapping,
        timeout=30
    )

    response.raise_for_status()

    print(
        f"Created Elasticsearch index: {INDEX_NAME}",
        flush=True
    )

elif check.status_code == 200:

    print(
        f"Elasticsearch index already exists: {INDEX_NAME}",
        flush=True
    )

else:
    check.raise_for_status()


# --------------------------------------------------
# 5. Load verified Biology records
# --------------------------------------------------

if not DATA_FILE.exists():
    raise FileNotFoundError(
        f"Verified dataset not found: {DATA_FILE}"
    )


with open(DATA_FILE, "r", encoding="utf-8") as file:

    papers = [
        json.loads(line)
        for line in file
        if line.strip()
    ]


print(
    f"\nLoaded {len(papers)} verified Biology papers.",
    flush=True
)


if not papers:
    raise ValueError(
        "The verified dataset contains no paper records."
    )


# --------------------------------------------------
# 6. Index each verified paper
# --------------------------------------------------

indexed = 0
seen_ids = set()

for paper in papers:

    # Use exactly the same DOI-based ID as ChromaDB.
    paper_id = paper["id"]

    if paper_id in seen_ids:
        raise ValueError(
            f"Duplicate paper ID in dataset: {paper_id}"
        )

    seen_ids.add(paper_id)

    # Prepare a consistent Elasticsearch document.
    document = {
        "paper_id": paper_id,

        "domain": "biology",

        "title": paper.get("title") or "",

        "abstract": paper.get("abstract") or "",

        "keywords": paper.get("keywords") or [],

        "mesh_terms": paper.get("mesh_terms") or [],

        # The verified CSV is our source of truth.
        # We no longer use the old PDF-extracted text.
        "full_text": "",

        "year": (
            int(paper["year"])
            if paper.get("year")
            else None
        ),

        "source": paper.get("source") or "verified_csv",

        "doi": paper.get("doi") or "",

        "authors": paper.get("authors") or [],

        "url": paper.get("url") or "",
    }

    # PUT with a stable ID updates existing documents
    # instead of creating duplicates.
    response = session.put(
        (
            f"{ES_URL}/{INDEX_NAME}/_doc/"
            f"{quote(paper_id, safe='')}"
        ),
        json=document,
        timeout=30
    )

    response.raise_for_status()

    indexed += 1

    print(
        f"[{indexed}/{len(papers)}] "
        f"Indexed: {document['title'][:75]}",
        flush=True
    )


# --------------------------------------------------
# 7. Refresh Elasticsearch
# --------------------------------------------------

print("\nRefreshing Elasticsearch index...", flush=True)

response = session.post(
    f"{ES_URL}/{INDEX_NAME}/_refresh",
    timeout=30
)

response.raise_for_status()


# --------------------------------------------------
# 8. Verify document count
# --------------------------------------------------

response = session.get(
    f"{ES_URL}/{INDEX_NAME}/_count",
    timeout=10
)

response.raise_for_status()

total = response.json()["count"]


# --------------------------------------------------
# 9. Print final summary
# --------------------------------------------------

print("\n========== VERIFIED ELASTICSEARCH SUMMARY ==========")

print(f"Index: {INDEX_NAME}")
print(f"Papers processed: {indexed}")
print(f"Total indexed documents: {total}")

print(
    "Papers with keywords:",
    sum(bool(p.get("keywords")) for p in papers)
)

print(
    "Papers with publication year:",
    sum(bool(p.get("year")) for p in papers)
)

print(
    "Papers with DOI:",
    sum(bool(p.get("doi")) for p in papers)
)

print("====================================================")


if total != len(papers):
    print(
        "\nWARNING: The index contains a different number "
        "of documents than the verified CSV."
    )
    print(
        "This can happen if the index already contained "
        "other records. Review before proceeding."
    )
else:
    print("\nVerified Elasticsearch indexing completed successfully.")
