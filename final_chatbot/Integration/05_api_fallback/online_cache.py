
"""Stage 5.2: PubMed caching and incremental indexing.

ResearchMate Biology domain.

Features:
- Fetch papers from PubMed
- Detect duplicates using DOI and PMID
- Store new papers in ChromaDB
- Store matching papers in Elasticsearch
- Repair incomplete indexing after a failure
- Preserve verified metadata
- Support safe dry-run testing

Default: DRY RUN (no database modifications).
Use --commit to save changes.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

import chromadb
import requests


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "02_embeddings"))
sys.path.insert(0, str(ROOT / "05_api_fallback"))

from config import DB_PATH
from semantic_similarity import embed
from pubmed_api import search_pubmed


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

DOMAIN = "biology"

CHROMA_COLLECTION = "researchmate_biology_verified"

ES_INDEX = "researchmate_biology_verified"

ES_URL = "http://localhost:9200"


# --------------------------------------------------
# 3. Identifier helpers
# --------------------------------------------------

def normalize_doi(value):
    """Standardise DOI for reliable matching."""

    doi = str(value or "").strip().lower()

    doi = re.sub(
        r"^https?://(?:dx\.)?doi\.org/",
        "",
        doi
    )

    return doi


def normalize_pmid(value):
    """Standardise PubMed identifiers."""

    return str(value or "").strip()


def identifiers(paper):
    """Return DOI and PMID for a paper."""

    return (
        normalize_doi(paper.get("doi")),
        normalize_pmid(paper.get("pmid")),
    )


def identify_duplicate(paper, existing):
    """Find an existing paper using DOI or PMID."""

    doi, pmid = identifiers(paper)

    for record in existing:
        existing_doi, existing_pmid = identifiers(
            record
        )

        if doi and existing_doi == doi:
            return record

        if pmid and existing_pmid == pmid:
            return record

    return None


# --------------------------------------------------
# 4. Build indexing document
# --------------------------------------------------

def make_document(paper):
    """Text used for semantic embeddings."""

    return "\n".join([
        paper.get("title") or "",
        paper.get("abstract") or "",
        "Keywords: " + ", ".join(
            paper.get("keywords") or []
        ),
        "MeSH: " + ", ".join(
            paper.get("mesh_terms") or []
        ),
    ]).strip()


def make_es_document(paper):
    """Metadata stored in Elasticsearch."""

    return {
        "paper_id": paper["id"],
        "domain": DOMAIN,
        "title": paper.get("title") or "",
        "abstract": paper.get("abstract") or "",
        "keywords": paper.get("keywords") or [],
        "mesh_terms": paper.get("mesh_terms") or [],
        "full_text": "",
        "year": (
            int(paper["year"])
            if paper.get("year")
            else None
        ),
        "source": paper.get("source") or "pubmed",
        "doi": normalize_doi(paper.get("doi")),
        "pmid": normalize_pmid(paper.get("pmid")),
        "authors": paper.get("authors") or [],
        "url": paper.get("url") or "",
    }


# --------------------------------------------------
# 5. Load existing ChromaDB records
# --------------------------------------------------

def get_chroma_records(collection):

    response = collection.get(
        include=["metadatas"]
    )

    papers = []

    for paper_id, metadata in zip(
        response["ids"],
        response["metadatas"]
    ):
        paper = json.loads(
            metadata["paper_json"]
        )

        paper["id"] = paper_id
        papers.append(paper)

    return papers


# --------------------------------------------------
# 6. Load existing Elasticsearch records
# --------------------------------------------------

def get_es_records(session):

    response = session.post(
        f"{ES_URL}/{ES_INDEX}/_search",
        json={
            "size": 10000,
            "query": {"match_all": {}},
        },
        timeout=30,
    )

    response.raise_for_status()

    data = response.json()

    total = data["hits"]["total"]

    total_count = (
        total["value"]
        if isinstance(total, dict)
        else total
    )

    if total_count > 10000:
        raise RuntimeError(
            "Elasticsearch contains more than 10000 "
            "records. Pagination is required."
        )

    records = []

    for hit in data["hits"]["hits"]:

        record = dict(hit["_source"])
        record["id"] = hit["_id"]

        records.append(record)

    return records


# --------------------------------------------------
# 7. Save paper to ChromaDB
# --------------------------------------------------

def save_to_chroma(collection, paper):

    document = make_document(paper)

    vector = embed([document])

    collection.upsert(
        ids=[paper["id"]],
        documents=[document],
        embeddings=vector.tolist(),
        metadatas=[{
            "paper_json": json.dumps(
                paper,
                ensure_ascii=False
            ),
            "domain": DOMAIN,
            "source": paper.get("source") or "pubmed",
        }],
    )


# --------------------------------------------------
# 8. Save paper to Elasticsearch
# --------------------------------------------------

def save_to_elasticsearch(session, paper):

    paper_id = paper["id"]

    response = session.put(
        (
            f"{ES_URL}/{ES_INDEX}/_doc/"
            f"{quote(paper_id, safe='')}"
        ),
        json=make_es_document(paper),
        timeout=30,
    )

    response.raise_for_status()


# --------------------------------------------------
# 9. Main caching function
# --------------------------------------------------

def cache_papers(papers, commit=False):
    """Deduplicate and optionally index PubMed papers.

    Returns a summary dictionary.

    A repeated run can repair records that were
    written to one database but not the other.
    """

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=CHROMA_COLLECTION
    )

    session = requests.Session()
    session.trust_env = False

    # Confirm Elasticsearch is accessible.
    response = session.get(
        ES_URL,
        timeout=10
    )
    response.raise_for_status()

    # Confirm the verified index exists.
    response = session.head(
        f"{ES_URL}/{ES_INDEX}",
        timeout=10
    )
    response.raise_for_status()

    chroma_records = get_chroma_records(
        collection
    )

    es_records = get_es_records(session)

    chroma_ids = {
        record["id"] for record in chroma_records
    }

    es_ids = {
        record["id"] for record in es_records
    }

    print("\n========== DATABASE BEFORE ==========")

    print("ChromaDB:", len(chroma_ids))
    print("Elasticsearch:", len(es_ids))
    print("=====================================")

    summary = {
        "retrieved": len(papers),
        "new": 0,
        "duplicates": 0,
        "repaired": 0,
        "failed": 0,
    }

    processed = []
    # Include existing records to detect duplicates
    # within the incoming PubMed batch as well.
    known = chroma_records + es_records

    for index, incoming in enumerate(
        papers, start=1
    ):

        incoming = dict(incoming)

        doi = normalize_doi(
            incoming.get("doi")
        )

        pmid = normalize_pmid(
            incoming.get("pmid")
        )

        if not doi and not pmid:
            print(
                f"[{index}] Skipped: no DOI or PMID"
            )
            continue

        incoming["doi"] = doi
        incoming["pmid"] = pmid

        incoming["id"] = (
            f"doi:{doi}" if doi
            else f"pmid:{pmid}"
        )

        # Search existing records and records
        # already processed in this API batch.
        duplicate = identify_duplicate(
            incoming,
            known + processed
        )

        if duplicate:
            paper = dict(duplicate)
            paper_id = paper["id"]
            summary["duplicates"] += 1

            print(
                f"\n[{index}/{len(papers)}] "
                f"DUPLICATE: {paper.get('title', '')[:70]}"
            )

        else:
            paper = incoming
            paper_id = paper["id"]
            summary["new"] += 1

            print(
                f"\n[{index}/{len(papers)}] "
                f"NEW: {paper.get('title', '')[:70]}"
            )

        processed.append(paper)

        in_chroma = paper_id in chroma_ids
        in_es = paper_id in es_ids

        needs_chroma = not in_chroma
        needs_es = not in_es

        if not needs_chroma and not needs_es:
            print("Already stored in both databases.")
            continue

        print(
            "ChromaDB:",
            "exists" if in_chroma else "needs indexing"
        )

        print(
            "Elasticsearch:",
            "exists" if in_es else "needs indexing"
        )

        if not commit:
            print("DRY RUN: no changes made.")
            continue

        try:
            if needs_chroma:
                save_to_chroma(
                    collection, paper
                )
                chroma_ids.add(paper_id)

                print("Saved to ChromaDB.")

            if needs_es:
                save_to_elasticsearch(
                    session, paper
                )
                es_ids.add(paper_id)

                print("Saved to Elasticsearch.")

            if duplicate:
                summary["repaired"] += 1

        except Exception as exc:
            summary["failed"] += 1

            print(
                f"INDEXING ERROR for {paper_id}: {exc}"
            )
            print(
                "Retrying this script later can "
                "repair incomplete indexing."
            )

        # Remember new IDs so a repeated DOI or PMID
        # within this batch cannot create another copy.
        if not duplicate:
            known.append(paper)

    # Refresh Elasticsearch to expose new documents.
    if commit:
        refresh = session.post(
            f"{ES_URL}/{ES_INDEX}/_refresh",
            timeout=30
        )
        refresh.raise_for_status()

    # --------------------------------------------------
    # 10. Final database verification
    # --------------------------------------------------

    final_chroma = get_chroma_records(collection)
    final_es = get_es_records(session)

    final_chroma_ids = {
        paper["id"] for paper in final_chroma
    }

    final_es_ids = {
        paper["id"] for paper in final_es
    }

    only_chroma = final_chroma_ids - final_es_ids
    only_es = final_es_ids - final_chroma_ids

    print("\n========== DATABASE AFTER ==========")

    print("ChromaDB:", len(final_chroma_ids))
    print("Elasticsearch:", len(final_es_ids))

    print("Only in ChromaDB:", len(only_chroma))
    print("Only in Elasticsearch:", len(only_es))

    if only_chroma:
        print("Missing from Elasticsearch:")
        for paper_id in sorted(only_chroma):
            print(" -", paper_id)

    if only_es:
        print("Missing from ChromaDB:")
        for paper_id in sorted(only_es):
            print(" -", paper_id)

    print("====================================")

    print("\n========== CACHE SUMMARY ==========")

    print("PubMed papers received:", summary["retrieved"])
    print("New papers identified:", summary["new"])
    print("Duplicates detected:", summary["duplicates"])
    print("Incomplete records repaired:", summary["repaired"])
    print("Indexing failures:", summary["failed"])

    print(
        "Mode:",
        "COMMIT" if commit else "DRY RUN"
    )

    print("===================================")

    return summary


# --------------------------------------------------
# 11. Standalone test
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default="CRISPR gene editing in plants"
    )

    parser.add_argument(
        "--max-results",
        type=int,
        default=5
    )

    parser.add_argument(
        "--commit",
        action="store_true",
        help="Save new papers to both databases"
    )

    args = parser.parse_args()

    print("\n========== RESEARCHMATE CACHE TEST ==========")

    print("Query:", args.query)

    print(
        "Mode:",
        "COMMIT" if args.commit else "DRY RUN"
    )

    papers = search_pubmed(
        args.query,
        max_results=args.max_results
    )

    cache_papers(
        papers,
        commit=args.commit
    )
