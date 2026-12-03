
"""Stage 4: Test hybrid ranking using verified Biology papers.

Combines:
- ChromaDB semantic similarity
- Elasticsearch BM25
- Python TF-IDF
- Publication recency

Final ranking: 70% semantic + 20% keywords + 10% recency.
RRF remains diagnostic only.
"""

import sys
import json
from pathlib import Path

import chromadb
import requests


# --------------------------------------------------
# 1. Project paths and imports
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

for folder in [
    ROOT,
    ROOT / "01_pdf_ingestion",
    ROOT / "02_embeddings",
    ROOT / "04_retrieval_ranking",
]:
    sys.path.insert(0, str(folder))

from config import DB_PATH
from semantic_similarity import embed
from hybrid_ranking import rank


# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

DOMAIN = "biology"

CHROMA_COLLECTION = "researchmate_biology_verified"

ES_INDEX = "researchmate_biology_verified"

ES_URL = "http://localhost:9200"

QUERY = (
    "How does temperature affect adaptation "
    "and gene expression in Drosophila?"
)

TOP_N = 10


# --------------------------------------------------
# 3. Search verified ChromaDB
# --------------------------------------------------

print("\nSearching verified ChromaDB...", flush=True)

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name=CHROMA_COLLECTION
)

total_papers = collection.count()

print(
    f"ChromaDB contains {total_papers} verified papers.",
    flush=True
)

if total_papers == 0:
    raise RuntimeError("Verified ChromaDB is empty.")

response = collection.query(
    query_embeddings=embed([QUERY]).tolist(),
    n_results=total_papers,
    include=["metadatas", "distances"],
)

matches = []

for metadata, distance in zip(
    response["metadatas"][0],
    response["distances"][0],
):

    paper = json.loads(metadata["paper_json"])

    semantic = max(
        0.0,
        min(1.0, 1.0 - float(distance))
    )

    matches.append({
        "record": paper,
        "distance": float(distance),
        "semantic_score": semantic,
    })

print(
    f"Retrieved {len(matches)} ChromaDB candidates.",
    flush=True
)


# --------------------------------------------------
# 4. Search verified Elasticsearch
# --------------------------------------------------

print("\nSearching verified Elasticsearch...", flush=True)

session = requests.Session()
session.trust_env = False

search_body = {
    "size": max(total_papers, 20),
    "query": {
        "multi_match": {
            "query": QUERY,
            "fields": [
                "keywords^4",
                "mesh_terms^4",
                "title^3",
                "abstract",
            ],
            "type": "best_fields",
        }
    },
}

es_response = session.post(
    f"{ES_URL}/{ES_INDEX}/_search",
    json=search_body,
    timeout=30,
)

es_response.raise_for_status()

hits = es_response.json()["hits"]["hits"]

es_scores = {
    hit["_id"]: float(hit["_score"])
    for hit in hits
}

print(
    f"Elasticsearch returned {len(hits)} results.",
    flush=True
)


# --------------------------------------------------
# 5. Align papers using DOI-based IDs
# --------------------------------------------------

bm25_values = []

matched_ids = 0

for match in matches:

    paper_id = match["record"]["id"]

    if paper_id in es_scores:
        matched_ids += 1

    bm25_values.append(
        es_scores.get(paper_id, 0.0)
    )

print(
    f"Paper IDs matched across databases: "
    f"{matched_ids}/{len(matches)}",
    flush=True
)


# --------------------------------------------------
# 6. Calculate hybrid ranking
# --------------------------------------------------

print("\nCalculating hybrid ranking...", flush=True)

ranked = rank(
    matches=matches,
    query=QUERY,
    top_n=TOP_N,
    external_bm25=bm25_values,
)


# --------------------------------------------------
# 7. Display ranking results
# --------------------------------------------------

print("\n========== VERIFIED HYBRID RANKING ==========")

print(f"\nResearch question: {QUERY}")

for result in ranked:

    paper = result["record"]

    print(f"\nRank {result['rank']}")
    print(f"Title: {paper['title']}")
    print(f"Year: {paper.get('year')}")
    print(f"DOI: {paper.get('doi')}")

    print(
        f"Semantic: "
        f"{result['semantic_score']:.4f}"
    )

    print(
        f"BM25 raw: "
        f"{result['bm25_score']:.4f}"
    )

    print(
        f"BM25 normalized: "
        f"{result['bm25_normalized']:.4f}"
    )

    print(
        f"TF-IDF: "
        f"{result['tfidf_score']:.4f}"
    )

    print(
        f"Keyword: "
        f"{result['keyword_score']:.4f}"
    )

    print(
        f"Recency: "
        f"{result['recency_score']:.4f}"
    )

    print(
        f"FINAL SCORE: "
        f"{result['final_score']:.4f}"
    )

    print(
        f"RRF diagnostic: "
        f"{result['rrf_diagnostic']:.5f}"
    )


# --------------------------------------------------
# 8. Final verification
# --------------------------------------------------

assert len(matches) == total_papers

assert all(
    0 <= item["final_score"] <= 1
    for item in ranked
)

print("\n========== STAGE 4 SUMMARY ==========")

print(f"ChromaDB records: {total_papers}")
print(f"Elasticsearch results: {len(hits)}")
print(f"Matching paper IDs: {matched_ids}")
print(f"Ranked papers displayed: {len(ranked)}")

print("\nRanking weights:")
print("Semantic similarity: 70%")
print("Keyword relevance: 20%")
print("Recency: 10%")
print("RRF: diagnostic only")

print("\nStage 4 verified hybrid test completed.")
print("=====================================")
