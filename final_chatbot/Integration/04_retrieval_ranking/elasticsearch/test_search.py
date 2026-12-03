
"""Test keyword-based BM25 search in Elasticsearch."""

import requests

ES_URL = "http://localhost:9200"
INDEX_NAME = "researchmate_biology"

query = "temperature adaptation gene expression Drosophila"

body = {
    "size": 5,
    "query": {
        "multi_match": {
            "query": query,
            "fields": [
                "keywords^4",
                "mesh_terms^4",
                "title^3",
                "abstract",
                "full_text"
            ],
            "type": "best_fields"
        }
    }
}

session = requests.Session()
session.trust_env = False

response = session.post(
    f"{ES_URL}/{INDEX_NAME}/_search",
    json=body,
    timeout=30
)

response.raise_for_status()

hits = response.json()["hits"]["hits"]

print("\n========== BM25 RESULTS ==========")

for rank, hit in enumerate(hits, start=1):
    paper = hit["_source"]

    print(f"\nRank: {rank}")
    print(f"Title: {paper['title']}")
    print(f"BM25 score: {hit['_score']:.4f}")

print("\n=================================")
