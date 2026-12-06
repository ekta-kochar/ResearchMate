
"""Stage 3: Index verified Biology papers in ChromaDB."""

from pathlib import Path
import json
import sys
import time

import chromadb


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "02_embeddings"))

from config import DB_PATH
from semantic_similarity import embed


INPUT_FILE = ROOT / "data" / "biology" / "papers_verified.jsonl"

COLLECTION_NAME = "researchmate_biology_verified"


# --------------------------------------------------
# 2. Load verified records
# --------------------------------------------------

with open(INPUT_FILE, encoding="utf-8") as f:
    papers = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(papers)} verified papers.", flush=True)


# --------------------------------------------------
# 3. Connect to ChromaDB
# --------------------------------------------------

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space": "cosine"}
)

print(
    "Records before indexing:",
    collection.count(),
    flush=True
)


# --------------------------------------------------
# 4. Index verified papers
# --------------------------------------------------

start = time.perf_counter()

for index, paper in enumerate(papers, start=1):

    document = "\n".join([
        paper.get("title") or "",
        paper.get("abstract") or "",
        "Keywords: " + ", ".join(
            paper.get("keywords") or []
        ),
        "MeSH: " + ", ".join(
            paper.get("mesh_terms") or []
        )
    ])

    vector = embed([document])

    collection.upsert(
        ids=[paper["id"]],
        documents=[document],
        embeddings=vector.tolist(),
        metadatas=[{
            "paper_json": json.dumps(
                paper, ensure_ascii=False
            ),
            "domain": "biology",
            "source": "verified_csv"
        }]
    )

    print(
        f"[{index}/{len(papers)}] "
        f"{paper['title'][:65]}",
        flush=True
    )

elapsed = time.perf_counter() - start


# --------------------------------------------------
# 5. Verify indexing
# --------------------------------------------------

print("\n========== VERIFIED INDEX SUMMARY ==========")

print("Collection:", COLLECTION_NAME)
print("Papers processed:", len(papers))
print("Total indexed records:", collection.count())
print(f"Indexing time: {elapsed:.2f} seconds")

print("============================================")


# --------------------------------------------------
# 6. Test semantic retrieval
# --------------------------------------------------

query = (
    "How does temperature affect adaptation "
    "and gene expression in Drosophila?"
)

response = collection.query(
    query_embeddings=embed([query]).tolist(),
    n_results=min(5, collection.count()),
    include=["metadatas", "distances"]
)

print("\n========== SEMANTIC RESULTS ==========")

for i, (metadata, distance) in enumerate(
    zip(
        response["metadatas"][0],
        response["distances"][0]
    ),
    start=1
):

    paper = json.loads(metadata["paper_json"])

    similarity = max(
        0.0,
        min(1.0, 1.0 - float(distance))
    )

    print(f"\nRank {i}")
    print("Title:", paper["title"])
    print("Year:", paper["year"])
    print("Keywords:", paper["keywords"])
    print(f"Similarity: {similarity:.4f}")

print("\nVerified indexing test completed.")
