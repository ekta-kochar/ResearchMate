
"""Test ChromaDB indexing independently."""

from pathlib import Path
import json
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(
    0, str(ROOT / "03_domain_indexing")
)

from database import PaperStore


# --------------------------------------------
# 1. Load the 17 Biology papers
# --------------------------------------------

input_file = (
    ROOT / "data" / "biology" / "papers.jsonl"
)

with open(input_file, encoding="utf-8") as f:
    papers = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(papers)} papers", flush=True)


# --------------------------------------------
# 2. Connect to Biology collection
# --------------------------------------------

store = PaperStore(domain="biology")

print(
    "Biology records before:",
    store.count(),
    flush=True,
)


# --------------------------------------------
# 3. Index papers
# --------------------------------------------

start = time.perf_counter()

# Begin with one paper to check stability.
TEST_PAPERS = papers

store.upsert(TEST_PAPERS)

elapsed = time.perf_counter() - start

print(
    "Biology records after:",
    store.count(),
    flush=True,
)

print(
    f"Indexing time: {elapsed:.2f}s",
    flush=True,
)


# --------------------------------------------
# 4. Test semantic retrieval
# --------------------------------------------

query = (
    "How does temperature affect "
    "adaptation and gene expression?"
)

results = store.search(query, k=5)

print("\nRETRIEVAL RESULTS")

for index, result in enumerate(results, 1):

    paper = result["record"]

    print(
        f"{index}. {paper.get('title')}"
    )

    print(
        f"   Similarity: "
        f"{result['semantic_score']:.4f}"
    )


# --------------------------------------------
# 5. Verify domain separation
# --------------------------------------------

print("\nDOMAIN COLLECTIONS")

for domain in (
    "biology",
    "ai_llm",
    "cybersecurity",
):

    domain_store = PaperStore(domain=domain)

    print(
        f"{domain}: {domain_store.count()} records"
    )


print("\nStage 3 test completed.")
