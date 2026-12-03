
from pathlib import Path
import json
import time

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# 1. Project paths and settings
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "biology" / "papers.jsonl"
OUTPUT_DIR = ROOT / "data" / "biology"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

MAX_PAPERS = 17
BATCH_SIZE = 1

# Limit CPU resource usage.
torch.set_num_threads(2)


# --------------------------------------------------
# 2. Load paper records
# --------------------------------------------------

print("\nLoading paper records...", flush=True)

with open(INPUT_FILE, "r", encoding="utf-8") as f:
    papers = [
        json.loads(line)
        for line in f
        if line.strip()
    ]

print(f"Loaded {len(papers)} paper records", flush=True)

papers = papers[:MAX_PAPERS]


# --------------------------------------------------
# 3. Prepare text for embeddings
# --------------------------------------------------

texts = []
paper_ids = []

for paper in papers:

    # Temporary stability test:
    # Use the first 2000 characters of each paper.
    text = (paper.get("full_text") or "")[:2000]

    if not text.strip():
        print(
            f"Skipping empty paper: {paper.get('filename')}",
            flush=True
        )
        continue

    texts.append(text)
    paper_ids.append(paper["paper_id"])

print(f"Prepared {len(texts)} texts for embedding", flush=True)

if not texts:
    raise ValueError("No valid paper text found.")


# --------------------------------------------------
# 4. Load MiniLM model
# --------------------------------------------------

print("\nLoading MiniLM on CPU...", flush=True)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("MiniLM loaded successfully", flush=True)


# --------------------------------------------------
# 5. Generate embeddings
# --------------------------------------------------

print("\nGenerating embeddings...", flush=True)

start_time = time.perf_counter()

embeddings = model.encode(
    texts,
    batch_size=BATCH_SIZE,
    normalize_embeddings=True,
    show_progress_bar=False,
    convert_to_numpy=True
)

elapsed = time.perf_counter() - start_time

print("Embeddings generated successfully", flush=True)


# --------------------------------------------------
# 6. Validate embeddings
# --------------------------------------------------

expected_shape = (len(texts), 384)

print("\n========== EMBEDDING RESULTS ==========")

print(f"Number of papers: {len(texts)}")
print(f"Embedding shape: {embeddings.shape}")
print(f"Embedding time: {elapsed:.2f} seconds")
print(f"First five values: {embeddings[0][:5]}")

assert embeddings.shape == expected_shape, (
    f"Expected {expected_shape}, got {embeddings.shape}"
)

assert np.isfinite(embeddings).all(), (
    "Embeddings contain NaN or infinite values."
)

print("All embedding checks passed.")


# --------------------------------------------------
# 7. Save embeddings and paper IDs
# --------------------------------------------------

embedding_file = OUTPUT_DIR / "paper_embeddings.npy"
ids_file = OUTPUT_DIR / "embedding_paper_ids.json"

np.save(embedding_file, embeddings)

with open(ids_file, "w", encoding="utf-8") as f:
    json.dump(paper_ids, f, indent=2)

print(f"\nEmbeddings saved to: {embedding_file}")
print(f"Paper IDs saved to: {ids_file}")


# --------------------------------------------------
# 8. Final summary
# --------------------------------------------------

print("\n========== STAGE 2 SUMMARY ==========")
print(f"Papers processed: {len(texts)}")
print(f"Embedding dimensions: {embeddings.shape[1]}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Device: CPU")
print(f"Processing time: {elapsed:.2f} seconds")
print("Stage 2 test passed.")
print("=====================================\n")
