
"""Generate semantic embeddings using MiniLM on CPU."""

from functools import lru_cache

import numpy as np
import torch
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Limit CPU threads to reduce resource pressure.
torch.set_num_threads(2)


@lru_cache(maxsize=1)
def get_model():
    """Load MiniLM once and reuse it."""
    print("Loading MiniLM on CPU...", flush=True)

    model = SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )

    model.max_seq_length = 256

    print("MiniLM loaded successfully", flush=True)
    return model


def embed(texts):
    """Generate normalized 384-dimensional embeddings."""

    if not texts:
        return np.empty((0, 384), dtype=np.float32)

    model = get_model()

    embeddings = model.encode(
        texts,
        batch_size=1,
        normalize_embeddings=True,
        show_progress_bar=False,
        convert_to_numpy=True,
        device="cpu",
    )

    return np.asarray(embeddings, dtype=np.float32)
