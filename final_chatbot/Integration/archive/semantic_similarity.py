"""Single shared MiniLM model for storage and semantic query embeddings."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from config import MODEL_NAME

@lru_cache(maxsize=1)
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(MODEL_NAME)

def embed(texts: list[str]) -> list[list[float]]:
    if not texts: return []
    values=model().encode(texts,batch_size=32,normalize_embeddings=True,show_progress_bar=False)
    return np.asarray(values,dtype=np.float32).tolist()
