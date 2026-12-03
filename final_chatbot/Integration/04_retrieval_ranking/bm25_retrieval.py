"""Compute corpus-dependent BM25 relevance scores."""
from __future__ import annotations
import numpy as np
from rank_bm25 import BM25Okapi
from preprocessing import lexical_text, tokenize

def scores(query: str, papers: list[dict]) -> list[float]:
    if not papers: return []
    docs=[tokenize(lexical_text(p)) or ['__empty__'] for p in papers]
    query_terms=tokenize(query)
    if not query_terms: return [0.0]*len(papers)
    return np.nan_to_num(BM25Okapi(docs).get_scores(query_terms),nan=0.0).astype(float).tolist()
