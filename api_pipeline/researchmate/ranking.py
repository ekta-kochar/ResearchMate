"""Hybrid ranking for paper records retrieved from ChromaDB."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

SEMANTIC_WEIGHT = 0.70
KEYWORD_WEIGHT = 0.20
RECENCY_WEIGHT = 0.10
RECENCY_WINDOW_YEARS = 10

def _lexical_text(record: dict[str, Any]) -> str:
    title = record.get("title") or ""
    terms = " ".join([*(record.get("keywords") or []), *(record.get("mesh_terms") or [])])
    return " ".join([title, title, terms, terms, record.get("abstract") or ""])


def _lexical_scores(
    query: str, records: list[dict[str, Any]]
) -> tuple[list[float], list[float]]:
    texts = [_lexical_text(record) for record in records]
    query_tokens = re.findall(r"[a-z0-9]+", query.casefold())
    if not texts or not query_tokens:
        return [0.0] * len(texts), [0.0] * len(texts)

    documents = [re.findall(r"[a-z0-9]+", text.casefold()) or ["__empty__"] for text in texts]
    raw_bm25 = BM25Okapi(documents).get_scores(query_tokens)
    max_positive = max(0.0, float(max(raw_bm25)))
    bm25 = [max(0.0, float(score)) / max_positive if max_positive else 0.0 for score in raw_bm25]

    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), max_features=30000)
    try:
        matrix = vectorizer.fit_transform([*texts, query])
    except ValueError:
        # A corpus made entirely of stop words has no TF-IDF vocabulary.
        return bm25, [0.0] * len(texts)
    # TF-IDF rows are L2-normalized, so the dot product is cosine similarity.
    tfidf = (matrix[:-1] @ matrix[-1].T).toarray().ravel().clip(0, 1).tolist()
    return bm25, tfidf


def _recency_score(record: dict[str, Any], current_year: int) -> float:
    try:
        year = int(str(record.get("year") or "").strip()[:4])
    except (TypeError, ValueError):
        return 0.0
    if year < 1 or year > current_year:
        return 0.0
    return max(0.0, min(1.0, 1 - (current_year - year) / RECENCY_WINDOW_YEARS))


def rank_search_results(
    matches: list[dict[str, Any]],
    query: str,
    top_n: int | None = None,
    current_year: int | None = None,
) -> list[dict[str, Any]]:
    """Add 70/20/10 semantic, keyword, and recency scores to Chroma matches.

    Chroma's cosine distance is converted to a 0–1 similarity with
    ``1 - distance``. Scores are returned with the original match and record.
    """
    year_now = current_year or datetime.now().year
    ranked: list[dict[str, Any]] = []
    bm25_scores, tfidf_scores = _lexical_scores(query, [match["record"] for match in matches])
    for match, bm25, tfidf in zip(matches, bm25_scores, tfidf_scores):
        record = match["record"]
        distance = float(match.get("distance", 1.0))
        semantic = max(0.0, min(1.0, 1.0 - distance))
        keyword = (bm25 + tfidf) / 2
        recency = _recency_score(record, year_now)
        score = (
            SEMANTIC_WEIGHT * semantic
            + KEYWORD_WEIGHT * keyword
            + RECENCY_WEIGHT * recency
        )
        ranked.append(
            {
                **match,
                "semantic_score": semantic,
                "bm25_score": bm25,
                "tfidf_score": tfidf,
                "keyword_score": keyword,
                "recency_score": recency,
                "final_score": score,
            }
        )
    ranked.sort(
        key=lambda item: (
            item["final_score"],
            item["semantic_score"],
            str(item["record"].get("title") or "").casefold(),
        ),
        reverse=True,
    )
    for rank, match in enumerate(ranked, start=1):
        match["rank"] = rank
    return ranked[:top_n] if top_n is not None else ranked
