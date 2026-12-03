
"""Hybrid ranking: 70% semantic, 20% keywords, 10% recency.

Supports Python BM25 or externally supplied Elasticsearch BM25.
RRF is diagnostic only and never affects final ranking.
"""

from __future__ import annotations

from datetime import datetime

import numpy as np

from bm25_retrieval import scores as python_bm25_scores
from tfidf_retrieval import scores as tfidf_scores


SEMANTIC_WEIGHT = 0.70
KEYWORD_WEIGHT = 0.20
RECENCY_WEIGHT = 0.10


def recency(year, now=None, window=10):
    """Calculate publication recency on a 0-1 scale."""

    now = now or datetime.now().year

    try:
        y = int(str(year)[:4])
    except (TypeError, ValueError):
        return 0.0

    if not 1 <= y <= now:
        return 0.0

    return max(0.0, 1.0 - (now - y) / window)


def normalized_bm25(values):
    """Normalise non-negative BM25 scores to 0-1."""

    if not values:
        return []

    array = np.asarray(values, dtype=float)

    array = np.nan_to_num(
        array,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    array = np.maximum(array, 0.0)

    highest = float(np.max(array))

    if highest == 0:
        return [0.0] * len(values)

    return (array / highest).tolist()


def _positions(values):
    """Calculate positions for diagnostic RRF."""

    ordered = sorted(
        range(len(values)),
        key=lambda i: (-values[i], i),
    )

    return {
        idx: rank
        for rank, idx in enumerate(ordered, start=1)
    }


def rank(
    matches,
    query,
    top_n=10,
    now=None,
    external_bm25=None,
):
    """
    Rank papers using the mentor's 70/20/10 formula.

    Parameters
    ----------
    matches:
        ChromaDB matches with record and semantic_score.

    query:
        Research question.

    top_n:
        Number of results to return.

    external_bm25:
        Optional list of Elasticsearch BM25 scores,
        aligned with the order of matches.

        If None, use Python BM25.

    Returns
    -------
    Ranked paper records with individual scores.
    """

    if not matches:
        return []

    papers = [m["record"] for m in matches]

    # -----------------------------------------
    # 1. Semantic similarity
    # -----------------------------------------

    semantic = [
        max(
            0.0,
            min(1.0, float(m["semantic_score"]))
        )
        for m in matches
    ]

    # -----------------------------------------
    # 2. BM25
    # -----------------------------------------

    if external_bm25 is not None:

        if len(external_bm25) != len(matches):
            raise ValueError(
                "Elasticsearch BM25 scores must "
                "match the number of papers."
            )

        raw_bm25 = list(external_bm25)
        bm25_source = "elasticsearch"

    else:
        raw_bm25 = python_bm25_scores(
            query, papers
        )
        bm25_source = "python"

    bm25 = normalized_bm25(raw_bm25)

    # -----------------------------------------
    # 3. TF-IDF
    # -----------------------------------------

    tfidf = [
        max(0.0, min(1.0, float(value)))
        for value in tfidf_scores(query, papers)
    ]

    # -----------------------------------------
    # 4. Recency
    # -----------------------------------------

    recent = [
        recency(p.get("year"), now)
        for p in papers
    ]

    # -----------------------------------------
    # 5. Combined keyword score
    # -----------------------------------------

    keyword = [
        0.5 * b + 0.5 * t
        for b, t in zip(bm25, tfidf)
    ]

    # -----------------------------------------
    # 6. Final mentor-weighted score
    # -----------------------------------------

    final = [
        SEMANTIC_WEIGHT * s
        + KEYWORD_WEIGHT * k
        + RECENCY_WEIGHT * r
        for s, k, r in zip(
            semantic, keyword, recent
        )
    ]

    # -----------------------------------------
    # 7. RRF: diagnostic only
    # -----------------------------------------

    positions = [
        _positions(semantic),
        _positions(raw_bm25),
        _positions(tfidf),
    ]

    rrf = [
        sum(1.0 / (60 + p[i]) for p in positions)
        for i in range(len(matches))
    ]

    # -----------------------------------------
    # 8. Assemble results
    # -----------------------------------------

    output = []

    for i, match in enumerate(matches):

        output.append({
            **match,
            "semantic_score": semantic[i],
            "bm25_score": raw_bm25[i],
            "bm25_normalized": bm25[i],
            "bm25_source": bm25_source,
            "tfidf_score": tfidf[i],
            "keyword_score": keyword[i],
            "recency_score": recent[i],
            "rrf_diagnostic": rrf[i],
            "final_score": final[i],
        })

    output.sort(
        key=lambda item: (
            -item["final_score"],
            -item["semantic_score"],
            str(
                item["record"].get("title") or ""
            ).casefold(),
        )
    )

    for index, item in enumerate(output, start=1):
        item["rank"] = index

    return (
        output
        if top_n is None
        else output[:top_n]
    )
