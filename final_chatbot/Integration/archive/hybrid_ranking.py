"""Mentor's 70/20/10 score; RRF is diagnostic ONLY, never the final score."""
from __future__ import annotations
from datetime import datetime
import numpy as np
from bm25_retrieval import scores as bm25_scores
from tfidf_retrieval import scores as tfidf_scores

SEMANTIC_WEIGHT = 0.70
KEYWORD_WEIGHT = 0.20
RECENCY_WEIGHT = 0.10

def recency(year: str, now: int | None = None, window: int = 10) -> float:
    now = now or datetime.now().year
    try:
        y = int(str(year)[:4])
    except (TypeError, ValueError):
        return 0.0
    if not 1 <= y <= now:
        return 0.0
    return max(0.0, 1.0 - (now-y)/window)

def normalized_bm25(values: list[float]) -> list[float]:
    """Scale positive BM25 scores by their candidate-set maximum to [0, 1]."""
    if not values:
        return []
    array = np.maximum(0.0, np.nan_to_num(np.asarray(values,dtype=float),nan=0.0))
    highest = float(np.max(array))
    return (array / highest).tolist() if highest > 0 else [0.0] * len(values)

def _positions(values: list[float]) -> dict[int,int]:
    ordered = sorted(range(len(values)),key=lambda i:(-values[i],i))
    return {idx: r for r,idx in enumerate(ordered,1)}

def rank(matches: list[dict], query: str, top_n: int | None=10,
         now: int | None=None) -> list[dict]:
    """Final = .70*semantic + .20*keyword + .10*recency.

    Keyword relevance = 50% normalized BM25 + 50% TF-IDF cosine;
    lexical documents heavily emphasize keywords, MeSH and title.
    RRF (semantic/BM25/TF-IDF, k=60) is reported only for diagnostics.
    """
    if not matches:
        return []
    papers = [m['record'] for m in matches]
    semantic = [max(0.0,min(1.0,float(m['semantic_score']))) for m in matches]
    raw_bm25 = bm25_scores(query,papers)
    bm25 = normalized_bm25(raw_bm25)
    tfidf = [max(0.0,min(1.0,float(x))) for x in tfidf_scores(query,papers)]
    recent = [recency(p.get('year'),now) for p in papers]
    keyword = [0.5*b + 0.5*t for b,t in zip(bm25,tfidf)]
    final = [SEMANTIC_WEIGHT*s + KEYWORD_WEIGHT*k + RECENCY_WEIGHT*r
             for s,k,r in zip(semantic,keyword,recent)]
    pos = [_positions(semantic),_positions(raw_bm25),_positions(tfidf)]
    rrf = [sum(1.0/(60+r[i]) for r in pos) for i in range(len(matches))]
    output=[]
    for i,m in enumerate(matches):
        output.append({**m,'semantic_score':semantic[i],
                       'bm25_score':raw_bm25[i],'bm25_normalized':bm25[i],
                       'tfidf_score':tfidf[i],'keyword_score':keyword[i],
                       'recency_score':recent[i], 'rrf_diagnostic':rrf[i],
                       'final_score':final[i]})
    output.sort(key=lambda x:(-x['final_score'],-x['semantic_score'],x['record']['title'].casefold()))
    for i,item in enumerate(output,1): item['rank']=i
    return output if top_n is None else output[:top_n]
