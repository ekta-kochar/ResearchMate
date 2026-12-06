"""Compute TF-IDF cosine similarities for query and candidate papers."""
from __future__ import annotations
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocessing import lexical_text

def scores(query: str, papers: list[dict]) -> list[float]:
    if not papers: return []
    texts=[lexical_text(p) for p in papers]
    if not any(texts) or not query.strip(): return [0.0]*len(papers)
    vectorizer=TfidfVectorizer(stop_words='english',ngram_range=(1,2),max_features=30000)
    try:
        matrix=vectorizer.fit_transform(texts+[query])
        return cosine_similarity(matrix[-1],matrix[:-1]).flatten().tolist()
    except ValueError: # e.g. all stop words
        return [0.0]*len(papers)
