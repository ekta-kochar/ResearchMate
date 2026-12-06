"""Local-first threshold decision, conditional PubMed retrieval and 70/20/10 ranking."""
from __future__ import annotations
from config import SEMANTIC_THRESHOLD, MIN_RELEVANT_PAPERS, MAX_PUBMED_RESULTS
from database import PaperStore
from pubmed_api import search_pubmed
from online_cache import was_searched, mark_searched
from hybrid_ranking import rank

def retrieve(question: str, *, store: PaperStore | None=None, threshold: float | None=None,
             min_relevant: int | None=None, online: bool=True, force_refresh: bool=False,
             top_n: int=10, candidate_k: int=100, max_pubmed: int | None=None) -> dict:
    """Check local semantic quality before API; cache is a request-control only.

    Explicit refresh overrides the cache when fallback is needed. A repeated
    query with insufficient local evidence can be retried if no successful
    cached PubMed response exists. No online requests are made when local is
    sufficient, regardless of the refresh checkbox.
    """
    if not question.strip():
        raise ValueError('Question cannot be empty.')
    store=store if store is not None else PaperStore()
    threshold=SEMANTIC_THRESHOLD if threshold is None else threshold
    min_relevant=MIN_RELEVANT_PAPERS if min_relevant is None else min_relevant
    max_pubmed=MAX_PUBMED_RESULTS if max_pubmed is None else max_pubmed
    local=store.search(question,k=candidate_k)
    local_count=sum(m['semantic_score']>=threshold for m in local)
    sufficient=local_count>=min_relevant
    api_called=False
    api_count=0
    api_error=None
    status='Local evidence meets the semantic relevance gate; no PubMed call needed.'
    if not sufficient and online:
        if was_searched(question) and not force_refresh:
            status=('This exact query has already returned PubMed records; reusing local results. '
                    'Local evidence is still below the threshold; enable Force refresh to try PubMed again.')
        else:
            try:
                incoming=search_pubmed(question,max_results=max_pubmed)
                api_called=True
                api_count=len(incoming)
                if incoming:
                    store.upsert(incoming)
                    mark_searched(question,len(incoming))
                    status=f'PubMed returned {len(incoming)} records. Saved to the local database and searched again.'
                else:
                    status='PubMed returned no records. Showing available local results.'
            except Exception as exc:
                api_error=str(exc)
                status=f'PubMed lookup failed; using available local results. Error: {exc}'
    elif not sufficient and not online:
        status='Local evidence is below threshold and PubMed fallback is disabled.'
    matches=store.search(question,k=candidate_k) if api_called and api_count else local
    ranked=rank(matches,question,top_n=top_n)
    return {'matches':ranked,'status':status,'api_called':api_called,'api_count':api_count,
            'api_error':api_error,'local_sufficient':sufficient,
            'best_local_similarity':max((m['semantic_score'] for m in local),default=0.0),
            'local_relevant_count':local_count,
            'relevant_count':sum(m['semantic_score']>=threshold for m in matches),
            'db_count':store.count()}
