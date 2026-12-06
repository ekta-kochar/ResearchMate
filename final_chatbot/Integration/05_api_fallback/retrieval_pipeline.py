
"""Stage 5.3: ResearchMate retrieval pipeline.

Features:
- Search verified ChromaDB
- Adjustable semantic similarity threshold
- Automatic PubMed fallback
- Rank PubMed papers without saving them
- DOI/PMID deduplication
- Optional persistent caching
- Hybrid ranking: 70% semantic, 20% keyword, 10% recency
- Structured output for conversational RAG

Default mode does not modify either database.
Use --commit to enable caching.
"""

import argparse
import json
import sys
from pathlib import Path

import chromadb
import numpy as np
import requests


# ==================================================
# 1. PROJECT PATHS AND IMPORTS
# ==================================================

ROOT = Path(__file__).resolve().parents[1]

for folder in [
    ROOT,
    ROOT / "01_pdf_ingestion",
    ROOT / "02_embeddings",
    ROOT / "04_retrieval_ranking",
    ROOT / "05_api_fallback",
]:
    sys.path.insert(0, str(folder))

from config import DB_PATH
from semantic_similarity import embed
from hybrid_ranking import rank
from bm25_retrieval import scores as local_bm25_scores
from pubmed_api import search_pubmed
from online_cache import (
    cache_papers,
    make_document,
    normalize_doi,
    normalize_pmid,
)


# ==================================================
# 2. CONFIGURATION
# ==================================================

DOMAIN = "biology"

CHROMA_COLLECTION = "researchmate_biology_verified"

ES_INDEX = "researchmate_biology_verified"

ES_URL = "http://localhost:9200"

DEFAULT_THRESHOLD = 0.65
DEFAULT_MIN_RELEVANT = 2
DEFAULT_TOP_K = 5
DEFAULT_API_RESULTS = 10


# ==================================================
# 3. IDENTIFIER MATCHING
# ==================================================

def paper_identifiers(paper):
    """Return identifiers used for deduplication."""

    doi = normalize_doi(paper.get("doi"))
    pmid = normalize_pmid(paper.get("pmid"))

    paper_id = str(paper.get("id") or "").strip()

    return doi, pmid, paper_id


def same_paper(first, second):
    """Check whether two records describe one paper."""

    doi_a, pmid_a, id_a = paper_identifiers(first)
    doi_b, pmid_b, id_b = paper_identifiers(second)

    if doi_a and doi_b and doi_a == doi_b:
        return True

    if pmid_a and pmid_b and pmid_a == pmid_b:
        return True

    if id_a and id_b and id_a == id_b:
        return True

    return False


# ==================================================
# 4. SEARCH LOCAL CHROMADB
# ==================================================

def search_local(query):
    """Retrieve semantic scores for local papers."""

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    collection = client.get_collection(
        name=CHROMA_COLLECTION
    )

    total = collection.count()

    if total == 0:
        return []

    query_vector = embed([query])

    response = collection.query(
        query_embeddings=query_vector.tolist(),
        n_results=total,
        include=["metadatas", "distances"],
    )

    matches = []

    for metadata, distance in zip(
        response["metadatas"][0],
        response["distances"][0],
    ):

        paper = json.loads(metadata["paper_json"])

        similarity = max(
            0.0,
            min(1.0, 1.0 - float(distance))
        )

        matches.append({
            "record": paper,
            "distance": float(distance),
            "semantic_score": similarity,
            "retrieval_source": "local",
        })

    return matches


# ==================================================
# 5. CHECK THRESHOLD
# ==================================================

def check_relevance(
    matches,
    threshold=DEFAULT_THRESHOLD,
    min_relevant=DEFAULT_MIN_RELEVANT,
):
    """Decide whether additional evidence is needed."""

    relevant = [
        match
        for match in matches
        if match["semantic_score"] >= threshold
    ]

    return {
        "relevant_count": len(relevant),
        "fallback_required": len(relevant) < min_relevant,
    }


# ==================================================
# 6. SEMANTIC SCORES FOR PUBMED PAPERS
# ==================================================

def score_api_papers(query, papers):
    """Compute MiniLM cosine similarity for PubMed records.

    Uses the same embedding model and document
    construction as the verified ChromaDB records.
    """

    if not papers:
        return []

    query_vector = embed([query])[0]

    documents = [
        make_document(paper)
        for paper in papers
    ]

    document_vectors = embed(documents)

    query_norm = np.linalg.norm(query_vector)

    document_norms = np.linalg.norm(
        document_vectors,
        axis=1
    )

    denominators = (
        document_norms * query_norm
    )

    similarities = np.divide(
        document_vectors @ query_vector,
        denominators,
        out=np.zeros(
            len(papers),
            dtype=float
        ),
        where=denominators > 0,
    )

    matches = []

    for paper, score in zip(
        papers,
        similarities
    ):

        similarity = max(
            0.0,
            min(1.0, float(score))
        )

        matches.append({
            "record": paper,
            "distance": 1.0 - similarity,
            "semantic_score": similarity,
            "retrieval_source": "pubmed",
        })

    return matches


# ==================================================
# 7. COMBINE AND DEDUPLICATE CANDIDATES
# ==================================================

def combine_candidates(local_matches, api_matches):
    """Merge papers without duplicating DOIs or PMIDs.

    Prefer existing local records when a paper
    occurs in both local and API results.
    """

    combined = list(local_matches)

    duplicate_count = 0

    for incoming in api_matches:

        incoming_paper = incoming["record"]

        duplicate = any(
            same_paper(
                incoming_paper,
                existing["record"]
            )
            for existing in combined
        )

        if duplicate:
            duplicate_count += 1
            continue

        combined.append(incoming)

    return combined, duplicate_count


# ==================================================
# 8. ELASTICSEARCH BM25 FOR LOCAL-ONLY SEARCH
# ==================================================

def get_elasticsearch_scores(query, candidate_ids):
    """Retrieve Elasticsearch BM25 scores."""

    if not candidate_ids:
        return {}

    session = requests.Session()
    session.trust_env = False

    search_body = {
        "size": len(candidate_ids),
        "query": {
            "bool": {
                "must": [
                    {
                        "multi_match": {
                            "query": query,
                            "fields": [
                                "keywords^4",
                                "mesh_terms^4",
                                "title^3",
                                "abstract",
                            ],
                            "type": "best_fields",
                        }
                    }
                ],
                "filter": [
                    {
                        "ids": {
                            "values": candidate_ids
                        }
                    }
                ],
            }
        },
    }

    response = session.post(
        f"{ES_URL}/{ES_INDEX}/_search",
        json=search_body,
        timeout=30,
    )

    response.raise_for_status()

    hits = response.json()["hits"]["hits"]

    return {
        hit["_id"]: float(hit["_score"])
        for hit in hits
    }


# ==================================================
# 9. CALCULATE HYBRID RANKING
# ==================================================

def hybrid_rank_candidates(
    matches,
    query,
    top_k=DEFAULT_TOP_K,
    mixed_sources=False,
):
    """Rank papers using existing hybrid_ranking.py.

    Local-only retrieval:
        Elasticsearch BM25.

    When PubMed fallback occurs:
        Python BM25 over the combined corpus.

    Using one BM25 corpus for mixed candidates
    avoids comparing Elasticsearch raw scores
    against independently calculated BM25 scores.
    """

    if not matches:
        return [], "none"

    papers = [
        match["record"]
        for match in matches
    ]

    if mixed_sources:

        bm25_values = local_bm25_scores(
            query,
            papers
        )

        bm25_source = "python_bm25_combined"

    else:

        candidate_ids = [
            paper["id"]
            for paper in papers
        ]

        es_scores = get_elasticsearch_scores(
            query,
            candidate_ids
        )

        bm25_values = [
            es_scores.get(paper_id, 0.0)
            for paper_id in candidate_ids
        ]

        bm25_source = "elasticsearch"

    ranked = rank(
        matches=matches,
        query=query,
        top_n=top_k,
        external_bm25=bm25_values,
    )

    return ranked, bm25_source


# ==================================================
# 10. MAIN RETRIEVAL FUNCTION
# ==================================================

def retrieve(
    query,
    threshold=DEFAULT_THRESHOLD,
    min_relevant=DEFAULT_MIN_RELEVANT,
    top_k=DEFAULT_TOP_K,
    max_api_results=DEFAULT_API_RESULTS,
    commit=False,
):
    """Return ranked research evidence.

    The threshold controls API fallback.

    PubMed results can be ranked immediately,
    even without saving them to databases.

    With commit=True, new PubMed papers are
    also cached for future searches.
    """

    query = query.strip()

    if not query:
        raise ValueError(
            "Research query cannot be empty."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    if min_relevant < 1:
        raise ValueError(
            "min_relevant must be at least 1."
        )

    if top_k < 1:
        raise ValueError(
            "top_k must be at least 1."
        )

    if max_api_results < 1:
        raise ValueError(
            "max_api_results must be at least 1."
        )

    print(
        "\n========== RESEARCHMATE RETRIEVAL =========="
    )

    print("Query:", query)
    print("Threshold:", threshold)
    print("Minimum relevant:", min_relevant)
    print("Caching enabled:", commit)

    # ----------------------------------------------
    # STEP A: LOCAL SEMANTIC RETRIEVAL
    # ----------------------------------------------

    print(
        "\nStep 1: Searching local ChromaDB...",
        flush=True
    )

    local_matches = search_local(query)

    local_relevance = check_relevance(
        local_matches,
        threshold=threshold,
        min_relevant=min_relevant,
    )

    print(
        "Local papers available:",
        len(local_matches)
    )

    print(
        "Local papers meeting threshold:",
        local_relevance["relevant_count"]
    )

    # ----------------------------------------------
    # STEP B: FALLBACK DECISION
    # ----------------------------------------------

    fallback_triggered = (
        local_relevance["fallback_required"]
    )

    pubmed_papers = []
    api_matches = []

    cache_summary = None
    api_error = None

    if fallback_triggered:

        print(
            "\nStep 2: PubMed fallback triggered.",
            flush=True
        )

        try:

            pubmed_papers = search_pubmed(
                query,
                max_results=max_api_results,
            )

            print(
                "Usable PubMed papers:",
                len(pubmed_papers)
            )

            # Calculate semantic scores for
            # API papers, even without caching.
            if pubmed_papers:

                print(
                    "\nCalculating PubMed semantic scores...",
                    flush=True
                )

                api_matches = score_api_papers(
                    query,
                    pubmed_papers
                )

                # Optional persistent caching.
                if commit:

                    print(
                        "\nCaching PubMed papers...",
                        flush=True
                    )

                    cache_summary = cache_papers(
                        pubmed_papers,
                        commit=True
                    )

                    # Reload updated local records.
                    # API results remain in memory too,
                    # in case some writes failed.
                    local_matches = search_local(
                        query
                    )

        except Exception as exc:

            api_error = str(exc)

            print(
                "API fallback error:",
                api_error
            )

            print(
                "Continuing with available evidence."
            )

    else:

        print(
            "\nStep 2: Local evidence sufficient."
        )

        print("PubMed not called.")

    # ----------------------------------------------
    # STEP C: COMBINE CANDIDATES
    # ----------------------------------------------

    print(
        "\nStep 3: Preparing candidate papers...",
        flush=True
    )

    if fallback_triggered:

        # Retain local and API evidence, even if
        # no candidate meets the strict threshold.
        candidates, duplicates_removed = (
            combine_candidates(
                local_matches,
                api_matches
            )
        )

    else:

        # Local-only retrieval: use qualifying papers
        # just like the previous version.
        candidates = [
            match
            for match in local_matches
            if match["semantic_score"] >= threshold
        ]

        duplicates_removed = 0

    relevant_candidates = sum(
        match["semantic_score"] >= threshold
        for match in candidates
    )

    api_candidates = sum(
        match["retrieval_source"] == "pubmed"
        for match in candidates
    )

    print(
        "Total unique candidates:",
        len(candidates)
    )

    print(
        "Candidates meeting threshold:",
        relevant_candidates
    )

    print(
        "Uncached/API candidates:",
        api_candidates
    )

    print(
        "Duplicate API papers removed:",
        duplicates_removed
    )

    # ----------------------------------------------
    # STEP D: HYBRID RANKING
    # ----------------------------------------------

    print(
        "\nStep 4: Calculating hybrid ranking...",
        flush=True
    )

    ranked, bm25_source = hybrid_rank_candidates(
        matches=candidates,
        query=query,
        top_k=top_k,
        mixed_sources=fallback_triggered,
    )

    # Add evidence provenance information.
    for item in ranked:

        item["meets_threshold"] = (
            item["semantic_score"] >= threshold
        )

        item["retrieval_source"] = item.get(
            "retrieval_source", "local"
        )

    print("BM25 source:", bm25_source)

    print(
        "Ranked results:",
        len(ranked)
    )

    # ----------------------------------------------
    # STEP E: RETURN STRUCTURED RESULTS
    # ----------------------------------------------

    return {
        "query": query,
        "domain": DOMAIN,
        "threshold": threshold,
        "min_relevant": min_relevant,

        "local_papers": len(local_matches),
        "local_relevant_before_fallback":
            local_relevance["relevant_count"],

        "fallback_triggered": fallback_triggered,

        "pubmed_retrieved": len(pubmed_papers),

        "api_candidates": api_candidates,

        "duplicates_removed": duplicates_removed,

        "total_candidates": len(candidates),

        "relevant_papers": relevant_candidates,

        "bm25_source": bm25_source,

        "cache_committed": commit,

        "cache_summary": cache_summary,

        "api_error": api_error,

        "ranked_results": ranked,
    }


# ==================================================
# 11. COMMAND-LINE TEST
# ==================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default=(
            "How does temperature affect adaptation "
            "and gene expression in Drosophila?"
        ),
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
    )

    parser.add_argument(
        "--min-relevant",
        type=int,
        default=DEFAULT_MIN_RELEVANT,
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
    )

    parser.add_argument(
        "--max-api-results",
        type=int,
        default=DEFAULT_API_RESULTS,
    )

    parser.add_argument(
        "--commit",
        action="store_true",
        help="Persist new PubMed records",
    )

    args = parser.parse_args()

    result = retrieve(
        query=args.query,
        threshold=args.threshold,
        min_relevant=args.min_relevant,
        top_k=args.top_k,
        max_api_results=args.max_api_results,
        commit=args.commit,
    )

    print(
        "\n========== RETRIEVAL SUMMARY =========="
    )

    print(
        "PubMed fallback triggered:",
        result["fallback_triggered"]
    )

    print(
        "PubMed papers retrieved:",
        result["pubmed_retrieved"]
    )

    print(
        "Total unique candidates:",
        result["total_candidates"]
    )

    print(
        "Candidates meeting threshold:",
        result["relevant_papers"]
    )

    print(
        "BM25 source:",
        result["bm25_source"]
    )

    print(
        "Ranked results:",
        len(result["ranked_results"])
    )

    if result["api_error"]:

        print(
            "API error:",
            result["api_error"]
        )

    # ----------------------------------------------
    # Display ranked papers
    # ----------------------------------------------

    for item in result["ranked_results"]:

        paper = item["record"]

        print(
            f"\nRank {item['rank']}"
        )

        print(
            "Title:",
            paper.get("title")
        )

        print(
            "Year:",
            paper.get("year")
        )

        print(
            "DOI:",
            paper.get("doi")
        )

        print(
            "Source:",
            item["retrieval_source"]
        )

        print(
            "Semantic:",
            f"{item['semantic_score']:.4f}"
        )

        print(
            "BM25 normalized:",
            f"{item['bm25_normalized']:.4f}"
        )

        print(
            "TF-IDF:",
            f"{item['tfidf_score']:.4f}"
        )

        print(
            "Keyword:",
            f"{item['keyword_score']:.4f}"
        )

        print(
            "Recency:",
            f"{item['recency_score']:.4f}"
        )

        print(
            "Final score:",
            f"{item['final_score']:.4f}"
        )

        print(
            "Meets threshold:",
            item["meets_threshold"]
        )

    print(
        "\nStage 5.3 retrieval test completed."
    )


if __name__ == "__main__":
    main()
