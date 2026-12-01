"""
ResearchMate - Part 2 / Tasks 4 + 5: the agent.

Flow for one question
---------------------
 1. route the question to ONE domain (or ask the user to pick)
 2. tool 1: local_search_tool  -> top chunks from THAT domain's index
 3. threshold check: a chunk is VERIFIED only if cosine >= threshold
 4. enough verified chunks?  -> answer from local papers (API NOT called)
 5. otherwise tool 2: search_academic_papers (the Part 1 APIs)
 6. new papers -> domain database + domain index (update_domain_database)
 7. search the updated index again and re-check the threshold
 8. still nothing verified -> say so (no invented answer, no citations)

The result is a plain dict. It contains the numbered, ranked list of
papers (`sources`) that the answer must cite, so the chatbot, the
citation audit and the UI all talk about the same [1], [2], ... numbers.
"""

import importlib.util
import os
import pickle
import sys

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from config import (                                            # noqa: E402
    ENABLE_API_FALLBACK,
    RAG_MAX_SOURCES,
    RAG_MIN_GOOD_CHUNKS,
    RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
)
from domain_config import (                                     # noqa: E402
    DOMAINS, detect_domain, domain_index_path, domain_name, slug_from_name,
)
from domain_store import parse_authors                          # noqa: E402


# ============================================================
# loading the other pipeline files (their names start with digits)
# ============================================================

_MODULES = {}


def _load(filename):
    if filename not in _MODULES:
        spec = importlib.util.spec_from_file_location(
            "rm_" + filename.replace(".py", "").replace("-", "_"),
            os.path.join(BASE_DIR, filename),
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULES[filename] = module
    return _MODULES[filename]


def get_embedding_model():
    return _load("15_domain_rag_index.py").get_model()


# ============================================================
# index cache (reloads automatically when the .pkl changes)
# ============================================================

_INDEX_CACHE = {}


def load_rag_index(slug):
    path = str(domain_index_path(slug))
    if not os.path.exists(path):
        return None
    stamp = os.path.getmtime(path)
    cached = _INDEX_CACHE.get(slug)
    if cached and cached[0] == stamp:
        return cached[1]
    with open(path, "rb") as file:
        index = pickle.load(file)
    _INDEX_CACHE[slug] = (stamp, index)
    return index


# ============================================================
# TOOL 1 - local search
# ============================================================

def local_search_tool(question, slug, model, top_k=RAG_TOP_K):
    """Top-k chunks of ONE domain index, each with its cosine score."""
    index = load_rag_index(slug)
    if not index or not len(index.get("records", [])):
        return []

    embeddings = np.asarray(index["embeddings"])
    query = model.encode([question], normalize_embeddings=True)[0]
    scores = embeddings @ query                   # cosine (unit vectors)

    order = np.argsort(-scores)[:top_k]
    results = []
    for i in order:
        record = dict(index["records"][i])
        record["semantic_score"] = float(scores[i])
        record["evidence"] = record.get("evidence") or record.get("chunk", "")
        record["chunk"] = record["evidence"]
        results.append(record)
    return results


def verify_chunks(chunks, threshold):
    """Verified = similarity >= threshold AND real evidence text."""
    return [
        c for c in chunks
        if c["semantic_score"] >= threshold and c.get("evidence", "").strip()
    ]


# ============================================================
# sources: group verified chunks into numbered, ranked papers
# ============================================================

def format_authors(authors):
    authors = [a for a in (authors or []) if a]
    if not authors:
        return "Unknown authors"
    if len(authors) <= 2:
        return " & ".join(authors)
    return f"{authors[0]} et al."


def make_citation(src):
    parts = [format_authors(src["authors"])]
    parts.append(f"({src['year']})" if src.get("year") else "(n.d.)")
    parts.append(src["title"] + ".")
    if src.get("journal"):
        parts.append(src["journal"] + ".")
    link = (f"https://doi.org/{src['doi']}" if src.get("doi")
            else src.get("url", ""))
    if link:
        parts.append(link)
    return " ".join(parts)


def build_sources(question, verified, max_sources=RAG_MAX_SOURCES):
    """
    One entry per PAPER (not per chunk), so [1] always means the same
    paper. Papers are ordered by the Part 1 formula:
        70% semantic + 20% keyword + 10% recency
    """
    ranker = _load("10_semantic_search.py")

    by_paper = {}
    for chunk in verified:
        by_paper.setdefault(chunk["paper_id"], []).append(chunk)

    papers = []
    for paper_id, chunks in by_paper.items():
        chunks.sort(key=lambda c: c["semantic_score"], reverse=True)
        first = chunks[0]
        papers.append({
            "paper_id": paper_id,
            "title": first.get("title", ""),
            "authors": parse_authors(first.get("authors", [])),
            "year": first.get("year", ""),
            "doi": first.get("doi", ""),
            "url": first.get("url", ""),
            "source": first.get("source", ""),
            "journal": first.get("journal", ""),
            "keywords": first.get("keywords", ""),
            "abstract": " ".join(c["evidence"] for c in chunks),
            "chunks": chunks,
            "_best": first["semantic_score"],
        })

    ranked = []
    for paper in papers:
        scores = ranker.score_paper(question, paper, paper["_best"])
        paper.update(scores)
        ranked.append(paper)

    ranked.sort(key=lambda p: p["final_score"], reverse=True)

    sources = []
    for number, paper in enumerate(ranked[:max_sources], start=1):
        paper.pop("_best", None)
        paper.pop("abstract", None)
        paper["number"] = number
        paper["citation"] = make_citation(paper)
        sources.append(paper)
    return sources


# ============================================================
# result helper
# ============================================================

def _result(**kw):
    base = {
        "success": False, "status": "", "message": "", "domain": None,
        "domain_name": None, "retrieval_mode": "none",
        "api_fallback_used": False, "api_tool_called": False,
        "api_papers_found": 0, "new_papers_added": 0, "api_errors": {},
        "threshold": RAG_SIMILARITY_THRESHOLD,
        "min_good_chunks": RAG_MIN_GOOD_CHUNKS,
        "results": [], "verified_results": [], "sources": [],
        "closest_unverified": [], "candidates": [], "trace": [],
    }
    base.update(kw)
    # names the old chatbot used
    base["mode"] = base["retrieval_mode"]
    base["api_called"] = base["api_tool_called"]
    return base


# ============================================================
# THE AGENT
# ============================================================

def run_agent(
    question,
    domain=None,
    threshold=None,
    top_k=None,
    min_good_chunks=None,
    allow_api=True,
    model=None,
):
    """
    question  : the user question
    domain    : slug or display name chosen by the user (None = auto-detect)
    threshold : override of RAG_SIMILARITY_THRESHOLD for this call
    """
    question = str(question or "").strip()
    threshold = RAG_SIMILARITY_THRESHOLD if threshold is None else threshold
    top_k = top_k or RAG_TOP_K
    min_good = RAG_MIN_GOOD_CHUNKS if min_good_chunks is None else min_good_chunks
    trace = []

    if not question:
        return _result(status="empty", message="Question is empty.")

    # ---------------- 1. domain ----------------
    slug = slug_from_name(domain) if domain else None
    if slug:
        trace.append(f"Domain chosen by user: {domain_name(slug)}")
    else:
        detected = detect_domain(question)
        slug = detected["domain"]
        if not slug:
            return _result(
                status="domain_required",
                retrieval_mode="domain_required",
                message=("I could not match your question to a single "
                         "domain. Please pick one."),
                candidates=detected.get("candidates") or list(DOMAINS),
                trace=["Domain detection: " + detected["status"]],
            )
        trace.append(
            f"Domain detected: {domain_name(slug)} "
            f"(keywords: {', '.join(detected['matches'][:5])})"
        )

    if load_rag_index(slug) is None:
        return _result(
            status="no_index", domain=slug, domain_name=domain_name(slug),
            message=f"No RAG index for {domain_name(slug)}. "
                    "Run 15_domain_rag_index.py first.",
            trace=trace,
        )

    model = model or get_embedding_model()

    # ---------------- 2-3. local search + threshold ----------------
    local = local_search_tool(question, slug, model, top_k)
    verified = verify_chunks(local, threshold)
    best = local[0]["semantic_score"] if local else 0.0
    trace.append(
        f"Local search tool: {len(local)} chunks, best similarity "
        f"{best:.3f}; {len(verified)} chunk(s) >= threshold {threshold:.2f}"
    )

    # ---------------- 4. local answer ----------------
    if len(verified) >= max(min_good, 1):
        trace.append("Decision: local papers cover the question - "
                     "API tool NOT called")
        return _result(
            success=True, status="answered_local", retrieval_mode="local_rag",
            domain=slug, domain_name=domain_name(slug),
            threshold=threshold, min_good_chunks=min_good,
            results=local, verified_results=verified,
            sources=build_sources(question, verified),
            message="Answered from verified local evidence.",
            trace=trace,
        )

    # ---------------- 5. API fallback ----------------
    if not (allow_api and ENABLE_API_FALLBACK):
        trace.append("Decision: local evidence too weak; API fallback disabled")
        return _result(
            status="insufficient_evidence", retrieval_mode="insufficient_local",
            domain=slug, domain_name=domain_name(slug),
            threshold=threshold, min_good_chunks=min_good,
            results=local, closest_unverified=local[:3],
            message="Local papers did not meet the similarity threshold.",
            trace=trace,
        )

    trace.append("Decision: local evidence too weak - calling the API tool")
    try:
        api = _load("17_api_search_tool.py").search_academic_papers(question)
    except Exception as error:
        trace.append(f"API tool failed: {error}")
        return _result(
            status="api_failed", retrieval_mode="api_fallback_failed",
            domain=slug, domain_name=domain_name(slug),
            api_fallback_used=True, api_tool_called=True,
            threshold=threshold, min_good_chunks=min_good,
            results=local, closest_unverified=local[:3],
            message="Local evidence was weak and the API search failed.",
            trace=trace,
        )

    trace.append(
        f"API tool returned {len(api['papers'])} unique papers "
        f"({', '.join(f'{k}:{v}' for k, v in api['per_api'].items())})"
    )

    # ---------------- 6. store new papers + index them ----------------
    update = _load("18_update_domain_database.py").update_domain_database(
        api["papers"], slug, model=model
    )
    trace.append(
        f"Domain database '{domain_name(slug)}': {update['added']} added, "
        f"{update['duplicates']} duplicates skipped, "
        f"{update['chunks_added']} chunks indexed"
    )

    # ---------------- 7. search again ----------------
    local2 = local_search_tool(question, slug, model, top_k)
    verified2 = verify_chunks(local2, threshold)
    best2 = local2[0]["semantic_score"] if local2 else 0.0
    trace.append(
        f"Updated index: best similarity {best2:.3f}; "
        f"{len(verified2)} chunk(s) >= threshold"
    )

    common = dict(
        domain=slug, domain_name=domain_name(slug),
        api_fallback_used=True, api_tool_called=True,
        api_papers_found=len(api["papers"]),
        new_papers_added=update["added"], api_errors=api["errors"],
        threshold=threshold, min_good_chunks=min_good,
        results=local2, trace=trace,
    )

    if len(verified2) >= max(min_good, 1):
        return _result(
            success=True, status="answered_after_api",
            retrieval_mode="api_updated_local_rag",
            verified_results=verified2,
            sources=build_sources(question, verified2),
            message="Local evidence was weak, so new papers were fetched, "
                    "stored in the domain database and used.",
            **common,
        )

    # ---------------- 8. still not enough ----------------
    return _result(
        status="insufficient_evidence",
        retrieval_mode="insufficient_evidence",
        closest_unverified=local2[:3],
        message="Even after searching the academic APIs, no paper met the "
                "similarity threshold, so I will not answer from them.",
        **common,
    )


# ============================================================
# terminal test
# ============================================================

if __name__ == "__main__":
    question = input("Enter your research question: ").strip()
    out = run_agent(question)

    print("\n" + "=" * 60)
    print("Status        :", out["status"])
    print("Domain        :", out["domain_name"])
    print("API tool used :", out["api_tool_called"])
    print("Message       :", out["message"])
    print("\nAgent trace:")
    for step in out["trace"]:
        print("  -", step)

    for src in out["sources"]:
        print(f"\n[{src['number']}] {src['citation']}")
        print(f"    final {src['final_score']}  semantic {src['semantic_score']}"
              f"  keyword {src['keyword_score']}  recency {src['recency_score']}")
        print("    evidence:", src["chunks"][0]["evidence"][:200], "...")