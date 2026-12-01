"""
ResearchMate - Part 2 / Task 6: The academic API search tool.

One tool the agent can call:

    search_academic_papers(question) -> {
        "query":        the user question,
        "search_query": keyword version actually sent to the APIs,
        "papers":       cleaned papers in the Part 1 format
                        (title, abstract, authors, year, doi, url, ...),
        "per_api":      {"Crossref": 5, "arXiv": 4, ...},
        "errors":       {"PubMed": "timeout", ...}
    }

It wraps the five Part 1 API files (02-06), runs them in parallel, cleans
every paper with the Part 1 normaliser (08_normalize_papers.normalize_paper)
and removes duplicates inside the result.

Run on its own:
    python 17_api_search_tool.py
"""

import importlib
import importlib.util
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from config import API_RESULTS_PER_SOURCE, API_TIMEOUT_SECONDS

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "api_tool_results"
OUTPUT_FILE = OUTPUT_DIR / "api_search_results.json"

if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

API_MODULES = [
    ("Crossref", "02_crossref_api", "search_crossref"),
    ("arXiv", "03_arxiv_api", "search_arxiv"),
    ("PubMed", "04_pubmed_api", "search_pubmed"),
    ("Europe PMC", "05_europepmc_api", "search_europepmc"),
    ("OpenAlex", "06_openalex_api", "search_openalex"),
]

# words that make an API return nothing when the whole question is sent
QUESTION_WORDS = {
    "what", "which", "who", "whom", "whose", "how", "why", "when",
    "where", "is", "are", "was", "were", "be", "been", "do", "does",
    "did", "can", "could", "should", "would", "will", "the", "a", "an",
    "of", "to", "in", "on", "for", "and", "or", "with", "about",
    "between", "me", "tell", "explain", "describe", "give", "show",
    "please", "it", "its", "this", "that", "these", "those", "there",
    "their", "they", "them", "from", "by", "as", "at", "into", "does",
}


def build_search_query(question):
    """'What is RAG and how does it reduce hallucination?'
       -> 'RAG reduce hallucination'"""
    words = re.findall(r"[A-Za-z0-9][A-Za-z0-9\-+]*", question)
    keep = [w for w in words if w.lower() not in QUESTION_WORDS]
    return " ".join(keep) if keep else question.strip()


def _load_normaliser():
    spec = importlib.util.spec_from_file_location(
        "researchmate_normalize", BASE_DIR / "08_normalize_papers.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.normalize_paper


def _norm_title(title):
    return re.sub(r"[^a-z0-9]+", " ", str(title or "").lower()).strip()


def _remove_duplicates(papers):
    seen_doi, seen_title, unique = set(), set(), []
    for paper in papers:
        doi = (paper.get("doi") or "").lower()
        title = _norm_title(paper.get("title"))
        if (doi and doi in seen_doi) or (title and title in seen_title):
            continue
        if doi:
            seen_doi.add(doi)
        if title:
            seen_title.add(title)
        unique.append(paper)
    return unique


def _call_api(api_name, module_name, function_name, query, limit):
    module = importlib.import_module(module_name)
    function = getattr(module, function_name)
    papers = function(query, limit=limit)
    for paper in papers:
        paper["source"] = paper.get("source") or api_name
        paper["api_used"] = api_name
    return papers


def search_academic_papers(question, limit=API_RESULTS_PER_SOURCE):
    """THE TOOL. Input: the user question. Output: see module docstring."""

    question = str(question or "").strip()
    search_query = build_search_query(question)
    normalise = _load_normaliser()

    raw, per_api, errors = [], {}, {}

    with ThreadPoolExecutor(max_workers=len(API_MODULES)) as pool:
        futures = {
            pool.submit(_call_api, name, mod, fn, search_query, limit): name
            for name, mod, fn in API_MODULES
        }
        try:
            for future in as_completed(futures, timeout=API_TIMEOUT_SECONDS):
                name = futures[future]
                try:
                    papers = future.result()
                    per_api[name] = len(papers)
                    raw.extend(papers)
                except Exception as error:          # one API failing is OK
                    per_api[name] = 0
                    errors[name] = str(error)[:200]
        except Exception:                           # overall timeout
            for future, name in futures.items():
                if name not in per_api:
                    per_api[name] = 0
                    errors[name] = "timed out"

    cleaned = []
    for number, record in enumerate(raw, start=1):
        record = dict(record)
        record["query_id"] = "LIVE_API"
        record["search_query"] = question
        paper = normalise(record, number)           # Part 1 format
        if paper.get("title"):
            paper["api_used"] = record.get("api_used", "")
            cleaned.append(paper)

    return {
        "query": question,
        "search_query": search_query,
        "papers": _remove_duplicates(cleaned),
        "per_api": per_api,
        "errors": errors,
    }


def search_all_apis(query, limit=API_RESULTS_PER_SOURCE):
    """Backward-compatible wrapper: returns only the paper list."""
    return search_academic_papers(query, limit)["papers"]


def save_results(result, path=OUTPUT_FILE):
    OUTPUT_DIR.mkdir(exist_ok=True)
    data = {
        "query": result["query"],
        "search_query": result["search_query"],
        "total_results": len(result["papers"]),
        "per_api": result["per_api"],
        "errors": result["errors"],
        "papers": result["papers"],
    }
    Path(path).write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return path


def main():
    question = input("Enter research question: ").strip()
    if not question:
        print("Query cannot be empty.")
        return

    result = search_academic_papers(question)

    print("\nSearch query sent:", result["search_query"])
    for api, count in result["per_api"].items():
        note = f"  ({result['errors'][api]})" if api in result["errors"] else ""
        print(f"  {api:12} {count} papers{note}")
    print("Total unique papers:", len(result["papers"]))
    print("Saved:", save_results(result))
    print("\nNext: python 18_update_domain_database.py <domain>")


if __name__ == "__main__":
    main()