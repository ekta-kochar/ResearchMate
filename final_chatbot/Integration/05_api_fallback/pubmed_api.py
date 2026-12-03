"""Stage 5: PubMed API retrieval for ResearchMate.

Searches PubMed using NCBI E-utilities:
1. ESearch finds relevant PubMed IDs.
2. EFetch retrieves publication metadata.

Does not modify ChromaDB or Elasticsearch.
"""

import os
import re
import time
import argparse
import xml.etree.ElementTree as ET

import requests


BASE_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"

NCBI_EMAIL = os.getenv("NCBI_EMAIL", "")
NCBI_API_KEY = os.getenv("NCBI_API_KEY", "")

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": "ResearchMate/1.0"
})


# --------------------------------------------------
# 1. Helper functions
# --------------------------------------------------

def clean_text(value):
    if not value:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip()


def xml_text(element):
    """Extract text, including nested XML tags."""
    if element is None:
        return ""
    return clean_text("".join(element.itertext()))


def extract_year(article):
    """Find the paper's publication year."""

    paths = [
        ".//Article/ArticleDate/Year",
        ".//JournalIssue/PubDate/Year",
        ".//PubMedPubDate[@PubStatus='pubmed']/Year",
    ]

    for path in paths:
        value = article.findtext(path)

        if value and re.fullmatch(r"\d{4}", value.strip()):
            return int(value.strip())

    medline_date = article.findtext(
        ".//JournalIssue/PubDate/MedlineDate"
    )

    if medline_date:
        match = re.search(r"\b(19|20)\d{2}\b", medline_date)
        if match:
            return int(match.group())

    return None


def extract_abstract(article):
    """Combine abstract sections into one text."""

    sections = article.findall(
        ".//Article/Abstract/AbstractText"
    )

    parts = []

    for section in sections:
        text = xml_text(section)
        label = section.attrib.get("Label", "")

        if text:
            parts.append(
                f"{label}: {text}" if label else text
            )

    return " ".join(parts)


def extract_authors(article):
    authors = []

    for author in article.findall(
        ".//Article/AuthorList/Author"
    ):
        collective = author.findtext("CollectiveName")

        if collective:
            authors.append(clean_text(collective))
            continue

        given = author.findtext("ForeName") or ""
        family = author.findtext("LastName") or ""

        name = clean_text(f"{given} {family}")

        if name:
            authors.append(name)

    return authors


def extract_doi(article):
    """Find DOI from PubMed's identifier fields."""

    for identifier in article.findall(
        ".//PubmedData/ArticleIdList/ArticleId"
    ):
        if identifier.attrib.get("IdType") == "doi":
            return clean_text(identifier.text).lower()

    for identifier in article.findall(
        ".//Article/ELocationID"
    ):
        if identifier.attrib.get("EIdType") == "doi":
            return clean_text(identifier.text).lower()

    return ""


def extract_keywords(article):
    """Extract author/indexed keyword lists when available."""

    terms = []

    for keyword in article.findall(
        ".//MedlineCitation/KeywordList/Keyword"
    ):
        value = xml_text(keyword)

        if value and value not in terms:
            terms.append(value)

    return terms


def extract_mesh(article):
    """Extract MeSH descriptors."""

    terms = []

    for descriptor in article.findall(
        ".//MedlineCitation/MeshHeadingList/"
        "MeshHeading/DescriptorName"
    ):
        value = xml_text(descriptor)

        if value and value not in terms:
            terms.append(value)

    return terms


# --------------------------------------------------
# 2. NCBI request helper
# --------------------------------------------------

def ncbi_request(endpoint, params):

    params = dict(params)
    params["tool"] = "ResearchMate"

    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL

    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY

    url = f"{BASE_URL}/{endpoint}"

    last_error = None

    for attempt in range(3):
        try:
            response = SESSION.get(
                url,
                params=params,
                timeout=30,
            )

            response.raise_for_status()
            return response

        except requests.RequestException as error:
            last_error = error

            if attempt < 2:
                time.sleep(2 * (attempt + 1))

    raise RuntimeError(
        f"NCBI request failed: {last_error}"
    )


# --------------------------------------------------
# 3. Search PubMed for PMIDs
# --------------------------------------------------

def search_pmids(query, max_results=10):

    print("\nSearching PubMed...", flush=True)
    print("Query:", query, flush=True)

    response = ncbi_request(
        "esearch.fcgi",
        {
            "db": "pubmed",
            "term": query,
            "retmax": max_results,
            "retmode": "json",
            "sort": "relevance",
        },
    )

    data = response.json()

    results = data.get("esearchresult", {})

    pmids = results.get("idlist", [])

    print(
        "Total PubMed matches:",
        results.get("count", "unknown"),
    )

    print("PMIDs selected:", len(pmids))

    return pmids


# --------------------------------------------------
# 4. Fetch and standardise paper metadata
# --------------------------------------------------

def fetch_papers(pmids):

    if not pmids:
        return []

    # Respect NCBI's unauthenticated request limits.
    time.sleep(0.4)

    response = ncbi_request(
        "efetch.fcgi",
        {
            "db": "pubmed",
            "id": ",".join(pmids),
            "retmode": "xml",
        },
    )

    root = ET.fromstring(response.content)

    papers = []

    for article in root.findall(".//PubmedArticle"):

        pmid = clean_text(
            article.findtext(
                ".//MedlineCitation/PMID"
            )
        )

        if not pmid:
            continue

        title = xml_text(
            article.find(".//Article/ArticleTitle")
        )

        abstract = extract_abstract(article)
        doi = extract_doi(article)
        year = extract_year(article)

        keywords = extract_keywords(article)
        mesh_terms = extract_mesh(article)
        authors = extract_authors(article)

        # Exclude records without an abstract, as they
        # are not useful for our current RAG pipeline.
        if not title or not abstract:
            continue

        paper = {
            "id": (
                f"doi:{doi}" if doi
                else f"pmid:{pmid}"
            ),
            "pmid": pmid,
            "doi": doi,
            "title": title,
            "abstract": abstract,
            "authors": authors,
            "keywords": keywords,
            "mesh_terms": mesh_terms,
            "year": str(year) if year else "",
            "domain": "biology",
            "source": "pubmed",
            "url": (
                f"https://doi.org/{doi}" if doi
                else f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            ),
        }

        papers.append(paper)

    return papers


# --------------------------------------------------
# 5. Main reusable function
# --------------------------------------------------

def search_pubmed(query, max_results=10):

    pmids = search_pmids(
        query,
        max_results=max_results,
    )

    if not pmids:
        print("No matching PubMed records found.")
        return []

    papers = fetch_papers(pmids)

    print(
        f"\nRetrieved {len(papers)} usable papers "
        "with abstracts."
    )

    return papers


# --------------------------------------------------
# 6. Standalone test
# --------------------------------------------------

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        default="CRISPR gene editing in plants",
    )

    parser.add_argument(
        "--max-results",
        type=int,
        default=10,
    )

    args = parser.parse_args()

    papers = search_pubmed(
        args.query,
        max_results=args.max_results,
    )

    print("\n========== PUBMED API RESULTS ==========")

    for index, paper in enumerate(papers, start=1):

        print(f"\nPaper {index}")

        print("Title:", paper["title"])
        print("Year:", paper["year"])
        print("PMID:", paper["pmid"])
        print("DOI:", paper["doi"])

        print("Authors:", paper["authors"][:3])

        print("Keywords:", paper["keywords"][:8])

        print("MeSH terms:", paper["mesh_terms"][:8])

        print(
            "Abstract:",
            paper["abstract"][:250] + "...",
        )

        print("URL:", paper["url"])

    print("\n========== STAGE 5 API SUMMARY ==========")

    print("Papers retrieved:", len(papers))

    print(
        "Papers with DOI:",
        sum(bool(p["doi"]) for p in papers),
    )

    print(
        "Papers with year:",
        sum(bool(p["year"]) for p in papers),
    )

    print(
        "Papers with keywords:",
        sum(bool(p["keywords"]) for p in papers),
    )

    print(
        "Papers with MeSH:",
        sum(bool(p["mesh_terms"]) for p in papers),
    )

    print("No databases were modified.")
    print("========================================")



