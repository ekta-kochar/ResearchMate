"""
ResearchMate - shared helpers for the three SQLite domain databases.

Used by:
    13_setup_domain_databases.py   (initial load)
    15_domain_rag_index.py         (read papers to index)
    18_update_domain_database.py   (add new API papers)
"""

import html
import json
import re
import sqlite3

from domain_config import DOMAINS, DOMAIN_DB_DIR, domain_db_path

PAPER_COLUMNS = [
    "paper_id", "title", "authors", "abstract", "keywords", "year",
    "doi", "url", "source", "journal", "publication_type", "query_id",
    "search_query", "abstract_status", "abstract_source", "sources_seen",
    "duplicate_count", "domain",
]

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS papers (
    paper_id TEXT PRIMARY KEY,
    title TEXT,
    authors TEXT,
    abstract TEXT,
    keywords TEXT,
    year INTEGER,
    doi TEXT,
    url TEXT,
    source TEXT,
    journal TEXT,
    publication_type TEXT,
    query_id TEXT,
    search_query TEXT,
    abstract_status TEXT,
    abstract_source TEXT,
    sources_seen TEXT,
    duplicate_count INTEGER,
    domain TEXT NOT NULL
)
"""


# ------------------------------------------------------------
# normalisation helpers
# ------------------------------------------------------------

def clean_text(value):
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(clean_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(clean_text(v) for v in value.values())
    text = html.unescape(str(value))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_title(title):
    text = clean_text(title).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize_doi(doi):
    doi = clean_text(doi).lower()
    doi = re.sub(r"^https?://(dx\.)?doi\.org/", "", doi)
    doi = re.sub(r"^doi:\s*", "", doi)
    return doi.strip()


def parse_year(value):
    match = re.search(r"\b(19|20)\d{2}\b", str(value or ""))
    return int(match.group()) if match else None


def parse_authors(value):
    """authors may be a list, a JSON string or 'A; B' - return a list."""
    if isinstance(value, list):
        return [str(a) for a in value if a]
    text = str(value or "").strip()
    if not text:
        return []
    if text.startswith("["):
        try:
            return [str(a) for a in json.loads(text) if a]
        except ValueError:
            pass
    return [a.strip() for a in re.split(r";|\|", text) if a.strip()]


def make_paper_id(paper):
    return (
        clean_text(paper.get("paper_id"))
        or normalize_doi(paper.get("doi"))
        or clean_text(paper.get("url"))
        or normalize_title(paper.get("title"))
    )


# ------------------------------------------------------------
# database access
# ------------------------------------------------------------

def connect(slug):
    DOMAIN_DB_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(domain_db_path(slug))
    connection.row_factory = sqlite3.Row
    connection.execute(CREATE_TABLE_SQL)
    connection.commit()
    return connection


def _serialize(value):
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return value


def find_duplicate(connection, paper):
    """Same DOI or same normalised title -> return the stored paper_id."""
    doi = normalize_doi(paper.get("doi"))
    title = normalize_title(paper.get("title"))

    for row in connection.execute("SELECT paper_id, title, doi FROM papers"):
        if doi and normalize_doi(row["doi"]) == doi:
            return row["paper_id"]
        if title and normalize_title(row["title"]) == title:
            return row["paper_id"]
    return None


def insert_paper(connection, paper, slug):
    """Insert one paper. Returns True if it was really added."""
    paper_id = make_paper_id(paper)
    if not paper_id:
        return False

    record = {
        "paper_id": paper_id,
        "title": clean_text(paper.get("title")),
        "authors": _serialize(parse_authors(paper.get("authors"))),
        "abstract": clean_text(paper.get("abstract")),
        "keywords": clean_text(paper.get("keywords")),
        "year": parse_year(paper.get("year")),
        "doi": normalize_doi(paper.get("doi")),
        "url": clean_text(paper.get("url")),
        "source": clean_text(paper.get("source")),
        "journal": clean_text(paper.get("journal")),
        "publication_type": clean_text(paper.get("publication_type")),
        "query_id": clean_text(paper.get("query_id")),
        "search_query": clean_text(paper.get("search_query")),
        "abstract_status": clean_text(paper.get("abstract_status")),
        "abstract_source": clean_text(paper.get("abstract_source")),
        "sources_seen": clean_text(paper.get("sources_seen")),
        "duplicate_count": paper.get("duplicate_count") or 1,
        "domain": slug,
    }

    columns = ", ".join(PAPER_COLUMNS)
    marks = ", ".join("?" for _ in PAPER_COLUMNS)

    cursor = connection.execute(
        f"INSERT OR IGNORE INTO papers ({columns}) VALUES ({marks})",
        [record[c] for c in PAPER_COLUMNS],
    )
    return cursor.rowcount == 1


def read_papers(slug):
    """All papers of one domain database as dicts (authors = list)."""
    path = domain_db_path(slug)
    if not path.exists():
        return []
    connection = connect(slug)
    try:
        rows = [dict(r) for r in connection.execute("SELECT * FROM papers")]
    finally:
        connection.close()
    for row in rows:
        row["authors"] = parse_authors(row.get("authors"))
    return rows


def count_papers(slug):
    path = domain_db_path(slug)
    if not path.exists():
        return 0
    connection = connect(slug)
    try:
        return connection.execute(
            "SELECT COUNT(*) FROM papers"
        ).fetchone()[0]
    finally:
        connection.close()


ALL_SLUGS = list(DOMAINS)