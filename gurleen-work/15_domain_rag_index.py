"""
ResearchMate - Part 2 / Task 3: Build the RAG index for every domain.

For every paper in a domain database:
    1. take title + abstract
    2. split the abstract into short chunks (on word boundaries)
    3. embed every chunk
    4. save embedding + paper id + chunk text + domain (+ citation data)

The embedding text is  "<title>. <chunk>"  so a chunk is searchable by
its paper's topic; the evidence shown to the user is the chunk only.

Two entry points:
    build_domain_index(slug)             full rebuild  (python 15_...py)
    add_papers_to_index(slug, papers)    incremental   (used by task 7,
                                         so the whole index is NOT rebuilt
                                         every time the API adds papers)
"""

import os
import pickle
import sys

import numpy as np

from config import RAG_CHUNK_OVERLAP, RAG_CHUNK_SIZE, RAG_EMBEDDING_MODEL
from domain_config import DOMAINS, RAG_DIR, domain_index_path, domain_name
from domain_store import clean_text, parse_authors, read_papers

_MODEL = None


def get_model(model_name=RAG_EMBEDDING_MODEL):
    """Load the embedding model once and reuse it."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(model_name)
    return _MODEL


# ------------------------------------------------------------
# chunking
# ------------------------------------------------------------

def create_chunks(text, chunk_size=RAG_CHUNK_SIZE,
                  overlap=RAG_CHUNK_OVERLAP):
    """Character-sized chunks that never cut a word in half."""
    text = clean_text(text)
    if not text:
        return []

    chunks, start = [], 0
    while start < len(text):
        end = min(start + chunk_size, len(text))

        if end < len(text):                       # move back to a space
            space = text.rfind(" ", start + chunk_size // 2, end)
            if space != -1:
                end = space

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        nxt = end - overlap
        if nxt <= start:                          # safety: always advance
            nxt = end
        else:                                     # start on a word edge
            space = text.find(" ", nxt, end)
            nxt = space + 1 if space != -1 else nxt
        start = nxt

    return chunks


def build_records(paper, slug):
    """Return (records, embedding_texts) for ONE paper."""
    paper_id = clean_text(paper.get("paper_id"))
    title = clean_text(paper.get("title"))
    abstract = clean_text(paper.get("abstract"))

    if not paper_id or not abstract:
        return [], []

    records, texts = [], []
    for number, chunk in enumerate(create_chunks(abstract)):
        records.append({
            "paper_id": paper_id,
            "domain": slug,
            "chunk_id": f"{paper_id}_{number}",
            "chunk": chunk,
            "evidence": chunk,
            "title": title,
            "authors": parse_authors(paper.get("authors")),
            "year": paper.get("year") or "",
            "doi": paper.get("doi") or "",
            "url": paper.get("url") or "",
            "source": paper.get("source") or "",
            "journal": paper.get("journal") or "",
            "keywords": clean_text(paper.get("keywords")),
            "query_id": paper.get("query_id") or "",
            "search_query": paper.get("search_query") or "",
        })
        texts.append(f"{title}. {chunk}".strip())
    return records, texts


# ------------------------------------------------------------
# save / load
# ------------------------------------------------------------

def _save_index(slug, records, embeddings):
    RAG_DIR.mkdir(parents=True, exist_ok=True)
    path = domain_index_path(slug)
    tmp = str(path) + ".tmp"

    with open(tmp, "wb") as file:
        pickle.dump({
            "domain": slug,
            "model": RAG_EMBEDDING_MODEL,
            "chunk_size": RAG_CHUNK_SIZE,
            "chunk_overlap": RAG_CHUNK_OVERLAP,
            "records": records,
            "embeddings": np.asarray(embeddings, dtype=np.float32),
        }, file)

    os.replace(tmp, path)                         # never a half-written file
    return path


def load_index(slug):
    path = domain_index_path(slug)
    if not path.exists():
        return None
    with open(path, "rb") as file:
        return pickle.load(file)


# ------------------------------------------------------------
# full rebuild
# ------------------------------------------------------------

def build_domain_index(slug, model=None):
    model = model or get_model()
    papers = read_papers(slug)

    print(f"\n{'=' * 60}\nBUILDING RAG INDEX: {domain_name(slug)}\n{'=' * 60}")
    print("Papers in database:", len(papers))

    records, texts, skipped = [], [], 0
    for paper in papers:
        r, t = build_records(paper, slug)
        if not r:
            skipped += 1
        records += r
        texts += t

    print("Chunks created    :", len(records))
    print("Papers w/o abstract (not searchable):", skipped)

    if not records:
        return None

    embeddings = model.encode(
        texts, normalize_embeddings=True, show_progress_bar=False
    )
    path = _save_index(slug, records, embeddings)
    print("Saved:", path)
    return path


# ------------------------------------------------------------
# incremental update (task 7, step 4)
# ------------------------------------------------------------

def add_papers_to_index(slug, papers, model=None):
    """
    Embed only the NEW papers and append them to the domain index.
    Papers already in the index (same paper_id) are skipped.
    Returns the number of chunks added.
    """
    model = model or get_model()

    index = load_index(slug)
    if index:
        records = list(index["records"])
        embeddings = index["embeddings"]
        known = {r["paper_id"] for r in records}
    else:
        records, embeddings, known = [], np.zeros((0, 0), np.float32), set()

    new_records, new_texts = [], []
    for paper in papers:
        if clean_text(paper.get("paper_id")) in known:
            continue
        r, t = build_records(paper, slug)
        new_records += r
        new_texts += t

    if not new_records:
        return 0

    new_vectors = model.encode(
        new_texts, normalize_embeddings=True, show_progress_bar=False
    )

    if len(records) == 0:
        merged = new_vectors
    else:
        merged = np.vstack([embeddings, new_vectors])

    _save_index(slug, records + new_records, merged)
    return len(new_records)


def main():
    only = [a for a in sys.argv[1:] if a in DOMAINS]
    model = get_model()
    for slug in (only or DOMAINS):
        build_domain_index(slug, model)
    print("\nALL DOMAIN RAG INDEXES CREATED")


if __name__ == "__main__":
    main()