
"""Stage 3: Domain-specific ChromaDB indexing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import chromadb


# --------------------------------------------
# 1. Locate existing project modules
# --------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "01_pdf_ingestion"))
sys.path.insert(0, str(ROOT / "02_embeddings"))

from config import DB_PATH
from preprocessing import normalize_paper
from semantic_similarity import embed


# --------------------------------------------
# 2. Supported domains
# --------------------------------------------

DOMAINS = ("biology", "ai_llm", "cybersecurity")


class PaperStore:

    def __init__(self, domain="biology", path=None):

        if domain not in DOMAINS:
            raise ValueError(
                f"Unknown domain: {domain}. "
                f"Choose from {DOMAINS}"
            )

        self.domain = domain

        self.client = chromadb.PersistentClient(
            path=str(path or DB_PATH)
        )

        self.collection = (
            self.client.get_or_create_collection(
                name=f"researchmate_{domain}",
                metadata={"hnsw:space": "cosine"},
            )
        )

    # ----------------------------------------
    # 3. Count indexed records
    # ----------------------------------------

    def count(self):
        return self.collection.count()

    # ----------------------------------------
    # 4. Prepare a paper
    # ----------------------------------------

    def prepare_paper(self, record):

        paper = normalize_paper(record)

        # Preserve local PDF identifiers.
        if record.get("paper_id"):
            paper["id"] = (
                "local:" + str(record["paper_id"])
            )

        # Local PDFs may lack structured titles.
        if not paper.get("title"):
            filename = record.get("filename", "")
            paper["title"] = (
                Path(filename).stem
                if filename else "Untitled paper"
            )

        paper["filename"] = record.get("filename", "")
        paper["domain"] = self.domain

        full_text = record.get("full_text") or ""

        # For the initial indexing test, retain
        # a limited portion of local PDF text.
        # Full chunk-based indexing comes next.
        paper["full_text"] = full_text[:2000]

        return paper

    # ----------------------------------------
    # 5. Insert or update paper records
    # ----------------------------------------

    def upsert(self, records):

        papers = [
            self.prepare_paper(r)
            for r in records
        ]

        # Remove duplicate IDs in input.
        by_id = {
            paper["id"]: paper
            for paper in papers
        }

        papers = list(by_id.values())

        if not papers:
            return 0

        for paper in papers:

            document = "\n".join([
                paper.get("title") or "",
                paper.get("abstract") or "",
                "Keywords: " + ", ".join(
                    paper.get("keywords") or []
                ),
                "MeSH: " + ", ".join(
                    paper.get("mesh_terms") or []
                ),
                paper.get("full_text") or "",
            ]).strip()

            if not document:
                continue

            # Embed one document at a time.
            # This matches our successful
            # low-memory testing approach.
            vector = embed([document])

            self.collection.upsert(
                ids=[paper["id"]],
                documents=[document],
                embeddings=vector,
                metadatas=[{
                    "paper_json": json.dumps(
                        paper, ensure_ascii=False
                    ),
                    "source": paper.get("source")
                              or "local_pdf",
                    "domain": self.domain,
                }],
            )

        return len(papers)

    # ----------------------------------------
    # 6. Semantic search
    # ----------------------------------------

    def search(self, query, k=10):

        if self.count() == 0:
            return []

        response = self.collection.query(
            query_embeddings=embed([query]),
            n_results=min(k, self.count()),
            include=["metadatas", "distances"],
        )

        results = []

        for metadata, distance in zip(
            response["metadatas"][0],
            response["distances"][0],
        ):

            paper = json.loads(
                metadata["paper_json"]
            )

            similarity = max(
                0.0,
                min(1.0, 1.0 - float(distance))
            )

            results.append({
                "record": paper,
                "distance": float(distance),
                "semantic_score": similarity,
            })

        return results

    # ----------------------------------------
    # 7. Retrieve all indexed papers
    # ----------------------------------------

    def all_records(self):

        response = self.collection.get(
            include=["metadatas"]
        )

        return [
            json.loads(metadata["paper_json"])
            for metadata in response["metadatas"]
        ]
