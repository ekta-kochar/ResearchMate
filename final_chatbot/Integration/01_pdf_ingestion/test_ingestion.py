
from pathlib import Path
import csv
import hashlib
import json
import re

import pymupdf


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

INTEGRATION_DIR = Path(__file__).resolve().parents[1]
CODE_DIR = INTEGRATION_DIR.parent.parent

PDF_DIR = CODE_DIR / "literature_repository"
OUTPUT_DIR = INTEGRATION_DIR / "data" / "biology"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Helper functions
# --------------------------------------------------

def clean_text(text):
    """Remove unnecessary whitespace."""
    return re.sub(r"\s+", " ", text or "").strip()


def extract_pdf(pdf_path):
    """Extract text and available PDF metadata."""

    with pymupdf.open(pdf_path) as doc:
        pages = []
        metadata = doc.metadata or {}
        page_count = len(doc)

        for page in doc:
            text = page.get_text("text")
            if text.strip():
                pages.append(text)

    full_text = clean_text("\n\n".join(pages))

    # PDF metadata is not always reliable.
    metadata_title = clean_text(metadata.get("title") or "")

    if metadata_title.lower() in {
        "untitled",
        "unknown",
        "microsoft word",
    }:
        metadata_title = ""

    # A missing title is marked for later enrichment.
    title = metadata_title or None

    # Extracting the full text does not reliably
    # identify abstracts, keywords, or publication year.
    # These are left unset for metadata enrichment.
    paper_id = hashlib.sha256(
        pdf_path.read_bytes()
    ).hexdigest()[:20]

    return {
        "paper_id": paper_id,
        "filename": pdf_path.name,
        "source": "local_pdf",
        "domain": "biology",
        "title": title,
        "abstract": None,
        "authors": [],
        "year": None,
        "doi": None,
        "keywords": [],
        "mesh_terms": [],
        "full_text": full_text,
        "page_count": page_count,
        "character_count": len(full_text),
        "metadata_status": "needs_enrichment",
    }


# --------------------------------------------------
# 3. Process all PDFs
# --------------------------------------------------

def main():

    pdf_files = sorted(PDF_DIR.rglob("*.pdf"))

    print(f"\nPDF directory: {PDF_DIR}")
    print(f"PDFs found: {len(pdf_files)}\n")

    if not pdf_files:
        raise FileNotFoundError(
            f"No PDFs found in {PDF_DIR}"
        )

    records = []
    report = []

    for index, pdf_path in enumerate(pdf_files, 1):

        print(f"[{index}/{len(pdf_files)}] {pdf_path.name}")

        try:
            paper = extract_pdf(pdf_path)
            records.append(paper)

            status = (
                "success"
                if paper["character_count"] >= 100
                else "needs_review"
            )

            report.append({
                "filename": pdf_path.name,
                "status": status,
                "pages": paper["page_count"],
                "characters": paper["character_count"],
                "title_available": bool(paper["title"]),
                "error": "",
            })

            print(
                f"  Pages: {paper['page_count']} | "
                f"Characters: {paper['character_count']} | "
                f"Status: {status}"
            )

        except Exception as exc:
            report.append({
                "filename": pdf_path.name,
                "status": "failed",
                "pages": 0,
                "characters": 0,
                "title_available": False,
                "error": str(exc),
            })

            print(f"  ERROR: {exc}")

    # --------------------------------------------------
    # 4. Save structured records
    # --------------------------------------------------

    jsonl_path = OUTPUT_DIR / "papers.jsonl"

    with open(jsonl_path, "w", encoding="utf-8") as file:
        for paper in records:
            file.write(
                json.dumps(paper, ensure_ascii=False) + "\n"
            )

    # --------------------------------------------------
    # 5. Save ingestion report
    # --------------------------------------------------

    csv_path = OUTPUT_DIR / "ingestion_report.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "filename",
                "status",
                "pages",
                "characters",
                "title_available",
                "error",
            ],
        )

        writer.writeheader()
        writer.writerows(report)

    # --------------------------------------------------
    # 6. Summary
    # --------------------------------------------------

    successful = sum(
        item["status"] == "success" for item in report
    )

    needs_review = sum(
        item["status"] == "needs_review" for item in report
    )

    failed = sum(
        item["status"] == "failed" for item in report
    )

    print("\n========== INGESTION SUMMARY ==========")
    print(f"Total PDFs:         {len(pdf_files)}")
    print(f"Successfully read:  {successful}")
    print(f"Needs review:       {needs_review}")
    print(f"Failed:             {failed}")
    print(f"Structured records: {len(records)}")

    print(f"\nRecords saved: {jsonl_path}")
    print(f"Report saved:  {csv_path}")
    print("=======================================\n")


if __name__ == "__main__":
    main()
