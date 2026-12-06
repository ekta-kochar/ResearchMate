
"""Convert verified CSV into ResearchMate paper records.

Does not modify the original CSV, PDFs, or databases.
"""

from pathlib import Path
import json
import re

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT.parent.parent
    / "model_exploration"
    / "papers_final_verified.csv"
)

OUTPUT_FILE = (
    ROOT / "data" / "biology"
    / "papers_verified.jsonl"
)


def clean(value):
    if pd.isna(value):
        return ""
    return " ".join(str(value).split())


def split_terms(value):
    text = clean(value)
    if not text:
        return []

    return [
        term.strip()
        for term in re.split(r"[;,]", text)
        if term.strip()
    ]


def main():

    df = pd.read_csv(INPUT_FILE)

    print(f"Loaded {len(df)} papers")

    required = [
        "doi", "title", "abstract",
        "author", "keywords", "year"
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    records = []
    seen = set()

    for _, row in df.iterrows():

        doi = clean(row["doi"]).lower()
        doi = re.sub(
            r"^https?://(?:dx\.)?doi\.org/",
            "",
            doi
        )

        title = clean(row["title"])
        abstract = clean(row["abstract"])

        if not doi or not title or not abstract:
            raise ValueError(
                "A paper is missing DOI, title "
                "or abstract."
            )

        if doi in seen:
            raise ValueError(
                f"Duplicate DOI detected: {doi}"
            )

        seen.add(doi)

        year_text = clean(row["year"])

        if not re.fullmatch(r"\d{4}", year_text):
            raise ValueError(
                f"Invalid year for {doi}: {year_text}"
            )

        paper = {
            "id": f"doi:{doi}",
            "doi": doi,
            "pmid": "",
            "title": title,
            "abstract": abstract,
            "authors": split_terms(row["author"]),
            "keywords": split_terms(row["keywords"]),
            "mesh_terms": [],
            "year": year_text,
            "domain": "biology",
            "source": "verified_csv",
            "url": f"https://doi.org/{doi}",
        }

        records.append(paper)

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        for paper in records:
            f.write(
                json.dumps(
                    paper,
                    ensure_ascii=False
                ) + "\n"
            )

    print("\n===== VERIFIED DATASET =====")
    print("Total papers:", len(records))

    print(
        "Papers with keywords:",
        sum(bool(p["keywords"]) for p in records)
    )

    print(
        "Papers with publication years:",
        sum(bool(p["year"]) for p in records)
    )

    print("Saved to:", OUTPUT_FILE)
    print("Original dataset unchanged.")
    print("============================")


if __name__ == "__main__":
    main()
