"""End-to-end verification script for ResearchMate Tasks 1-8."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

from dotenv import load_dotenv

from researchmate import (
    DOMAIN_CHUNK_COLLECTIONS,
    DOMAIN_COLLECTIONS,
    ChromaChunkIndex,
    ChromaPaperStore,
    route_query_domain,
    run_research_agent,
)

load_dotenv(Path(__file__).with_name(".env"))

TEST_CASES = [
    {
        "id": "Q1_biomedical_local",
        "question": "What AI methods are used for medical imaging and pneumonia diagnosis?",
        "expected_domain": "Biomedical AI",
        "expect_api": False,
    },
    {
        "id": "Q2_nlp_local",
        "question": "How do large language models summarize scientific text and what is generalization bias?",
        "expected_domain": "NLP/LLM",
        "expect_api": False,
    },
    {
        "id": "Q3_cybersecurity_local",
        "question": "What machine learning and deep learning techniques detect phishing URLs?",
        "expected_domain": "Cybersecurity",
        "expect_api": False,
    },
    {
        "id": "Q4_cybersecurity_saved_followup",
        "question": "How is post-quantum cryptography used for zero trust network security?",
        "expected_domain": "Cybersecurity",
        "expect_api": False,
    },
    {
        "id": "Q5_nlp_api",
        "question": "How does speculative decoding accelerate large language model inference?",
        "expected_domain": "NLP/LLM",
        "expect_api": True,
    },
]


def snapshot_counts() -> dict[str, dict[str, int]]:
    counts: dict[str, dict[str, int]] = {}
    for domain, paper_col in DOMAIN_COLLECTIONS.items():
        chunk_col = DOMAIN_CHUNK_COLLECTIONS[domain]
        with ChromaPaperStore(collection_name=paper_col) as p_store, ChromaChunkIndex(
            collection_name=chunk_col
        ) as c_index:
            counts[domain] = {
                "papers": p_store.count(),
                "chunks": c_index.count(),
            }
    return counts


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")

    before = snapshot_counts()
    print("Initial domain counts:", json.dumps(before, indent=2))

    report: list[dict] = []
    for index, case in enumerate(TEST_CASES):
        if index > 0:
            time.sleep(3)
        routing = route_query_domain(case["question"])
        domain = routing["domain"] or case["expected_domain"]
        result = run_research_agent(
            question=case["question"],
            domain=domain,
            allow_api_search=True,
            n_local_chunks=6,
            max_api_results=2,
        )
        entry = {
            "id": case["id"],
            "question": case["question"],
            "routed_domain": routing["domain"],
            "confident": routing["confident"],
            "expected_domain": case["expected_domain"],
            "local_search_called": result.local_search_called,
            "api_search_called": result.api_search_called,
            "expected_api": case["expect_api"],
            "db_update": result.db_update,
            "sources_count": len(result.sources),
            "top_sources": result.sources[:3],
            "answer_preview": result.answer[:350],
            "tool_trace": result.tool_trace,
        }
        report.append(entry)
        print(f"\n--- {case['id']} ---")
        print(
            f"Routed: {routing['domain']} (confident={routing['confident']}) | "
            f"local={result.local_search_called} | api={result.api_search_called} "
            f"(expected={case['expect_api']})"
        )
        if result.db_update:
            print("DB update:", result.db_update)
        print("Sources:", [(s["title"][:50], s["url"]) for s in result.sources[:3]])
        print("Answer:", result.answer[:240].replace("\n", " "))

    ambiguous_q = "How can large language models support clinical medical imaging diagnosis and phishing defense?"
    ambiguous_routing = route_query_domain(ambiguous_q)
    print("\n--- Q6_ambiguous_routing ---")
    print(
        f"Question: {ambiguous_q}\n"
        f"Routed: {ambiguous_routing['domain']} (confident={ambiguous_routing['confident']}), "
        f"candidates={[c['domain'] for c in ambiguous_routing['candidates']]}"
    )

    after = snapshot_counts()
    print("\nFinal domain counts:", json.dumps(after, indent=2))
    Path("full_flow_results.json").write_text(
        json.dumps(
            {
                "before": before,
                "after": after,
                "cases": report,
                "ambiguous_check": {
                    "question": ambiguous_q,
                    "routing": ambiguous_routing,
                },
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print("Saved full_flow_results.json")


if __name__ == "__main__":
    main()
