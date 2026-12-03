# ResearchMate Part 2 Test Notes (Tasks 1–8)

## Overview

End-to-end verification of the ResearchMate Part 2 workflow covering domain databases (Task 1), keyword domain routing (Task 2), chunk-based RAG indexing (Task 3), local-first agent answering (Task 4), agentic API fallback decision (Task 5), Part 1 academic API tool wrapping (Task 6), deduplicated domain database + index updates (Task 7), and full-flow testing (Task 8).

## Offline Unit & UI Test Suite

Ran from `api_pipeline/`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s researchmate/tests -v
```

- **Result:** 47 tests ran, **47 passed** (`OK`).
- **Coverage added:**
  - `test_domains.py` — domain configuration, clear routing for all 3 domains, multi-domain/unrelated fallback, and paper classification.
  - `test_rag_index.py` — title+abstract chunking, deterministic chunk IDs/metadata, building all 3 domain chunk indexes, and querying chunks.
  - `test_tools_and_agent.py` — DOI/title duplicate skipping in `update_domain_database`, Part 1 formatting in `search_academic_apis_tool`, local-only answering without API calls, and API fallback when local chunks are insufficient.
  - `test_app_ui.py` — Streamlit `AppTest` checks for chat answering and ambiguous-domain manual selector rendering.

## Live End-to-End Flow Verification (`run_full_flow_tests.py`)

Executed against live ChromaDB (`api_pipeline/chroma_db`), Groq (`openai/gpt-oss-20b`), and academic APIs (PubMed, arXiv, Crossref, Europe PMC, OpenAlex). Full machine-readable log saved in `full_flow_results.json`.

### Domain Database & Chunk Index Counts

| Domain | Initial (after `build_rag_index.py`) | After Q4/Q5 live API updates |
|---|---|---|
| Biomedical AI | 20 papers / 108 chunks *(27 / 135 after earlier PQC/GNN run)* | 27 papers / 135 chunks |
| NLP/LLM | 20 papers / 114 chunks | **27 papers / 134 chunks** (+7 papers, +20 chunks) |
| Cybersecurity | 18 papers / 80 chunks *(25 / 115 after PQC API run)* | 25 papers / 115 chunks |

### Sample Questions Tested

| ID | Question | Routed Domain | Local Search First? | API Tool Called? | Result & DB Impact |
|---|---|---|---|---|---|
| **Q1** | *What AI methods are used for medical imaging and pneumonia diagnosis?* | `Biomedical AI` (confident) | Yes (6 chunks) | **No** | Answered from local chunks (CNNs, transfer learning, multimodal fusion) with 5 local sources + URLs. |
| **Q2** | *How do large language models summarize scientific text and what is generalization bias?* | `NLP/LLM` (confident) | Yes (6 chunks) | **No** | Answered from local chunks (including *Generalization bias in LLM summarization*) with 5 local sources + URLs. |
| **Q3** | *What machine learning and deep learning techniques detect phishing URLs?* | `Cybersecurity` (confident) | Yes (6 chunks) | **No** | Answered from local chunks (DNNs, lexical/host features, *PhishDetect*, *ADUIN*) with 4 local sources + URLs. |
| **Q4** | *How is post-quantum cryptography used for zero trust network security?* | `Cybersecurity` (confident) | Yes (6 chunks) | **No** *(was **Yes** on initial unseen run: +7 papers / +35 chunks)* | Verified **follow-up reuse**: papers saved by the earlier API call into `Cybersecurity` answered the repeat question purely from local chunks. |
| **Q5** | *How does speculative decoding accelerate large language model inference?* | `NLP/LLM` (confident) | Yes (6 chunks) | **Yes** | Local chunks lacked speculative decoding; agent called `search_academic_apis`, fetched 7 cleaned papers, saved all 7 (+20 chunks) to `NLP/LLM`, and cited titles + URLs. |
| **Q6** | *How can large language models support clinical medical imaging diagnosis and phishing defense?* | `NLP/LLM` (confident=True; candidates: NLP/LLM=9, Cybersecurity=4, Biomedical AI=3) | — | — | Demonstrated a routing edge case (see *What still needs fixing* #2). |

## What Worked

1. **Chunk-based RAG index (`rag_index.py`):** Splitting `Title + Abstract` into 500-char overlapping chunks (`100`-char overlap) with per-paper diversity (`max_chunks_per_paper=2`) prevented one long abstract from crowding out other relevant local papers.
2. **Local-first agent & smart API gating (`agent.py`):** The agent consistently called `search_local_domain_index` first, answered directly without touching web APIs for Q1–Q4, and autonomously triggered `search_academic_apis` only on Q5 (and on the unseen Q4/GNN runs).
3. **Clean Part 1 tool wrapping & deduplicated DB updates (`tools.py`):** Returned papers were standardized into Part 1 schema fields (`title`, `abstract`, `authors`, `year`, `doi`, `url`), saved only into the selected domain collection and its chunk index, and immediately available to subsequent queries (verified by Q4 follow-up).
4. **Resilience improvements:** Parallelizing the 5 Part 1 API calls in `tools.py`, compacting tool JSON payloads for the LLM, and adding 429 rate-limit backoff reduced API fallback latency from >2 minutes to ~20s and prevented Groq 8,000 TPM crashes.

## What Still Needs Fixing

1. **arXiv HTTP 403 Forbidden:** `export.arxiv.org` returned `403 Client Error: Forbidden` during live fallback queries. `api_02_arxiv.py` was updated to fail fast on non-429 4xx errors instead of sleeping 30+ seconds across retries, so other sources (OpenAlex, Crossref, PubMed, Europe PMC) still return papers promptly, though arXiv remains blocked from this environment/User-Agent.
2. **Substring double-counting in `domains.py`:** `score_domains()` matches overlapping phrases independently (e.g., `"large language models"` + `"language models"` gives NLP/LLM a score of 9 on Q6), which exceeded the `>= 3` margin over Cybersecurity (`4`) and Biomedical AI (`3`) even though all three domains matched. Multi-domain questions should match longest/non-overlapping phrases or require manual confirmation whenever 2+ domains score above a threshold.
3. **Groq on-demand 8,000 TPM ceiling:** `openai/gpt-oss-20b` has an 8,000 tokens-per-minute limit on the current Groq tier; rapid back-to-back multi-tool runs can still trigger brief backoff delays.
4. **Pre-existing noisy seed records & viewer scope:** The initial `researchmate_domain_nlp_llm` collection contains a few Crossref review/decision letters (empty abstracts) and off-topic PubMed hits from earlier unfiltered ingestion; `view_chroma.py` also still defaults to `researchmate_papers` without a selector for domain/chunk collections.
