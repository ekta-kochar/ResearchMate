# ResearchMate: Project Progress Report

- **Prepared for:** Mentor & Peer Progress Review
- **Branch:** `Prtotype`
- **Status:** Part 1 complete · Part 2 (`task1`–`task8`) complete & verified · **53/53** offline tests passing

---

## 1. Executive Summary & 60-Second Explanation

**ResearchMate** is an AI-powered academic research assistant that discovers, cleans, indexes, and synthesizes scholarly papers across five open academic APIs (**PubMed**, **arXiv**, **Crossref**, **Europe PMC**, and **OpenAlex**). Instead of letting an LLM hallucinate citations or blindly re-query external APIs on every turn, ResearchMate routes questions into domain-specific **ChromaDB** vector indexes, searches local paper chunks first, calls external APIs **only when local similarity falls below `0.70`**, automatically deduplicates and saves newly discovered papers for future questions, and persists multi-turn conversations in a local **SQLite** database.

### 60-Second Spoken Pitch (for Mentors & Peers)

> *"ResearchMate solves two common problems with AI research assistants: ungrounded answers and redundant API calls. In Part 1, we built a reusable ingestion pipeline that fetches papers from five scholarly APIs—PubMed, arXiv, Crossref, Europe PMC, and OpenAlex—standardizes them into a validated schema, recovers missing abstracts, deduplicates records with provenance, and stores them in ChromaDB.*
>
> *In Part 2, we built a domain-routed agentic RAG system on top of that database. Incoming questions are routed to one of three domain indexes—Biomedical AI, NLP/LLM, or Cybersecurity—or handled directly if they are general follow-ups like 'give me a summary'. For research questions, the agent always searches our chunked local RAG index first. If the top chunk similarity is `0.70` or higher, it answers purely from local papers with clickable titles and URLs. If similarity is below `0.70`, the agent calls our academic API tool, cleans and deduplicates new papers by DOI and title, saves them and their chunk embeddings back into that domain's database for future queries, and persists the full chat history in SQLite."*

---

## 2. End-to-End System Architecture

```mermaid
flowchart TD
    Q["User Prompt (Streamlit UI: app.py)"] --> R{"Intent & Domain Router\n(domains.py)"}
    R -->|"Greeting / Summary / Follow-up"| G["General Conversation Agent\n(run_generic_agent)"]
    R -->|"Unclear / Multi-Domain"| P["Manual Domain Picker\n(choose_research_domain)"]
    R -->|"Confident Domain Match"| A["Tool-Calling Research Agent\n(run_research_agent)"]
    P --> A
    A -->|"Step 1: Always First"| L["Local RAG Chunk Search\n(ChromaChunkIndex)"]
    L -->|"Top Similarity >= 0.70"| S1["Answer from Local Chunks\n(API Called: No)"]
    L -->|"Top Similarity < 0.70"| API["Part 1 Academic APIs Tool\n(PubMed, arXiv, Crossref, Europe PMC, OpenAlex)"]
    API -->|"Standardize + Skip Existing DOI/Title"| U["Update Domain DB & Chunk Index\n(ChromaPaperStore + ChromaChunkIndex)"]
    U --> S2["Answer from Retrieved Papers\n(API Called: Yes)"]
    G --> CS["Persistent SQLite Chat History\n(chat_history.db via ChatStore)"]
    S1 --> CS
    S2 --> CS
```

---

## 3. Part 1 Foundation: Multi-Source Paper Ingestion & ChromaDB

Built under `api_pipeline/researchmate/`, Part 1 provides the reusable data backbone:

| Module | Responsibility |
|---|---|
| `api_01_pubmed.py` – `api_05_openalex.py` | Adapters for PubMed, arXiv, Crossref, Europe PMC, and OpenAlex returning uniform paper records. |
| `schema.py` | Enforces the canonical 10-field contract (`query`, `source`, `source_id`, `title`, `authors`, `abstract`, `keywords`, `year`, `doi`, `url`) plus optional extensions (`canonical_id`, `identifiers`, `provenance`, `metadata_conflicts`, `domain`). |
| `normalization.py` | Cleans HTML/whitespace, normalizes DOIs and publication years, standardizes lists, builds `canonical_id` and `identifiers`, and records field-level provenance. |
| `enrichment.py` | Recovers missing abstracts strictly via exact identifier match or high-threshold (`0.97`) title + compatible-year match. |
| `deduplication.py` | Merges records conservatively by DOI, shared provider ID, or exact normalized title + year + first author, retaining `metadata_conflicts` and `domain`. |
| `pipeline_20.py` & `export_30.py` | Orchestrates multi-source searches and exports validated records to pandas DataFrames and CSVs. |
| `vector_store.py` | `ChromaPaperStore` wraps `chromadb.PersistentClient` (`api_pipeline/chroma_db`), embedding paper text (`Title`, `Authors`, `Abstract`, `Keywords`) with cosine distance. |

*(Commits `b8e6551`, `07cb217`, and `e744838` established schema validation, the unified ingestion pipeline, `ChromaPaperStore`, weighted ranking in `ranking.py`, `view_chroma.py`, and the initial Streamlit prototype.)*

---

## 4. Part 2 Implementation (`task1`–`task8`)

| Task | Requirement | Implementation & Files |
|---|---|---|
| **task1** — Set Up Domain Databases | 3 isolated domain DBs reusing Part 1 fields + `domain` | Created `researchmate_domain_biomedical_ai`, `researchmate_domain_nlp_llm`, and `researchmate_domain_cybersecurity` in `chroma_db`; added `domain` across `schema.py`, `normalization.py`, `vector_store.py`, and `migrate_domain_databases.py`. Preserved the 31 legacy climate/agriculture records in `researchmate_papers`. |
| **task2** — Filter Query by Domain | Keyword-based question routing + manual fallback | Implemented weighted keyword vocabularies and `route_query_domain()` in `domains.py`; unclear or multi-domain questions pause and render a domain selector in `app.py`. |
| **task3** — Build Simple RAG Index | Chunk title + abstract, embed with `paper_id` & `domain` | Implemented `ChromaChunkIndex` and `chunk_paper_record()` in `rag_index.py` (500-char chunks, 100-char overlap, `max_chunks_per_paper=2` diversity cap) plus `build_rag_index.py` to index all 3 domain collections (`*_chunks`). |
| **task4** — Answer with an Agent | Local-first agent citing source title & URL | Built `run_research_agent()` in `agent.py` with `search_local_domain_index` forced on turn 1 (`tool_choice="required"`), short grounded answers, and clickable source titles + URLs in `app.py`. |
| **task5** — Let the Agent Decide | Answer locally when sufficient; call API only when needed | Agent evaluates local chunk coverage and similarity against the `0.70` threshold; `app.py` explicitly displays `API tool called: Yes / No`. |
| **task6** — Build the API Search Tool | Wrap Part 1 APIs into one cleaned agent tool | Built `search_academic_apis_tool()` in `tools.py` running all 5 Part 1 APIs concurrently (`ThreadPoolExecutor`), standardizing outputs to `title`, `abstract`, `authors`, `year`, `doi`, and `url`. |
| **task7** — Update the Domain Database | Skip existing DOI/title; embed new papers for next query | Built `update_domain_database()` in `tools.py` to skip duplicates (matching DOI or normalized title), upsert new papers to `ChromaPaperStore`, and immediately embed their chunks in `ChromaChunkIndex`. |
| **task8** — Test the Full Flow | 4–6 multi-domain questions, local vs. API + test notes | Ran live end-to-end verification via `run_full_flow_tests.py` (results in `full_flow_results.json`) and recorded findings in `PART2_TEST_NOTES.md`. |

---

## 5. Additional Enhancements Beyond the Task Sheet

1. **`0.70` Cosine Similarity Threshold Gating (`agent.py`, `app.py`):**
   - Formalized a `DEFAULT_LOCAL_SIMILARITY_THRESHOLD = 0.70` rule (also adjustable in the sidebar):
     - `top_similarity >= 0.70` → Agent answers solely from local chunks (`search_academic_apis` disabled for that turn).
     - `top_similarity < 0.70` → Agent is required to call `search_academic_apis` (with deterministic loop fallback if the model omits the tool call).
2. **Persistent Multi-Conversation Chat History (`chat_store.py`, `app.py`):**
   - Added SQLite storage (`api_pipeline/chat_history.db`, ignored by Git) with `conversations` and `messages` tables (`ON DELETE CASCADE`).
   - Preserves full structured turn metadata (`domain`, `top_local_similarity`, `api_search_called`, `sources`, `tool_trace`, `local_chunks`, `db_update`).
   - Sidebar **Chat history** controls allow **New chat**, switching between auto-titled **Saved chats**, **Export** as Markdown, and **Delete**.
3. **Generic & Follow-Up Conversation Handling (`domains.py`, `agent.py`):**
   - Added `is_generic_query()` and `run_generic_agent()` so greetings (`Hii`, `Good morning`), meta-questions (`What can you do?`), and follow-ups (`Give me a summary`, `Explain that in simpler words`, `List the sources and URLs`) are answered directly from conversation history—without triggering the domain picker or fabricating external sources.
4. **API & LLM Resilience Fixes (`api_02_arxiv.py`, `agent.py`):**
   - Fixed `search_arxiv` to fail fast on non-429 4xx HTTP responses (`403 Forbidden`) instead of sleeping 30+ seconds across retries.
   - Compacted tool JSON sent to Groq and added backoff retries on transient `429` token-per-minute limits.

---

## 6. Verified Database State & Test Results

### Live ChromaDB Collection Counts (`api_pipeline/chroma_db`)

| Domain / Collection | Papers Collection | Count | Chunk RAG Index | Chunk Count |
|---|---:|---:|---|---:|
| **Biomedical AI** | `researchmate_domain_biomedical_ai` | **59** | `researchmate_domain_biomedical_ai_chunks` | **271** |
| **NLP/LLM** | `researchmate_domain_nlp_llm` | **39** | `researchmate_domain_nlp_llm_chunks` | **192** |
| **Cybersecurity** | `researchmate_domain_cybersecurity` | **25** | `researchmate_domain_cybersecurity_chunks` | **115** |
| **Legacy Baseline** | `researchmate_papers` | **31** | — | — |
| **Query Cache** | `researchmate_online_query_cache` | **5** | — | — |
| **Total Domain-Indexed** | — | **123** | — | **578** |

### Offline Automated Test Suite

Executed from `api_pipeline/`:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s researchmate/tests -v
```

- **Result:** **53 tests ran, 53 passed (`OK`)** across:
  - `test_api_adapters.py`, `test_schema.py`, `test_normalization.py`, `test_enrichment.py`, `test_deduplication.py`, `test_export.py`, `test_pipeline.py`, `test_vector_store.py` (Part 1 core)
  - `test_domains.py`, `test_rag_index.py`, `test_tools_and_agent.py`, `test_chat_store.py`, `test_app_ui.py` (Part 2, threshold gating, SQLite chat persistence, generic/follow-up routing, and Streamlit `AppTest` UI checks)

---

## 7. Known Limitations & Next Steps

1. **arXiv HTTP `403 Forbidden`:** `export.arxiv.org` currently blocks requests from this client (`403`). `api_02_arxiv.py` aborts immediately so the remaining 4 sources (`PubMed`, `Crossref`, `Europe PMC`, `OpenAlex`) return smoothly in parallel.
2. **Multi-Domain Substring Scoring (`domains.py`):** In `score_domains()`, overlapping keywords (e.g., `"large language models"` + `"language models"`) can inflate one domain's score enough to pass the `>= 3` margin on cross-domain prompts. Deduping overlapping phrase spans is a straightforward refinement.
3. **Groq On-Demand TPM Ceiling (`8,000 TPM`):** Rapid multi-tool turns with large abstracts can hit rate limits on `openai/gpt-oss-20b`; payload compaction and retry backoff mitigate this for interactive use.
4. **Legacy Seed Noise & Viewer Scope:** Early seed records in `researchmate_domain_nlp_llm` include a few Crossref review/decision letters without abstracts, and `view_chroma.py` still defaults to the legacy `researchmate_papers` collection without a domain/chunk selector.
5. **Git Commit Hygiene:** Current Part 2 additions and UI enhancements are in the local working tree on branch `gaganjot-task2-task3` and ready for review and commit.

---

## 8. Five-Minute Live Demo Script

Run from `api_pipeline/`:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

1. **Show Local-Only RAG (`API tool called: No`, similarity `>= 0.70`):**
   - Ask: *"What AI methods are used for medical imaging and pneumonia diagnosis?"* → Routes to **Biomedical AI**, shows local chunk trace, similarity `>= 0.70`, and clickable paper URLs.
2. **Show Generic Follow-Up (no domain prompt):**
   - Ask: *"Give me a summary"* → Summarizes the previous answer directly without asking for a domain.
3. **Show Threshold-Triggered API Fallback (`API tool called: Yes`, similarity `< 0.70`):**
   - Ask: *"How is machine learning used for ransomware behavioral detection in cybersecurity?"* (or *"How does retrieval augmented generation reduce hallucination in chatbots?"* for **NLP/LLM**) → Local similarity is `< 0.70`, agent calls `search_academic_apis`, saves new papers + chunks, and increments the sidebar counts.
4. **Show Task 7 Persistence ("Available for the next question"):**
   - Click **New chat** and re-ask the exact question from Step 3 → Now answers locally (`API tool called: No`) from the newly saved papers, and stays saved in the **Saved chats** dropdown across browser refreshes.
5. **Show Task 2 Manual Domain Picker:**
   - Ask: *"How does soil nitrogen affect wheat crop yield?"* → Prompts the user to pick a domain rather than guessing.
