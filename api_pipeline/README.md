# ResearchMate API pipeline

This folder contains the reusable paper search, cleanup, enrichment,
deduplication, export, and persistent ChromaDB storage code.

## Structure

```text
api_pipeline/
├── researchmate/
│   ├── __init__.py
│   ├── api_01_pubmed.py
│   ├── api_02_arxiv.py
│   ├── api_03_crossref.py
│   ├── api_04_europepmc.py
│   ├── api_05_openalex.py
│   ├── queries_10.py
│   ├── pipeline_20.py
│   ├── export_30.py
│   ├── schema.py
│   ├── normalization.py
│   ├── enrichment.py
│   ├── deduplication.py
│   ├── vector_store.py
│   ├── domains.py
│   ├── rag_index.py
│   ├── tools.py
│   ├── agent.py
│   ├── chat_store.py
│   ├── online_cache.py
│   ├── ranking.py
│   └── tests/
│       ├── test_api_adapters.py
│       ├── test_app_ui.py
│       ├── test_chat_store.py
│       ├── test_deduplication.py
│       ├── test_domains.py
│       ├── test_enrichment.py
│       ├── test_export.py
│       ├── test_normalization.py
│       ├── test_pipeline.py
│       ├── test_rag_index.py
│       ├── test_schema.py
│       ├── test_setup_env.py
│       ├── test_tools_and_agent.py
│       └── test_vector_store.py
├── .env.example
├── setup.ps1
├── setup_env.py
├── app.py
├── view_chroma.py
├── build_rag_index.py
├── migrate_domain_databases.py
├── run_example.py
├── run_25_queries.py
├── run_full_flow_tests.py
├── DOMAIN_TASKS_REPORT.md
├── PART2_TEST_NOTES.md
├── PROJECT_PROGRESS_REPORT.md
├── requirements-app.txt
├── requirements-viewer.txt
├── requirements.txt
└── README.md
```

## One-time automated setup

On a fresh clone, run the one-time setup script from `api_pipeline/` to create
`.venv`, install `requirements-app.txt`, paste your `GROQ_API_KEY` directly in
the shell to generate `.env` (or copy `.env.example`), initialize/optionally
seed the domain databases and chunk indexes, run the offline test suite, and
launch ResearchMate:

```powershell
.\setup.ps1
```

Or run cross-platform with Python 3.10–3.14:

```bash
python setup_env.py
```

Useful flags: `--groq-key <KEY>`, `--seed`, `--skip-seed`, `--skip-tests`, `--launch`, `--non-interactive`.

## Install (manual)

From this folder:

```bash
pip install -r requirements-app.txt
```

## Use one API directly

```python
from researchmate import search_pubmed

results = search_pubmed("climate change agriculture", max_results=5)
```

The package also provides `search_europepmc` and `search_openalex`. They can be
called directly or selected through `search_all_sources`, for example:

```python
results = search_all_sources(
    "climate change agriculture",
    max_results=5,
    sources=("pubmed", "arxiv", "crossref", "europepmc", "openalex"),
)
```

These two adapters include optional `canonical_id`, `identifiers`, and
field-level `provenance` values in addition to the shared paper fields.
Records returned through `search_all_sources` also pass through a shared
standardization step that cleans text, DOI, year, author lists, and keywords;
it retains source evidence and records the normalization event in provenance.
If an abstract is missing, the pipeline tries exact identifiers first and then
requires a very close title match with a compatible publication year. Recovered
abstracts retain the provider, record ID, match method, and retrieval time in
field-level provenance; unmatched abstracts remain empty.
The combined results are then deduplicated by DOI or matching provider IDs. A
fallback merge requires the same normalized title, publication year, and first
author. Authors, keywords, identifiers, and provenance are combined; conflicting
metadata values are kept in `metadata_conflicts` for review.

## Persistent ChromaDB storage

Use Python 3.14 for the ChromaDB dependency in this environment.
Chroma's default embedding stack depends on `onnxruntime`, which currently
does not publish a Python 3.15 Windows wheel. The `chromadb` requirement is
limited to the compatible 1.x API range to avoid pip resolving obsolete major
versions.

Install the added dependency from this folder:

```bash
pip install -r requirements.txt
```

Search the APIs, validate and deduplicate the results, then store papers and
their embeddings in the local persistent collection:

```python
from researchmate import ChromaPaperStore, search_all_sources

papers = search_all_sources("climate change agriculture", max_results=2)
with ChromaPaperStore() as store:  # persists under api_pipeline/chroma_db
    print(f"Stored {store.upsert_records(papers)} unique papers")

    for match in store.query_papers("agriculture under climate stress", n_results=3):
        paper = match["record"]
        print(paper["title"], match["distance"])
```

Chroma uses its default embedding function unless one is injected. Its first
use may download the embedding model. The local database keeps paper records,
provenance, metadata conflicts, searchable text, and generated embeddings.
Re-running an upsert updates the same canonical ID.
The database directory is ignored by Git. Chroma's local `PersistentClient` is
intended for local development; a server-backed client is the documented choice
for a production deployment.

### View the local database

The read-only browser displays papers in a table, lets you filter by source,
search by semantic similarity, and inspect an individual record's abstract,
keywords, identifiers, provenance, and metadata conflicts. It reads the local
`chroma_db` collection and does not add, edit, or delete records.

Install the viewer dependency once, from this folder:

```powershell
python -m pip install -r requirements-viewer.txt
```

Then start the viewer:

```powershell
python -m streamlit run view_chroma.py
```

Streamlit opens the viewer in your browser. In VS Code, leave the terminal
running while browsing; press `Ctrl+C` in that terminal to stop it. If the
viewer reports an empty collection, first run the paper search/storage workflow
so records are upserted into `api_pipeline/chroma_db`.

### Run the ResearchMate prototype

The chat prototype combines domain routing, generic/follow-up handling, a
chunk-based RAG index, a `0.70` similarity threshold gate, and a tool-calling
Groq agent:

1. Checks whether a prompt is a generic greeting/summary/follow-up (`is_generic_query`);
   if so, `run_generic_agent` answers directly from conversation history without
   prompting for a domain.
2. Otherwise routes the question to one of the configured domain databases
   (default: `Biomedical AI`, `NLP/LLM`, `Cybersecurity`), asking the user to
   pick an existing domain or **create a new domain** if unclear or out-of-domain.
   When creating a new domain, `find_similar_domains` checks for overlap with
   existing domains and displays an **"Are you sure?"** confirmation prompt
   before persisting custom domains in `chroma_db/domains_config.json`.
3. Always calls `search_local_domain_index` first against that domain's
   chunk index (`*_chunks`).
4. Evaluates the top chunk cosine similarity against the threshold (default
   `0.70`, adjustable in the sidebar):
   - If `top_similarity >= 0.70`, the agent answers solely from local chunks
     (citing paper titles and URLs) and does not call external APIs.
   - If `top_similarity < 0.70` (and online fallback is enabled), the agent calls
     `search_academic_apis` across PubMed, arXiv, Crossref, Europe PMC, and
     OpenAlex, cleans records into Part 1 format, skips papers with an existing
     DOI or title, saves new papers and chunk embeddings into the selected domain
     database and index, and explicitly displays `API tool called: Yes / No`.

Build or refresh the chunk RAG indexes for all three domains from this folder:

```powershell
python build_rag_index.py
```

Install the app dependencies from this folder:

```powershell
python -m pip install -r requirements-app.txt
```

Create `api_pipeline/.env` with your own Groq credentials:

```text
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
```

The `.env` file is ignored by Git. Then launch the app:

```powershell
python -m streamlit run app.py
```

The app writes newly retrieved API records and chunk embeddings only to the
selected domain collections, and persists all agent conversations locally in
`api_pipeline/chat_history.db` (SQLite, excluded from Git). Saved chats can be
resumed, exported as Markdown, or deleted from the sidebar. It does not delete
paper records. See `PART2_TEST_NOTES.md` for Task 1–8 end-to-end verification
results and known limitations.

### Domain databases and question routing

ResearchMate has three domain collections in the same persistent ChromaDB:

- `researchmate_domain_biomedical_ai`
- `researchmate_domain_nlp_llm`
- `researchmate_domain_cybersecurity`

Each domain paper record carries a `domain` value. The app uses a transparent
keyword vocabulary to route clear questions. If there is no strong match or
the question overlaps multiple domains, it asks the user to choose a domain.
Search, online ingestion, and query caching then use only that domain's
collection. The original `researchmate_papers` collection is preserved.

Preview how existing papers would be classified from this folder:

```powershell
python migrate_domain_databases.py
```

Apply the migration (safe to rerun; it upserts into the domain collections and
never deletes or edits the original collection):

```powershell
python migrate_domain_databases.py --apply
```

The 31 legacy climate/agriculture records remain in `researchmate_papers`; the
three domain collections and their chunk RAG indexes (`*_chunks`) are populated
from domain-matched queries and live API updates. See `DOMAIN_TASKS_REPORT.md`
and `PROJECT_PROGRESS_REPORT.md` for mentor-ready summaries.

## Verification results

- The offline suite passed: **58 tests** covering adapters, schema,
  standardization, abstract recovery, deduplication, CSV export, Chroma
  persistence, domain routing, dynamic domain creation + similarity checking,
  generic/follow-up detection, chunk-based RAG indexing, API search + domain DB
  updates, tool-calling agent behavior with the `0.70` similarity threshold,
  persistent SQLite chat storage (`ChatStore`), one-time `setup_env.py`, and
  Streamlit `AppTest` UI checks.
- End-to-end live verification (`python run_full_flow_tests.py`) tested sample
  questions across all three domains; see `PART2_TEST_NOTES.md` for counts,
  results, and open issues.

Run the tests from this folder with:

```bash
python -m unittest discover -s researchmate/tests -v
```

## Search all current APIs

```python
from researchmate import search_all_sources, results_to_dataframe

results = search_all_sources("climate change agriculture", max_results=5)
df = results_to_dataframe(results)
print(df)
```

## Run the 25-query experiment

```bash
python run_25_queries.py
```

This creates:

- `researchmate_25_queries.csv` — all normalized paper records
- `researchmate_api_comparison.csv` — result counts by query and API
- `chroma_db/` — persistent validated records and their embeddings

## Add another API later

Create the next numbered module, for example:

```text
researchmate/api_06_newsource.py
```

Make its search function return the same fields:

```python
{
    "query": ..., 
    "source": ...,
    "source_id": ...,
    "title": ...,
    "authors": [...],
    "abstract": ...,
    "keywords": [...],
    "year": ...,
    "doi": ...,
    "url": ...,
}
```

Then add the search function to `SEARCHERS` in `pipeline_20.py`, export it from
`__init__.py`, and add a parser test using a representative fixture.
