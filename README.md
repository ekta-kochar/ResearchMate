# ResearchMate

ResearchMate is an AI-powered academic discovery and agentic RAG assistant.
Its reusable Python pipeline searches **PubMed**, **arXiv**, **Crossref**,
**Europe PMC**, and **OpenAlex**; standardizes records; recovers missing
abstracts when a strict match is available; deduplicates records while retaining
provenance; indexes papers and text chunks in persistent **ChromaDB** domain
collections; and answers research questions through a local-first Groq agent
with persistent **SQLite** chat history.

## Repository layout

```text
ResearchMate/
├── api_pipeline/                     # Core Python package, RAG agent, and Streamlit UI
│   ├── researchmate/                 # API clients, schema, RAG index, tools, agent, chat store
│   │   └── tests/                    # 58 offline unit and Streamlit AppTest checks
│   ├── setup.ps1                     # One-time Windows PowerShell setup launcher
│   ├── setup_env.py                  # Cross-platform one-time venv, .env, DB, and test setup
│   ├── .env.example                  # Template for GROQ_API_KEY and GROQ_MODEL
│   ├── app.py                        # Streamlit domain-routed RAG chat interface
│   ├── view_chroma.py                # Read-only ChromaDB record browser
│   ├── build_rag_index.py            # Build/refresh domain chunk RAG indexes
│   ├── migrate_domain_databases.py   # Legacy-to-domain migration preview/apply script
│   ├── run_example.py                # Small multi-source search example
│   ├── run_25_queries.py             # Batch retrieval, CSV export, Chroma upsert
│   ├── run_full_flow_tests.py        # Live multi-domain end-to-end verification
│   ├── PROJECT_PROGRESS_REPORT.md    # Mentor & peer progress overview + demo script
│   ├── PART2_TEST_NOTES.md           # Task 1-8 verification results and notes
│   ├── DOMAIN_TASKS_REPORT.md        # Domain setup and routing report
│   ├── requirements.txt
│   ├── requirements-app.txt
│   ├── requirements-viewer.txt
│   └── README.md                     # Detailed setup, architecture, and usage guide
├── model_exploration/                # Cleaning, deduplication, embedding notebooks
└── preliminary_tests/                # Earlier API experiments and sample exports
```

## Quick start

Use Python 3.14 (3.10–3.14) for the ChromaDB dependency on Windows. From `api_pipeline`, run the one-time setup script (creates `.venv`, installs dependencies, prompts you to paste your `GROQ_API_KEY` into `.env`, initializes/optionally seeds ChromaDB & SQLite, runs tests, and can launch the app):

```powershell
cd api_pipeline
.\setup.ps1
```

Or cross-platform with Python directly:

```bash
cd api_pipeline
python setup_env.py
```

Manual startup after setup:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.port 8501
```

See [api_pipeline/README.md](api_pipeline/README.md) for API usage, domain RAG
indexing, and configuration (`api_pipeline/.env`), and
[api_pipeline/PROJECT_PROGRESS_REPORT.md](api_pipeline/PROJECT_PROGRESS_REPORT.md)
for the full project summary. Local databases (`api_pipeline/chroma_db/`,
`api_pipeline/chat_history.db`) and `.env` are excluded from Git.

## Ekta's Biology chatbot

The Biology chatbot lives under `final_chatbot/Integration`. It provides
keyword-aware retrieval with BM25 and TF-IDF, PubMed fallback, and a chat
interface with retrieval diagnostics. It uses its own ChromaDB collection and
Streamlit session history.

From the repository root, with your Python environment active:

```bash
cd final_chatbot/Integration
python -m pip install -r requirements.txt
python -m streamlit run 06_rag_application/app.py --server.port 8502
```

Configure the Groq credentials in `final_chatbot/Integration/.env`.
See the [Integration guide](final_chatbot/Integration/README.md) for settings
and retrieval evaluation.
