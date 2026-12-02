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
│   │   └── tests/                    # 53 offline unit and Streamlit AppTest checks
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

Use Python 3.14 for the ChromaDB dependency on Windows. From `api_pipeline`:

```powershell
python -m pip install -r requirements-app.txt
python -m unittest discover -s researchmate/tests -v
python -m streamlit run app.py --server.port 8501
```

See [api_pipeline/README.md](api_pipeline/README.md) for API usage, domain RAG
indexing, and configuration (`api_pipeline/.env`), and
[api_pipeline/PROJECT_PROGRESS_REPORT.md](api_pipeline/PROJECT_PROGRESS_REPORT.md)
for the full project summary. Local databases (`api_pipeline/chroma_db/`,
`api_pipeline/chat_history.db`) and `.env` are excluded from Git.
