# ResearchMate — standalone end-to-end Integration

A complete **independent** implementation for your existing `Code/Integration` folder. It does not import anything from `api_pipeline` and uses its own `Integration/chroma_db` collection.

## Architecture

1. **Streamlit** accepts a question and displays ranked papers, component scores, PubMed status and grounded answers.
2. **MiniLM + ChromaDB** retrieve local candidate papers using cosine similarity.
3. **Semantic quality gate:** if fewer than `MIN_RELEVANT_PAPERS` local papers meet `SEMANTIC_THRESHOLD`, call **PubMed** (unless disabled or exact-query successful result cached). Then store new papers locally and search again.
4. **Keyword-aware ranking:** construct lexical text by emphasizing the title, author-supplied keywords and PubMed MeSH terms, while retaining the abstract. Calculate **BM25** and **TF-IDF**, then combine them equally into one keyword score.
5. **Mentor's final formula (always used):**

   `FINAL = 0.70 * SEMANTIC + 0.20 * KEYWORD + 0.10 * RECENCY`

   `KEYWORD = 0.50 * BM25_NORMALIZED + 0.50 * TFIDF_COSINE`

6. **RRF is a separate diagnostic only** (`rrf_diagnostic`), never used to determine the final score or sort order.
7. **Groq** generates an evidence-grounded answer using up to five top-ranked records, with numbered citations.
8. **Evaluation** calculates precision@k and recall@k from actual human-labelled relevant PMIDs (no invented labels).

**Note:** PubMed keywords and MeSH are used when available; their absence is normal for some articles. BM25 is scaled by the largest positive BM25 score among candidates, and lexical methods are fitted to the candidates returned by ChromaDB. This is a candidate reranker, *not* a global BM25 retrieval index. A query with zero locally retrieved papers triggers PubMed automatically when enabled. Threshold `0.65` and minimum 2 papers are provisional settings, **not calibrated accuracy guarantees**.

## Add files to your existing project

Unzip, then copy the **contents** of the supplied `Integration/` folder into your existing `Code/Integration/` folder. Keep your existing notebooks and data. If you already have files with the same names, compare before replacing. The package intentionally does **not** include a real `.env` or any credentials.

Your existing top-level `Code/.venv` can be used; no separate environment is required. Run from `Code`:

```bash
source .venv/bin/activate
python -m pip install -r Integration/requirements.txt
```

In `Code/Integration/.env`, keep your Groq credentials (do **not** replace an existing `.env` with the example):

```dotenv
GROQ_API_KEY=YOUR_NEW_KEY_HERE
GROQ_MODEL=openai/gpt-oss-20b
NCBI_EMAIL=optional_contact_email
NCBI_API_KEY=
SEMANTIC_THRESHOLD=0.65
MIN_RELEVANT_PAPERS=2
MAX_PUBMED_RESULTS=20
```

`NCBI_EMAIL` is recommended for NCBI API etiquette, and `NCBI_API_KEY` is optional. `.env.example` provides blank settings without a secret. Keep `.env`, `chroma_db/` and the query cache ignored by Git. **If a real API key has been visible in a screenshot or chat, revoke it and generate a replacement before using it.**

Launch:

```bash
cd Integration
python -m streamlit run app.py
```

Open the local URL printed in the terminal, usually `http://localhost:8501`. The embedding model must download on first use, so the first retrieval may take longer. Online requests and downloads require network access.

### Recommended test question

`How does temperature affect adaptation and gene expression in Drosophila melanogaster?`

In the sidebar, leave **Search PubMed if local evidence is insufficient** enabled. Inspect the status message, local score, keywords/MeSH and final ranking table. The 70/20/10 final score is always used. Tick **Show RRF diagnostic** if you want to inspect RRF separately.

### Run automated tests

From the `Integration` directory:

```bash
python -m pytest tests -q
```

### Evaluate retrieval quality

Add real human-labelled queries and relevant PMIDs to `evaluation/test_queries.csv` using semicolon-separated PMIDs:

```csv
query,relevant_pmids
"your actual question","12345;67890"
```

Then run:

```bash
python evaluation/evaluate_retrieval.py --k 5
```

The included CSV contains only column headers, deliberately avoiding fabricated labels. Evaluation uses **existing local DB records only**. Fix the corpus and labels between comparison runs.

## File map

- `app.py` — Streamlit interface and displayed diagnostics
- `config.py` — settings, model, threshold, key loading
- `pubmed_api.py` — PubMed ESearch/EFetch; article metadata, abstracts, keywords, MeSH
- `preprocessing.py` — normalization, deduplication, keyword-enriched lexical content
- `semantic_similarity.py` — MiniLM embeddings
- `database.py` — independent persistent ChromaDB collection
- `bm25_retrieval.py` — BM25 candidate scores
- `tfidf_retrieval.py` — TF-IDF cosine candidate scores
- `hybrid_ranking.py` — 70/20/10 final score, diagnostic RRF, recency
- `online_cache.py` — exact query history to limit repeated online calls
- `retrieval_pipeline.py` — local search → threshold → PubMed → rerank
- `answer_generation.py` — Groq citation-based responses
- `evaluation/evaluate_retrieval.py` — labelled offline precision / recall
- `tests/test_core.py` — normalization, scoring and threshold tests

## Caveats

- Scientific answer grounding requires evaluation; prompting a model to cite papers does **not** prove citations are correct.
- PubMed is biomedical-focused; this version does not yet support all ResearchMate research domains.
- The local-first threshold should be tuned on labelled real queries and can miss important new papers if the database already meets the gate.
- Caching an exact query with a successful PubMed result can prevent automatic repeat searches even if similarity remains low; check **Force fresh PubMed search** to retry.
- MiniLM cosine scores must be recalibrated if you change embedding model or document preparation.
- The database is separate from your teammate's `api_pipeline/chroma_db`, so papers previously stored there do not automatically appear here.
