# ResearchMate Domain Tasks: Mentor Report

## What was completed

This change implements the first two domain tasks: creating separate local
paper collections and routing a research question to a domain before searching
papers.

### 1. Domain-specific paper databases

Three ChromaDB collections now exist in the existing persistent database:

| Domain | ChromaDB collection |
|---|---|
| Biomedical AI | `researchmate_domain_biomedical_ai` |
| NLP/LLM | `researchmate_domain_nlp_llm` |
| Cybersecurity | `researchmate_domain_cybersecurity` |

Paper records retain the existing ResearchMate fields and can also carry a
validated `domain` field. The domain is stored in Chroma metadata and in the
full record JSON. Each collection is separate, so searches can be limited to
the selected domain. The original `researchmate_papers` collection remains
available and was not edited or deleted.

A migration script previews or copies confident matches from the original
collection. It can be rerun safely because records are upserted by their
existing canonical paper identifiers.

### 2. Question-to-domain routing

The app checks questions against domain-specific keyword and phrase lists. It
shows the detected domain for a confident match. If no domain matches or the
question appears to span multiple domains, the app asks the user to choose
before searching. Only the chosen domain collection is searched. When online
search is enabled, returned records are tagged with that selected domain and
stored in its collection.

Examples:

- “How do large language models summarize research?” routes to **NLP/LLM**.
- “How can AI support medical imaging?” routes to **Biomedical AI**.
- “How are phishing attacks detected?” routes to **Cybersecurity**.
- An unrelated or ambiguous question asks the user to choose a domain.

## Initial data migration results

The legacy paper collection contained **31 records**. The preview found no
high-confidence match for the selected domains: the existing records are
primarily about climate, agriculture, life sciences, and unrelated catalog or
bibliometric topics. Those records were left in the legacy collection rather
than being assigned to an inaccurate domain.

The three domain collections were created and are currently empty:

| Domain | Migrated records |
|---|---:|
| Biomedical AI | 0 |
| NLP/LLM | 0 |
| Cybersecurity | 0 |
| Kept in original collection | 31 |

New online records will populate the chosen domain collection when a matching
question is submitted with online search enabled. The original 31 records
remain available for rollback or future reassignment.

## How to describe this work

> “I added three domain-specific ChromaDB collections and a keyword-based
> question router. ResearchMate identifies Biomedical AI, NLP/LLM, or
> Cybersecurity questions and searches only the matching collection. When the
> question is unclear, it asks the user to choose. I preserved the original
> paper database, and left all 31 existing papers there because none matched
> the selected domains confidently.”

## Files involved

- `researchmate/domains.py` — domain keyword lists and routing logic.
- `researchmate/schema.py` and `researchmate/normalization.py` — optional
  validated domain field.
- `researchmate/vector_store.py` — domain metadata in Chroma records.
- `migrate_domain_databases.py` — preview and safe, repeatable migration.
- `researchmate/online_cache.py` — query cache keys include the domain.
- `app.py` — asks for a domain when needed and uses only that collection.

## Still to do in the assigned workflow

The next tasks are chunk-based RAG indexing, local-first agent answers with
citations, an agent-callable API search tool, saving new API results into the
chosen domain index, and end-to-end evaluation. This report covers only domain
database setup and query routing.
