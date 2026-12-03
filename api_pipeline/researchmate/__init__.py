"""ResearchMate academic search, RAG indexing, and agent utilities."""

from .api_01_pubmed import search_pubmed
from .api_02_arxiv import search_arxiv
from .api_03_crossref import search_crossref
from .api_04_europepmc import search_europepmc
from .api_05_openalex import search_openalex
from .queries_10 import DEFAULT_QUERIES
from .pipeline_20 import search_all_sources, run_query_batch
from .export_30 import (
    results_to_dataframe,
    save_results_csv,
    source_counts,
    query_source_comparison,
)
from .normalization import standardize_paper_record, standardize_paper_records
from .enrichment import recover_missing_abstracts
from .deduplication import deduplicate_paper_records
from .vector_store import ChromaPaperStore
from .domains import (
    DEFAULT_DOMAINS_PATH,
    DOMAIN_COLLECTIONS,
    DOMAIN_KEYWORDS,
    classify_paper_domain,
    find_similar_domains,
    get_domain_collections,
    get_domain_keywords,
    is_generic_query,
    register_domain,
    route_query_domain,
    score_domains,
    suggest_domain_keywords,
)
from .rag_index import (
    DOMAIN_CHUNK_COLLECTIONS,
    ChromaChunkIndex,
    build_all_domain_indexes,
    chunk_paper_record,
    get_chunk_collection_name,
    get_domain_chunk_collections,
)
from .tools import (
    search_academic_apis_tool,
    search_local_domain_index,
    update_domain_database,
)
from .agent import (
    DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
    AgentResult,
    run_generic_agent,
    run_research_agent,
)
from .chat_store import DEFAULT_CHAT_DB_PATH, ChatStore

__all__ = [
    "search_pubmed",
    "search_arxiv",
    "search_crossref",
    "search_europepmc",
    "search_openalex",
    "DEFAULT_QUERIES",
    "search_all_sources",
    "run_query_batch",
    "results_to_dataframe",
    "save_results_csv",
    "source_counts",
    "query_source_comparison",
    "standardize_paper_record",
    "standardize_paper_records",
    "recover_missing_abstracts",
    "deduplicate_paper_records",
    "ChromaPaperStore",
    "DEFAULT_DOMAINS_PATH",
    "DOMAIN_COLLECTIONS",
    "DOMAIN_KEYWORDS",
    "classify_paper_domain",
    "find_similar_domains",
    "get_domain_collections",
    "get_domain_keywords",
    "is_generic_query",
    "register_domain",
    "route_query_domain",
    "score_domains",
    "suggest_domain_keywords",
    "DOMAIN_CHUNK_COLLECTIONS",
    "ChromaChunkIndex",
    "build_all_domain_indexes",
    "chunk_paper_record",
    "get_chunk_collection_name",
    "get_domain_chunk_collections",
    "search_local_domain_index",
    "search_academic_apis_tool",
    "update_domain_database",
    "DEFAULT_LOCAL_SIMILARITY_THRESHOLD",
    "AgentResult",
    "run_generic_agent",
    "run_research_agent",
    "DEFAULT_CHAT_DB_PATH",
    "ChatStore",
]
