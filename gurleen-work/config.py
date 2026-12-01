"""
ResearchMate central configuration.

Every value can be overridden with an environment variable, so you can
tune the system (especially the semantic threshold) without editing code.
"""

import os


def _float(name, default):
    return float(os.getenv(name, str(default)))


def _int(name, default):
    return int(os.getenv(name, str(default)))


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in (
        "1", "true", "yes", "on"
    )


# ------------------------------------------------------------
# LOCAL RAG
# ------------------------------------------------------------

# Chunks retrieved from the local index for every question.
RAG_TOP_K = _int("RAG_TOP_K", 8)

# Minimum cosine similarity for a chunk to count as VERIFIED evidence.
# (Configurable threshold requested by the teacher.)
RAG_SIMILARITY_THRESHOLD = _float("RAG_SIMILARITY_THRESHOLD", 0.60)

# Verified chunks needed before local RAG is "sufficient".
RAG_MIN_GOOD_CHUNKS = _int("RAG_MIN_GOOD_CHUNKS", 1)

# Embedding model + chunking.
RAG_EMBEDDING_MODEL = os.getenv("RAG_EMBEDDING_MODEL", "all-MiniLM-L6-v2")
RAG_CHUNK_SIZE = _int("RAG_CHUNK_SIZE", 500)
RAG_CHUNK_OVERLAP = _int("RAG_CHUNK_OVERLAP", 50)

# ------------------------------------------------------------
# PAPERS SHOWN / CITED
# ------------------------------------------------------------

# Maximum number of distinct papers released to the user and cited.
RAG_MAX_SOURCES = _int("RAG_MAX_SOURCES", 5)

# Part 1 ranking formula (must add up to 1.0).
RANK_WEIGHT_SEMANTIC = _float("RANK_WEIGHT_SEMANTIC", 0.70)
RANK_WEIGHT_KEYWORD = _float("RANK_WEIGHT_KEYWORD", 0.20)
RANK_WEIGHT_RECENCY = _float("RANK_WEIGHT_RECENCY", 0.10)
RANK_RECENCY_WINDOW_YEARS = _int("RANK_RECENCY_WINDOW_YEARS", 10)

# ------------------------------------------------------------
# API FALLBACK
# ------------------------------------------------------------

ENABLE_API_FALLBACK = _bool("ENABLE_API_FALLBACK", True)
API_RESULTS_PER_SOURCE = _int("API_RESULTS_PER_SOURCE", 5)
API_TIMEOUT_SECONDS = _int("API_TIMEOUT_SECONDS", 45)