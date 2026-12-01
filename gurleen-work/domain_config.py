"""
ResearchMate - single source of truth for domains.

Before this file existed, the domain keyword lists lived in 13, 14, 18
and 19 and had drifted apart (so the same question or paper could land
in different domains depending on which script handled it).

Everything that needs a domain now imports from here:
    13_setup_domain_databases.py   (assign existing papers)
    14_domain_router.py            (route a question)
    15_domain_rag_index.py         (index file names)
    18_update_domain_database.py   (assign / store new API papers)
    19_agent.py                    (route a question)
"""

import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DOMAIN_DB_DIR = BASE_DIR.parent / "domain_db"
RAG_DIR = BASE_DIR / "domain_rag"


# slug -> display name, database file, keywords
DOMAINS = {

    "biomedical_ai": {
        "name": "Biomedical AI",
        "db_file": "biomedical_ai.db",
        "keywords": [
            "biomedical", "bioinformatics", "medical", "medicine",
            "healthcare", "health care", "clinical", "patient",
            "diagnosis", "diagnostic", "disease", "cancer", "tumor",
            "tumour", "radiology", "medical imaging", "mri", "ct scan",
            "x-ray", "ultrasound", "pathology", "genomics", "genomic",
            "proteomics", "drug discovery", "drug design",
            "electronic health record", "ehr", "clinical decision",
            "health informatics", "neuroimaging", "brain imaging",
            "wearable health", "health monitoring", "biomedical image",
            "medical image", "health data", "precision medicine",
            "public health", "telemedicine", "clinical trial",
            "infectious disease", "disease prediction",
            "medical diagnosis", "healthcare ai", "medical ai",
            "healthcare artificial intelligence", "hospital", "dental",
            "ophthalmic", "surgical", "pubmed", "protein", "covid",
        ],
    },

    "nlp_llm": {
        "name": "NLP / LLM",
        "db_file": "nlp_llm.db",
        "keywords": [
            "natural language processing", "nlp", "language model",
            "large language model", "llm", "generative ai",
            "generative artificial intelligence", "transformer", "bert",
            "gpt", "t5", "llama", "language understanding",
            "language generation", "text generation",
            "text classification", "sentiment analysis",
            "named entity recognition", "ner", "question answering",
            "machine translation", "text summarization",
            "retrieval augmented generation",
            "retrieval-augmented generation", "retrieval augmented",
            "rag", "prompt engineering", "prompt", "hallucination",
            "embedding", "semantic search", "vector search",
            "vector database", "chatbot", "conversational ai",
            "document question answering", "text mining",
            "word embedding", "knowledge graph", "speech recognition",
            "speech to text", "multilingual", "tokenization",
            "sequence to sequence", "agentic ai", "ai agent",
            "text retrieval", "fine-tuning", "fine tuning",
        ],
    },

    "academic_search_research_ai": {
        "name": "Academic Search / Research AI",
        "db_file": "academic_search_research_ai.db",
        "keywords": [
            "academic search", "academic literature", "academic papers",
            "research paper", "research papers", "literature review",
            "systematic review", "scientific literature",
            "academic search engine", "paper retrieval",
            "paper recommendation", "citation recommendation",
            "citation network", "citation analysis", "citation",
            "research discovery", "literature discovery",
            "research workflow", "research assistant",
            "scholarly search", "scholarly literature",
            "scientific papers", "scientific question answering",
            "research paper recommendation", "academic repository",
            "scholar papers", "document retrieval", "literature mining",
            "systematic literature", "scientific document",
            "research knowledge", "knowledge discovery",
            "academic information retrieval",
            "research information retrieval", "paper search",
            "literature search", "research database", "academic database",
            "scientific knowledge", "research automation",
            "information retrieval", "bibliometric", "scholarly",
        ],
    },
}


# ------------------------------------------------------------
# helpers
# ------------------------------------------------------------

def domain_name(slug):
    return DOMAINS[slug]["name"] if slug in DOMAINS else str(slug)


def domain_db_path(slug):
    return DOMAIN_DB_DIR / DOMAINS[slug]["db_file"]


def domain_index_path(slug):
    return RAG_DIR / f"{slug}_rag_index.pkl"


def slug_from_name(name):
    """'NLP / LLM' -> 'nlp_llm' (also accepts a slug)."""
    if name in DOMAINS:
        return name
    for slug, info in DOMAINS.items():
        if info["name"].lower() == str(name).strip().lower():
            return slug
    return None


def normalize_text(text):
    text = str(text or "").lower()
    text = re.sub(r"[^a-z0-9+/#.\- ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _keyword_pattern(keyword):
    # Whole-word match, plural allowed ("llm" also matches "llms").
    # This fixes the old substring bug where "rag" matched
    # "storage", "average", "fragment", "leverage".
    kw = re.escape(normalize_text(keyword))
    return re.compile(r"(?<![a-z0-9])" + kw + r"(?:s|es)?(?![a-z0-9])")


_PATTERNS = {
    slug: [(kw, _keyword_pattern(kw)) for kw in info["keywords"]]
    for slug, info in DOMAINS.items()
}


def score_domains(text):
    """Return {slug: (score, [matched keywords])}."""
    text = normalize_text(text)
    out = {}
    for slug, patterns in _PATTERNS.items():
        score, matched = 0, []
        for kw, pat in patterns:
            if pat.search(text):
                score += 2 if " " in kw or "-" in kw else 1
                matched.append(kw)
        out[slug] = (score, matched)
    return out


def detect_domain(text):
    """
    Match text (a user question or a paper) to ONE domain.

    status:
        matched    -> domain is set
        ambiguous  -> two or more domains tie for first place
        no_match   -> nothing matched
    """
    scores = score_domains(text)
    ranked = sorted(scores.items(), key=lambda kv: kv[1][0], reverse=True)
    best_slug, (best, best_kw) = ranked[0]
    second = ranked[1][1][0]

    result = {
        "status": "no_match",
        "domain": None,
        "score": best,
        "matches": best_kw,
        "scores": {s: v[0] for s, v in scores.items()},
    }
    if best == 0:
        return result
    if best == second:
        result["status"] = "ambiguous"
        result["candidates"] = [
            s for s, v in scores.items() if v[0] == best
        ]
        return result

    result["status"] = "matched"
    result["domain"] = best_slug
    return result