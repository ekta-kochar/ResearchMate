"""Domain vocabulary and conservative routing for ResearchMate questions."""

from __future__ import annotations

from difflib import SequenceMatcher
import json
import os
from pathlib import Path
import re
from typing import Any

DEFAULT_DOMAINS_PATH = (
    Path(__file__).resolve().parent.parent / "chroma_db" / "domains_config.json"
)

_NAME_STOPWORDS = {
    "a", "an", "and", "for", "in", "of", "on", "or", "the", "to", "with",
    "ai", "ml", "computing", "computer", "computational", "science", "sciences",
    "system", "systems", "engineering", "technology", "technologies",
    "analysis", "analytics", "learning", "research", "data", "model", "models",
    "deep", "neural", "network", "networks", "intelligence", "artificial",
    "detection", "framework", "method", "methods", "application", "applications",
}

DOMAIN_KEYWORDS: dict[str, tuple[tuple[str, int], ...]] = {
    "Biomedical AI": (
        ("biomedical ai", 5), ("medical ai", 5), ("healthcare ai", 5),
        ("clinical ai", 5), ("artificial intelligence in medicine", 5),
        ("artificial intelligence in healthcare", 5), ("machine learning in medicine", 5),
        ("machine learning in healthcare", 5), ("deep learning in medicine", 5),
        ("medical imaging", 3), ("radiology ai", 5), ("clinical decision support", 4),
        ("clinical prediction", 4), ("medical diagnosis", 4), ("computational pathology", 5),
        ("electronic health records", 3), ("electronic medical records", 3),
        ("bioinformatics", 3), ("computational biology", 3), ("genomic medicine", 3),
        ("drug discovery", 3), ("precision medicine", 3), ("health informatics", 3),
        ("biomedical informatics", 4), ("clinical natural language processing", 5),
        ("cancer", 3), ("oncology", 3), ("clinical trial", 2),
        ("medical research", 2), ("healthcare", 2), ("patient care", 2),
        ("disease diagnosis", 3), ("public health", 2),
    ),
    "NLP/LLM": (
        ("natural language processing", 5), ("large language model", 5),
        ("large language models", 5), ("llm", 5), ("llms", 5),
        ("language model", 4), ("language models", 4),
        ("retrieval augmented generation", 5), ("retrieval augmented", 4),
        ("generative ai", 3),
        ("prompt engineering", 4), ("named entity recognition", 4),
        ("text mining", 3), ("text classification", 3), ("text generation", 3),
        ("sentiment analysis", 3), ("machine translation", 3),
        ("question answering", 3), ("information extraction", 3),
        ("speech recognition", 3), ("conversational ai", 3), ("chatbot", 3),
        ("chatbots", 3), ("nlp", 5), ("natural language understanding", 5),
        ("language technology", 3), ("text analytics", 3),
    ),
    "Cybersecurity": (
        ("cybersecurity", 5), ("cyber security", 5), ("information security", 4),
        ("network security", 4), ("computer security", 4), ("cyber threat", 4),
        ("threat intelligence", 3), ("intrusion detection", 4),
        ("malware", 4), ("ransomware", 4), ("phishing", 4),
        ("vulnerability assessment", 4), ("software vulnerability", 4),
        ("security vulnerability", 4), ("penetration testing", 4),
        ("security incident", 3), ("security attack", 3), ("data breach", 3),
        ("cryptography", 3), ("digital forensics", 3), ("secure authentication", 3),
        ("access control", 2), ("web security", 4), ("cloud security", 4),
        ("privacy preserving security", 3), ("zero trust", 3),
        ("cyber attack", 4), ("password attack", 3), ("security operations", 3),
        ("sql injection", 4), ("cross site scripting", 4), ("denial of service", 4),
        ("ddos", 4), ("social engineering", 3), ("identity theft", 3),
        ("secure communication", 3), ("encryption", 3), ("exploit", 3),
        ("hacking", 3), ("botnet", 4),
    ),
}

DOMAIN_COLLECTIONS = {
    "Biomedical AI": "researchmate_domain_biomedical_ai",
    "NLP/LLM": "researchmate_domain_nlp_llm",
    "Cybersecurity": "researchmate_domain_cybersecurity",
}


def _resolve_domains_path(domains_path: str | Path | None = None) -> Path:
    base = DEFAULT_DOMAINS_PATH if domains_path is None else domains_path
    return Path(base).expanduser().resolve()


def _load_custom_domains(domains_path: str | Path | None = None) -> dict[str, dict[str, Any]]:
    path = _resolve_domains_path(domains_path)
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, dict[str, Any]] = {}
    for name, entry in raw.items():
        if not isinstance(name, str) or not isinstance(entry, dict):
            continue
        collection = entry.get("collection")
        keywords = entry.get("keywords") or []
        if not isinstance(collection, str) or not collection.strip():
            continue
        pairs: list[tuple[str, int]] = []
        for item in keywords:
            if isinstance(item, (list, tuple)) and len(item) == 2 and isinstance(item[0], str):
                pairs.append((item[0], int(item[1])))
            elif isinstance(item, str) and item.strip():
                pairs.append((item.strip(), 3))
        cleaned[name] = {
            "collection": collection.strip(),
            "keywords": tuple(pairs),
        }
    return cleaned


def get_domain_collections(domains_path: str | Path | None = None) -> dict[str, str]:
    """Return built-in and custom domain -> Chroma collection mappings."""
    merged = dict(DOMAIN_COLLECTIONS)
    for name, entry in _load_custom_domains(domains_path).items():
        merged[name] = entry["collection"]
    return merged


def get_domain_keywords(
    domains_path: str | Path | None = None,
) -> dict[str, tuple[tuple[str, int], ...]]:
    """Return built-in and custom domain -> weighted keyword lists."""
    merged = dict(DOMAIN_KEYWORDS)
    for name, entry in _load_custom_domains(domains_path).items():
        merged[name] = entry["keywords"]
    return merged


def _slugify_domain(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.casefold()).strip("_")
    return slug[:36].strip("_") or "custom"


def _significant_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]+", text.casefold())
        if len(tok) > 1 and tok not in _NAME_STOPWORDS
    }


def _tokens_resemble(left: str, right: str) -> bool:
    if left == right:
        return True
    if len(left) >= 5 and len(right) >= 5 and (left[:5] == right[:5]):
        return True
    return SequenceMatcher(None, left, right).ratio() >= 0.84


def find_similar_domains(
    new_name: str,
    keywords: list[str] | None = None,
    domains_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Find existing domains that closely resemble a proposed new domain."""
    clean_name = " ".join((new_name or "").strip().split())
    if not clean_name:
        return []

    existing_collections = get_domain_collections(domains_path)
    existing_keywords = get_domain_keywords(domains_path)
    new_norm = _normalize_for_matching(clean_name).strip()
    new_tokens = _significant_tokens(clean_name)
    probe_text = f"{clean_name} {' '.join(keywords or [])}".strip()
    keyword_scores = {
        item["domain"]: item for item in score_domains(probe_text, domains_path=domains_path)
    }

    matches: list[dict[str, Any]] = []
    for domain in existing_collections:
        dom_norm = _normalize_for_matching(domain).strip()
        if new_norm == dom_norm:
            matches.append(
                {
                    "domain": domain,
                    "similarity": 1.0,
                    "reason": "exact normalized name match",
                }
            )
            continue

        reasons: list[str] = []
        name_ratio = SequenceMatcher(None, new_norm, dom_norm).ratio()
        if name_ratio >= 0.58:
            reasons.append(f"similar name ({name_ratio:.2f})")

        dom_tokens = _significant_tokens(domain)
        kw_tokens: set[str] = set(dom_tokens)
        for phrase, _ in existing_keywords.get(domain, ()):
            kw_tokens.update(_significant_tokens(phrase))

        token_hits = sorted(
            {
                tok
                for tok in new_tokens
                if any(_tokens_resemble(tok, existing_tok) for existing_tok in kw_tokens)
            }
        )
        if token_hits:
            reasons.append(f"overlapping terms: {', '.join(token_hits[:4])}")

        scored = keyword_scores.get(domain, {})
        if scored.get("score", 0) >= 2:
            reasons.append(
                f"matched domain keywords: {', '.join(scored.get('matched_keywords', [])[:4])}"
            )

        if reasons:
            combined_sim = max(
                name_ratio,
                0.85 if scored.get("score", 0) >= 4 else (0.70 if token_hits else 0.0),
            )
            matches.append(
                {
                    "domain": domain,
                    "similarity": round(min(1.0, combined_sim), 2),
                    "reason": "; ".join(reasons),
                }
            )

    return sorted(matches, key=lambda item: (-item["similarity"], item["domain"]))


def suggest_domain_keywords(
    domain_name: str,
    question: str = "",
    llm_client: Any | None = None,
    model: str | None = None,
) -> list[str]:
    """Generate clean routing keywords for a new domain (with offline fallback)."""
    clean_name = " ".join((domain_name or "").strip().split())
    if not clean_name:
        return []

    fallback: list[str] = [clean_name.casefold()]
    words = [
        tok
        for tok in re.findall(r"[a-z0-9]+", clean_name.casefold())
        if len(tok) > 2 and tok not in _NAME_STOPWORDS
    ]
    fallback.extend(words)
    if question:
        q_words = [
            tok
            for tok in re.findall(r"[a-z0-9]+", question.casefold())
            if len(tok) > 3 and tok not in _NAME_STOPWORDS
        ]
        for idx in range(len(q_words) - 1):
            fallback.append(f"{q_words[idx]} {q_words[idx + 1]}")
        fallback.extend(q_words[:6])

    if llm_client is None and os.getenv("GROQ_API_KEY"):
        try:
            from groq import Groq

            llm_client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        except Exception:
            llm_client = None

    if llm_client is not None:
        try:
            resolved_model = model or os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
            resp = llm_client.chat.completions.create(
                model=resolved_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Return ONLY a JSON array of 8 to 12 concise lowercase search phrases "
                            "that identify academic questions belonging to the given domain."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Domain: {clean_name}\nExample question: {question}",
                    },
                ],
                temperature=0.1,
                max_completion_tokens=200,
            )
            raw = (resp.choices[0].message.content or "").strip()
            start, end = raw.find("["), raw.rfind("]")
            if start != -1 and end != -1:
                parsed = json.loads(raw[start : end + 1])
                if isinstance(parsed, list):
                    llm_phrases = [
                        str(item).strip().casefold()
                        for item in parsed
                        if isinstance(item, str) and len(str(item).strip()) >= 2
                    ]
                    if llm_phrases:
                        fallback = [clean_name.casefold(), *llm_phrases, *words]
        except Exception:
            pass

    deduped: list[str] = []
    seen: set[str] = set()
    for phrase in fallback:
        key = _normalize_for_matching(phrase).strip()
        if key and key not in seen:
            seen.add(key)
            deduped.append(phrase.strip().casefold())
    return deduped[:15]


def register_domain(
    name: str,
    keywords: list[str] | None = None,
    domains_path: str | Path | None = None,
) -> dict[str, Any]:
    """Persist a new custom domain and return its collection and keyword metadata."""
    clean_name = " ".join((name or "").strip().split())
    if len(clean_name) < 2:
        raise ValueError("Domain name must be at least 2 characters.")

    existing_collections = get_domain_collections(domains_path)
    new_norm = _normalize_for_matching(clean_name).strip()
    for existing in existing_collections:
        if _normalize_for_matching(existing).strip() == new_norm:
            raise ValueError(f"Domain '{existing}' already exists.")

    slug = _slugify_domain(clean_name)
    collection_name = f"researchmate_domain_{slug}"
    used_collections = set(existing_collections.values())
    suffix = 2
    while collection_name in used_collections:
        collection_name = f"researchmate_domain_{slug[:30]}_{suffix}"
        suffix += 1

    raw_keywords = keywords if keywords else suggest_domain_keywords(clean_name)
    weighted_keywords: list[list[Any]] = []
    seen: set[str] = set()
    for phrase in [clean_name.casefold(), *raw_keywords]:
        norm = _normalize_for_matching(phrase).strip()
        if norm and norm not in seen:
            seen.add(norm)
            weight = 5 if norm == new_norm else (4 if " " in norm else 3)
            weighted_keywords.append([phrase.strip().casefold(), weight])

    path = _resolve_domains_path(domains_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    stored = _load_custom_domains(path)
    serializable = {
        k: {
            "collection": v["collection"],
            "keywords": [[p, w] for p, w in v["keywords"]],
        }
        for k, v in stored.items()
    }
    serializable[clean_name] = {
        "collection": collection_name,
        "keywords": weighted_keywords,
    }
    path.write_text(json.dumps(serializable, indent=2, ensure_ascii=False), encoding="utf-8")

    return {
        "domain": clean_name,
        "collection": collection_name,
        "chunk_collection": f"{collection_name}_chunks",
        "keywords": [p for p, _ in weighted_keywords],
    }


def _normalize_for_matching(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip() + " "


def score_domains(
    text: str,
    domains_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Score the configured domains and return matched terms for transparency."""
    normalized = _normalize_for_matching(text)
    ranked = []
    for domain, keywords in get_domain_keywords(domains_path).items():
        matches = [(phrase, weight) for phrase, weight in keywords
                   if f" {_normalize_for_matching(phrase).strip()} " in normalized]
        ranked.append(
            {
                "domain": domain,
                "score": sum(weight for _, weight in matches),
                "matched_keywords": [phrase for phrase, _ in matches],
            }
        )
    return sorted(ranked, key=lambda item: (-item["score"], item["domain"]))


def route_query_domain(
    query: str,
    domains_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a confident domain, or candidates so the UI can ask the user."""
    ranked = score_domains(query, domains_path=domains_path)
    positive = [item for item in ranked if item["score"] > 0]
    top = positive[0] if positive else None
    second_score = positive[1]["score"] if len(positive) > 1 else 0
    confident = bool(
        top
        and top["score"] >= 3
        and top["score"] - second_score >= 3
    )
    return {
        "domain": top["domain"] if confident and top else None,
        "candidates": positive,
        "scores": ranked,
        "confident": confident,
    }


_GREETING_PHRASE = (
    r"(?:"
    r"(?:h+i+|h+e+l+o+|h+e+y+|heya+|hiya+|y+o+|s+u+p+|h+o+w+d+y+|greetings?)"
    r"(?:\s+(?:there|everyone|all|team|bot|assistant|researchmate|friend|mate))?|"
    r"good\s+(?:morning|afternoon|evening|day|night)(?:\s+(?:there|everyone|all))?|"
    r"how\s+(?:are\s+(?:you|u|ya)|r\s+u)(?:\s+doing)?(?:\s+today)?|"
    r"how(?:'?s|\s+is)\s+(?:it\s+going|everything|life)|"
    r"what(?:'?s|\s+is)\s+up|nice\s+to\s+meet\s+(?:you|u)|"
    r"t+h+a+n+k+s*(?:\s+(?:a\s+lot|so\s+much|very\s+much))?|thank\s+(?:you|u)(?:\s+(?:so\s+much|very\s+much))?|"
    r"thx|ty|much\s+appreciated|appreciated|cheers|"
    r"o+k+a*y*|k+|kk|sure|yes+|y+e+p+|y+e+a+h+|n+o+|nope|alright|fine|"
    r"cool|nice|great|awesome|perfect|good|wonderful|amazing|brilliant|"
    r"makes\s+sense|got\s+it|understood|i\s+see|sounds\s+good|noted|"
    r"sorry|my\s+bad|never\s*mind|nvm|forget\s+it|"
    r"b+y+e+|goodbye|see\s+(?:ya|you)|cya|take\s+care|"
    r"(?:i\s+need\s+|can\s+you\s+)?help(?:\s+me)?"
    r")"
)

_GENERIC_GREETING_ONLY = re.compile(
    rf"^(?:{_GREETING_PHRASE}(?:[\s,;!?.]+{_GREETING_PHRASE})*)[!.,?\s]*$",
    re.IGNORECASE,
)

_GENERIC_META_OR_SUMMARY = re.compile(
    r"^(?:(?:h+i+|h+e+l+o+|h+e+y+|t+h+a+n+k+s*|thank\s+(?:you|u)|ok(?:ay)?|sure|please)[,!\s]+)*"
    r"(?:"
    r"(?:who\s+are\s+you|what\s+are\s+you|what(?:'?s|\s+is)\s+your\s+name|tell\s+me\s+about\s+yourself|"
    r"what\s+(?:can|do)\s+you\s+do|what\s+are\s+your\s+(?:capabilities|features)|"
    r"how\s+do\s+you\s+work|how\s+can\s+you\s+help(?:\s+me)?|how\s+to\s+use\s+(?:this|you)|"
    r"what\s+domains(?:\s+(?:do\s+you|are)\s+(?:have|support|cover|available))?)"
    r"(?:\s+and\s+(?:what\s+(?:can|do)\s+you\s+do|what\s+domains(?:\s+(?:do\s+you|are)\s+(?:have|support|cover|available))?|how\s+do\s+you\s+work))?[?!.,\s]*|"
    r"(?:please\s+)?(?:give\s+me\s+(?:a|an)\s+|write\s+(?:a|an)\s+|provide\s+(?:a|an)\s+|make\s+(?:a|an)\s+|show\s+(?:me\s+)?(?:a|an)\s+)?"
    r"(?:short\s+|brief\s+|quick\s+|concise\s+|simple\s+)?"
    r"(?:summary|recap|overview|tl;?dr|key\s+takeaways|takeaways|main\s+points|highlights|bullet\s+points)"
    r"(?:\s+of\s+(?:this|that|it|above|the\s+chat|our\s+conversation|the\s+conversation|the\s+results|the\s+papers|everything))?[?!.,\s]*|"
    r"(?:please\s+)?(?:summarize|summarise|recap|explain|clarify|elaborate|simplify|rephrase|paraphrase|rewrite|compare|contrast|break\s+down)"
    r"(?:\s+(?:this|that|it|them|above|more|again|simply|briefly|in\s+simple\s+(?:words|terms)|in\s+short|the\s+above|the\s+chat|the\s+papers|the\s+results))?[?!.,\s]*|"
    r"(?:make\s+it\s+(?:shorter|simpler|brief|clearer)|in\s+(?:short|brief|bullet\s+points|a\s+table)|try\s+again|say\s+that\s+again|go\s+on|continue)[?!.,\s]*"
    r")$",
    re.IGNORECASE,
)

_FOLLOWUP_CUES = re.compile(
    r"\b(?:"
    r"summary|summarize|summarise|recap|tl;?dr|takeaways|main\s+points|highlights|bullet\s+points|"
    r"explain|clarify|elaborate|simplify|simpler|simple\s+(?:words|terms)|rephrase|paraphrase|rewrite|"
    r"shorter|briefly|in\s+short|in\s+a\s+table|more\s+details|"
    r"compare|contrast|difference|differences|similarities|limitations|strengths|weaknesses|pros|cons|"
    r"authors?|urls?|links?|sources?|citations?|references?|dois?|"
    r"tell\s+me\s+more|go\s+on|continue|repeat|try\s+again|say\s+that\s+again|"
    r"what\s+about|why\s+(?:is\s+that|so|did)|how\s+(?:so|come)|which\s+(?:one|paper)|who\s+wrote|"
    r"(?:give|show)\s+(?:me\s+)?(?:some\s+|an?\s+)?examples?|"
    r"that|those|these|them|above|previous|earlier|last\s+(?:answer|paper|response)|first|second|third"
    r")\b",
    re.IGNORECASE,
)


def _is_greeting_or_ack(text: str) -> bool:
    parts = [part.strip() for part in re.split(r"[,;!?.]+", text) if part.strip()]
    return bool(parts) and all(_GENERIC_GREETING_ONLY.match(part) for part in parts)


def is_generic_query(
    query: str,
    has_history: bool = False,
    domains_path: str | Path | None = None,
) -> bool:
    """Return True when a prompt is conversational, meta, or a generic follow-up."""
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return False
    routing = route_query_domain(cleaned, domains_path=domains_path)
    if routing["candidates"]:
        return False
    if _is_greeting_or_ack(cleaned) or _GENERIC_META_OR_SUMMARY.match(cleaned):
        return True
    if has_history and len(cleaned.split()) <= 16 and _FOLLOWUP_CUES.search(cleaned):
        return True
    return False


def classify_paper_domain(
    record: dict[str, Any],
    domains_path: str | Path | None = None,
) -> str | None:
    """Assign an existing record only when its own metadata is a clear match."""
    text = " ".join(
        [
            str(record.get("title") or ""),
            str(record.get("abstract") or ""),
            " ".join(record.get("keywords") or []),
        ]
    )
    ranked = score_domains(text, domains_path=domains_path)
    top = ranked[0]
    second_score = ranked[1]["score"]
    if top["score"] >= 4 and top["score"] - second_score >= 2:
        return top["domain"]
    return None
