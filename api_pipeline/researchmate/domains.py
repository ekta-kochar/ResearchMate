"""Domain vocabulary and conservative routing for ResearchMate questions."""

from __future__ import annotations

import re
from typing import Any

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


def _normalize_for_matching(text: str) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip() + " "


def score_domains(text: str) -> list[dict[str, Any]]:
    """Score the configured domains and return matched terms for transparency."""
    normalized = _normalize_for_matching(text)
    ranked = []
    for domain, keywords in DOMAIN_KEYWORDS.items():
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


def route_query_domain(query: str) -> dict[str, Any]:
    """Return a confident domain, or candidates so the UI can ask the user."""
    ranked = score_domains(query)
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
    r"how\s+(?:are\s+(?:you|u|ya)|r\s+u)(?:\s+(?:doing|today))?|"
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
    r"what\s+domains(?:\s+(?:do\s+you|are)\s+(?:have|support|cover|available))?)[?!.,\s]*|"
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


def is_generic_query(query: str, has_history: bool = False) -> bool:
    """Return True when a prompt is conversational, meta, or a generic follow-up."""
    cleaned = " ".join((query or "").strip().split())
    if not cleaned:
        return False
    routing = route_query_domain(cleaned)
    if routing["candidates"]:
        return False
    if _is_greeting_or_ack(cleaned) or _GENERIC_META_OR_SUMMARY.match(cleaned):
        return True
    if has_history and len(cleaned.split()) <= 16 and _FOLLOWUP_CUES.search(cleaned):
        return True
    return False


def classify_paper_domain(record: dict[str, Any]) -> str | None:
    """Assign an existing record only when its own metadata is a clear match."""
    text = " ".join(
        [
            str(record.get("title") or ""),
            str(record.get("abstract") or ""),
            " ".join(record.get("keywords") or []),
        ]
    )
    ranked = score_domains(text)
    top = ranked[0]
    second_score = ranked[1]["score"]
    if top["score"] >= 4 and top["score"] - second_score >= 2:
        return top["domain"]
    return None
