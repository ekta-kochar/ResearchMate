"""
ResearchMate - citation / grounding audit.

Checks a generated answer against the sources the agent gave the LLM:

  1. every [n] points to a real source            (invalid_citations)
  2. the answer cites at least one source         (has_citations)
  3. each cited sentence shares content words with the evidence of the
     source(s) it cites - a cheap, model-free support check
                                                   (weakly_supported)

This cannot prove a claim is true, but it reliably catches invented
citation numbers, uncited answers and sentences with no link to the
evidence, which is what the UI shows as a grounding badge.
"""

import re

CITATION_RE = re.compile(r"\[(\d+)\]")

STOP = {
    "the", "a", "an", "of", "to", "in", "on", "for", "and", "or", "with",
    "is", "are", "was", "were", "be", "by", "as", "at", "that", "this",
    "it", "its", "from", "which", "can", "may", "also", "than", "such",
    "these", "those", "has", "have", "had", "their", "into", "not",
    "using", "used", "use", "based", "paper", "study", "studies",
    "according", "source", "sources", "evidence", "shows", "show",
}


def _numbers(source_list):
    return [s.get("number", i) for i, s in enumerate(source_list, 1)]


def _content_words(text):
    words = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {w for w in words if w not in STOP}


def _evidence_text(source):
    chunks = source.get("chunks") or []
    text = " ".join(c.get("evidence", "") for c in chunks)
    return text or source.get("evidence", "") or source.get("chunk", "")


def split_sentences(text):
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


def audit_answer(answer, sources, min_overlap=0.20):
    """
    answer  : text produced by the LLM
    sources : list of dicts from agent.run_agent()["sources"]
              (each has "number" and "chunks")
    """
    answer = answer or ""
    valid_numbers = set(_numbers(sources))
    by_number = {s.get("number", i): s for i, s in enumerate(sources, 1)}

    found = sorted({int(n) for n in CITATION_RE.findall(answer)})
    valid = [n for n in found if n in valid_numbers]
    invalid = [n for n in found if n not in valid_numbers]

    weak = []
    for sentence in split_sentences(answer):
        cited = [int(n) for n in CITATION_RE.findall(sentence)]
        cited = [n for n in cited if n in by_number]
        if not cited:
            continue

        claim = _content_words(CITATION_RE.sub(" ", sentence))
        if len(claim) < 4:                      # too short to judge
            continue

        evidence = set()
        for n in cited:
            evidence |= _content_words(_evidence_text(by_number[n]))

        overlap = len(claim & evidence) / len(claim)
        if overlap < min_overlap:
            weak.append({
                "sentence": sentence,
                "citations": cited,
                "overlap": round(overlap, 2),
            })

    return {
        "citations_found": found,
        "valid_citations": valid,
        "invalid_citations": invalid,
        "citation_count": len(found),
        "valid_citation_count": len(valid),
        "invalid_citation_count": len(invalid),
        "all_citations_valid": not invalid,
        "has_citations": bool(found),
        "weakly_supported": weak,
        "grounded": bool(found) and not invalid and not weak,
    }


def remove_invalid_citations(answer, sources):
    """Delete [n] markers that do not match a real source."""
    valid = set(_numbers(sources))
    return re.sub(
        r"\s?\[(\d+)\]",
        lambda m: m.group(0) if int(m.group(1)) in valid else "",
        answer or "",
    )


def grounding_label(audit):
    """Short text for the UI badge."""
    if not audit["has_citations"]:
        return "No citations in answer"
    if audit["invalid_citations"]:
        return "Invalid citation numbers removed"
    if audit["weakly_supported"]:
        return f"{len(audit['weakly_supported'])} sentence(s) weakly supported"
    return "All citations valid and supported"