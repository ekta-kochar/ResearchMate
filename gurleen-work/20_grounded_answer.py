"""
ResearchMate - grounded answer generation (LLM-agnostic).

Every answer now has TWO clearly separated parts:

  1. 💡 Answer          - the LLM explains / defines the topic from its own
                          knowledge (e.g. "What is RAG?"). It is labelled as
                          general knowledge and is NEVER cited as research.
  2. 📄 What the papers say - written ONLY from verified evidence chunks
                          (similarity >= threshold), cited with [1], [2] ...,
                          audited by citation_audit.py, with a safe
                          extractive fallback.

If no chunk reaches the threshold, part 1 is still produced, but no paper is
cited and the user is told that clearly (so nothing is faked).

`llm_call` is any function  llm_call(system_prompt, user_prompt) -> str,
so the same code works with Groq, Gemini or OpenAI.
"""

import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from citation_audit import (                                    # noqa: E402
    audit_answer, grounding_label, remove_invalid_citations,
)

# ------------------------------------------------------------
# prompts
# ------------------------------------------------------------

EXPLAIN_SYSTEM_PROMPT = """You are ResearchMate, an expert AI research assistant.

Answer the user's question directly from your own knowledge.

Rules:
1. Start with a clear definition or direct answer, then explain how/why
   it works. Use simple language and, if useful, a short example.
2. Keep it about 120-200 words. Use short bullet points only if they help.
3. Do NOT cite papers and do NOT use [1], [2] style markers - this part is
   general knowledge, not paper evidence.
4. Never invent paper titles, authors, years, DOIs, URLs, statistics or
   experimental results. If you are unsure about something, say so.
5. The conversation summary is only to understand follow-up questions."""

GROUNDED_SYSTEM_PROMPT = """You are ResearchMate, a research assistant.

You answer ONLY from the numbered research evidence you are given.

Rules:
1. Every factual sentence must end with a citation like [1] or [2][3].
   Always use one bracket per number: write [1][2], never [1, 2] or [1-2].
2. Use only the source numbers that appear in the evidence. Never invent
   a source, author, year, DOI, URL, number or result.
3. If the evidence does not answer part of the question, say so plainly
   instead of filling the gap from general knowledge.
4. State what the papers actually report (findings, methods, claims).
   Keep it short and direct (about 100-180 words); use bullet points
   when comparing several papers.
5. The evidence snippets may be fragments of abstracts - summarise only
   what they really state.
6. The conversation summary is for understanding follow-up questions
   only. It is NOT evidence and must never be cited.
7. Do not print a reference list; the application adds it."""


# ------------------------------------------------------------
# prompt building
# ------------------------------------------------------------

def build_evidence_block(sources):
    blocks = []
    for src in sources:
        evidence = "\n".join(
            f"  - ({c['semantic_score']:.2f}) {c['evidence']}"
            for c in src["chunks"]
        )
        blocks.append(
            f"[{src['number']}] {src['title']}\n"
            f"    {src['citation']}\n"
            f"    Evidence:\n{evidence}"
        )
    return "\n\n".join(blocks)


def build_user_prompt(question, sources, memory_summary=""):
    memory = (memory_summary or "").strip() or "No previous conversation."
    return (
        f"QUESTION:\n{question}\n\n"
        f"CONVERSATION SUMMARY (context only, not evidence):\n{memory}\n\n"
        f"NUMBERED EVIDENCE:\n{build_evidence_block(sources)}\n\n"
        "Answer the question using only the evidence above, citing "
        "[n] after every claim."
    )


def build_explain_prompt(question, memory_summary=""):
    memory = (memory_summary or "").strip() or "No previous conversation."
    return (
        f"QUESTION:\n{question}\n\n"
        f"CONVERSATION SUMMARY (context only):\n{memory}\n\n"
        "Answer the question clearly and directly."
    )


# ------------------------------------------------------------
# citation normaliser (models write citations in many styles)
# ------------------------------------------------------------

def normalize_citations(text):
    """[1, 2] / [1,2] / [1-3] / [Source 1] / (Source 1) / 【1】  ->  [1][2]..."""
    text = text or ""
    text = text.replace("【", "[").replace("】", "]")

    def expand(match):
        body = match.group(1)
        numbers = []
        for part in re.split(r"\s*[,;]\s*", body):
            span = re.fullmatch(r"(\d+)\s*[-–]\s*(\d+)", part.strip())
            if span and 0 < int(span.group(2)) - int(span.group(1)) < 10:
                numbers += list(range(int(span.group(1)),
                                      int(span.group(2)) + 1))
            elif part.strip().isdigit():
                numbers.append(int(part))
        return "".join(f"[{n}]" for n in numbers) if numbers else match.group(0)

    text = re.sub(r"\[(?:Sources?|Refs?|References?)\s*([\d,;\s\-–]+)\]",
                  r"[\1]", text, flags=re.I)
    text = re.sub(r"\((?:Sources?)\s*(\d+)\)", r"[\1]", text, flags=re.I)
    text = re.sub(r"\[(\d+(?:\s*[,;\-–]\s*\d+)+)\]", expand, text)
    return text


def _short_error(error):
    text = " ".join(str(error).split())
    return (text[:260] + "…") if len(text) > 260 else text


def _words(text):
    return {w for w in re.findall(r"[a-z0-9]{4,}", (text or "").lower())}


# ------------------------------------------------------------
# part 1: general explanation (no citations)
# ------------------------------------------------------------

def generate_explanation(question, llm_call, memory_summary=""):
    """LLM definition/explanation. Any [n] marker is stripped, because this
    part must never look like it is citing a paper."""
    text = llm_call(
        EXPLAIN_SYSTEM_PROMPT, build_explain_prompt(question, memory_summary)
    )
    text = normalize_citations(text)
    text = re.sub(r"\s?\[\d+\]", "", text or "").strip()
    if not text:
        raise ValueError("the LLM returned an empty response "
                         "(blocked or no text)")
    return text


# ------------------------------------------------------------
# part 2 fallback that cannot hallucinate
# ------------------------------------------------------------

def extractive_answer(sources, question="", max_points=3, reason=""):
    """Safe fallback: complete sentences from the evidence that best match
    the question, each with its citation. Nothing is generated."""
    q_words = _words(question)
    points = []
    for src in sources[:max_points]:
        text = " ".join(c["evidence"] for c in src["chunks"])
        sentences = [x.strip() for x in re.split(r"(?<=[.!?])\s+", text)
                     if len(x.strip()) > 40]
        if not sentences:
            sentences = [text.strip()]
        ranked = sorted(
            range(len(sentences)),
            key=lambda i: -len(q_words & _words(sentences[i])),
        )[:2]
        snippet = " ".join(sentences[i] for i in sorted(ranked)).strip()
        points.append(f"- **{src['title']}**: {snippet} [{src['number']}]")
    head = "Here is what the retrieved papers report"
    if reason:
        head += f" ({reason})"
    return head + ":\n\n" + "\n".join(points)


def references_markdown(sources, cited_numbers=None):
    lines = []
    for src in sources:
        if cited_numbers and src["number"] not in cited_numbers:
            continue
        lines.append(f"[{src['number']}] {src['citation']}")
    return lines


# ------------------------------------------------------------
# messages when nothing is verified
# ------------------------------------------------------------

def no_evidence_answer(result):
    """Text used when there is no verified evidence AND no explanation."""
    status = result.get("status")
    if status == "domain_required":
        return result["message"]

    lines = [
        "I could not find evidence for this question in the "
        f"**{result.get('domain_name') or 'selected'}** papers that "
        f"meets the similarity threshold ({result['threshold']:.2f}), so I "
        "will not guess an answer."
    ]
    if result.get("api_tool_called"):
        lines.append(
            f"I also searched the academic APIs "
            f"({result['api_papers_found']} papers found, "
            f"{result['new_papers_added']} new ones saved), but none were "
            "close enough."
        )
    lines.append(
        "You can rephrase the question, lower the threshold in the "
        "sidebar, or choose a different domain."
    )
    return "\n\n".join(lines)


def no_papers_notice(result):
    """Shown UNDER the general explanation when no paper was verified."""
    text = (
        f"No paper reached the similarity threshold "
        f"({result['threshold']:.2f}) in the "
        f"**{result.get('domain_name') or 'selected'}** database, so I am "
        "**not citing any research paper** for this answer. The explanation "
        "above is the language model's general knowledge and has not been "
        "verified against your papers."
    )
    if result.get("api_tool_called"):
        text += (
            f" I also searched the academic APIs "
            f"({result['api_papers_found']} papers found, "
            f"{result['new_papers_added']} new ones saved), but none were "
            "close enough to verify."
        )
    text += (
        " Try rephrasing, lowering the threshold in the sidebar, or "
        "choosing a different domain."
    )
    return text


# ------------------------------------------------------------
# main entry
# ------------------------------------------------------------

# statuses where there is nothing sensible to answer (user must act first)
_BLOCKING = {"domain_required", "empty", "no_index"}


def generate_answer(result, question, llm_call, memory_summary="",
                    include_explanation=True):
    """
    Returns:
        {answer, explanation, grounded_answer, audit, grounding,
         fallback_used, retried, references, llm_called, answer_type}

    answer_type:
        "explanation+papers"  LLM explanation + cited paper evidence
        "explanation_only"    LLM explanation, no paper cleared the threshold
        "papers_only"         cited evidence only (explanation turned off)
        "none"                nothing could be answered
    """
    sources = result.get("sources") or []
    has_evidence = bool(result.get("success") and sources)
    status = result.get("status")

    # ---- the user has to act first (pick a domain, build an index) ----
    if status in _BLOCKING:
        return {
            "answer": no_evidence_answer(result), "explanation": "",
            "grounded_answer": "", "audit": None,
            "grounding": "No answer generated", "fallback_used": False,
            "retried": False, "references": [], "llm_called": False,
            "answer_type": "none",
        }

    # ---- part 1: general LLM explanation (always, if switched on) ----
    explanation = ""
    explain_error = ""
    llm_called = False
    if include_explanation:
        try:
            llm_called = True
            explanation = generate_explanation(
                question, llm_call, memory_summary
            )
        except Exception as error:
            explain_error = _short_error(error)
            explanation = ""

    error_note = ""
    if explain_error:
        error_note = (
            "\n\n> ⚠️ **The LLM explanation could not be generated:** "
            f"{explain_error}\n> Check the model name, API key and quota "
            "in `.env`."
        )

    # ---- no verified paper: explanation + honest notice ----
    if not has_evidence:
        if not explanation:
            return {
                "answer": no_evidence_answer(result) + error_note,
                "explanation": "",
                "grounded_answer": "", "audit": None,
                "grounding": "No verified evidence - no answer generated",
                "fallback_used": False, "retried": False, "references": [],
                "llm_called": llm_called, "answer_type": "none",
            }
        answer = (
            "### 💡 Answer\n\n" + explanation +
            "\n\n### 📄 What the research papers say\n\n" +
            no_papers_notice(result)
        )
        return {
            "answer": answer, "explanation": explanation,
            "grounded_answer": "", "audit": None,
            "grounding": "General knowledge only - no verified papers cited",
            "fallback_used": False, "retried": False, "references": [],
            "llm_called": True, "answer_type": "explanation_only",
        }

    # ---- part 2: strictly grounded, cited answer from verified papers ----
    prompt = build_user_prompt(question, sources, memory_summary)
    retried = fallback = False
    fallback_reason = ""

    try:
        llm_called = True
        grounded = llm_call(GROUNDED_SYSTEM_PROMPT, prompt)
        grounded = remove_invalid_citations(
            normalize_citations(grounded), sources
        )
        audit = audit_answer(grounded, sources)

        if not audit["has_citations"]:                 # one corrective retry
            retried = True
            grounded = llm_call(
                GROUNDED_SYSTEM_PROMPT,
                prompt + "\n\nYour previous answer had no [n] citations. "
                "Rewrite it and cite the evidence after every claim.",
            )
            grounded = remove_invalid_citations(
                normalize_citations(grounded), sources
            )
            audit = audit_answer(grounded, sources)

        if not audit["has_citations"]:
            raise ValueError("the LLM answered but did not cite the evidence")

    except Exception as error:
        fallback = True
        fallback_reason = _short_error(error)
        grounded = extractive_answer(
            sources, question,
            reason="the LLM could not write a cited summary",
        ) + (f"\n\n> ⚠️ **LLM problem:** {fallback_reason}"
             if not explain_error and "cite" not in fallback_reason else "")
        audit = audit_answer(grounded, sources)

    if explanation:
        answer = (
            "### 💡 Answer\n\n" + explanation +
            "\n\n### 📄 What the research papers say\n\n" + grounded
        )
        answer_type = "explanation+papers"
    else:
        answer = ("### 📄 What the research papers say\n\n" + grounded
                  + error_note)
        answer_type = "papers_only"

    return {
        "answer": answer,
        "explanation": explanation,
        "grounded_answer": grounded,
        "audit": audit,
        "grounding": grounding_label(audit),
        "fallback_used": fallback,
        "retried": retried,
        "references": references_markdown(sources),
        "llm_called": llm_called,
        "answer_type": answer_type,
    }