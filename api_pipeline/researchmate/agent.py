"""Domain-scoped research agent with local RAG search and optional API fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import time
from typing import Any, Callable

from .domains import get_domain_collections
from .tools import search_academic_apis_tool, search_local_domain_index
from .vector_store import DEFAULT_PERSIST_DIRECTORY

_CONVERSATIONAL_STYLE = (
    "Respond directly in natural, short paragraphs. In a follow-up, continue from what was already "
    "discussed, answer the new question first, and avoid repeating a broad overview. Use a table "
    "only if the user explicitly asks for one."
)

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_LOCAL_SIMILARITY_THRESHOLD = 0.70

LOCAL_SEARCH_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_local_domain_index",
        "description": (
            "Search the local RAG chunk index for the currently selected research domain. "
            "ALWAYS call this tool first before answering or calling any other tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user research question or focused search query.",
                },
                "n_results": {
                    "type": "integer",
                    "description": "Number of top matching chunks to retrieve (1-10).",
                    "default": 6,
                },
            },
            "required": ["query"],
        },
    },
}

API_SEARCH_TOOL_SPEC: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_academic_apis",
        "description": (
            "Search external academic APIs (PubMed, arXiv, Crossref, Europe PMC, OpenAlex) "
            "and save new papers into the selected domain database. Call this ONLY if the "
            "chunks returned by search_local_domain_index do not sufficiently answer the question."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The user's research question to search across academic APIs.",
                }
            },
            "required": ["query"],
        },
    },
}


@dataclass
class AgentResult:
    """Structured outcome from one ResearchMate agent run."""

    answer: str
    domain: str
    local_search_called: bool = False
    api_search_called: bool = False
    top_local_similarity: float = 0.0
    similarity_threshold: float = DEFAULT_LOCAL_SIMILARITY_THRESHOLD
    local_chunks: list[dict[str, Any]] = field(default_factory=list)
    api_papers: list[dict[str, Any]] = field(default_factory=list)
    db_update: dict[str, Any] | None = None
    sources: list[dict[str, str]] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


def _collect_sources(
    local_chunks: list[dict[str, Any]],
    api_papers: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Deduplicate paper titles and URLs from local chunks and API results."""
    seen: set[str] = set()
    sources: list[dict[str, str]] = []

    def add_source(item: dict[str, Any], origin: str) -> None:
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        doi = str(item.get("doi") or "").strip()
        if not title and not url:
            return
        dedupe_key = (doi or title or url).casefold()
        if dedupe_key in seen:
            return
        seen.add(dedupe_key)
        sources.append(
            {
                "title": title or "(untitled)",
                "url": url,
                "doi": doi,
                "year": str(item.get("year") or ""),
                "source": str(item.get("source") or ""),
                "origin": origin,
            }
        )

    if api_papers:
        for paper in api_papers:
            add_source(paper, "Academic API search")
    for chunk in local_chunks:
        add_source(chunk, "Local domain index")
    return sources


def _build_system_prompt(
    domain: str,
    allow_api_search: bool,
    similarity_threshold: float = DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
) -> str:
    base = (
        f"You are ResearchMate, an academic research assistant scoped strictly to the '{domain}' domain.\n"
        "Follow these rules strictly:\n"
        "1. ALWAYS call `search_local_domain_index` first for the user's question before answering.\n"
    )
    if allow_api_search:
        base += (
            f"2. Check `top_similarity` in the `search_local_domain_index` result against the threshold {similarity_threshold:.2f}:\n"
            f"   - If `top_similarity >= {similarity_threshold:.2f}`, the local database is sufficient: write a short, "
            "accurate answer using ONLY those local chunks and DO NOT call `search_academic_apis`.\n"
            f"   - If `top_similarity < {similarity_threshold:.2f}` (or no chunks are returned), the local database is "
            "insufficient: you MUST call `search_academic_apis` with the user's question, then write your final "
            "answer from the papers returned.\n"
        )
    else:
        base += (
            "2. Answer using ONLY the chunks returned by `search_local_domain_index`. "
            "If the local chunks do not cover the question, state clearly that the local domain database "
            "does not have enough information.\n"
        )
    base += (
        "3. Never invent papers, authors, findings, DOIs, or URLs.\n"
        "4. Keep the answer concise and grounded. Cite sources inline as [1], [2], etc., and include "
        "each cited paper's title and URL."
    )
    return base


def _parse_arguments(raw_args: str | dict[str, Any] | None) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return raw_args
    if not raw_args:
        return {}
    try:
        parsed = json.loads(raw_args)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _compact_chunks_for_llm(
    payload: dict[str, Any],
    similarity_threshold: float = DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    chunks = payload.get("chunks", [])
    top_sim = payload["top_similarity"]
    meets_threshold = top_sim >= similarity_threshold
    return {
        "domain": payload["domain"],
        "total_papers_in_domain": payload["total_papers_in_domain"],
        "top_similarity": top_sim,
        "similarity_threshold": similarity_threshold,
        "meets_similarity_threshold": meets_threshold,
        "recommended_action": (
            "answer_from_local_chunks"
            if meets_threshold
            else "call_search_academic_apis"
        ),
        "chunks": [
            {
                "title": chunk.get("title") or "",
                "year": chunk.get("year") or "",
                "url": chunk.get("url") or "",
                "similarity_score": chunk.get("similarity_score", 0.0),
                "chunk_text": (chunk.get("chunk_text") or "")[:600],
            }
            for chunk in chunks
        ],
    }


def _compact_api_for_llm(payload: dict[str, Any]) -> dict[str, Any]:
    return {
        "domain": payload["domain"],
        "papers": [
            {
                "title": paper.get("title") or "",
                "authors": (paper.get("authors") or [])[:5],
                "year": paper.get("year") or "",
                "doi": paper.get("doi") or "",
                "url": paper.get("url") or "",
                "abstract": (paper.get("abstract") or "")[:1000],
            }
            for paper in payload.get("papers", [])[:6]
        ],
        "database_update": {
            "added_count": payload["database_update"]["added_count"],
            "skipped_count": payload["database_update"]["skipped_count"],
        },
    }


def _create_completion_with_retry(llm_client: Any, create_kwargs: dict[str, Any]) -> Any:
    """Call chat completions with brief backoff on transient 429 rate limits."""
    delays = (5, 10)
    for attempt in range(len(delays) + 1):
        try:
            return llm_client.chat.completions.create(**create_kwargs)
        except Exception as exc:
            status_code = getattr(exc, "status_code", None)
            is_rate_limit = status_code == 429 or "rate_limit" in str(exc).casefold()
            if is_rate_limit and attempt < len(delays):
                time.sleep(delays[attempt])
                continue
            raise


def _history_messages(
    history: list[dict[str, Any]] | None, *, include_sources: bool
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = []
    for item in history or []:
        role = item.get("role")
        content = item.get("content")
        if role not in {"user", "assistant"} or not content:
            continue
        formatted = str(content)
        sources = (item.get("sources") or []) if include_sources else []
        if role == "assistant" and sources:
            source_lines = "\n".join(
                f"- {src.get('title') or '(untitled)'} ({src.get('url') or 'URL not available'})"
                for src in sources[:6]
            )
            formatted += f"\n\nCited sources from this turn:\n{source_lines}"
        messages.append({"role": role, "content": formatted})
    return messages


def run_research_agent(
    question: str,
    domain: str,
    history: list[dict[str, Any]] | None = None,
    allow_api_search: bool = True,
    n_local_chunks: int = 6,
    max_api_results: int = 3,
    similarity_threshold: float = DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
    persist_directory: str | Path = DEFAULT_PERSIST_DIRECTORY,
    embedding_function: Callable[..., Any] | None = None,
    llm_client: Any | None = None,
    model: str | None = None,
    api_searcher: Callable[..., list[dict[str, Any]]] | None = None,
    domains_path: str | Path | None = None,
    conversational: bool = False,
) -> AgentResult:
    """Run the tool-calling ResearchMate agent for one domain-routed question."""
    collections = get_domain_collections(domains_path)
    if domain not in collections:
        raise ValueError(
            f"Unknown domain '{domain}'. Available: {', '.join(collections)}"
        )
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")
    if not 0.0 <= similarity_threshold <= 1.0:
        raise ValueError("similarity_threshold must be between 0.0 and 1.0.")

    if llm_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set it in api_pipeline/.env to run the agent."
            )
        from groq import Groq

        llm_client = Groq(api_key=api_key)

    resolved_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    system_prompt = _build_system_prompt(domain, allow_api_search, similarity_threshold)
    if conversational:
        system_prompt += (
            "\n" + _CONVERSATIONAL_STYLE
            + " For follow-up searches, resolve references against the earlier discussion and search "
            "for the specific new point using a standalone query. When asked to choose the strongest "
            "example, qualify the scope of the comparison based on the evidence. Only cite evidence "
            "available for the current answer."
        )
    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_history_messages(history, include_sources=conversational))
    messages.append({"role": "user", "content": question})

    result = AgentResult(
        answer="",
        domain=domain,
        similarity_threshold=similarity_threshold,
    )
    max_steps = 5

    def _apply_local_payload(payload: dict[str, Any], search_query: str, top_k: int) -> None:
        result.local_search_called = True
        result.local_chunks = payload["chunks"]
        result.top_local_similarity = payload["top_similarity"]
        status_note = (
            "meets threshold"
            if result.top_local_similarity >= similarity_threshold
            else "below threshold -> API required"
        )
        result.tool_trace.append(
            {
                "tool": "search_local_domain_index",
                "arguments": {"query": search_query, "n_results": top_k},
                "summary": (
                    f"Retrieved {len(payload['chunks'])} chunk(s) from {domain} "
                    f"({payload['total_chunks_in_index']} indexed); "
                    f"top similarity={result.top_local_similarity:.3f} "
                    f"(threshold {similarity_threshold:.2f}: {status_note})."
                ),
            }
        )

    def _apply_api_payload(payload: dict[str, Any], api_query: str) -> None:
        result.api_search_called = True
        result.api_papers = payload["papers"]
        result.db_update = payload["database_update"]
        update = payload["database_update"]
        result.tool_trace.append(
            {
                "tool": "search_academic_apis",
                "arguments": {"query": api_query},
                "summary": (
                    f"Fetched {len(payload['papers'])} paper(s); "
                    f"added {update['added_count']} new paper(s) "
                    f"({update['chunks_added']} chunks) and skipped "
                    f"{update['skipped_count']} existing paper(s)."
                ),
            }
        )

    for step in range(max_steps):
        needs_api = (
            result.local_search_called
            and allow_api_search
            and not result.api_search_called
            and result.top_local_similarity < similarity_threshold
        )

        if not result.local_search_called:
            tools_for_step = [LOCAL_SEARCH_TOOL_SPEC]
        elif needs_api and step < max_steps - 1:
            tools_for_step = [API_SEARCH_TOOL_SPEC]
        else:
            tools_for_step = None

        create_kwargs: dict[str, Any] = {
            "model": resolved_model,
            "messages": messages,
            "temperature": 0.2,
            "max_completion_tokens": 1200,
        }
        if tools_for_step is not None:
            create_kwargs["tools"] = tools_for_step
            create_kwargs["tool_choice"] = "required"

        completion = _create_completion_with_retry(llm_client, create_kwargs)
        assistant_msg = completion.choices[0].message
        tool_calls = list(getattr(assistant_msg, "tool_calls", None) or [])

        # Guarantee Task 4 rule: local search runs first even if the model skipped tool calling.
        if not result.local_search_called and not tool_calls:
            local_payload = search_local_domain_index(
                query=question,
                domain=domain,
                n_results=n_local_chunks,
                persist_directory=persist_directory,
                embedding_function=embedding_function,
                domains_path=domains_path,
            )
            _apply_local_payload(local_payload, question, n_local_chunks)
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Local domain search results for the user's question:\n"
                        + json.dumps(
                            _compact_chunks_for_llm(local_payload, similarity_threshold),
                            ensure_ascii=False,
                        )
                    ),
                }
            )
            continue

        # Enforce threshold rule: if similarity < threshold and model omitted tool call, run API search.
        if needs_api and not tool_calls:
            api_payload = search_academic_apis_tool(
                query=question,
                domain=domain,
                max_results=max_api_results,
                persist_directory=persist_directory,
                embedding_function=embedding_function,
                searcher=api_searcher,
                domains_path=domains_path,
            )
            _apply_api_payload(api_payload, question)
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Academic API search results (local similarity was below threshold):\n"
                        + json.dumps(_compact_api_for_llm(api_payload), ensure_ascii=False)
                    ),
                }
            )
            continue

        if not tool_calls:
            result.answer = (assistant_msg.content or "").strip() or "No answer text was returned."
            break

        assistant_entry: dict[str, Any] = {
            "role": "assistant",
            "content": assistant_msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments or "{}",
                    },
                }
                for tc in tool_calls
            ],
        }
        messages.append(assistant_entry)

        for tc in tool_calls:
            fn_name = tc.function.name
            args = _parse_arguments(tc.function.arguments)

            if fn_name == "search_local_domain_index":
                search_query = str(args.get("query") or question).strip() or question
                top_k = max(1, min(10, int(args.get("n_results") or n_local_chunks)))
                payload = search_local_domain_index(
                    query=search_query,
                    domain=domain,
                    n_results=top_k,
                    persist_directory=persist_directory,
                    embedding_function=embedding_function,
                    domains_path=domains_path,
                )
                _apply_local_payload(payload, search_query, top_k)
                tool_output = json.dumps(
                    _compact_chunks_for_llm(payload, similarity_threshold),
                    ensure_ascii=False,
                )
            elif (
                fn_name == "search_academic_apis"
                and allow_api_search
                and result.top_local_similarity < similarity_threshold
            ):
                api_query = str(args.get("query") or question).strip() or question
                payload = search_academic_apis_tool(
                    query=api_query,
                    domain=domain,
                    max_results=max_api_results,
                    persist_directory=persist_directory,
                    embedding_function=embedding_function,
                    searcher=api_searcher,
                    domains_path=domains_path,
                )
                _apply_api_payload(payload, api_query)
                tool_output = json.dumps(_compact_api_for_llm(payload), ensure_ascii=False)
            else:
                tool_output = json.dumps(
                    {
                        "error": (
                            f"Tool '{fn_name}' is not allowed because top_similarity "
                            f"({result.top_local_similarity:.3f}) already meets threshold "
                            f"{similarity_threshold:.2f}."
                            if fn_name == "search_academic_apis"
                            and result.top_local_similarity >= similarity_threshold
                            else f"Tool '{fn_name}' is not available in the current mode."
                        )
                    }
                )

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": tool_output,
                }
            )
    else:
        final_completion = _create_completion_with_retry(llm_client, {
            "model": resolved_model,
            "messages": messages,
            "temperature": 0.2,
            "max_completion_tokens": 1200,
        })
        result.answer = (
            (final_completion.choices[0].message.content or "").strip()
            or "No answer text was returned."
        )

    result.sources = _collect_sources(result.local_chunks, result.api_papers)
    return result


def run_generic_agent(
    question: str,
    history: list[dict[str, Any]] | None = None,
    llm_client: Any | None = None,
    model: str | None = None,
    conversational: bool = False,
) -> AgentResult:
    """Answer generic, meta, or follow-up prompts without forcing a domain DB search."""
    if not question or not question.strip():
        raise ValueError("Question must not be empty.")

    if llm_client is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not configured. Set it in api_pipeline/.env to run the agent."
            )
        from groq import Groq

        llm_client = Groq(api_key=api_key)

    resolved_model = model or os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL)
    system_prompt = (
        "You are ResearchMate, an AI academic research assistant.\n"
        "The user asked a general, conversational, or follow-up question that does not require "
        "searching a domain paper database.\n"
        "Rules:\n"
        "1. If the user asks for a summary, comparison, simplification, or details about earlier messages "
        "or papers in the conversation, answer accurately using ONLY the conversation history and cited "
        "sources already provided. Never fabricate paper titles, authors, findings, DOIs, URLs, or numbers.\n"
        "2. If the requested detail is not present in the conversation history, say so clearly and offer "
        "to search a domain database (Biomedical AI, NLP/LLM, Cybersecurity).\n"
        "3. If there is no prior conversation yet and the user asks for a summary without providing text "
        "or a topic, briefly explain that there is no conversation to summarize yet and invite them to "
        "ask a research question.\n"
        "4. For greetings, acknowledgments, or questions about what ResearchMate can do, respond clearly and concisely."
    )

    if conversational:
        system_prompt += "\n" + _CONVERSATIONAL_STYLE

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    messages.extend(_history_messages(history, include_sources=True))

    messages.append({"role": "user", "content": question})

    completion = _create_completion_with_retry(
        llm_client,
        {
            "model": resolved_model,
            "messages": messages,
            "temperature": 0.2,
            "max_completion_tokens": 900,
        },
    )
    answer = (completion.choices[0].message.content or "").strip() or "No answer text was returned."
    return AgentResult(
        answer=answer,
        domain="General",
        local_search_called=False,
        api_search_called=False,
        tool_trace=[
            {
                "tool": "general_conversation",
                "arguments": {"question": question},
                "summary": "Answered generic/follow-up prompt directly without a domain database search.",
            }
        ],
    )
