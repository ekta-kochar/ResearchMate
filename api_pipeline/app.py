"""ResearchMate: domain-routed RAG agent with local search, API fallback, and saved chats."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from researchmate import (
    DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
    ChatStore,
    ChromaChunkIndex,
    ChromaPaperStore,
    find_similar_domains,
    get_domain_chunk_collections,
    get_domain_collections,
    is_generic_query,
    register_domain,
    route_query_domain,
    run_generic_agent,
    run_research_agent,
    suggest_domain_keywords,
)

load_dotenv(Path(__file__).with_name(".env"))
conversational = globals().get("CONVERSATIONAL", False)
app_title = "ResearchMate Chat" if conversational else "ResearchMate"


def _open_chat_store() -> ChatStore:
    if conversational:
        return ChatStore(Path(__file__).with_name("chat_history_conversational.db"))
    return ChatStore()

st.set_page_config(
    page_title=app_title,
    page_icon=":material/menu_book:",
    layout="centered" if conversational else "wide",
)
st.title(app_title)
if not conversational:
    st.caption(
        "Questions are routed to a domain database, searched via local RAG chunks first, "
        "and expanded with academic APIs when local similarity is below the threshold."
    )


def _read_domain_stats() -> dict[str, dict[str, int]]:
    stats: dict[str, dict[str, int]] = {}
    chunk_collections = get_domain_chunk_collections()
    for domain, paper_collection in get_domain_collections().items():
        chunk_collection = chunk_collections[domain]
        with ChromaPaperStore(collection_name=paper_collection) as paper_store, ChromaChunkIndex(
            collection_name=chunk_collection
        ) as chunk_index:
            stats[domain] = {
                "papers": paper_store.count(),
                "chunks": chunk_index.count(),
            }
    return stats


def _chunks_table(chunks: list[dict[str, Any]]) -> pd.DataFrame:
    score_columns = {
        "bm25_score": "BM25",
        "tfidf_score": "TF-IDF",
        "recency_score": "Recency",
        "final_score": "Hybrid score",
    }
    return pd.DataFrame(
        [
            {
                "Similarity": round(float(chunk.get("similarity_score", 0.0)), 3),
                **{
                    label: round(float(chunk[key]), 3)
                    for key, label in score_columns.items()
                    if key in chunk
                },
                "Title": chunk.get("title") or "(untitled)",
                "Year": chunk.get("year") or "",
                "Source": chunk.get("source") or "",
                "Chunk": f"{int(chunk.get('chunk_index', 0)) + 1}/{int(chunk.get('chunk_count', 1))}",
                "Excerpt": (chunk.get("chunk_text") or "")[:220],
                "URL": chunk.get("url") or "",
            }
            for chunk in chunks
        ]
    )


def _render_sources(sources: list[dict[str, str]]) -> None:
    if not sources:
        return
    st.markdown("**Sources**")
    for index, src in enumerate(sources, start=1):
        title = src.get("title") or "(untitled)"
        url = src.get("url") or ""
        year = src.get("year")
        origin = src.get("origin") or ""
        meta = " · ".join(part for part in (year, origin) if part)
        suffix = f" ({meta})" if meta else ""
        if url:
            st.markdown(f"{index}. [{title}]({url}){suffix}")
        else:
            st.markdown(f"{index}. {title} — URL not available{suffix}")


def _render_agent_details(message: dict[str, Any]) -> None:
    domain = message.get("domain")
    api_called = message.get("api_search_called")
    trace = message.get("tool_trace") or []
    sources = message.get("sources") or []
    chunks = message.get("local_chunks") or []
    db_update = message.get("db_update")

    if conversational:
        if sources:
            with st.expander("Sources"):
                _render_sources(sources)
        return

    if trace:
        with st.expander("Agent tool trace", expanded=False):
            for step in trace:
                st.markdown(f"- `{step['tool']}`: {step['summary']}")

    if domain == "General":
        st.caption("Mode: General conversation (no domain database search needed)")
    elif domain is not None and api_called is not None:
        top_sim = message.get("top_local_similarity")
        threshold = message.get("similarity_threshold", DEFAULT_LOCAL_SIMILARITY_THRESHOLD)
        sim_note = (
            f"Top local similarity: {float(top_sim):.3f} (threshold {float(threshold):.2f})"
            if top_sim is not None
            else ""
        )
        api_badge = (
            f"Yes (similarity < {float(threshold):.2f})"
            if api_called
            else f"No (local similarity >= {float(threshold):.2f})"
        )
        parts = [f"Domain: {domain}"]
        if sim_note:
            parts.append(sim_note)
        parts.append(f"API tool called: {api_badge}")
        st.caption(" | ".join(parts))

    if db_update:
        st.caption(
            f"Domain DB update: +{db_update['added_count']} new paper(s), "
            f"+{db_update['chunks_added']} chunk(s), "
            f"{db_update['skipped_count']} duplicate(s) skipped "
            f"(now {db_update['total_papers_in_domain']} papers / {db_update['total_chunks_in_domain']} chunks)."
        )

    _render_sources(sources)

    if chunks:
        with st.expander("Retrieved local chunks", expanded=False):
            st.dataframe(
                _chunks_table(chunks),
                hide_index=True,
                column_config={"URL": st.column_config.LinkColumn("URL")},
            )


def _persist_message(message: dict[str, Any]) -> str:
    with _open_chat_store() as chat_store:
        conv_id = st.session_state.get("active_conversation_id")
        if not conv_id:
            conv_id = chat_store.create_conversation(primary_domain=message.get("domain"))
            st.session_state["active_conversation_id"] = conv_id
        chat_store.append_message(conv_id, message)
        return conv_id


def _clear_pending_question() -> None:
    st.session_state.pop("pending_domain_question", None)
    st.session_state.pop("pending_domain", None)
    st.session_state.pop("pending_domain_routing", None)
    st.session_state.pop("pending_generic_question", None)
    st.session_state.pop("pending_new_domain_confirm", None)


if "active_conversation_id" not in st.session_state:
    with _open_chat_store() as chat_store:
        recent = chat_store.list_conversations(limit=1)
        if recent:
            latest_id = recent[0]["id"]
            st.session_state["active_conversation_id"] = latest_id
            st.session_state["messages"] = chat_store.get_messages(latest_id)
        else:
            st.session_state["active_conversation_id"] = None
            st.session_state["messages"] = []
elif "messages" not in st.session_state:
    active_id = st.session_state.get("active_conversation_id")
    if active_id:
        with _open_chat_store() as chat_store:
            st.session_state["messages"] = chat_store.get_messages(active_id)
    else:
        st.session_state["messages"] = []

with st.sidebar:
    st.subheader("Chat history")
    sidebar_chat_slot = st.container()
    st.divider()
    st.subheader("Domain databases")
    sidebar_stats_slot = st.container()
    st.divider()
    top_k_chunks = st.slider("Local chunks to retrieve", min_value=2, max_value=12, value=6)
    similarity_threshold = st.slider(
        "Local similarity threshold",
        min_value=0.40,
        max_value=0.90,
        value=DEFAULT_LOCAL_SIMILARITY_THRESHOLD,
        step=0.05,
        help="If top local chunk similarity is below this threshold, the agent calls academic APIs.",
    )
    allow_api_fallback = st.toggle(
        "Allow academic API search if needed",
        value=True,
        help="When enabled, the agent searches PubMed, arXiv, Crossref, Europe PMC, and OpenAlex whenever top local similarity is below the threshold.",
    )

try:
    _read_domain_stats()
except Exception as exc:
    st.error(
        f"Could not open the domain paper collections: {exc}",
        icon=":material/error:",
    )
    st.info("Install requirements and confirm api_pipeline/chroma_db is accessible.")
    st.stop()

for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "user" and message.get("domain"):
            st.caption(f"Domain: {message['domain']}")
        elif message["role"] == "assistant":
            _render_agent_details(message)

new_question = st.chat_input(
    "Ask a question or follow up…" if conversational else "Ask an academic research question…",
    submit_mode="disable",
)
if new_question:
    routing = route_query_domain(new_question)
    if routing["domain"]:
        st.session_state["pending_domain_question"] = new_question
        st.session_state["pending_domain"] = routing["domain"]
        st.session_state["pending_domain_routing"] = routing
    elif is_generic_query(new_question, has_history=bool(st.session_state["messages"])):
        st.session_state["pending_generic_question"] = new_question
    else:
        st.session_state["pending_domain_question"] = new_question
        st.session_state["pending_domain"] = None
        st.session_state["pending_domain_routing"] = routing

pending_generic = st.session_state.get("pending_generic_question")
pending_question = st.session_state.get("pending_domain_question")
selected_domain = st.session_state.get("pending_domain")

if pending_generic:
    history = st.session_state["messages"]
    prior_history = [dict(item) for item in history if item.get("role") in {"user", "assistant"}]
    user_record = {"role": "user", "content": pending_generic}
    history.append(user_record)
    _persist_message(user_record)

    with st.chat_message("user"):
        st.markdown(pending_generic)

    with st.chat_message("assistant"):
        if not os.getenv("GROQ_API_KEY"):
            error_msg = (
                "GROQ_API_KEY is not configured. Add it to `api_pipeline/.env` to run the "
                "ResearchMate agent."
            )
            st.error(error_msg)
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": error_msg,
                "domain": "General",
            }
            history.append(assistant_record)
            _persist_message(assistant_record)
        else:
            try:
                with st.spinner("Thinking…"):
                    agent_result = run_generic_agent(
                        question=pending_generic,
                        history=prior_history,
                        conversational=conversational,
                    )
                st.markdown(agent_result.answer)
                assistant_record = {
                    "role": "assistant",
                    "content": agent_result.answer,
                    "domain": "General",
                    "local_search_called": False,
                    "api_search_called": False,
                    "tool_trace": agent_result.tool_trace,
                }
                _render_agent_details(assistant_record)
                history.append(assistant_record)
                _persist_message(assistant_record)
            except Exception as exc:
                error_msg = f"Agent execution failed: {exc}"
                st.error(error_msg)
                assistant_record = {
                    "role": "assistant",
                    "content": error_msg,
                    "domain": "General",
                }
                history.append(assistant_record)
                _persist_message(assistant_record)

    _clear_pending_question()

if pending_question and not selected_domain:
    with st.chat_message("user"):
        st.markdown(pending_question)
    routing = st.session_state.get("pending_domain_routing", {})
    candidates = routing.get("candidates", [])
    if candidates:
        candidate_text = ", ".join(
            f"{item['domain']} ({', '.join(item['matched_keywords'])})"
            for item in candidates
        )
        st.warning(
            f"The question is unclear or spans multiple domains. Possible matches: {candidate_text}."
        )
    else:
        st.warning("Could not confidently match this question to a domain. Pick one to continue.")
    domain_collections = get_domain_collections()
    with st.form("choose_research_domain"):
        manual_domain = st.selectbox("Select domain database", list(domain_collections))
        submitted = st.form_submit_button("Search this domain", width="stretch")
    if submitted:
        st.session_state.pop("pending_new_domain_confirm", None)
        st.session_state["pending_domain"] = manual_domain
        st.rerun()

    confirm_state = st.session_state.get("pending_new_domain_confirm")
    with st.expander(
        "Or create a new domain database",
        icon=":material/add_circle:",
        expanded=bool(confirm_state),
    ):
        with st.form("create_new_domain_form"):
            new_domain_name = st.text_input(
                "New domain name",
                placeholder="e.g., Quantum Computing, Climate and Agriculture",
            )
            new_domain_keywords = st.text_input(
                "Routing keywords (optional, comma-separated)",
                placeholder="Leave blank to auto-generate keywords from the domain and question",
            )
            create_clicked = st.form_submit_button("Check & create domain", width="stretch")

        if create_clicked:
            clean_new_name = " ".join((new_domain_name or "").strip().split())
            if len(clean_new_name) < 2:
                st.error("Enter a domain name (at least 2 characters).")
            else:
                parsed_kw = [k.strip() for k in new_domain_keywords.split(",") if k.strip()]
                similar = find_similar_domains(clean_new_name, keywords=parsed_kw)
                exact_match = next(
                    (item["domain"] for item in similar if item["similarity"] >= 1.0),
                    None,
                )
                if exact_match:
                    st.error(
                        f"Domain **{exact_match}** already exists. Select it in the dropdown above."
                    )
                elif similar:
                    st.session_state["pending_new_domain_confirm"] = {
                        "name": clean_new_name,
                        "keywords": parsed_kw,
                        "similar": similar,
                    }
                    st.rerun()
                else:
                    final_kw = parsed_kw or suggest_domain_keywords(
                        clean_new_name, question=pending_question
                    )
                    created = register_domain(clean_new_name, keywords=final_kw)
                    st.session_state.pop("pending_new_domain_confirm", None)
                    st.session_state["pending_domain"] = created["domain"]
                    st.rerun()

        if confirm_state:
            similar_lines = "\n".join(
                f"- **{item['domain']}** ({item['reason']})"
                for item in confirm_state["similar"]
            )
            st.warning(
                f"**{confirm_state['name']}** resembles existing domain(s):\n"
                f"{similar_lines}\n\n"
                "Creating a separate database will split related papers across collections.",
                title="Are you sure?",
                icon=":material/warning:",
            )
            top_existing = confirm_state["similar"][0]["domain"]
            with st.container(horizontal=True):
                if st.button(
                    f"Yes, create '{confirm_state['name']}'",
                    type="primary",
                    icon=":material/check:",
                    key="confirm_create_new_domain",
                ):
                    final_kw = confirm_state["keywords"] or suggest_domain_keywords(
                        confirm_state["name"], question=pending_question
                    )
                    created = register_domain(confirm_state["name"], keywords=final_kw)
                    st.session_state.pop("pending_new_domain_confirm", None)
                    st.session_state["pending_domain"] = created["domain"]
                    st.rerun()
                if st.button(
                    f"Use '{top_existing}' instead",
                    icon=":material/arrow_forward:",
                    key="use_similar_existing_domain",
                ):
                    st.session_state.pop("pending_new_domain_confirm", None)
                    st.session_state["pending_domain"] = top_existing
                    st.rerun()
                if st.button(
                    "Cancel",
                    icon=":material/close:",
                    key="cancel_create_new_domain",
                ):
                    st.session_state.pop("pending_new_domain_confirm", None)
                    st.rerun()

if pending_question and selected_domain:
    history = st.session_state["messages"]
    prior_history = [
        dict(item)
        for item in history
        if item.get("role") in {"user", "assistant"}
    ]
    user_record = {"role": "user", "content": pending_question, "domain": selected_domain}
    history.append(user_record)
    _persist_message(user_record)

    with st.chat_message("user"):
        st.markdown(pending_question)
        st.caption(f"Domain: {selected_domain}")

    with st.chat_message("assistant"):
        if not os.getenv("GROQ_API_KEY"):
            error_msg = (
                "GROQ_API_KEY is not configured. Add it to `api_pipeline/.env` to run the "
                "tool-calling ResearchMate agent."
            )
            st.error(error_msg)
            assistant_record: dict[str, Any] = {
                "role": "assistant",
                "content": error_msg,
                "domain": selected_domain,
            }
            history.append(assistant_record)
            _persist_message(assistant_record)
        else:
            try:
                with st.status(
                    "Looking up sources…" if conversational else ":shimmer[Running ResearchMate agent]",
                    type="compact",
                ) as status:
                    agent_result = run_research_agent(
                        question=pending_question,
                        domain=selected_domain,
                        history=prior_history,
                        conversational=conversational,
                        allow_api_search=allow_api_fallback,
                        n_local_chunks=top_k_chunks,
                        similarity_threshold=similarity_threshold,
                    )
                    if not conversational:
                        for step in agent_result.tool_trace:
                            with st.status(step["tool"], type="step", state="complete"):
                                st.write(step["summary"])
                    status.update(
                        label=(
                            "Research complete"
                            if conversational
                            else f"Completed ({selected_domain}; API called: "
                            f"{'Yes' if agent_result.api_search_called else 'No'})"
                        ),
                        state="complete",
                    )

                st.markdown(agent_result.answer)
                assistant_record = {
                    "role": "assistant",
                    "content": agent_result.answer,
                    "domain": agent_result.domain,
                    "local_search_called": agent_result.local_search_called,
                    "api_search_called": agent_result.api_search_called,
                    "top_local_similarity": agent_result.top_local_similarity,
                    "similarity_threshold": agent_result.similarity_threshold,
                    "local_chunks": agent_result.local_chunks,
                    "api_papers": agent_result.api_papers,
                    "db_update": agent_result.db_update,
                    "sources": agent_result.sources,
                    "tool_trace": agent_result.tool_trace,
                }
                _render_agent_details(assistant_record)
                history.append(assistant_record)
                _persist_message(assistant_record)
            except Exception as exc:
                error_msg = f"Agent execution failed: {exc}"
                st.error(error_msg)
                assistant_record = {
                    "role": "assistant",
                    "content": error_msg,
                    "domain": selected_domain,
                }
                history.append(assistant_record)
                _persist_message(assistant_record)

    _clear_pending_question()

with sidebar_chat_slot:
    if st.button("New chat", icon=":material/add:", width="stretch"):
        st.session_state["active_conversation_id"] = None
        st.session_state["messages"] = []
        _clear_pending_question()
        st.rerun()

    with _open_chat_store() as chat_store:
        conversations = chat_store.list_conversations(limit=50)
        active_id = st.session_state.get("active_conversation_id")
        if conversations:
            conv_by_id = {conv["id"]: conv for conv in conversations}
            conv_ids = list(conv_by_id)
            selected_index = conv_ids.index(active_id) if active_id in conv_by_id else None
            chosen_id = st.selectbox(
                "Saved chats",
                options=conv_ids,
                index=selected_index,
                placeholder="Select a saved chat…",
                key=f"chat_select_{active_id or 'new'}",
                format_func=lambda cid: f"{conv_by_id[cid]['title']} ({conv_by_id[cid]['message_count']})",
            )
            if chosen_id and chosen_id != active_id:
                st.session_state["active_conversation_id"] = chosen_id
                st.session_state["messages"] = chat_store.get_messages(chosen_id)
                _clear_pending_question()
                st.rerun()

        if active_id and any(conv["id"] == active_id for conv in conversations):
            markdown_export = chat_store.export_markdown(active_id)
            with st.container(horizontal=True):
                st.download_button(
                    "Export",
                    data=markdown_export,
                    file_name=f"researchmate_chat_{active_id[:8]}.md",
                    mime="text/markdown",
                    icon=":material/download:",
                    width="stretch",
                )
                if st.button("Delete", icon=":material/delete:", width="stretch"):
                    chat_store.delete_conversation(active_id)
                    remaining = chat_store.list_conversations(limit=1)
                    if remaining:
                        next_id = remaining[0]["id"]
                        st.session_state["active_conversation_id"] = next_id
                        st.session_state["messages"] = chat_store.get_messages(next_id)
                    else:
                        st.session_state["active_conversation_id"] = None
                        st.session_state["messages"] = []
                    _clear_pending_question()
                    st.rerun()

with sidebar_stats_slot:
    for domain, counts in _read_domain_stats().items():
        st.metric(
            label=domain,
            value=f"{counts['papers']} papers",
            delta=f"{counts['chunks']} chunks",
            delta_color="off",
            border=True,
        )
