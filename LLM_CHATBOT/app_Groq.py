"""
ResearchMate chatbot (Groq).

Run:   streamlit run app_Groq.py

What happens for every question
--------------------------------
  agent (19_agent.py)         domain -> local RAG -> threshold ->
                              API fallback only if needed -> update DB/index
  grounded answer (20_...)    1) LLM explanation / definition (general
                                 knowledge, clearly labelled, no citations)
                              2) answer written ONLY from verified papers,
                                 cited [n], citation audit, safe fallback
  UI                          answer + ranked relevant papers + sources +
                              agent steps + grounding badge

If no chunk reaches the similarity threshold the LLM still explains the
topic, but NO paper is cited and the user is told so.
"""

import importlib.util
import os
import sys

import streamlit as st
from dotenv import load_dotenv
from groq import Groq

# ------------------------------------------------------------
# paths
# ------------------------------------------------------------

CHATBOT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(os.path.dirname(CHATBOT_DIR), "Backend_Pipeline")

for path in (BACKEND_DIR, CHATBOT_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

load_dotenv(os.path.join(CHATBOT_DIR, ".env"))

from chat_memory import (                                       # noqa: E402
    add_turn, clear_memory, get_session_summary, get_turn_count,
    initialize_memory,
)
from config import (                                            # noqa: E402
    ENABLE_API_FALLBACK, RAG_MIN_GOOD_CHUNKS, RAG_SIMILARITY_THRESHOLD,
    RAG_TOP_K,
)
from domain_config import DOMAINS, domain_name                  # noqa: E402
from domain_store import count_papers                           # noqa: E402

st.set_page_config(page_title="ResearchMate", page_icon="🔬", layout="wide")
initialize_memory()


# ------------------------------------------------------------
# load backend modules ONCE (otherwise the embedding model would be
# reloaded on every click)
# ------------------------------------------------------------

@st.cache_resource(show_spinner="Loading ResearchMate...")
def load_backend():
    def load(filename, name):
        spec = importlib.util.spec_from_file_location(
            name, os.path.join(BACKEND_DIR, filename)
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    agent = load("19_agent.py", "researchmate_agent")
    answers = load("20_grounded_answer.py", "researchmate_answers")
    agent.get_embedding_model()          # warm up the embedding model
    return agent, answers


agent, answers = load_backend()


# ------------------------------------------------------------
# Groq
# ------------------------------------------------------------

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY was not found in LLM_Chatbot/.env")
    st.stop()

client = Groq(api_key=GROQ_API_KEY)


def groq_llm(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return response.choices[0].message.content


# ------------------------------------------------------------
# session state
# ------------------------------------------------------------

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending_question", None)   # waiting for domain


# ------------------------------------------------------------
# sidebar
# ------------------------------------------------------------

with st.sidebar:
    st.markdown("## ResearchMate")
    st.caption("Source-grounded research assistant")

    st.markdown("###  Domain")
    domain_choice = st.selectbox(
        "Domain",
        ["Auto-detect"] + [domain_name(s) for s in DOMAINS],
        label_visibility="collapsed",
        help="Auto-detect uses the keyword router. If it cannot decide, "
             "ResearchMate asks you.",
    )

    st.markdown("###  Retrieval settings")
    threshold = st.slider(
        "Similarity threshold",
        0.10, 0.95, float(RAG_SIMILARITY_THRESHOLD), 0.01,
        help="A chunk is verified evidence only if its cosine similarity "
             "reaches this value.",
    )
    min_chunks = st.number_input(
        "Verified chunks needed", 1, 10, int(RAG_MIN_GOOD_CHUNKS)
    )
    top_k = st.number_input("Top-K chunks", 1, 30, int(RAG_TOP_K))
    allow_api = st.toggle(
        "Allow API fallback", value=bool(ENABLE_API_FALLBACK),
        help="When local papers are not enough, search Crossref, arXiv, "
             "PubMed, Europe PMC and OpenAlex and save the new papers.",
    )
    include_explanation = st.toggle(
        "LLM explanation + paper evidence", value=True,
        help="ON: the LLM first answers the question (definition / "
             "explanation), then shows what the verified papers say with "
             "[n] citations. OFF: only the cited paper-based answer.",
    )

    st.markdown("###  Local databases")
    for slug in DOMAINS:
        st.write(f"**{domain_name(slug)}**: {count_papers(slug)} papers")

    st.markdown("###  Memory")
    st.write(f"Turns: **{get_turn_count()}**")
    if get_session_summary():
        with st.expander("Conversation summary"):
            st.write(get_session_summary())

    if st.button(" New conversation", use_container_width=True):
        clear_memory()
        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.markdown("###  Try")
    examples = [
        "What is retrieval-augmented generation and how does it reduce hallucination?",
        "How are LLMs used for automated literature review?",
        "How is AI used for medical image diagnosis?",
    ]
    for text in examples:
        if st.button(text, use_container_width=True, key="ex_" + text[:20]):
            st.session_state.pending_example = text


# ------------------------------------------------------------
# rendering helpers
# ------------------------------------------------------------

MODE_LABEL = {
    "answered_local": "Local papers",
    "answered_after_api": "API fetched → saved → local RAG",
    "insufficient_evidence": "Insufficient evidence",
    "domain_required": "Domain needed",
    "api_failed": "API failed",
    "no_index": "Index missing",
}


def render_meta(meta):
    """Everything shown under an assistant answer."""
    if not meta:
        return

    cols = st.columns(4)
    cols[0].metric("Domain", meta.get("domain_name") or "-")
    cols[1].metric("Source of evidence",
                   MODE_LABEL.get(meta["status"], meta["status"]))
    cols[2].metric("API tool called", "Yes" if meta["api_tool_called"] else "No")
    cols[3].metric("Threshold", f"{meta['threshold']:.2f}")

    if meta["api_tool_called"]:
        st.info(
            f"Local papers were not enough, so the academic APIs were "
            f"searched: {meta['api_papers_found']} papers found, "
            f"{meta['new_papers_added']} new papers saved to the "
            f"{meta['domain_name']} database."
        )

    if meta.get("grounding"):
        good = meta.get("grounded", False)
        (st.success if good else st.warning)(
            f"Grounding check: {meta['grounding']}"
        )

    sources = meta.get("sources", [])

    if sources:
        st.markdown("####  Relevant research papers")
        st.caption(
            "Ranked with 70% semantic similarity + 20% keyword relevance "
            "+ 10% recency. Only papers above the threshold are listed."
        )
        for src in sources:
            link = (f"https://doi.org/{src['doi']}" if src.get("doi")
                    else src.get("url", ""))
            title = f"[{src['number']}] {src['title']}"
            with st.expander(
                f"{title}  —  score {src['final_score']:.2f}", expanded=False
            ):
                st.markdown(f"**{answers_format_authors(src['authors'])}** "
                            f"({src.get('year') or 'n.d.'}) · "
                            f"{src.get('journal') or src.get('source', '')}")
                if link:
                    st.markdown(f" {link}")
                c = st.columns(4)
                c[0].metric("Semantic", f"{src['semantic_score']:.2f}")
                c[1].metric("Keyword", f"{src['keyword_score']:.2f}")
                c[2].metric("Recency", f"{src['recency_score']:.2f}")
                c[3].metric("Final", f"{src['final_score']:.2f}")
                st.markdown("**Evidence used:**")
                for chunk in src["chunks"]:
                    st.info(f"({chunk['semantic_score']:.2f}) "
                            f"{chunk['evidence']}")

        st.markdown("#### References")
        for line in meta.get("references", []):
            st.markdown(f"- {line}")

    elif meta.get("closest"):
        with st.expander("Closest papers found (below threshold - NOT "
                         "verified, not cited)"):
            for chunk in meta["closest"]:
                st.write(f"**{chunk['title']}** — similarity "
                         f"{chunk['semantic_score']:.2f}")
                if chunk.get("url"):
                    st.write(chunk["url"])

    if meta.get("trace"):
        with st.expander(" What the agent did"):
            for step in meta["trace"]:
                st.write("• " + step)


def answers_format_authors(authors):
    return agent.format_authors(authors)


def build_meta(result, generated):
    audit = generated.get("audit")
    return {
        "status": result["status"],
        "domain_name": result.get("domain_name"),
        "api_tool_called": result["api_tool_called"],
        "api_papers_found": result["api_papers_found"],
        "new_papers_added": result["new_papers_added"],
        "threshold": result["threshold"],
        "grounding": generated.get("grounding"),
        "grounded": bool(audit and audit["grounded"]),
        "sources": result["sources"],
        "references": generated.get("references", []),
        "closest": [
            {k: c.get(k) for k in ("title", "url", "semantic_score")}
            for c in result.get("closest_unverified", [])
        ],
        "trace": result["trace"],
    }


# ------------------------------------------------------------
# chat history
# ------------------------------------------------------------

st.markdown("#  ResearchMate")
st.caption("Ask a research question. You get an explanation from the LLM "
           "plus what verified papers say, cited as [1], [2], …")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            render_meta(message.get("meta"))


# ------------------------------------------------------------
# answering
# ------------------------------------------------------------

def run_question(question, domain=None):
    with st.chat_message("assistant"):
        with st.status("ResearchMate is working…", expanded=True) as status:
            st.write("Routing question and searching local papers…")
            result = agent.run_agent(
                question,
                domain=domain,
                threshold=threshold,
                top_k=int(top_k),
                min_good_chunks=int(min_chunks),
                allow_api=allow_api,
            )
            for step in result["trace"]:
                st.write("• " + step)

            if result["status"] == "domain_required":
                status.update(label="Domain needed", state="complete")
                return result, None

            st.write("Writing the answer…" if not result["success"] else
                     "Writing the explanation and a cited answer from "
                     "verified evidence…")
            generated = answers.generate_answer(
                result, question, groq_llm, get_session_summary(),
                include_explanation=include_explanation,
            )
            status.update(label="Done", state="complete", expanded=False)

        st.markdown(generated["answer"])
        meta = build_meta(result, generated)
        render_meta(meta)

    st.session_state.messages.append({
        "role": "assistant", "content": generated["answer"], "meta": meta,
    })
    add_turn(question, generated["answer"])
    return result, generated


def handle(question, domain=None):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    result, _ = run_question(question, domain)

    if result["status"] == "domain_required":
        st.session_state.pending_question = question
        st.rerun()          # show the domain picker immediately


# a domain button was pressed for a question that needed a domain
pending = st.session_state.pending_question
if pending:
    st.warning("I could not tell which domain this question belongs to. "
               "Please pick one:")
    columns = st.columns(len(DOMAINS))
    for column, slug in zip(columns, DOMAINS):
        if column.button(domain_name(slug), key="pick_" + slug):
            st.session_state.pending_question = None
            # the user message is already in the history
            run_question(pending, slug)
            st.rerun()

example = st.session_state.pop("pending_example", None)
user_input = st.chat_input("Ask a research question…") or example

if user_input:
    st.session_state.pending_question = None
    selected = None if domain_choice == "Auto-detect" else domain_choice
    handle(user_input, selected)