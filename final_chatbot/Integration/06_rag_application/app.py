
"""ResearchMate: Streamlit Conversational Research Assistant.

Features:
- ChatGPT-style interface
- Groq-generated research answers
- Context-aware follow-up questions
- Scientific summaries and paper comparisons
- ChromaDB semantic retrieval
- Elasticsearch BM25 and TF-IDF
- PubMed API fallback
- Adjustable similarity threshold
- Optional PubMed caching
- Scientific citations and DOI links
- Conversation history in Streamlit session state

Run from the Integration directory:

streamlit run 06_rag_application/app.py
"""

import streamlit as st

from answer_generation import generate_answer


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ResearchMate",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2. SESSION STATE
# ==================================================

# Messages displayed in the chat interface.
if "messages" not in st.session_state:
    st.session_state.messages = []

# Successful conversation turns supplied to Groq.
if "conversation_history" not in st.session_state:
    st.session_state.conversation_history = []

# Previously retrieved papers and research topic.
if "evidence_context" not in st.session_state:
    st.session_state.evidence_context = None

# Metadata for each successful retrieval.
if "retrieval_logs" not in st.session_state:
    st.session_state.retrieval_logs = []


# ==================================================
# 3. SIDEBAR: RETRIEVAL SETTINGS
# ==================================================

with st.sidebar:

    st.title("ResearchMate")

    st.caption(
        "Conversational research assistant"
    )

    st.divider()

    st.subheader("Research settings")

    # Biology is the first connected domain.
    domain = st.selectbox(
        "Research domain",
        options=["Biology"],
        index=0,
        help=(
            "The current retrieval and PubMed fallback "
            "pipeline supports Biology. Other research "
            "domains will be connected later."
        ),
    )

    st.divider()

    st.subheader("Retrieval settings")

    threshold = st.slider(
        "Semantic similarity threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.65,
        step=0.05,
        help=(
            "The minimum semantic similarity used "
            "to decide whether sufficient local "
            "research evidence is available."
        ),
    )

    min_relevant = st.number_input(
        "Minimum relevant papers",
        min_value=1,
        max_value=10,
        value=2,
        step=1,
        help=(
            "If fewer local papers meet the similarity "
            "threshold, ResearchMate searches PubMed."
        ),
    )

    top_k = st.slider(
        "Maximum papers per answer",
        min_value=1,
        max_value=10,
        value=5,
        step=1,
        help=(
            "Number of ranked papers supplied "
            "to Groq for answer generation."
        ),
    )

    st.divider()

    st.subheader("PubMed settings")

    cache_enabled = st.checkbox(
        "Save new PubMed papers",
        value=False,
        help=(
            "When enabled, new PubMed papers are "
            "stored in ChromaDB and Elasticsearch "
            "for future searches."
        ),
    )

    if cache_enabled:
        st.info(
            "New PubMed records will be saved "
            "to your local databases."
        )
    else:
        st.caption(
            "New PubMed papers can still be used "
            "for answers without being saved."
        )

    st.divider()

    # ----------------------------------------------
    # Start a new conversation
    # ----------------------------------------------

    if st.button(
        "New conversation",
        use_container_width=True,
        type="primary",
    ):

        st.session_state.messages = []
        st.session_state.conversation_history = []
        st.session_state.evidence_context = None
        st.session_state.retrieval_logs = []

        st.rerun()

    st.divider()

    # ----------------------------------------------
    # Current conversation information
    # ----------------------------------------------

    st.subheader("Current session")

    st.metric(
        "Messages",
        len(st.session_state.messages),
    )

    evidence_context = (
        st.session_state.evidence_context or {}
    )

    stored_papers = evidence_context.get(
        "ranked_results", []
    )

    st.metric(
        "Papers in conversation context",
        len(stored_papers),
    )

    st.caption(
        "Chat history is retained during the "
        "current Streamlit session."
    )


# ==================================================
# 4. MAIN CHAT HEADER
# ==================================================

st.title("ResearchMate")

st.write(
    "Ask research questions, explore scientific "
    "findings, compare studies, and generate "
    "evidence-grounded summaries."
)

st.caption(
    "Currently connected: Biology | "
    "PubMed + ChromaDB + Elasticsearch + Groq"
)

st.divider()


# ==================================================
# 5. WELCOME SCREEN
# ==================================================

if not st.session_state.messages:

    st.subheader("What would you like to research?")

    st.write(
        "You can ask a new research question or "
        "continue discussing papers from an "
        "earlier question in this conversation."
    )

    st.markdown(
        """
        **Example questions**

        - How does temperature affect gene expression
          in Drosophila?
        - How does CRISPR improve drought tolerance
          in wheat?
        - What are the major mechanisms of
          phenotypic plasticity?

        **Example follow-ups**

        - Summarise the main findings in three sentences.
        - What did the 2025 study find?
        - How does it differ from the 2020 study?
        - What are the limitations of these studies?
        """
    )


# ==================================================
# 6. DISPLAY PREVIOUS CHAT MESSAGES
# ==================================================

for message in st.session_state.messages:

    with st.chat_message(
        message["role"]
    ):

        st.markdown(
            message["content"]
        )


# ==================================================
# 7. USER CHAT INPUT
# ==================================================

prompt = st.chat_input(
    "Ask a research question or follow-up..."
)


# ==================================================
# 8. PROCESS USER MESSAGE
# ==================================================

if prompt:

    # Display the user's latest message.
    with st.chat_message("user"):
        st.markdown(prompt)

    # Keep a separate copy of the conversation
    # before adding the new question.
    #
    # generate_answer() expects previous turns,
    # not the current user message twice.
    previous_history = list(
        st.session_state.conversation_history
    )

    previous_evidence = (
        st.session_state.evidence_context
    )

    # Save message for the UI.
    st.session_state.messages.append({
        "role": "user",
        "content": prompt,
    })

    # ----------------------------------------------
    # Generate assistant response
    # ----------------------------------------------

    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching research evidence "
                "and generating an answer..."
            ):

                result = generate_answer(
                    question=prompt,
                    history=previous_history,
                    evidence_context=previous_evidence,
                    threshold=float(threshold),
                    min_relevant=int(min_relevant),
                    top_k=int(top_k),
                    commit=cache_enabled,
                )

            answer = result["answer"]

            st.markdown(answer)

            # --------------------------------------
            # Preserve successful conversation
            # --------------------------------------

            st.session_state.conversation_history.append({
                "role": "user",
                "content": prompt,
            })

            st.session_state.conversation_history.append({
                "role": "assistant",
                "content": answer,
            })

            # Critical: retain retrieved paper
            # records for future follow-up questions.
            st.session_state.evidence_context = (
                result["evidence_context"]
            )

            # --------------------------------------
            # Save displayed assistant message
            # --------------------------------------

            st.session_state.messages.append({
                "role": "assistant",
                "content": answer,
            })

            # --------------------------------------
            # Retrieval diagnostics
            # --------------------------------------

            retrieval = result.get("retrieval")

            if retrieval is not None:

                st.session_state.retrieval_logs.append({
                    "query": result["search_query"],
                    "fallback": retrieval.get(
                        "fallback_triggered", False
                    ),
                    "pubmed_retrieved": retrieval.get(
                        "pubmed_retrieved", 0
                    ),
                    "papers_returned": len(
                        retrieval.get(
                            "ranked_results", []
                        )
                    ),
                })

            # --------------------------------------
            # Display source details
            # --------------------------------------

            references = result.get(
                "references", []
            )

            if references:

                with st.expander(
                    "View research papers used"
                ):

                    for reference in references:

                        title = reference.get(
                            "title", "Untitled"
                        )

                        year = reference.get(
                            "year", "Unknown"
                        )

                        url = reference.get(
                            "url", ""
                        )

                        number = reference.get(
                            "number", ""
                        )

                        st.markdown(
                            f"**[{number}] {title} ({year})**"
                        )

                        if url:
                            st.markdown(
                                f"[Open publication]({url})"
                            )

            # --------------------------------------
            # Display retrieval information
            # --------------------------------------

            with st.expander(
                "Retrieval details"
            ):

                if result.get(
                    "used_previous_context", False
                ):

                    st.success(
                        "Previous conversation evidence reused."
                    )

                    st.write(
                        "No new database or PubMed "
                        "search was required."
                    )

                elif retrieval is not None:

                    st.write(
                        "**Search query:**",
                        result["search_query"]
                    )

                    st.write(
                        "**PubMed fallback triggered:**",
                        retrieval.get(
                            "fallback_triggered",
                            False
                        )
                    )

                    st.write(
                        "**PubMed papers retrieved:**",
                        retrieval.get(
                            "pubmed_retrieved",
                            0
                        )
                    )

                    st.write(
                        "**Ranked papers:**",
                        len(
                            retrieval.get(
                                "ranked_results", []
                            )
                        )
                    )

                    st.write(
                        "**BM25 source:**",
                        retrieval.get(
                            "bm25_source",
                            "Not available"
                        )
                    )

                    st.write(
                        "**Caching enabled:**",
                        cache_enabled
                    )

        except Exception as exc:

            error_message = str(exc)

            st.error(
                "ResearchMate could not generate "
                "a response."
            )

            st.write(error_message)

            # Do not add failed responses to
            # conversation history or replace
            # the existing evidence context.
            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    "I couldn't complete that request. "
                    "Please try again."
                ),
            })


# ==================================================
# 9. FOOTER
# ==================================================

st.divider()

st.caption(
    "ResearchMate provides research assistance "
    "using retrieved publication metadata and "
    "abstracts. Verify important scientific "
    "claims against the original publications."
)
