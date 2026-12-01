import streamlit as st


# ============================================================
# INITIALIZE SESSION MEMORY
# ============================================================

def initialize_memory():

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "session_summary" not in st.session_state:
        st.session_state.session_summary = ""

    if "turn_count" not in st.session_state:
        st.session_state.turn_count = 0


# ============================================================
# ADD NEW CONVERSATION TURN
# ============================================================

def add_turn(user_question, assistant_answer):

    initialize_memory()

    st.session_state.chat_history.append(
        {
            "user": user_question,
            "assistant": assistant_answer
        }
    )

    st.session_state.turn_count += 1

    # Update local whole-session summary.
    update_local_summary()


# ============================================================
# UPDATE WHOLE-SESSION SUMMARY LOCALLY
# ============================================================

MAX_SUMMARY_TURNS = 4        # only the most recent turns go to the LLM
MAX_ANSWER_CHARS = 300


def update_local_summary():
    """
    Compact summary of the most recent turns. It is used ONLY to
    understand follow-up questions; it is never treated as evidence.
    (Before, every turn was kept, so the prompt grew without limit.)
    """

    initialize_memory()

    history = st.session_state.chat_history

    if not history:
        st.session_state.session_summary = ""
        return

    first_turn = len(history) - MAX_SUMMARY_TURNS
    parts = []

    for number, turn in enumerate(history, start=1):

        if number <= first_turn:
            continue

        answer = turn.get("assistant", "").strip()

        if len(answer) > MAX_ANSWER_CHARS:
            answer = answer[:MAX_ANSWER_CHARS] + "..."

        parts.append(
            f"Turn {number}:\n"
            f"User asked: {turn.get('user', '')}\n"
            f"ResearchMate answered: {answer}"
        )

    older = max(0, first_turn)
    header = f"(Earlier turns not shown: {older})\n\n" if older else ""

    st.session_state.session_summary = header + "\n\n".join(parts)


# ============================================================
# GET CHAT HISTORY
# ============================================================

def get_chat_history():

    initialize_memory()

    return st.session_state.chat_history


# ============================================================
# GET WHOLE-SESSION SUMMARY
# ============================================================

def get_session_summary():

    initialize_memory()

    return st.session_state.session_summary


# ============================================================
# UPDATE SESSION SUMMARY MANUALLY
# ============================================================

def update_session_summary(new_summary):

    initialize_memory()

    st.session_state.session_summary = new_summary


# ============================================================
# GET TURN COUNT
# ============================================================

def get_turn_count():

    initialize_memory()

    return st.session_state.turn_count


# ============================================================
# CLEAR CONVERSATION
# ============================================================

def clear_memory():

    st.session_state.chat_history = []

    st.session_state.session_summary = ""

    st.session_state.turn_count = 0