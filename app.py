"""Streamlit chat UI.   Run:  streamlit run app.py

Streamlit re-runs this whole script on every interaction, so the conversation is kept
in st.session_state. The agent and index are cached so they load only once.
"""
import json

import streamlit as st

from cirs_assistant.agent import CIRSAgent

st.set_page_config(page_title="CIRS Assistant", page_icon="🩺", layout="wide")


@st.cache_resource
def get_agent() -> CIRSAgent:
    return CIRSAgent()


def render_details(result: dict):
    with st.expander(f"Sources & tool trace ({len(result['trace'])} tool calls)"):
        for c in result["citations"]:
            ok = c["exists"] and c["retrieved"]
            st.markdown(f"{'✅' if ok else '⚠️'} `{c['citation']}` — exists: {c['exists']}, "
                        f"retrieved in this conversation: {c['retrieved']}")
        if not result["citations"]:
            st.markdown("⚠️ The answer contains no citations.")
        for step in result["trace"]:
            st.markdown(f"**{step['tool']}** `{step['arguments']}`")
            try:
                st.json(json.loads(step["output"]), expanded=False)
            except json.JSONDecodeError:
                st.code(step["output"])


st.title("CIRS Assistant")
st.caption("Analyse critical-incident reports with ICPS and WHO medication-safety guidance. "
           "Questions in German or English. Every statement should cite its source.")

with st.sidebar:
    st.subheader("Example questions")
    examples = [
        "According to the WHO guidance, how should a hospital handle concentrated potassium "
        "chloride on general wards? Cite the section.",
        "A nurse reports that a patient received the insulin intended for the patient in the next "
        "bed. How should this be classified under ICPS, and what measures were taken in similar cases?",
        "Which strategies does the WHO recommend to prevent insulin errors, and have such measures "
        "already been implemented in the reported insulin incidents?",
        "Welche Massnahmen wurden nach Verwechslungen von Infusionen getroffen?",
        "How have patient-identification incidents developed over the years?",
    ]
    for ex in examples:
        if st.button(ex[:70] + "…", use_container_width=True):
            st.session_state.pending = ex
    if st.button("New conversation", type="primary"):
        st.session_state.clear()
        st.rerun()

st.session_state.setdefault("turns", [])      # what we display
st.session_state.setdefault("history", None)  # full LLM message list for follow-ups

for turn in st.session_state.turns:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(turn["answer"])
        render_details(turn)

question = st.chat_input("Ask a question or paste a new incident report…")
question = question or st.session_state.pop("pending", None)
if question:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.spinner("Searching reports and guidance…"):
            res = get_agent().ask(question, st.session_state.history)
        turn = {"question": question, "answer": res.answer, "trace": res.trace,
                "citations": res.citations}
        st.markdown(res.answer)
        render_details(turn)
    st.session_state.turns.append(turn)
    st.session_state.history = res.messages
