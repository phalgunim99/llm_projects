"""Web interface: streamlit run src/ui.py"""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, llm  # noqa: E402
from src.rag_pipeline import answer_with_rag  # noqa: E402
from src.retriever import get_retriever  # noqa: E402

EXAMPLES = {
    "Crash loop": "Pod is crash looping. Container is in waiting state (reason: CrashLoopBackOff).",
    "Disk filling up": "Filesystem is predicted to run out of space within the next 24 hours.",
    "Clock problem": "Clock on the node is not synchronising. Ensure NTP is configured on this host.",
    "Not covered": "Our office printer is out of toner",
}

st.set_page_config(page_title="On-call assistant", layout="centered")
st.title("What should I do about this alert?")
st.write("Paste an alert or describe the problem. The assistant finds the matching runbook and shows what to check and how to fix it.")


@st.cache_resource(show_spinner="Loading the index...")
def load():
    return get_retriever()


@st.cache_data(show_spinner="Searching...", max_entries=200)
def ask(question: str) -> dict:
    return answer_with_rag(question, load())


st.session_state.setdefault("question", EXAMPLES["Crash loop"])
for column, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    column.button(label, on_click=lambda t=text: st.session_state.update(question=t), width="stretch")
question = st.text_area("Alert or question", key="question", max_chars=4000, height=90)

try:
    load()
except FileNotFoundError:
    st.error("There is no index yet. Run `python -m src.download_data` and `python -m src.indexer` first.")
    st.stop()

if question.strip():
    result = ask(question)
    for warning in result["warnings"]:
        st.warning(warning)
    if result["match"] == "none":
        st.info(result["answer"])
    else:
        if result["written_by"] != "documents":
            with st.container(border=True):
                st.markdown(result["answer"])
            st.caption(f"Written by {result['written_by']} from the documents below. Every command was checked against them.")
        st.subheader("Best matches")
        for tab, source in zip(st.tabs([f"{s['number']}. {s['title']}" for s in result["sources"]]), result["sources"]):
            with tab:
                st.markdown(source["text"])
                st.caption(f"From {source['source']}, similarity {source['similarity']:.2f}")
if not llm.available():
    st.caption("Running without an LLM: answers are quoted from the documents. Set LLM_BASE_URL in .env to have them summarised.")
