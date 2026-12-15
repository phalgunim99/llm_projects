"""Web interface: streamlit run src/ui.py"""
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import llm  # noqa: E402
from src.calculators import VEHICLES  # noqa: E402
from src.inference import DISCLAIMER, get_assistant  # noqa: E402

EXAMPLES = ["Can I hold my phone at a red light?", "Can I use my Indian licence in Germany?",
            "I was 33 km/h too fast in town", "Wie stelle ich die Parkscheibe ein?"]

st.set_page_config(page_title="Traffic rules in Germany", layout="centered")
st.title("Traffic rules in Germany, explained")


@st.cache_resource(show_spinner="Reading the law (about half a minute the first time)...")
def load():
    return get_assistant()


@st.cache_data(show_spinner="Looking it up...", max_entries=300)
def ask(question: str, topic: str | None = None) -> dict:
    return load().answer(question, topic)


try:
    assistant = load()
except FileNotFoundError:
    st.error("There is no data yet. Run `python -m src.data_preprocessing` first.")
    st.stop()

ask_tab, speed_tab = st.tabs(["Ask a question", "Speeding calculator"])

with ask_tab:
    st.write("Ask in English, German or another language. Every fine comes from the official catalogue.")
    st.session_state.setdefault("question", EXAMPLES[0])
    for column, text in zip(st.columns(2) * 2, EXAMPLES):
        column.button(text, on_click=lambda t=text: st.session_state.update(question=t), width="stretch")
    question = st.text_input("Your question", key="question", max_chars=1000)
    if question.strip():
        result = ask(question)
        if result["other_topics"]:
            titles = {None: result["title"], **{t["id"]: t["title"] for t in result["other_topics"]}}
            choice = st.pills("Topic. Not what you meant? Pick another one.", list(titles), default=None,
                              format_func=titles.get, key=f"topic-{question}")
            if choice:
                result = ask(question, choice)
        for notice in result["notices"]:
            st.warning(notice)
        if result["kind"] in {"refused", "not_found"}:
            st.info(result["answer"])
        else:
            st.subheader(result["title"])
            with st.container(border=True):
                st.markdown(result["answer"])
            if result["written_by"] != "template":
                st.caption(f"Written by {result['written_by']}. Every number was checked against the sources below.")
            with st.expander("The official German text"):
                for s in result["sources"]:
                    st.markdown(f"**[{s['id']}]({s['url']})** {s['title']}")
                    if s["text"]:
                        st.write(s["text"])

with speed_tab:
    over = st.slider("How much too fast (km/h, after the measuring tolerance)?", 1, 100, 25)
    vehicle = st.selectbox("Vehicle", list(VEHICLES), format_func=VEHICLES.get)
    with st.container(border=True):
        st.markdown(assistant.speeding(over, None, vehicle))

st.caption(f"{DISCLAIMER} Law as of {assistant.law['version']}."
           + ("" if llm.available() else " Running without an LLM, with prepared explanations."))
