import streamlit as st
import requests
import os

API_URL = os.environ.get('RAG_API_URL', 'http://localhost:8001/query')

st.title("RAG Assistant (Skeleton)")
q = st.text_input("Ask a question about the indexed documents:")

if st.button("Search"):
    if not q.strip():
        st.warning("Please enter a query")
    else:
        resp = requests.post(API_URL, json={'question': q})
        if resp.ok:
            data = resp.json()
            st.subheader("Answer (stub)")
            st.write(data.get('answer'))
            st.subheader("Retrieved Context")
            st.write(data.get('context'))
        else:
            st.error(f"API error: {resp.status_code}")
