import streamlit as st

from query import ask_question

st.set_page_config(
    page_title="College RAG Assistant",
    page_icon="🎓"
)

st.title("🎓 College RAG Assistant")

question = st.text_input(
    "Ask your question"
)

if st.button("Ask"):

    if question:

        answer = ask_question(question)

        st.success(answer)