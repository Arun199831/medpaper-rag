import streamlit as st
from ingestion.loader import load_and_split
from retrieval.retriever import get_ensemble_retriever
from retrieval.reranker import rerank
from app import ask, format_context
from config import settings

st.set_page_config(page_title="MedPaper RAG", page_icon="🧬", layout="centered")
st.title("🧬 Medical Research Q&A")
st.caption("Ask questions about loaded research papers. Answers grounded in papers with source citations.")

@st.cache_resource(show_spinner="Loading papers and building index...")
def load_pipeline():
    chunks = load_and_split()
    retriever = get_ensemble_retriever(chunks)
    return chunks, retriever

chunks, retriever = load_pipeline()

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg.get("sources"):
            with st.expander("📄 Sources"):
                for s in msg["sources"]:
                    st.write(f"**{s['source']}** | page {s['page']}")
                    st.caption(s["content"])

if question := st.chat_input("Ask a question about the research papers..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching papers..."):
            result = ask(question)
        st.write(result["answer"])
        with st.expander("📄 Sources"):
            for s in result["sources"]:
                st.write(f"**{s['source']}** | page {s['page']}")
                st.caption(s["content"])

    st.session_state.messages.append({
        "role": "assistant",
        "content": result["answer"],
        "sources": result["sources"]
    })
