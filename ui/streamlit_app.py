
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

import streamlit as st

from app.loaders.pdf_loader import load_pdfs_from_folder
from app.splitters.text_splitter import split_documents
from app.embeddings.embedding_model import get_embeddings
from app.vectorstore.faiss_store import create_vectorstore
from app.retriever.rag_retriever import get_retriever
from app.agents.teacher_agent import build_teacher_agent
from app.services.query_service import handle_query


st.set_page_config(
    page_title="EdTech AI Tutor",
    page_icon="📘",
    layout="wide"
)

st.title("📘 EdTech AI Tutor")
st.caption("Ask questions from your study material")


# -------------------------------
# Build RAG pipeline only once
# -------------------------------
@st.cache_resource
def initialize_agent():
    docs = load_pdfs_from_folder("data/raw")
    chunks = split_documents(docs)

    embeddings = get_embeddings()
    vectorstore = create_vectorstore(chunks, embeddings)

    retriever = get_retriever(vectorstore)
    agent = build_teacher_agent(retriever)

    return agent


agent = initialize_agent()

# -------------------------------
# Chat UI
# -------------------------------
query = st.text_input(
    "Ask your question:",
    placeholder="Explain Newton's First Law in simple terms"
)

if query:
    with st.spinner("Thinking like a teacher..."):
        result = handle_query(agent, query)

    st.markdown("### Answer")
    st.write(result["answer"])
