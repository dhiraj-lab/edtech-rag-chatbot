
import sys
from pathlib import Path
import tempfile
import os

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
from app.services.document_review_service import review_document
from langchain_community.document_loaders import PyPDFLoader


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


# -------------------------------
# User_document_uploader
# -------------------------------

st.divider()
st.subheader("📄 Review Your Document")

uploaded_file = st.file_uploader(
    "Upload a PDF to review",
    type=["pdf"]
)

document_text = None

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded_file.read())
        tmp_path = tmp.name

    loader = PyPDFLoader(tmp_path)
    docs = loader.load()
    document_text = "\n".join([d.page_content for d in docs])

    os.remove(tmp_path)

    st.success("Document uploaded and ready for review")

if document_text:
    user_doc_question = st.text_input(
        "Ask a question about this document:",
        placeholder="Summarize this document"
    )

    if user_doc_question:
        with st.spinner("Reviewing document..."):
            answer = review_document(document_text, user_doc_question)

        st.markdown("### 📌 Document Answer")
        st.write(answer)

    st.caption(
    "⚠️ Uploaded documents are used only for this session and are not saved or added to the knowledge base."
)
