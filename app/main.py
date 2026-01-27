from app.loaders.pdf_loader import load_pdfs_from_folder
from app.splitters.text_splitter import split_documents
from app.embeddings.embedding_model import get_embeddings
from app.vectorstore.faiss_store import create_vectorstore
from app.retriever.rag_retriever import get_retriever
from app.agents.teacher_agent import build_teacher_agent
from app.services.query_service import handle_query
from langchain_core.documents import Document


def main():

    docs = load_pdfs_from_folder("data/raw")
    print(f"📄 Total pages loaded: {len(docs)}")

    if not docs:
     raise ValueError("❌ No pages loaded from PDF. File may be corrupted or scanned.")

    chunks = split_documents(docs)
    print(f"✂️ Chunks created: {len(chunks)}")

    if not chunks:
     raise ValueError("❌ No chunks created. PDF likely has no readable text.")

    sample_text = chunks[0].page_content.strip()
    if not sample_text:
     raise ValueError("❌ Chunks are empty. PDF text extraction failed.")


    embeddings = get_embeddings()
    vectorstore = create_vectorstore(chunks, embeddings)

    retriever = get_retriever(vectorstore)
    agent = build_teacher_agent(retriever)

    print("📘 EdTech Tutor Bot (type 'exit' to quit)\n")

    while True:
        query = input("Student: ")
        if query.lower() == "exit":
            break

        result = handle_query(agent, query)
        print("\nTeacher:", result["answer"], "\n")

if __name__ == "__main__":
    main()

