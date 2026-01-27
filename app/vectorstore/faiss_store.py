from langchain_community.vectorstores import FAISS

def create_vectorstore(chunks, embeddings):
    if not chunks:
        raise ValueError("❌ Cannot create vectorstore: no chunks provided.")

    return FAISS.from_documents(chunks, embeddings)

def save_vectorstore(store, path: str):
    store.save_local(path)

def load_vectorstore(path: str, embeddings):
    return FAISS.load_local(path, embeddings)

