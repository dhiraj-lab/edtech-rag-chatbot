from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader


def load_pdfs_from_folder(folder_path: str):
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"❌ Folder not found: {folder_path}")

    all_docs = []

    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        raise ValueError(f"❌ No PDF files found in: {folder_path}")

    for pdf_file in pdf_files:
        try:
            loader = PyPDFLoader(str(pdf_file))
            docs = loader.load()

            if docs:
                all_docs.extend(docs)
            else:
                print(f"⚠️ No readable text in: {pdf_file.name}")

        except Exception as e:
            print(f"❌ Failed to load {pdf_file.name}: {e}")

    if not all_docs:
        raise ValueError("❌ PDFs found but no readable text extracted")

    return all_docs




