import os
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# Path to your STM32 PDF documents
# Place your PDFs in a folder called "datasheets" in the root of the repo,
# or change this to an absolute path on your machine.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)  # one level up from app/ folder

DATA_PATH = os.path.join(ROOT_DIR, "datasheets")
DB_PATH = os.path.join(ROOT_DIR, "vectorstore")

EMBED_MODEL = "nomic-embed-text"

def infer_doc_id(filename: str) -> str:
    name = filename.lower()
    if "rm0351" in name:
        return "RM0351"
    if "pm0214" in name or "programming" in name:
        return "PM0214"
    if "um1724" in name or "nucleo" in name:
        return "UM1724"
    if "ds10198" in name or "datasheet" in name or "stm32l476" in name:
        return "DS10198"
    return "UNKNOWN"

def get_splitter(doc_id: str):
    # Smallest chunks for large register-heavy docs
    if doc_id == "RM0351":
        return RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    # Small chunks for feature summary / table-heavy docs
    if doc_id == "DS10198":
        return RecursiveCharacterTextSplitter(
            chunk_size=400,
            chunk_overlap=80,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    # Small chunks for board layout / connector tables
    if doc_id == "UM1724":
        return RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=100,
            separators=["\n\n", "\n", ". ", " ", ""]
        )
    # Slightly larger for prose-heavy programming manual
    return RecursiveCharacterTextSplitter(
        chunk_size=600,
        chunk_overlap=120,
        separators=["\n\n", "\n", ". ", " ", ""]
    )

def load_and_split_documents():
    all_splits = []

    for file in os.listdir(DATA_PATH):
        if not file.lower().endswith(".pdf"):
            continue

        full_path = os.path.join(DATA_PATH, file)
        doc_id = infer_doc_id(file)

        print(f"Loading: {file} -> {doc_id}")
        loader = PyPDFLoader(full_path)
        docs = loader.load()

        for d in docs:
            d.metadata["doc_name"] = os.path.basename(full_path)
            d.metadata["doc_id"] = doc_id

        splitter = get_splitter(doc_id)
        splits = splitter.split_documents(docs)

        for s in splits:
            s.metadata["doc_name"] = os.path.basename(full_path)
            s.metadata["doc_id"] = doc_id

        print(f"  Pages: {len(docs)} | Chunks: {len(splits)}")
        all_splits.extend(splits)

    return all_splits

def main():
    print("Loading and splitting documents...")
    splits = load_and_split_documents()
    print(f"Total chunks created: {len(splits)}")

    if os.path.exists(DB_PATH):
        print(f"Removing old vectorstore: {DB_PATH}")
        shutil.rmtree(DB_PATH)

    print("Creating embeddings...")
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    print("Building vector store...")
    vectorstore = Chroma(
        embedding_function=embeddings,
        persist_directory=DB_PATH
    )
    BATCH_SIZE = 50
    total = len(splits)
    for i in range(0, total, BATCH_SIZE):
        batch = splits[i:i + BATCH_SIZE]
        vectorstore.add_documents(batch)
        print(f"  Embedded {min(i + BATCH_SIZE, total)} / {total} chunks")
    print("Index built successfully.")

if __name__ == "__main__":
    main()
