"""
build_index_md.py  (v2 - fixes page number metadata bug)

Changes from v1:
- pymupdf4llm page_chunks=True returns "page" as 1-based already.
  v1 stored it as 0-based -> format_context added +1 -> every chunk = p.1.
  Fixed: store the raw 1-based value, flag it with page_1based=True so
  format_context knows not to add 1.
- header=False, footer=False strips running page headers/footers from chunks.
- table_strategy="lines_strict" kept explicit.
"""

import os
import shutil
from typing import List

import pymupdf4llm
from langchain_core.documents import Document
from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

# ---------------------------------------------------------------------------
# Paths — all relative to the repo root, works on Windows and Mac
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)  # one level up from app/ folder

DATA_PATH = os.path.join(ROOT_DIR, "datasheets")
DB_PATH = os.path.join(ROOT_DIR, "vectorstore_md")
MARKDOWN_CACHE_DIR = os.path.join(ROOT_DIR, "markdown_cache")

EMBED_MODEL = "nomic-embed-text"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150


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


def pdf_to_markdown_pages(pdf_path: str):
    """Returns list of (page_num_1based, markdown_text)."""
    chunks = pymupdf4llm.to_markdown(
        pdf_path,
        page_chunks=True,
        header=False,
        footer=False,
        table_strategy="lines_strict",
    )
    pages = []
    for chunk in chunks:
        text = chunk.get("text", "") if isinstance(chunk, dict) else str(chunk)
        meta = chunk.get("metadata", {}) if isinstance(chunk, dict) else {}
        # pymupdf4llm "page" key is already 1-based
        page_num = meta.get("page", meta.get("page_number", 1))
        if text and text.strip():
            pages.append((page_num, text))
    return pages


def save_markdown_cache(doc_id: str, filename: str, pages):
    os.makedirs(MARKDOWN_CACHE_DIR, exist_ok=True)
    out = os.path.join(MARKDOWN_CACHE_DIR, f"{doc_id}__{os.path.splitext(filename)[0]}.md")
    with open(out, "w", encoding="utf-8") as f:
        for page_num, text in pages:
            f.write(f"\n\n<!-- ===== page {page_num} ===== -->\n\n")
            f.write(text)
    print(f"  Markdown cache: {out}")


def chunks_for_page(page_text, page_num_1based, doc_id, doc_name,
                    header_splitter, size_splitter) -> List[Document]:
    try:
        header_chunks = header_splitter.split_text(page_text)
    except Exception:
        header_chunks = []
    if not header_chunks:
        header_chunks = [Document(page_content=page_text, metadata={})]

    out = []
    for hc in header_chunks:
        if not hc.page_content or len(hc.page_content.strip()) < 30:
            continue
        subs = size_splitter.create_documents(
            texts=[hc.page_content],
            metadatas=[dict(hc.metadata) if hc.metadata else {}],
        )
        for sd in subs:
            sd.metadata.update({
                "page": page_num_1based,   # already 1-based
                "page_1based": True,       # signal to format_context
                "doc_id": doc_id,
                "doc_name": doc_name,
                "source": doc_name,
            })
            out.append(sd)
    return out


def main():
    if not os.path.isdir(DATA_PATH):
        raise FileNotFoundError(
            f"PDF source dir not found: {DATA_PATH}\n"
            f"Create a 'datasheets/' folder in the repo root and place your PDFs there."
        )

    pdf_files = sorted(f for f in os.listdir(DATA_PATH) if f.lower().endswith(".pdf"))
    if not pdf_files:
        raise RuntimeError(f"No PDFs found in {DATA_PATH}")

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[("#","h1"),("##","h2"),("###","h3"),("####","h4")],
        strip_headers=False,
    )
    size_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    all_chunks, per_doc_counts = [], {}

    for filename in pdf_files:
        doc_id = infer_doc_id(filename)
        print(f"\n[{doc_id}] {filename}")
        try:
            pages = pdf_to_markdown_pages(os.path.join(DATA_PATH, filename))
        except Exception as e:
            print(f"  ERROR: {e}"); continue

        print(f"  {len(pages)} non-empty pages")
        save_markdown_cache(doc_id, filename, pages)

        doc_chunks = []
        for page_num, page_text in pages:
            doc_chunks.extend(chunks_for_page(
                page_text, page_num, doc_id, filename, header_splitter, size_splitter))

        per_doc_counts[doc_id] = len(doc_chunks)
        print(f"  {len(doc_chunks)} chunks")
        all_chunks.extend(doc_chunks)

    print(f"\n=== Total: {len(all_chunks)} chunks ===")
    for k, v in per_doc_counts.items():
        print(f"  {k}: {v}")

    if os.path.exists(DB_PATH):
        print(f"Removing old {DB_PATH}/ ...")
        shutil.rmtree(DB_PATH)

    print("Embedding... (slow)")
    Chroma.from_documents(
        documents=all_chunks,
        embedding=OllamaEmbeddings(model=EMBED_MODEL),
        persist_directory=DB_PATH,
    )
    print("Done.")


if __name__ == "__main__":
    main()
