import json
import time
import os
import csv
from typing import List, Dict, Any

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM

DB_PATH = "vectorstore"
DATASET_JSON = "stm32_rag_trainset_40q.json"
EMBED_MODEL = "nomic-embed-text"
MODEL_NAME = "llama3"
TOP_K = 4

PROMPT_TEMPLATE = """You are a strict STM32 documentation assistant.

Use ONLY the provided context.

Rules:
1. If the answer is explicitly present in the context, respond in exactly this format:

ANSWER: <short factual answer>
CITATION: <filename>, p.<page>

2. If the answer is not explicitly present in the context, respond with exactly:
NOT_FOUND_IN_CONTEXT

3. Do not use outside knowledge.
4. Do not add explanations, notes, bullets, or extra text.

CONTEXT:
{context}

QUESTION:
{question}
"""

def load_dataset(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def guess_doc_id(question: str) -> str:
    q = question.lower()

    rm_terms = ["rcc", "gpio", "moder", "pupdr", "afrl", "afrh", "usart", "adc", "register", "bit enables"]
    pm_terms = ["msp", "psp", "nvic", "primask", "control register", "xpsr", "exception", "vector table", "systick", "thumb"]
    um_terms = ["cn4", "cn7", "cn10", "jp5", "led", "button", "st-link", "nucleo", "connector", "swd"]
    ds_terms = ["flash memory", "sram", "maximum cpu frequency", "cpu core", "i2c interfaces", "dac channels", "usb capability", "spi", "uart/usart", "peripheral count"]

    if any(term in q for term in rm_terms):
        return "RM0351"
    if any(term in q for term in pm_terms):
        return "PM0214"
    if any(term in q for term in um_terms):
        return "UM1724"
    if any(term in q for term in ds_terms):
        return "DS10198"

    # fallback
    return "DS10198"

def format_context(docs) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", d.metadata.get("doc_name", "UNKNOWN_SOURCE"))
        filename = os.path.basename(str(src))
        page0 = d.metadata.get("page", None)
        page = (page0 + 1) if isinstance(page0, int) else "?"
        text = d.page_content.strip()
        parts.append(f"SOURCE: {filename}, p.{page}\n{text}")
    return "\n\n---\n\n".join(parts)

def main():
    if not os.path.exists(DATASET_JSON):
        raise FileNotFoundError(f"Missing {DATASET_JSON}")
    if not os.path.isdir(DB_PATH):
        raise FileNotFoundError(f"Missing {DB_PATH}")

    dataset = load_dataset(DATASET_JSON)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectordb = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    llm = OllamaLLM(model=MODEL_NAME)

    rows = []

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        expected = item.get("expected_answer", "")
        expected_citation = item.get("citation", "")
        routed_doc = guess_doc_id(question)

        docs = vectordb.similarity_search(
            question,
            k=TOP_K,
            filter={"doc_id": routed_doc}
        )

        context = format_context(docs)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

        t0 = time.time()
        answer = llm.invoke(prompt).strip()
        dt = time.time() - t0

        rows.append({
            "question_id": idx,
            "model": MODEL_NAME,
            "routed_doc": routed_doc,
            "question": question,
            "answer": answer,
            "expected_answer": expected,
            "expected_citation": expected_citation,
            "topk": TOP_K,
            "latency_sec": round(dt, 3),
        })

        print(f"[{MODEL_NAME}] Q{idx:02d} routed to {routed_doc} in {dt:.2f}s")

    out_file = "model_outputs_llama3_routed.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nWrote results to: {out_file}")

if __name__ == "__main__":
    main()
