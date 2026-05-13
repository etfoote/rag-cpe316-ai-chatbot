import json
import time
import os
import re
import csv
from typing import List, Dict, Any

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from groq import Groq, RateLimitError

DB_PATH = "vectorstore"
DATASET_JSON = "stm32_rag_trainset_40q.json"
EMBED_MODEL = "nomic-embed-text"
GROQ_MODEL = "llama-3.3-70b-versatile"
MODEL_LABEL = "llama-3.3-70b-v2"   # bumped so CSVs don't collide with v1 run
TOP_K = 4

# Free tier is 30 RPM. Sleep at least this long between requests to stay under.
MIN_REQUEST_INTERVAL = 2.1  # seconds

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
    """Score-based router with word-boundary matching.

    Fixes vs the previous version:
    - Word-boundary tokenization so 'led' no longer matches 'calLED'
    - Score-based instead of first-match, so DS10198 feature questions
      stop being stolen by RM0351 just because they contain 'adc' or 'usart'
    - Question-style cues ('how many', 'listed for', 'maximum') strongly
      signal datasheet-style questions
    """
    q = question.lower()
    words = set(re.findall(r"[a-z0-9_]+", q))

    def has_phrase(p: str) -> bool:
        return p in q

    score = {"DS10198": 0, "UM1724": 0, "PM0214": 0, "RM0351": 0}

    # === DS10198: STM32L476 datasheet ===
    if "stm32l476" in q:
        score["DS10198"] += 5
    if has_phrase("how many") or has_phrase("listed for") or has_phrase("listed on"):
        score["DS10198"] += 3
    if "maximum" in words or has_phrase("max ") or "capability" in words:
        score["DS10198"] += 2
    for term in ["flash", "sram", "frequency", "mhz", "kbyte", "mbyte",
                 "kbytes", "mbytes", "resolution", "peripherals", "interfaces"]:
        if term in words:
            score["DS10198"] += 2

    # === UM1724: Nucleo-64 board ===
    if "nucleo" in q:
        score["UM1724"] += 5
    if has_phrase("push-button") or has_phrase("push button"):
        score["UM1724"] += 4
    if has_phrase("st-link") or has_phrase("st link"):
        score["UM1724"] += 4
    board_tokens = ["cn1", "cn4", "cn7", "cn10", "jp5", "ld1", "ld2", "ld3",
                    "swd", "swclk", "swdio", "u5v", "led", "leds"]
    for t in board_tokens:
        if t in words:
            score["UM1724"] += 4
    if "morpho" in words or "arduino" in words:
        score["UM1724"] += 4
    if "connector" in words or "jumper" in words or "buttons" in words:
        score["UM1724"] += 2
    if "board" in words or "boards" in words:
        score["UM1724"] += 1

    # === PM0214: Cortex-M4 programming manual ===
    if has_phrase("cortex-m4") or has_phrase("cortex m4") or has_phrase("cortex-m"):
        score["PM0214"] += 4
    arch_tokens = ["msp", "psp", "nvic", "xpsr", "primask", "systick", "thumb"]
    for t in arch_tokens:
        if t in words:
            score["PM0214"] += 5
    arch_phrases = ["stack pointer", "vector table", "exception handler",
                    "control register", "program status", "instruction set",
                    "thread mode", "handler mode"]
    for p in arch_phrases:
        if has_phrase(p):
            score["PM0214"] += 4
    if "exception" in words or "interrupts" in words:
        score["PM0214"] += 2

    # === RM0351: STM32L4 reference manual ===
    register_patterns = ["rcc_", "gpiox_", "_apb1enr", "_apb2enr", "_pupdr",
                         "_moder", "_afrl", "_afrh", "_idr", "_odr"]
    for p in register_patterns:
        if p in q:
            score["RM0351"] += 6
    if "rcc" in words:
        score["RM0351"] += 3
    if "gpio" in words:
        score["RM0351"] += 3
    if has_phrase("bit enables") or has_phrase("setting selects") or has_phrase("alternate function"):
        score["RM0351"] += 4
    rm_specific = ["usart1en", "usart2en", "af0", "af1", "af2", "af3",
                   "af4", "af5", "af6", "af7", "pupdr", "moder", "afrl", "afrh"]
    for t in rm_specific:
        if t in words:
            score["RM0351"] += 5
    # 'register' alone is weak — and 'CONTROL register' is PM0214 territory
    if ("register" in words or "registers" in words) and "control" not in words:
        score["RM0351"] += 1

    best = max(score.items(), key=lambda x: x[1])
    if best[1] == 0:
        return "DS10198"
    return best[0]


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


def call_groq_with_retry(client: Groq, prompt: str, max_retries: int = 5) -> str:
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
            )
            return response.choices[0].message.content.strip()
        except RateLimitError:
            wait = (2 ** attempt) * 2
            print(f"  Rate limited, waiting {wait}s (attempt {attempt+1}/{max_retries})")
            time.sleep(wait)
        except Exception as e:
            print(f"  Error on attempt {attempt+1}: {e}")
            if attempt == max_retries - 1:
                raise
            time.sleep(2)
    raise RuntimeError("Exceeded max retries for Groq call")


def main():
    if not os.path.exists(DATASET_JSON):
        raise FileNotFoundError(f"Missing {DATASET_JSON}")
    if not os.path.isdir(DB_PATH):
        raise FileNotFoundError(f"Missing {DB_PATH}/. Build index first.")
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY environment variable is not set")

    dataset = load_dataset(DATASET_JSON)
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectordb = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    client = Groq()

    rows = []
    last_call_end = 0.0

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

        # Stay under 30 RPM
        since_last = time.time() - last_call_end
        if since_last < MIN_REQUEST_INTERVAL:
            time.sleep(MIN_REQUEST_INTERVAL - since_last)

        t0 = time.time()
        answer = call_groq_with_retry(client, prompt)
        dt = time.time() - t0
        last_call_end = time.time()

        rows.append({
            "question_id": idx,
            "model": MODEL_LABEL,
            "routed_doc": routed_doc,
            "question": question,
            "answer": answer,
            "expected_answer": expected,
            "expected_citation": expected_citation,
            "topk": TOP_K,
            "latency_sec": round(dt, 3),
        })

        print(f"[{MODEL_LABEL}] Q{idx:02d} routed to {routed_doc} in {dt:.2f}s")

    out_file = "model_outputs_groq_routed_v2.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_latency = sum(r["latency_sec"] for r in rows) / len(rows)
    print(f"\nWrote results to: {out_file}")
    print(f"Avg latency: {avg_latency:.2f}s")


if __name__ == "__main__":
    main()
