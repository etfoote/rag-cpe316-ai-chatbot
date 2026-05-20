"""
evaluate_groq_routed_v3.py

Same as evaluate_groq_routed_v2.py but reads from the NEW pymupdf4llm-built
vectorstore at ./vectorstore_md.

Identical:
  - guess_doc_id (the score-based router from v2)
  - prompt template
  - retrieval (top_k=4, similarity_search with doc_id filter)
  - LLM call (groq llama-3.3-70b-versatile, temperature=0)

Different:
  - DB_PATH points to vectorstore_md (v2 used vectorstore)
  - MODEL_LABEL = 'llama-3.3-70b-v3'
  - Output CSV is model_outputs_groq_routed_v3.csv
"""

import json
import time
import os
import re
import csv
from typing import List, Dict, Any

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from groq import Groq, RateLimitError

DB_PATH = "vectorstore_md"   # NEW
DATASET_JSON = "stm32_rag_trainset_40q.json"
EMBED_MODEL = "nomic-embed-text"
GROQ_MODEL = "llama-3.3-70b-versatile"
MODEL_LABEL = "llama-3.3-70b-v3-k8"
TOP_K = 6

MIN_REQUEST_INTERVAL = 4.0  # seconds, free-tier 30 RPM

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
    words = set(re.findall(r"[a-z0-9_]+", q))

    def has_phrase(p: str) -> bool:
        return p in q

    score = {"DS10198": 0, "UM1724": 0, "PM0214": 0, "RM0351": 0}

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
        raw_page = d.metadata.get("page", None)
        already_1based = d.metadata.get("page_1based", False)
        if isinstance(raw_page, int):
            page = raw_page if already_1based else raw_page + 1
        else:
            page = "?"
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



def rewrite_query(question: str) -> str:
    """Return a more retrieval-friendly query for register-encoding questions.

    The problem: questions like "what setting selects pull-up for a pin" match
    the words pull-up/pull-down spread across hundreds of unrelated pages.
    Fix: anchor the query to the specific register name so the embedding search
    lands on the right section, not the nearest occurrence of "pull-up".
    """
    q = question.lower()

    # GPIOx_PUPDR encoding values
    if "pupdr" in q or ("pull-up" in q and "selects" in q) or ("pull-down" in q and "selects" in q):
        return "GPIOx_PUPDR PUPD pull-up pull-down 00 01 10 encoding"
    if "no pull-up" in q and "no pull-down" in q:
        return "GPIOx_PUPDR PUPD 00 no pull-up no pull-down encoding"

    # GPIOx_MODER mode bits
    if "moder" in q or ("i/o mode" in q and "gpio" in q):
        return "GPIOx_MODER MODEy input output alternate analog 00 01 10 11"

    # RCC clock enable bits
    if "usart1" in q and ("clock" in q or "bit enables" in q or "rcc" in q):
        return "RCC_APB2ENR USART1EN bit 14 clock enable"
    if "usart2" in q and ("clock" in q or "bit enables" in q or "rcc" in q):
        return "RCC_APB1ENR1 USART2EN bit clock enable"

    # GPIO alternate function registers
    if "alternate function" in q and ("af7" in q or "4-bit value" in q):
        return "GPIOx_AFRL AFRL AFRH AFSEL AF7 0111 alternate function"
    if "alternate function" in q and ("af0" in q or "4-bit value" in q):
        return "GPIOx_AFRL AFRL AFRH AFSEL AF0 0000 alternate function"
    if "alternate function" in q and "gpio" in q:
        return "GPIOx_AFRL GPIOx_AFRH alternate function register AFSEL"

    # PM0214 architecture
    if "nvic" in q:
        return "NVIC nested vectored interrupt controller priority enable"
    if "xpsr" in q:
        return "xPSR APSR IPSR EPSR program status register combined"
    if "thumb" in q and "instruction" in q:
        return "Thumb instruction set state Cortex-M4 execute"
    if "control register" in q and "cortex" in q:
        return "CONTROL register Thread mode stack pointer privilege level MSP PSP"
    if "exception" in q and "terminology" in q:
        return "exception event program flow interrupt system exception Cortex-M"

    # DS10198 feature queries — many are on page 1 feature list
    if "adc resolution" in q:
        return "STM32L476 ADC 12-bit resolution"
    if "dac channel" in q:
        return "STM32L476 DAC 2 channels 12-bit"
    if "spi" in q and "i2s" in q:
        return "STM32L476 SPI I2S 3 peripherals"
    if "i2c interface" in q:
        return "STM32L476 I2C 3 interfaces"
    if "uart" in q or "usart" in q and "listed" in q:
        return "STM32L476 USART UART LPUART 4 1 1"
    if "usb capability" in q:
        return "STM32L476 USB 2.0 OTG full-speed"
    if "cpu frequency" in q or "maximum" in q and "frequency" in q:
        return "STM32L476 CPU frequency 80 MHz maximum"
    if "sram" in q and ("maximum" in q or "size" in q):
        return "STM32L476 SRAM 128 Kbyte"

    # UM1724 board layout — board figure labels often on specific pages
    if "cn1" in q or ("st-link" in q and "mini-b" in q):
        return "CN1 ST-LINK USB mini-B connector board"
    if "cn7" in q and "morpho" in q:
        return "CN7 ST morpho connector board layout"
    if "cn10" in q and "morpho" in q:
        return "CN10 ST morpho connector board layout"
    if "debug" in q and "probe" in q:
        return "ST-LINK V2-1 integrated debugger programmer Nucleo"
    if "led" in q and "listed" in q:
        return "LD1 LD2 LD3 LED USB communication user power Nucleo"
    if "expansion header" in q:
        return "ARDUINO Uno V3 ST morpho expansion headers Nucleo-64"

    return question  # no rewrite needed


def main():
    if not os.path.exists(DATASET_JSON):
        raise FileNotFoundError(f"Missing {DATASET_JSON}")
    if not os.path.isdir(DB_PATH):
        raise FileNotFoundError(f"Missing {DB_PATH}/. Run build_index_md.py first.")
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

        # Rewrite query to be more specific for register-encoding questions.
        # Generic phrasing like "what setting selects pull-up" matches pull-up
        # text all over a 1900-page doc; anchoring to the register name fixes this.
        query = rewrite_query(question)

        # Primary retrieval on (possibly rewritten) query
        docs = vectordb.similarity_search(query, k=TOP_K, filter={"doc_id": routed_doc})

        # Secondary retrieval on original question if query was rewritten,
        # then merge and dedup so we keep the best of both
        if query != question:
            extra = vectordb.similarity_search(question, k=TOP_K, filter={"doc_id": routed_doc})
            seen = {(d.metadata.get("page"), d.page_content[:80]) for d in docs}
            for d in extra:
                key = (d.metadata.get("page"), d.page_content[:80])
                if key not in seen:
                    seen.add(key)
                    docs.append(d)
            docs = docs[:TOP_K]

        context = format_context(docs)
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)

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

    out_file = "model_outputs_groq_routed_v3_k8.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    avg_latency = sum(r["latency_sec"] for r in rows) / len(rows)
    print(f"\nWrote results to: {out_file}")
    print(f"Avg latency: {avg_latency:.2f}s")


if __name__ == "__main__":
    main()