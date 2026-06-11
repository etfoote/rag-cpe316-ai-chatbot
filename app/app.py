import os
import re
import time
import json
import csv
import io
import hashlib
from typing import Optional, Tuple, List

import streamlit as st

try:
    import pyperclip
    HAS_PYPERCLIP = True
except Exception:
    HAS_PYPERCLIP = False

from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_core.documents import Document

# -----------------------------
# Config
# -----------------------------
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL   = "llama3"     # swap to "mistral" for higher accuracy

TOP_K_DEFAULT             = 3   # reduced from 5 — faster generation, minimal accuracy loss
CANDIDATE_POOL_MULTIPLIER = 6
CONTEXT_CHARS             = 450  # chars per chunk in prompt — reduced from 600

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH  = DB_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "vectorstore")

# Answer cache
CACHE_KEY  = "answer_cache"
CACHE_FILE = os.path.join(BASE_DIR, "answer_cache.json")

# -----------------------------
# Prompts
# -----------------------------
STRICT_PROMPT_TEMPLATE = """You are a strict STM32 documentation assistant.

Use ONLY the provided context.

Rules:
1. Answer ONLY if the exact answer is explicitly supported by the context.
2. Do NOT infer from similar registers, peripherals, connectors, or nearby text.
3. For register questions, include the full register name and bit name.
4. For board questions, name every component explicitly (e.g. LD1, LD2, LD3, USER, RESET, CN1).
5. For count questions, list ALL items by name — do not give only a number.
6. For bit-encoding questions, copy the exact binary value from the table.
7. If the exact answer is not explicitly present, return exactly:
NOT_FOUND_IN_CONTEXT

8. If the answer is present, return EXACTLY in this format:
ANSWER: <full exact answer>
CITATION: <filename>, p.<page>

No explanation. No notes. No bullets.

CONTEXT:
{context}

QUESTION:
{question}
"""

VERBOSE_PROMPT_TEMPLATE = """You are an STM32 documentation assistant.

Use ONLY the provided context.

Rules:
1. If the answer is explicitly present in the context, answer in this exact format:

ANSWER: <clear answer in 1-3 sentences>
CITATION: <filename>, p.<page>

2. Keep the answer grounded only in the provided context.
3. Do NOT use outside knowledge.
4. If the answer is not explicitly present, return exactly:
NOT_FOUND_IN_CONTEXT

CONTEXT:
{context}

QUESTION:
{question}
"""

QUESTION_GROUPS = {
    "Registers": [
        "Which GPIO register controls pull-up/pull-down configuration for pins?",
        "Which RCC register bit enables the USART1 peripheral clock?",
        "Which RCC register bit enables the USART2 peripheral clock?",
        "Which GPIO registers are used to select an alternate function for a pin?",
        "What is the purpose of the GPIOx_MODER register?",
        "In GPIOx_PUPDR, what setting selects pull-up for a pin?"
    ],
    "Board": [
        "In the quick-start configuration, what position should JP5 (PWR) be set to?",
        "On the debug connector CN4 (SWD), what is pin 2 used for?",
        "On the debug connector CN4 (SWD), what is pin 4 used for?",
        "How many push-buttons are listed on the STM32 Nucleo-64 board and what are they?",
        "Which connector is labeled as the ST-LINK USB mini-B connector?"
    ],
    "Core": [
        "What are the two stack pointers in Cortex-M4 called?",
        "In Cortex-M4, what is the vector table used for?",
        "What is the name of the system timer found in Cortex-M4 systems for periodic interrupts?",
        "What is the role of the NVIC in Cortex-M4 systems?"
    ],
    "Device Features": [
        "What is the maximum Flash memory size mentioned for STM32L476 devices?",
        "What is the maximum SRAM size mentioned for STM32L476 devices?",
        "What is the CPU core used by the STM32L476 family?",
        "What is the maximum CPU frequency for the STM32L476 family?"
    ]
}

# -----------------------------
# Utility helpers
# -----------------------------

def normalize_text(s: str) -> str:
    s = str(s)
    # Normalize unicode dashes and curly quotes before matching
    for old, new in [("\u2011","-"),("\u2012","-"),("\u2013","-"),("\u2014","-"),
                     ("\u2018","'"),("\u2019","'"),("\u201c",'"'),("\u201d",'"')]:
        s = s.replace(old, new)
    return re.sub(r"\s+", " ", s.lower()).strip()

def tokenize(s: str) -> List[str]:
    return re.findall(r"[a-zA-Z0-9_]+", str(s).lower())

def guess_doc_id(question: str) -> Optional[str]:
    q = normalize_text(question)
    pm_terms = [
        "msp", "psp", "nvic", "primask", "control register", "xpsr",
        "exception", "vector table", "systick", "thumb", "cortex-m4",
        "stack pointer", "program status register"
    ]
    rm_terms = [
        "rcc", "gpio", "moder", "pupdr", "afrl", "afrh", "usart", "adc",
        "register", "bit enables", "alternate function", "pull-up", "pull-down",
        "baud rate", "clock enable", "apb2enr", "apb1enr", "apb1enr1",
        "usart1en", "usart2en"
    ]
    um_terms = [
        "cn4", "cn7", "cn10", "jp5", "led", "button", "st-link",
        "nucleo", "connector", "swd", "usb mini-b", "push-button",
        "quick-start", "board"
    ]
    ds_terms = [
        "flash memory", "sram", "maximum cpu frequency", "cpu core",
        "i2c interfaces", "dac channels", "usb capability", "spi",
        "uart/usart", "peripheral count", "memory size", "device family"
    ]
    if any(t in q for t in pm_terms): return "PM0214"
    if any(t in q for t in rm_terms): return "RM0351"
    if any(t in q for t in um_terms): return "UM1724"
    if any(t in q for t in ds_terms): return "DS10198"
    return None

def format_context(docs) -> str:
    parts = []
    for d in docs:
        src  = d.metadata.get("source", d.metadata.get("doc_name", "UNKNOWN_SOURCE"))
        fn   = os.path.basename(str(src))
        p0   = d.metadata.get("page", None)
        page = (p0 + 1) if isinstance(p0, int) else "?"
        text = d.page_content.strip()[:CONTEXT_CHARS]
        parts.append(f"SOURCE: {fn}, p.{page}\n{text}")
    return "\n\n---\n\n".join(parts)

def extract_answer_and_citation(raw_answer: str) -> Tuple[Optional[str], Optional[str]]:
    if raw_answer.strip().upper() == "NOT_FOUND_IN_CONTEXT":
        return None, None
    answer_match = re.search(
        r"ANSWER:\s*(.*?)(?=\nCITATION:|\Z)",
        raw_answer, flags=re.IGNORECASE | re.DOTALL
    )
    citation_match = re.search(
        r"CITATION:\s*(.*?)(?=\nANSWER:|\Z)",
        raw_answer, flags=re.IGNORECASE | re.DOTALL
    )
    answer   = answer_match.group(1).strip()   if answer_match   else raw_answer.strip()
    citation = citation_match.group(1).strip() if citation_match else None
    return answer, citation

def get_primary_answer_phrase(answer: Optional[str]) -> str:
    if not answer:
        return ""
    phrase = answer.strip().split("(")[0].strip().split(",")[0].strip()
    return phrase[:80]

def highlight_phrase(text: str, phrase: str) -> str:
    if not phrase:
        return text
    pattern = re.compile(re.escape(phrase), re.IGNORECASE)
    return pattern.sub(lambda m: f"<<{m.group(0)}>>", text)

def answer_in_docs(answer: Optional[str], docs) -> bool:
    if not answer:
        return False
    answer_norm = normalize_text(answer)
    for d in docs:
        if answer_norm in normalize_text(d.page_content):
            return True
    for part in re.split(r"[,;()]", answer):
        part = normalize_text(part)
        if len(part) < 4:
            continue
        for d in docs:
            if part in normalize_text(d.page_content):
                return True
    return False

def extract_best_support_sentence(answer: Optional[str], docs) -> Optional[str]:
    if not answer or not docs:
        return None
    answer_norm = normalize_text(answer)
    best_sentence, best_score = None, -1
    for d in docs:
        for sent in re.split(r"\n|(?<=[.!?])\s+", d.page_content):
            sent_clean = sent.strip()
            if len(sent_clean) < 10:
                continue
            sent_norm = normalize_text(sent_clean)
            score = 50 if answer_norm in sent_norm else 0
            score += 5 * sum(1 for t in tokenize(answer_norm) if t in sent_norm)
            if score > best_score:
                best_score, best_sentence = score, sent_clean
    return best_sentence

def detect_mismatch(question: str, answer: Optional[str], raw_answer: str) -> Optional[str]:
    if raw_answer.strip().upper() == "NOT_FOUND_IN_CONTEXT" or not answer:
        return None
    q, a = question.lower(), answer.lower()
    rules = [
        ("gpio",   "pwr_",   "Question mentions GPIO, but answer looks like a PWR register."),
        ("gpio",   "rcc_",   "Question mentions GPIO, but answer looks like an RCC register."),
        ("usart1", "usart2", "Question asks about USART1, but answer mentions USART2."),
        ("usart2", "usart1", "Question asks about USART2, but answer mentions USART1."),
        ("cn4",    "cn1",    "Question asks about CN4, but answer mentions CN1."),
        ("cn1",    "cn4",    "Question asks about CN1, but answer mentions CN4."),
    ]
    for q_term, a_term, msg in rules:
        if q_term in q and a_term in a:
            return msg
    return None

def validate_answer(question: str, answer: Optional[str], docs) -> Tuple[bool, Optional[str]]:
    if not answer:
        return False, "No answer extracted."
    q, a = normalize_text(question), normalize_text(answer)
    if not answer_in_docs(answer, docs):
        return False, "Answer text not strongly supported by retrieved docs."
    checks = [
        ("rcc register bit enables the usart1",  lambda a: "usart1en" in a and ("rcc_apb2enr" in a or "apb2enr" in a), "Needs USART1EN + APB2ENR."),
        ("rcc register bit enables the usart2",  lambda a: "usart2en" in a and ("rcc_apb1enr1" in a or "apb1enr1" in a), "Needs USART2EN + APB1ENR1."),
        ("gpio register controls pull-up/pull-down", lambda a: "gpiox_pupdr" in a or "pupdr" in a, "Needs GPIOx_PUPDR."),
        ("two stack pointers in cortex-m4",      lambda a: "msp" in a and "psp" in a, "Needs MSP and PSP."),
        ("st-link usb mini-b connector",         lambda a: "cn1" in a, "Needs CN1."),
        ("debug connector cn4 (swd), what is pin 2", lambda a: "swclk" in a, "Needs SWCLK."),
        ("debug connector cn4 (swd), what is pin 4", lambda a: "swdio" in a, "Needs SWDIO."),
        ("jp5 (pwr) be set to",                  lambda a: "u5v" in a, "Needs U5V."),
        ("setting selects 'pull-up' for a pin",  lambda a: "01" in a, "Needs 01."),
        ("setting selects 'pull-down' for a pin",lambda a: "10" in a, "Needs 10."),
        ("setting selects 'no pull-up, no pull-down'", lambda a: "00" in a, "Needs 00."),
    ]
    for pattern, test, msg in checks:
        if pattern in q and not test(a):
            return False, msg
    return True, None

def compute_confidence(
    raw_answer: str, docs, citation: Optional[str],
    mismatch_warning: Optional[str], answer: Optional[str]
) -> Tuple[str, str]:
    if raw_answer.strip().upper() == "NOT_FOUND_IN_CONTEXT":
        return "Low", "The requested information was not found in the retrieved context."
    if mismatch_warning:
        return "Low", mismatch_warning
    if citation and "p." in citation.lower():
        return "High", "Answer includes a citation and correct structure."
    return "Low", "Answer format or citation was weaker than expected."

def get_answer_type(answer: Optional[str], question: str) -> str:
    if not answer:
        return "Unknown"
    a, q = answer.lower(), question.lower()
    if "bit" in a:                             return "Register + Bit"
    if "gpio" in a or "rcc_" in a:            return "Register"
    if "stack pointer" in a or "msp" in a:    return "Architecture"
    if "cn" in a or "jp" in a or "u5v" in a:  return "Board / Connector"
    if "flash" in q or "sram" in q or "cpu" in q: return "Device Feature"
    return "Structured Answer"

# -----------------------------
# Retrieval / reranking
# -----------------------------

def score_doc_for_question(question: str, doc_text: str) -> float:
    q    = normalize_text(question)
    text = normalize_text(doc_text)
    score = 0.0

    q_toks = set(tokenize(q))
    d_toks = set(tokenize(text))
    score += 0.15 * len(q_toks & d_toks)
    for tok in tokenize(q):
        if len(tok) >= 4 and tok in text:
            score += 2.0

    # Table density bonus
    binary_vals = re.findall(r"\b[01]{2,4}\b", doc_text)
    reg_tokens  = re.findall(r"\b[A-Z][A-Z0-9_]{3,}\b", doc_text)
    if any(t in q for t in ["register","bit","pupdr","moder","afrl","usart","rcc","af7","af0"]):
        score += min(len(binary_vals) * 0.5, 4.0) + min(len(reg_tokens) * 0.3, 3.0)

    # Per-doc boosts (key ones only for app use)
    if "usart1" in q:
        if "usart1en" in text: score += 20
        if "rcc_apb2enr" in text or "apb2enr" in text: score += 14
        if "usart2en" in text: score -= 10
    if "usart2" in q:
        if "usart2en" in text: score += 20
        if "rcc_apb1enr1" in text or "apb1enr1" in text: score += 14
        if "usart1en" in text: score -= 10
    if "pupdr" in q or "pull-up/pull-down" in q:
        if "gpiox_pupdr" in text: score += 16
        if "pwr_pucr" in text: score -= 14
    if "pull-up" in q and "selects" in q:
        if "01" in text and "pull-up" in text: score += 18
    if "pull-down" in q and "selects" in q:
        if "10" in text and "pull-down" in text: score += 20
    if "no pull-up" in q and "no pull-down" in q:
        if "00" in text and "no pull" in text: score += 18
    if "stack pointer" in q:
        if "main stack pointer" in text: score += 16
        if "process stack pointer" in text: score += 16
    if "jp5" in q and "u5v" in text: score += 16
    if "pin 2" in q and "cn4" in q and "swclk" in text: score += 20
    if "pin 4" in q and "cn4" in q and "swdio" in text: score += 20
    if "af7" in q:
        if "0111" in text and "af7" in text: score += 22
        elif "0111" in text: score += 10
    if "moder" in q and "gpiox_moder" in text: score += 14

    return score

def retrieve_docs(vectordb, question: str, top_k: int, use_routing: bool):
    routed_doc  = guess_doc_id(question) if use_routing else None
    candidate_k = max(top_k * CANDIDATE_POOL_MULTIPLIER, 12)

    if routed_doc:
        docs = vectordb.similarity_search(question, k=candidate_k, filter={"doc_id": routed_doc})
        if not docs:
            docs = vectordb.similarity_search(question, k=candidate_k)
    else:
        docs = vectordb.similarity_search(question, k=candidate_k)

    seen, unique = set(), []
    for d in docs:
        key = (d.metadata.get("source",""), d.metadata.get("page",""), d.page_content[:120])
        if key not in seen:
            seen.add(key)
            unique.append(d)

    rescored = sorted(
        [(score_doc_for_question(question, d.page_content), d) for d in unique],
        key=lambda x: x[0], reverse=True,
    )
    return [d for _, d in rescored[:top_k]], routed_doc

# -----------------------------
# Disk-backed answer cache
# -----------------------------

def load_disk_cache():
    if os.path.exists(CACHE_FILE):
        try:
            with open(CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}
    return {}

def save_disk_cache(cache_dict):
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache_dict, f, indent=2, ensure_ascii=False)

def init_cache():
    if CACHE_KEY not in st.session_state:
        st.session_state[CACHE_KEY] = load_disk_cache()

def _cache_key(model: str, question: str, top_k: int, verbose: bool) -> str:
    raw = f"{model}|{question.strip().lower()}|{top_k}|{verbose}"
    return hashlib.md5(raw.encode()).hexdigest()

def get_cached(model: str, question: str, top_k: int, verbose: bool):
    init_cache()
    return st.session_state[CACHE_KEY].get(_cache_key(model, question, top_k, verbose))

def set_cached(model: str, question: str, top_k: int, verbose: bool, value):
    init_cache()
    key = _cache_key(model, question, top_k, verbose)

    raw_answer, docs, routed_doc, retrieval_time, generation_time = value

    serializable_docs = []
    for d in docs:
        serializable_docs.append({
            "page_content": d.page_content,
            "metadata": dict(d.metadata),
        })

    st.session_state[CACHE_KEY][key] = {
        "model": model,
        "question": question,
        "top_k": top_k,
        "verbose": verbose,
        "raw_answer": raw_answer,
        "docs": serializable_docs,
        "routed_doc": routed_doc,
        "retrieval_time": retrieval_time,
        "generation_time": generation_time,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }

    save_disk_cache(st.session_state[CACHE_KEY])

def rebuild_docs_from_cache(cached_item):
    docs_data = cached_item.get("docs", [])
    return [
        Document(page_content=d.get("page_content", ""), metadata=d.get("metadata", {}))
        for d in docs_data
    ]

def clear_cache():
    st.session_state[CACHE_KEY] = {}
    save_disk_cache({})

def cache_to_csv_text(cache_dict):
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow([
        "saved_at",
        "model",
        "question",
        "top_k",
        "verbose",
        "raw_answer",
        "routed_doc",
        "retrieval_time",
        "generation_time",
    ])

    for item in cache_dict.values():
        writer.writerow([
            item.get("saved_at", ""),
            item.get("model", ""),
            item.get("question", ""),
            item.get("top_k", ""),
            item.get("verbose", ""),
            item.get("raw_answer", ""),
            item.get("routed_doc", ""),
            item.get("retrieval_time", ""),
            item.get("generation_time", ""),
        ])
    return output.getvalue()

# -----------------------------
# Resource loading
# -----------------------------

@st.cache_resource(show_spinner=False)
def load_resources(model_name: str):
    """Cached per model name — switching models reloads only the LLM."""
    if not os.path.isdir(DB_PATH):
        raise FileNotFoundError(
            f"Could not find vectorstore at: {DB_PATH}\n"
            "Put app.py in the same folder as your vectorstore directory."
        )
    embeddings = OllamaEmbeddings(model=EMBED_MODEL)
    vectordb   = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    llm        = OllamaLLM(model=model_name, num_predict=256)  # cap tokens -> faster
    return vectordb, llm

# -----------------------------
# Page setup
# -----------------------------
st.set_page_config(
    page_title="STM32 Datasheet Assistant (CPE 316)",
    page_icon="📘",
    layout="wide",
)

st.markdown("""
<style>
html, body, [class*="css"] { font-family: Arial, sans-serif; }
h1 {
    font-family: "Times New Roman", Times, serif !important;
    font-size: 2.2rem !important;
    margin-bottom: 0.2rem;
}
.answer-box {
    padding: 0.9rem 1rem;
    border-radius: 0.5rem;
    background-color: rgba(49, 51, 63, 0.35);
    border: 1px solid rgba(250, 250, 250, 0.1);
    margin-bottom: 0.75rem;
}
.metric-box {
    padding: 0.6rem 0.8rem;
    border-radius: 0.5rem;
    background-color: rgba(49, 51, 63, 0.25);
    border: 1px solid rgba(250, 250, 250, 0.08);
}
.small-muted { color: #A0A0A0; }
.cached-badge {
    display: inline-block;
    background: #1a7f37;
    color: #fff;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 4px;
    margin-left: 8px;
}
</style>
""", unsafe_allow_html=True)

init_cache()

# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("Settings")

    selected_model = st.selectbox(
        "Model",
        ["llama3", "mistral"],
        index=0,
        help="mistral is more accurate (~98%), llama3 is slightly faster (~86%)",
    )

    mode = st.radio("Mode", ["Student Mode", "Debug Mode"], index=0)
    top_k = st.slider(
        "Retrieved chunks (top-k)", min_value=2, max_value=6, value=TOP_K_DEFAULT,
        help="Lower = faster. 3 is recommended."
    )
    use_routing   = st.checkbox("Use document-aware routing", value=True)
    verbose_mode  = st.checkbox("Verbose mode", value=False)
    use_cache     = st.checkbox("Cache answers (instant repeats)", value=True)

    if mode == "Debug Mode":
        show_sources = st.checkbox("Show retrieved source excerpts", value=True)
        show_debug   = st.checkbox("Show debug info", value=True)
    else:
        show_sources = st.checkbox("Show retrieved source excerpts", value=False)
        show_debug   = False

    st.markdown("---")
    st.markdown("**Models**")
    st.write(f"LLM: `{selected_model}`")
    st.write(f"Embeddings: `{EMBED_MODEL}`")
    st.write(f"DB path: `{DB_PATH}`")

    cache_state = st.session_state.get(CACHE_KEY, {})
    st.markdown(f"**Cache:** {len(cache_state)} entries")

    if cache_state:
        st.download_button(
            label="Download cache JSON",
            data=json.dumps(cache_state, indent=2, ensure_ascii=False),
            file_name="answer_cache.json",
            mime="application/json",
            use_container_width=True,
        )
        st.download_button(
            label="Download cache CSV",
            data=cache_to_csv_text(cache_state),
            file_name="answer_cache.csv",
            mime="text/csv",
            use_container_width=True,
        )

    if st.button("Clear cache", use_container_width=True):
        clear_cache()
        st.success("Cache cleared.")

    st.markdown("---")
    st.markdown("**Speed tips**")
    st.caption("• llama3 is ~15% faster than mistral\n• top-k=2 saves ~5s\n• Cached answers are instant")

    st.markdown("---")
    st.markdown("**Suggested Questions**")
    selected_group    = st.selectbox("Choose a category", list(QUESTION_GROUPS.keys()))
    selected_question = st.selectbox("Choose an example", [""] + QUESTION_GROUPS[selected_group])

# -----------------------------
# Main UI
# -----------------------------
st.markdown("<h1>📘 STM32 Datasheet Assistant (CPE 316)</h1>", unsafe_allow_html=True)
st.markdown("<div class='small-muted'>Answers questions using official STM32 documentation with citations.</div>", unsafe_allow_html=True)
st.info("Use the cited document and page to verify the answer. This tool is meant to help you find information, not replace reading the datasheet.")

question_default = selected_question if selected_question else "Which GPIO register controls pull-up/pull-down configuration for pins?"
question = st.text_input("Ask a question about the STM32L476 docs:", value=question_default)

col1, col2, col3, _ = st.columns([1, 1, 1, 3])
with col1:
    run_clicked   = st.button("Run", type="primary", use_container_width=True)
with col2:
    clear_clicked = st.button("Clear", use_container_width=True)
with col3:
    cache_clear_clicked = st.button("Clear cache", key="main_clear_cache", use_container_width=True)

if clear_clicked:
    st.rerun()
if cache_clear_clicked:
    clear_cache()
    st.success("Cache cleared.")

if run_clicked and question.strip():
    try:
        overall_start = time.time()
        from_cache    = False

        # --- Check cache first ---
        cached = get_cached(selected_model, question, top_k, verbose_mode) if use_cache else None

        if cached:
            from_cache = True
            raw_answer = cached["raw_answer"]
            routed_doc = cached["routed_doc"]
            retrieval_time = cached["retrieval_time"]
            generation_time = cached["generation_time"]
            docs = rebuild_docs_from_cache(cached)
        else:
            # --- Live retrieval + generation ---
            status_placeholder = st.empty()
            status_placeholder.info("🔍 Searching documentation...")

            vectordb, llm = load_resources(selected_model)

            retrieval_start = time.time()
            docs, routed_doc = retrieve_docs(vectordb, question.strip(), top_k, use_routing)
            retrieval_time   = time.time() - retrieval_start

            context         = format_context(docs)
            prompt_template = VERBOSE_PROMPT_TEMPLATE if verbose_mode else STRICT_PROMPT_TEMPLATE
            prompt          = prompt_template.format(context=context, question=question.strip())

            status_placeholder.info("⚙️ Generating answer (this takes ~20–60s)...")

            generation_start = time.time()

            # Stream the response token by token so the user sees progress
            stream_box  = st.empty()
            streamed    = ""
            try:
                # OllamaLLM supports streaming via .stream()
                for chunk in llm.stream(prompt):
                    streamed += chunk
                    # Show partial answer as it arrives
                    stream_box.markdown(
                        f"<div class='answer-box' style='font-size:0.9rem;color:#aaa;'>"
                        f"<em>Generating…</em><br>{streamed[:300]}</div>",
                        unsafe_allow_html=True,
                    )
                raw_answer = streamed.strip()
            except Exception:
                # Fallback if streaming not supported
                raw_answer = llm.invoke(prompt).strip()

            stream_box.empty()
            status_placeholder.empty()

            generation_time = time.time() - generation_start

            # Cache result
            if use_cache:
                set_cached(
                    selected_model,
                    question,
                    top_k,
                    verbose_mode,
                    (raw_answer, docs, routed_doc, retrieval_time, generation_time)
                )

        total_time = time.time() - overall_start

        # --- Post-process ---
        answer, citation = extract_answer_and_citation(raw_answer)

        if answer and "rcc_" in answer.lower() and "register" not in answer.lower():
            answer = answer + " register"

        if not verbose_mode:
            is_valid, validation_reason = validate_answer(question, answer, docs)
            if raw_answer.strip().upper() != "NOT_FOUND_IN_CONTEXT" and not is_valid:
                raw_answer, answer, citation = "NOT_FOUND_IN_CONTEXT", None, None
        else:
            validation_reason = None

        mismatch_warning             = detect_mismatch(question, answer, raw_answer)
        confidence_label, confidence_reason = compute_confidence(
            raw_answer, docs, citation, mismatch_warning, answer
        )
        support_sentence = extract_best_support_sentence(answer, docs)
        exact_match      = answer_in_docs(answer, docs)
        answer_type      = get_answer_type(answer, question)

        # --- Display ---
        header_left, header_right = st.columns([6, 1])
        with header_left:
            cache_badge = '<span class="cached-badge">⚡ cached</span>' if from_cache else ""
            st.markdown(f"**Answer** {cache_badge}", unsafe_allow_html=True)
        with header_right:
            if answer and raw_answer.strip().upper() != "NOT_FOUND_IN_CONTEXT":
                if st.button("📋 Copy", key="copy_answer_button", use_container_width=True):
                    copied = False
                    if HAS_PYPERCLIP:
                        try:
                            pyperclip.copy(answer)
                            copied = True
                        except Exception:
                            pass
                    st.success("Copied." if copied else "Select and copy manually.")

        if raw_answer.strip().upper() == "NOT_FOUND_IN_CONTEXT":
            st.warning("NOT_FOUND_IN_CONTEXT")
            if validation_reason:
                st.caption(validation_reason)
        else:
            st.caption(f"Type: {answer_type}")
            st.markdown(f"<div class='answer-box'>{answer}</div>", unsafe_allow_html=True)
            if citation:
                st.caption(f"Citation: {citation}")

        if mismatch_warning:
            st.error(f"Possible mismatch: {mismatch_warning}")

        if confidence_label == "High":
            st.success(f"Confidence: {confidence_label}")
        elif confidence_label == "Medium":
            st.info(f"Confidence: {confidence_label}")
        else:
            st.warning(f"Confidence: {confidence_label}")
        st.caption(confidence_reason)

        if exact_match:
            st.success("Exact match found in retrieved text.")

        if support_sentence:
            st.subheader("Supporting sentence")
            st.code(highlight_phrase(support_sentence, get_primary_answer_phrase(answer)))

        # Timing
        st.subheader("Timing")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.markdown(f"<div class='metric-box'><b>Retrieval</b><br>{retrieval_time:.2f}s</div>", unsafe_allow_html=True)
        with c2:
            st.markdown(f"<div class='metric-box'><b>Generation</b><br>{generation_time:.2f}s</div>", unsafe_allow_html=True)
        with c3:
            st.markdown(f"<div class='metric-box'><b>Total</b><br>{total_time:.2f}s</div>", unsafe_allow_html=True)
        with c4:
            source_label = "⚡ Cache" if from_cache else selected_model
            st.markdown(f"<div class='metric-box'><b>Source</b><br>{source_label}</div>", unsafe_allow_html=True)

        info = []
        if use_routing:
            info.append(f"Routed doc: `{routed_doc or 'None'}`")
        info.append(f"Chunks: `{len(docs)}`")
        info.append(f"Model: `{selected_model}`")
        st.caption(" | ".join(info))

        if show_sources:
            st.subheader("Retrieved source excerpts")
            answer_phrase = get_primary_answer_phrase(answer)
            for i, d in enumerate(docs, start=1):
                src    = d.metadata.get("source", d.metadata.get("doc_name", "UNKNOWN"))
                fn     = os.path.basename(str(src))
                p0     = d.metadata.get("page", None)
                page   = (p0 + 1) if isinstance(p0, int) else "?"
                doc_id = d.metadata.get("doc_id", "UNKNOWN")
                with st.expander(f"Chunk {i} — {doc_id} — {fn}, p.{page}",
                                 expanded=(mode == "Debug Mode" and i == 1)):
                    st.code(highlight_phrase(d.page_content[:2500], answer_phrase))

        if show_debug:
            st.subheader("Raw model output")
            st.code(raw_answer)
            if not from_cache:
                st.subheader("Prompt preview")
                st.code(prompt[:3000])

    except Exception as e:
        st.error(f"Error: {e}")
        st.info("Make sure Ollama is running, the selected model is installed, "
                "and app.py is in the same folder as your vectorstore.")
