# STM32 RAG AI Chatbot — CPE 316

A retrieval-augmented generation (RAG) chatbot for querying official STM32 documentation. Built with LangChain, ChromaDB, Ollama, and Streamlit. Developed for CPE 316 at Cal Poly SLO.

---

## What It Does

Ask natural-language questions about STM32L476 hardware and get answers grounded in the official datasheets, with citations pointing to the exact document and page number.

**Supported documents:**
- `DS10198` — STM32L476xx datasheet
- `RM0351` — STM32L4 reference manual
- `UM1724` — STM32 Nucleo-64 boards user manual
- `PM0214` — Cortex-M4 programming manual

**Example questions:**
- "Which GPIO register controls pull-up/pull-down configuration for pins?"
- "Which RCC register bit enables the USART1 peripheral clock?"
- "What are the two stack pointers in Cortex-M4 called?"
- "On the debug connector CN4 (SWD), what is pin 2 used for?"

---

## Requirements

- Python 3.10 or 3.11
- [Ollama](https://ollama.com) installed and running
- The four STM32 PDF documents (see below)

---

## Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/etfoote/rag-cpe316-ai-chatbot.git
cd rag-cpe316-ai-chatbot
```

### 2. Create and activate a virtual environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Mac / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama and pull required models

Download Ollama from [ollama.com](https://ollama.com) and install it.

Then pull the three required models:

```bash
ollama pull llama3
ollama pull mistral
ollama pull nomic-embed-text
```

Make sure Ollama is running before using the app (`ollama serve` if it doesn't start automatically).

### 5. Add the STM32 PDFs

Create a folder called `datasheets/` in the project root and place the four PDFs inside it:

```
datasheets/
  rm0351.pdf        ← STM32L4 reference manual
  ds10198.pdf       ← STM32L476xx datasheet
  um1724.pdf        ← Nucleo-64 user manual
  pm0214.pdf        ← Cortex-M4 programming manual
```

The PDFs are available for free from [st.com](https://www.st.com).

### 6. Edit the data path in `build_index.py`

Open `build_index.py` and update `DATA_PATH` to point to your datasheets folder:

**Windows:**
```python
DATA_PATH = r"C:\path\to\your\datasheets"
```

**Mac / Linux:**
```python
DATA_PATH = "datasheets"
```

### 7. Build the vector index

This only needs to be done once (or whenever you add new documents):

```bash
python build_index.py
```

This will create a `vectorstore/` folder in the project directory. It may take a few minutes.

### 8. Run the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Project Structure

```
rag-cpe316-ai-chatbot/
├── app.py                          # Main Streamlit app
├── build_index.py                  # Builds the ChromaDB vector index from PDFs
├── query.py                        # Simple CLI query script
├── evaluate_models.py              # Evaluation pipeline (llama3 + mistral)
├── evaluate_llama3_routed.py       # Evaluation with document routing
├── evaluate_llama3_gold_doc.py     # Evaluation with gold document retrieval
├── score_models.py                 # Auto-scoring of model outputs
├── auto_score.py                   # Citation and correctness scoring
├── auto_score_routed.py            # Scoring for routed evaluation
├── auto_score_gold_doc.py          # Scoring for gold-doc evaluation
├── stm32_rag_trainset_40q.json     # 40-question evaluation dataset
├── stm32_rag_trainset_40q.csv      # Same dataset in CSV format
├── model_outputs*.csv              # Raw model outputs from evaluation runs
├── model_summary*.csv              # Aggregated metrics per model
├── model_outputs_scored*.csv       # Outputs with auto-scoring applied
├── eval_scoring_template.csv       # Manual scoring template
└── requirements.txt                # Python dependencies
```

---

## Evaluation

The project includes a full evaluation pipeline tested on a 40-question dataset covering all four documents.

To run an evaluation:

```bash
python evaluate_models.py
```

To score the outputs:

```bash
python score_models.py
```

Results are saved to `model_outputs_scored.csv` and `model_summary.csv`.

---

## Notes

- The `vectorstore/` directory is excluded from the repository (it's large and binary). Rebuild it locally with `build_index.py`.
- `pyperclip` is optional — the app works without it, but clipboard copy won't function on some systems.
- Tested with Python 3.10 and 3.11. Python 3.12+ may have compatibility issues with some LangChain dependencies.
