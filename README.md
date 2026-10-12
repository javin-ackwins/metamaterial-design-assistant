# Metamaterial Design Assistant

An LLM agent that helps design vibration-isolating metamaterials. It combines **retrieval-augmented generation (RAG) over 37 research papers** with **physics-based tools**: a Bloch-wave band-structure solver validated against published equations, and NSGA-II multi-objective inverse design. Served as a REST API (FastAPI) with a chat UI (Streamlit), packaged with Docker, and evaluated systematically at every stage.

![Demo](docs/demo.gif)
<!-- Record a short demo (see "Demo" below) and save it as docs/demo.gif -->

---

## What it does

Ask in plain English; the agent decides which tools to use.

| You ask | The agent | Example |
|---|---|---|
| A question about the literature | searches the papers and answers with citations (author, year, page) | *"Why are low-frequency band gaps hard to achieve with Bragg scattering?"* |
| For the band gap of a specific lattice | runs the Bloch-wave solver and plots the dispersion diagram | *"Band gap of a diatomic chain with m1 = 2 kg, m2 = 1 kg, k = 1000 N/m?"* |
| For a design that blocks a frequency range | runs NSGA-II and returns Pareto-optimal designs | *"Design an inertial amplification lattice that blocks 2.5 to 3.5 Hz."* |
| Which mechanism is better | designs both, compares them, and explains why from the literature | *"Is local resonance or inertial amplification lighter for 2.5-3.5 Hz, and why?"* |

Example result: to block 2.5-3.5 Hz, the lightest local-resonator design needs **85% added mass**, while inertial amplification needs **13%** (with ideal lever joints), reproducing the central claim of the inertial amplification literature. With a realistic joint stiffness of 20 N/m the advantage disappears (87%), as Banerjee et al. (2021) warn.

---

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit chat UI]
    UI -->|HTTP| API[FastAPI REST API]
    API --> AG[Tool-calling agent<br/>Gemini]
    AG --> T1[search_papers]
    AG --> T2[compute_band_structure]
    AG --> T3[design_lattice]
    AG --> T4[compare_mechanisms]
    T1 --> R[Retriever<br/>bge-base + ChromaDB]
    R --> DB[(37 papers<br/>2,825 chunks)]
    T2 --> S[Bloch-wave solver<br/>NumPy / SciPy]
    T3 --> O[NSGA-II<br/>pymoo]
    T4 --> O
    O --> S
```

**Ingestion pipeline:** PDFs → text extraction (PyMuPDF) → cleaning (headers, references, duplicates, ligature repair) → chunking (1,000 characters, 200 overlap) → embeddings (BAAI/bge-base-en-v1.5) → ChromaDB.

**Agent:** a hand-written tool-calling loop (LLM → tool calls → tool results → LLM, up to 6 steps) with conversation memory. Tools return errors as messages instead of crashing, so the agent can correct itself.

---

## Results

All numbers come from the evaluation scripts in `src/eval/`; every experiment is logged in `data/eval/*.csv`.

### 1. Retrieval (23 test questions with expert-labelled source papers)

| Experiment | Hit@3 | Hit@6 | MRR | Recall | Papers / query |
|---|---|---|---|---|---|
| Baseline (bge-small, pypdf) | 91.3% | 95.7% | 0.851 | 82.3% | 2.70 |
| + max 2 chunks per paper | 91.3% | 95.7% | 0.851 | 87.4% | 4.17 |
| + cleaning (headers, duplicates) | 91.3% | 95.7% | 0.828 | 86.5% | 4.04 |
| + larger embedding model (bge-base) | 91.3% | 95.7% | 0.830 | 88.7% | 4.30 |
| **+ PyMuPDF text extraction** | **100%** | **100%** | **0.942** | **91.7%** | 4.26 |

### 2. Answer quality (LLM-as-a-judge; 23 answerable + 5 unanswerable questions)

| Setting | Overall correct | Faithfulness | Unanswerable refused | Answerable wrongly refused |
|---|---|---|---|---|
| **Final: max 2 chunks/paper, k = 6, strict prompt** | **56.5%** | **100%** | **100%** | 26.1% |
| Max 1 chunk/paper | 50.0% | 93.8% | 100% | 30.4% |
| Prompt allowing partial answers | 47.8% | 73.9% | 100% | 0.0% |
| k = 8 excerpts | 56.5% | 97.2% | 100% | 21.7% |

*Overall correct* counts refusals of answerable questions as wrong. Answering LLM and judge: Gemini Flash Lite.

### 3. Agent (15 test prompts across literature, computation, design, comparison, missing information and out-of-scope)

| Version | Tool choice | Arguments | Number fidelity | Asks for missing values |
|---|---|---|---|---|
| v1: system prompt rules | 80.0% | 100% | 99.6% | 0/1 |
| v2: more prompt rules | 73.3% | 100% | 99.3% | 0/1 |
| **v3: instructions in tool descriptions and error messages (avg. of 2 runs)** | **90.0%** | **94.4%** | **99.4%** | 1/2 runs |

*Number fidelity* = share of numbers in the answer that can be traced to a tool result or the user's prompt.

### 4. Physics tools

- **46 automated tests** (pytest): solver, design tool, agent tools, agent loop and API.
- The dispersion solver is checked against closed-form results (diatomic chain) and against equations from **Banerjee, Adhikari & Hussein (2021)**: Eqs. 2, 10, 11, 16 and 17, including their Fig. 6 parameters.

---

## Key findings

1. **The biggest retrieval gain came from fixing the data, not the model.** Per-question error analysis showed that one PDF reader merged words in two papers (98% and 93% of their chunks, e.g. "dimensionalphononiccrystals"). Switching to PyMuPDF raised MRR from 0.83 to 0.94.
2. **Retrieval metrics can mislead.** One chunk per paper scored best on paper-level recall, but end-to-end answer evaluation showed it gave the LLM too little detail (50.0% vs 56.5% overall correct).
3. **Refusals vs. hallucinations is a real trade-off.** Allowing partial answers removed all false refusals but dropped faithfulness from 100% to 74%: the model filled gaps with unsupported claims. The strict prompt was kept.
4. **Put instructions where the decision is made.** System-prompt rules changed a small model's behaviour little and inconsistently; the same guidance in tool descriptions and error messages raised tool-choice accuracy from 73-80% to 90%.
5. **Optimisers exploit model assumptions.** NSGA-II first found a 5%-added-mass design by pushing the lever angle to 3° with perfectly rigid joints; adding 5% joint stiffness made its gap collapse. The design space and the reported assumptions were changed accordingly.
6. **Check convergence and noise.** A too-small NSGA-II budget made inertial amplification look 4x heavier than it is; on 15-23 questions, a single question moving changes averages by 4-7 points, so small differences were treated as noise.

---

## Tech stack

| Area | Tools |
|---|---|
| LLM and agent | Gemini (LangChain), hand-written tool-calling loop, Pydantic tool schemas |
| RAG | PyMuPDF, LangChain text splitters, sentence-transformers (bge-base-en-v1.5), ChromaDB |
| Physics and optimisation | NumPy, SciPy (Bloch-wave eigenvalue solver), pymoo (NSGA-II), Matplotlib |
| Evaluation | Custom retrieval metrics (Hit@k, MRR, recall), LLM-as-a-judge, agent tool/argument checks |
| Serving | FastAPI, Uvicorn, Streamlit |
| Engineering | pytest (46 tests), Docker, Docker Compose, Git |

---

## Project structure

```
metamaterial-design-assistant/
├── src/
│   ├── ingestion/ingest.py        # PDF -> clean text -> chunks
│   ├── rag/                       # config, vector index, retriever, RAG question answering
│   ├── tools/                     # band-structure solver, NSGA-II design, agent tool wrappers
│   ├── agent/agent.py             # tool-calling agent
│   ├── api/main.py                # FastAPI app
│   ├── ui/app.py                  # Streamlit chat UI
│   └── eval/                      # retrieval, answer and agent evaluation
├── tests/                         # 46 pytest tests
├── data/
│   ├── papers_catalog.csv         # paper metadata (PDFs are not included)
│   └── eval/                      # test sets and experiment logs
├── Dockerfile, Dockerfile.ui, docker-compose.yml
└── requirements.txt
```

---

## How to run

**Prerequisites:** Python 3.11+, a Google AI Studio API key, and your own PDFs. The research papers are copyrighted and are not included in this repository; add your own to `data/papers/` and list them in `data/papers_catalog.csv`.

### Locally

```bash
python -m venv .venv
.venv\Scripts\activate                 # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

# API key
echo GOOGLE_API_KEY=your_key_here > .env

# Build the knowledge base (once)
python src/ingestion/ingest.py
python -m src.rag.build_index

# Run the API (terminal 1) and the chat UI (terminal 2)
uvicorn src.api.main:app
streamlit run src/ui/app.py
```

Chat UI: http://localhost:8501 · API docs: http://localhost:8000/docs

### With Docker

Build the knowledge base locally first (the `chroma_db/` folder is mounted into the container), then:

```bash
docker compose up --build
```

### Tests and evaluation

```bash
python -m pytest tests -v                                 # 46 tests, no API key needed
python -m src.eval.eval_retrieval --label my_run          # retrieval metrics
python -m src.eval.eval_answers --label my_run            # answer quality (uses the LLM)
python -m src.eval.eval_agent --label my_run              # agent behaviour (uses the LLM)
```

---

## Limitations and future work

- **Physics models are 1D lumped-parameter models.** They capture the band-gap mechanisms but not 2D/3D geometry or continuous structures; inertial amplification results assume ideal levers unless a joint stiffness is given.
- **The small LLM is cautious.** 26% of answerable questions are refused, and the agent asks for missing values only about half the time. Next steps: a stronger LLM, and enforcing critical behaviour (such as asking for missing parameters) in code rather than in the prompt.
- **Small test sets** (23 questions, 15 agent prompts) and mostly single runs: results indicate trends, not precise rates. Next: larger, held-out test sets and repeated runs.
- **Conversations are stored in memory** and are lost when the API restarts; a database (e.g. Redis) would fix this.
- **Planned:** an ML surrogate model (Gaussian process regression on FEM data) for continuous inertial amplification unit cells, added as one more tool behind the same interface.

---

## Acknowledgements

The knowledge base is built from published research papers; all rights belong to their authors and publishers. The band-structure models follow, in particular, Banerjee, Adhikari & Hussein (2021), *International Journal of Mechanical Sciences* 207, 106630.

## License

MIT
