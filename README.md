# Citation-Backed Hybrid RAG Assistant (FastAPI + Qdrant)

A production-style Retrieval-Augmented Generation (RAG) REST API built with **Python, FastAPI, Qdrant, and FastEmbed**. Designed to answer questions over structured regulatory documents (Indian Income Tax Rules FY 2025–26) and uploaded multi-page PDFs with **verified source citations**, **out-of-scope abstention**, and an **automated evaluation benchmark**.

---

## System Architecture

```text
OFFLINE INGESTION PIPELINE
[Markdown / PDF Docs]
        │
        ▼
  chunker.py (Section-header & page-aware splitting + deterministic uuid5 IDs)
        │
        ├──► Dense Embeddings  (BAAI/bge-small-en-v1.5, 384-dim ONNX) ──┐
        └──► Sparse Embeddings (Qdrant/bm25 keyword weights)      ─────┼──► [Qdrant Hybrid Collection]
                                                                       ┘

ONLINE QUERY & CITATION PIPELINE
[POST /api/v1/query]
        │
        ▼
  hybrid_retriever.py (Parallel Dense + Sparse Prefetch + Reciprocal Rank Fusion + Metadata Filter)
        │
        ▼
  citation_generator.py (Numbered [Source N] context + Structured JSON + Citation ID Verification)
        │
        ▼
  JSON Response: { answer, answered, verified_citations[], latency_ms }
```

---

## Key Engineering Highlights

- **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Combines dense semantic vectors (`BAAI/bge-small-en-v1.5`) for paraphrased queries with sparse `Qdrant/bm25` vectors for exact statutory codes (e.g., `Section 80CCD(1B)`, `Section 115BAC`), fused via rank position rather than raw unnormalized scores.
- **Structure-Aware & Idempotent Ingestion:** Splits Markdown documents by `##` section headers and multi-page PDFs (`pypdf`) by page number, generating deterministic `uuid5` point IDs so re-indexing updates records without duplicates.
- **Verified Citations & Hallucination Guardrails:** Prompts the LLM with numbered `[Source N]` context blocks, enforces structured JSON output with an explicit abstention path (`answered: false`) for out-of-scope queries, and deterministically validates returned citation indices against retrieved chunk metadata.
- **Non-Blocking FastAPI Service:** Initializes ONNX embedding models and the Qdrant client once inside FastAPI's `lifespan` context, offloads CPU-bound embedding inference via `run_in_threadpool`, and reports per-request `retrieval_ms`, `generation_ms`, and `total_ms` telemetry.
- **Automated Evaluation Harness:** Benchmarks retrieval modes (`dense`, `sparse`, `hybrid`) on **Hit Rate@3** and **MRR@3**, alongside end-to-end **Citation Grounding Rate**, **Out-of-Scope Abstention Accuracy**, and **P50 / P95 latency**.

---

## Project Structure

```text
prod-rag-assistant/
├── data/
│   └── indian_tax_rules_fy25_26.md    # Seed knowledge corpus (FY 2025-26 / AY 2026-27)
├── eval/
│   ├── golden_dataset.json            # 12 ground-truth Q&A cases + out-of-scope traps
│   ├── evaluate.py                    # Retrieval & end-to-end evaluation harness
│   └── benchmark_report.json          # Saved benchmark output
├── src/
│   └── rag_app/
│       ├── core/
│       │   ├── config.py              # Pydantic Settings configuration
│       │   └── schemas.py             # FastAPI request/response contracts
│       ├── ingestion/
│       │   ├── chunker.py             # Markdown & PDF parser with deterministic IDs
│       │   └── indexer.py             # Dual dense + sparse Qdrant upsert
│       ├── retrieval/
│       │   └── hybrid_retriever.py    # Prefetch + RRF fusion + metadata pre-filtering
│       ├── generation/
│       │   └── citation_generator.py  # Grounded LLM generation & citation validation
│       └── api/
│           └── main.py                # FastAPI routes, lifespan hooks & latency tracking
├── .env.example
├── requirements.txt
└── README.md
```

---

## Quickstart Setup

### 1. Clone & Create Virtual Environment

**Windows (PowerShell):**
```powershell
git clone <your-repo-url>
cd prod-rag-assistant
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone <your-repo-url>
cd prod-rag-assistant
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and add your OpenAI-compatible LLM credentials (supports Groq, OpenAI, Gemini, or local Ollama):

```powershell
copy .env.example .env   # On macOS/Linux: cp .env.example .env
```

Example `.env` setup:
```env
QDRANT_LOCAL_PATH=./qdrant_storage
QDRANT_COLLECTION_NAME=indian_tax_kb
LLM_BASE_URL=[https://api.groq.com/openai/v1](https://api.groq.com/openai/v1)
LLM_API_KEY=your_api_key_here
LLM_MODEL=openai/gpt-oss-120b
```

### 3. Index the Seed Knowledge Base

```powershell
$env:PYTHONPATH="src"   # On macOS/Linux: export PYTHONPATH=src
python -c "from pathlib import Path; from rag_app.ingestion.indexer import ingest_markdown_file; print('Indexed:', ingest_markdown_file(Path('data/indian_tax_rules_fy25_26.md')))"
```

### 4. Start the API Server

```powershell
$env:PYTHONPATH="src"
uvicorn rag_app.api.main:app --host 127.0.0.1 --port 8000
```

Open **`http://127.0.0.1:8000/docs`** to test endpoints interactively via Swagger UI.

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Returns service readiness, active LLM model, and indexed chunk count |
| `POST` | `/api/v1/query` | Runs hybrid/dense/sparse retrieval and returns a citation-backed answer + latency breakdown |
| `POST` | `/api/v1/ingest` | Chunks and indexes an existing `.md` or `.pdf` file on disk |
| `POST` | `/api/v1/ingest/upload` | Uploads a `.pdf` or `.md` file and indexes it into Qdrant |

### Example Query Request (`POST /api/v1/query`)

```json
{
  "question": "What is the Section 87A tax rebate under the New Tax Regime?",
  "top_k": 4,
  "mode": "hybrid",
  "source_filter": "indian_tax_rules_fy25_26.md"
}
```

---

## Evaluation & Benchmark Results

Run the automated evaluation suite (`python eval/evaluate.py`) against `eval/golden_dataset.json`:

### Retrieval Benchmark (Top-3 Across Answerable Queries)

| Mode | Hit Rate@3 | MRR@3 | P50 Latency | P95 Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Dense (`bge-small-en-v1.5`)** | 100.00% | 1.0000 | 8.71 ms | 10.27 ms |
| **Sparse (`Qdrant/bm25`)** | 100.00% | 1.0000 | 0.48 ms | 0.66 ms |
| **Hybrid (RRF Fusion)** | 100.00% | 1.0000 | 9.05 ms | 10.17 ms |

### End-to-End Generation & Safety Benchmark (All 12 Cases)

- **Citation Grounding Rate:** 100.00%
- **Answer Keyword Recall:** 85.00%
- **Out-of-Scope Abstention Accuracy:** 100.00% (refused unsupported crypto & GST traps without hallucinating)
- **End-to-End Latency:** 1235.36 ms (P50) | 5260.74 ms (P95)
- **Failed Cases:** 0 / 12