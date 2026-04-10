# FinSight AI — Financial Document Intelligence

> Upload any financial PDF. Ask natural-language questions. Get cited, context-grounded answers.

FinSight AI is a production-quality RAG (Retrieval-Augmented Generation) application that lets you query annual reports, earnings transcripts, mutual fund factsheets, and regulatory filings using a hybrid search pipeline backed by Google Gemini.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          FinSight AI RAG Pipeline                        │
└──────────────────────────────────────────────────────────────────────────┘

  PDF Upload
      │
      ▼
┌─────────────┐    ┌──────────────┐    ┌─────────────────────────────────┐
│ pdf_parser  │───▶│   chunker    │───▶│           embedder              │
│ (pdfplumber)│    │ (sections +  │    │  sentence-transformers (MiniLM) │
│             │    │  metadata)   │    │  ChromaDB (persistent)          │
└─────────────┘    └──────────────┘    └─────────────────────────────────┘
                                                       │ also writes
                                                       ▼
                                               registry.json

  User Question
      │
      ▼
┌─────────────┐
│  rewriter   │ ◀── conversation history (in-memory session dict)
│  (Gemini)   │
└──────┬──────┘
       │ rewritten query
       ▼
┌──────────────────────────────────────────────────────────┐
│                    Hybrid Search (fusion.py)              │
│                                                          │
│  ┌─────────────────────┐   ┌────────────────────────┐   │
│  │   Dense Retriever   │   │    BM25 Retriever       │   │
│  │  (ChromaDB + MiniLM)│   │   (rank_bm25, in-mem)  │   │
│  └──────────┬──────────┘   └───────────┬────────────┘   │
│             │ top-10              top-10 │                │
│             └──────────┬────────────────┘                │
│                        ▼                                 │
│               Reciprocal Rank Fusion (k=60)              │
│                        │ top-5 chunks                    │
└────────────────────────┼─────────────────────────────────┘
                         │
                         ▼
               ┌──────────────────┐
               │  prompt_builder  │
               │  System + Context│
               │  + History + Q   │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │  Gemini 2.0 Flash│  ◀── GEMINI_API_KEY
               │  (LLM answer +   │
               │   citations)     │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │  FastAPI /query  │
               └────────┬─────────┘
                        │
                        ▼
               ┌──────────────────┐
               │ Streamlit Chat UI│
               │ (sources expand) │
               └──────────────────┘
```

---

## Features

| Feature | Details |
|---|---|
| **Hybrid Search** | Dense (cosine) + BM25 keyword search fused with Reciprocal Rank Fusion |
| **Multi-document** | Ingest any number of PDFs; filter by company, fiscal year, or doc type |
| **Citation Enforcement** | LLM is instructed to always cite `[doc_name, section, page]` |
| **Query Rewriting** | Co-reference resolution using conversation history |
| **Multi-turn Memory** | Per-session in-memory conversation history (last 10 turns) |
| **Table Extraction** | pdfplumber extracts and stringifies PDF tables |
| **Header/Footer Strip** | Auto-detects and removes repeated lines across pages |
| **Auto Metadata** | Company name and doc type auto-extracted via Gemini |
| **RAGAS Evaluation** | faithfulness + answer_relevancy metrics out of the box |
| **Zero paid infra** | Runs fully locally — only free Google Gemini API needed |

---

## Tech Stack

| Layer | Library |
|---|---|
| Backend API | FastAPI + Uvicorn |
| LLM | Google Gemini 2.0 Flash (`google-generativeai`) |
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2, local) |
| Vector Store | ChromaDB (persistent, local disk) |
| Keyword Search | `rank-bm25` (BM25Okapi, in-memory) |
| PDF Parsing | `pdfplumber` |
| RAG Orchestration | LangChain (chain utilities only) |
| Frontend | Streamlit |
| Evaluation | RAGAS |
| Env management | `python-dotenv` |

---

## Quickstart

### 1. Clone the repository

```bash
git clone https://github.com/your-username/finsight-ai.git
cd finsight-ai
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Gemini API key

```bash
cp .env.example .env
# Open .env and set:
# GEMINI_API_KEY=your_actual_key_here
```

Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey).

### 5. Start the API server

```bash
uvicorn api.main:app --reload
# API docs available at http://localhost:8000/docs
```

### 6. Start the Streamlit frontend (new terminal)

```bash
streamlit run frontend/app.py
# Opens at http://localhost:8501
```

### 7. Upload a PDF and start asking questions

1. Use the sidebar to upload any financial PDF.
2. Wait for ingestion to complete (company and doc type are auto-detected).
3. Type a question in the chat input at the bottom.

---

## API Documentation

### `POST /ingest`

Upload and ingest a PDF document.

**Request** (multipart/form-data):
```
file: <pdf_binary>
```

**Response**:
```json
{
  "success": true,
  "doc_id": "3f7a1b2c-...",
  "doc_name": "Infosys_AR2024.pdf",
  "company": "Infosys",
  "fiscal_year": "FY2024",
  "doc_type": "annual_report",
  "chunk_count": 142
}
```

---

### `POST /query`

Ask a natural-language question.

**Request**:
```json
{
  "question": "What is the net profit for FY2024?",
  "session_id": "abc-123",
  "filters": {
    "company": "Infosys",
    "fiscal_year": "FY2024",
    "doc_type": "annual_report"
  }
}
```

**Response**:
```json
{
  "answer": "Infosys reported a net profit of ₹26,248 crore for FY2024... [Infosys_AR2024.pdf, Financial Highlights, Page 12]",
  "sources": [
    {
      "doc_name": "Infosys_AR2024.pdf",
      "company": "Infosys",
      "section": "Financial Highlights",
      "page_start": 12,
      "page_end": 13,
      "doc_type": "annual_report",
      "fiscal_year": "FY2024",
      "chunk_id": "a1b2c3d4e5f6"
    }
  ],
  "session_id": "abc-123",
  "rewritten_query": "What is the net profit for Infosys in FY2024?"
}
```

---

### `GET /documents`

List all ingested documents.

**Response**:
```json
[
  {
    "doc_id": "3f7a1b2c-...",
    "doc_name": "Infosys_AR2024.pdf",
    "company": "Infosys",
    "fiscal_year": "FY2024",
    "doc_type": "annual_report",
    "chunk_count": 142,
    "ingested_at": "2024-04-10T08:00:00+00:00"
  }
]
```

---

### `GET /history/{session_id}`

Retrieve conversation history for a session.

**Response**:
```json
{
  "session_id": "abc-123",
  "history": [
    {"role": "user", "content": "What is the revenue?"},
    {"role": "assistant", "content": "The revenue for FY2024 was..."}
  ]
}
```

---

### `DELETE /documents/{doc_id}`

Remove a document from the index.

**Response**:
```json
{
  "success": true,
  "doc_id": "3f7a1b2c-...",
  "deleted_chunks": 142
}
```

---

### `GET /health`

Health check.

**Response**:
```json
{
  "status": "ok",
  "documents_indexed": 3,
  "chroma_collection_size": 426
}
```

---

## Project Structure

```
finsight-ai/
├── ingestion/
│   ├── __init__.py
│   ├── pdf_parser.py       # pdfplumber extraction + header/footer stripping
│   ├── chunker.py          # Section detection + chunk splitting + metadata via Gemini
│   └── embedder.py         # sentence-transformers + ChromaDB + registry.json
├── retrieval/
│   ├── __init__.py
│   ├── dense.py            # ChromaDB cosine similarity search
│   ├── bm25_retriever.py   # In-memory BM25Okapi index
│   └── fusion.py           # Reciprocal Rank Fusion (RRF)
├── chain/
│   ├── __init__.py
│   ├── rewriter.py         # Query rewriting with conversation context
│   ├── prompt_builder.py   # Structured prompt assembly
│   └── rag_chain.py        # Full pipeline orchestration + session memory
├── api/
│   ├── __init__.py
│   └── main.py             # FastAPI app (ingest, query, documents, health)
├── eval/
│   ├── test_set.json        # 10 generic financial QA pairs
│   └── evaluate.py          # RAGAS evaluation script
├── frontend/
│   └── app.py               # Streamlit chat UI
├── data/
│   └── sample_docs/         # Place your PDFs here (gitignored)
├── chroma_store/            # Auto-created ChromaDB storage (gitignored)
├── registry.json            # Auto-created document registry
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## How to Run Evaluation

1. Ensure the API server is running and at least one PDF is ingested.
2. Run the evaluation script:

```bash
python eval/evaluate.py
# or with a specific session
python eval/evaluate.py --session-id my-eval-run
# or against a remote server
python eval/evaluate.py --api-url http://your-server:8000
```

Results are saved to `eval/results.json` and printed to the console.

---

## Sample Questions to Try

After uploading a financial PDF, try these questions:

- "What are the key risks mentioned in this document?"
- "What is the total revenue for the reported period?"
- "Summarize the management's outlook for the coming year."
- "What dividends were declared and what was the payout ratio?"
- "Who are the key members of the board of directors?"
- "What is the net profit margin and how does it compare to last year?"
- "What are the company's major business segments and their revenue breakdown?"
- "What significant events occurred after the balance sheet date?"
- "What is the company's debt-to-equity ratio?"
- "What are the main growth drivers mentioned by management?"

---

## Production Architecture on AWS

While FinSight AI runs entirely locally in its current form, here is how it maps to a production AWS architecture:

```
                        ┌────────────────────────────────────┐
                        │           AWS Production            │
                        └────────────────────────────────────┘

User Browser ──HTTPS──▶  CloudFront (CDN)
                              │
                              ▼
                    Application Load Balancer
                         │           │
                         ▼           ▼
              ┌──────────────┐  ┌──────────────┐
              │  EC2 (API)   │  │ EC2 (Streamlit│
              │  FastAPI +   │  │  Frontend)    │
              │  Uvicorn     │  └──────────────┘
              │  Auto Scaling│
              └──────┬───────┘
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
    ┌──────────┐ ┌────────┐ ┌────────────────┐
    │  Amazon  │ │  RDS   │ │  ElastiCache   │
    │    S3    │ │(Postgres│ │   (Redis)      │
    │ (PDF     │ │registry)│ │ Session Memory │
    │ storage) │ └────────┘ └────────────────┘
    └──────────┘
          │
          ▼ (Lambda trigger on S3 upload)
    ┌──────────────┐
    │ AWS Lambda   │
    │ (Ingestion   │
    │  Pipeline)   │
    └──────┬───────┘
           │
           ▼
    ┌──────────────┐
    │  Pinecone /  │
    │  OpenSearch  │
    │ (Vector DB,  │
    │  replaces    │
    │  ChromaDB)   │
    └──────────────┘
```

**Component mapping:**

| Local | AWS Production |
|---|---|
| `chroma_store/` (local disk) | Amazon OpenSearch or Pinecone |
| `registry.json` (file) | Amazon RDS (PostgreSQL) |
| Python dict session memory | Amazon ElastiCache (Redis) |
| PDF uploads via API | Amazon S3 + Lambda trigger |
| Uvicorn process | EC2 Auto Scaling Group + ALB |
| `logs/app.log` | Amazon CloudWatch Logs |
| `.env` file | AWS Secrets Manager |

---

## Known Limitations & Future Improvements

### Current Limitations
- **Session memory is in-process**: All conversation history is lost on server restart. Use Redis for production.
- **BM25 index is in-memory**: Rebuilt on every startup from ChromaDB. For very large corpora, consider a persistent BM25 store.
- **Single-node ChromaDB**: Not horizontally scalable. Replace with a managed vector DB for production.
- **PDF parsing quality**: Complex layouts (multi-column, scanned PDFs) may extract poorly. Consider AWS Textract or Azure Form Recognizer for production.

### Future Improvements
- [ ] Add OCR support for scanned PDFs (pytesseract / AWS Textract)
- [ ] Support Excel and CSV financial data uploads
- [ ] Add user authentication (OAuth2 / JWT)
- [ ] Streaming responses (server-sent events) for better UX
- [ ] Document comparison across multiple filings
- [ ] Persistent Redis session store
- [ ] Fine-tuned re-ranker (cross-encoder) as a third retrieval stage
- [ ] Automatic financial chart/graph extraction and description
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Docker Compose for one-command deployment
- [ ] Multi-language support for non-English financial documents

---

## License

MIT License — free to use, modify, and distribute.

---

*Built as a portfolio project demonstrating production-quality RAG system design.*
