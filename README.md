# FinSight AI — Financial Document Intelligence

> Upload any financial PDF. Ask natural-language questions. Get cited, context-grounded answers.

FinSight AI is a production-quality RAG (Retrieval-Augmented Generation) application that lets you query annual reports, earnings transcripts, mutual fund factsheets, and regulatory filings using a three-stage hybrid search pipeline backed by a free LLM via OpenRouter.

---

## Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                          FinSight AI RAG Pipeline                        │
└──────────────────────────────────────────────────────────────────────────┘

  PDF Upload
      │
      ▼
┌─────────────┐    ┌──────────────────────────────┐    ┌─────────────────────────────────┐
│ pdf_parser  │───▶│           chunker             │───▶│           embedder              │
│ (pdfplumber │    │ • Sentence-aware prose chunks │    │  BAAI/bge-base-en-v1.5 (768-d) │
│  + Docling  │    │ • Separate table chunks       │    │  ChromaDB (persistent)          │
│    OCR)     │    │ • tiktoken token counting     │    │  registry.json                  │
└─────────────┘    │ • section + chunk_index meta  │    └─────────────────────────────────┘
                   └──────────────────────────────┘

  User Question
      │
      ▼
┌─────────────┐
│  rewriter   │ ◀── conversation history (in-memory session dict)
│  (LLM)      │
└──────┬──────┘
       │ rewritten query
       ▼
┌─────────────────────────────────────────────────────────────────────┐
│                       Hybrid Search (fusion.py)                      │
│                                                                     │
│  ┌──────────────────────────┐   ┌───────────────────────────────┐  │
│  │     Dense Retriever      │   │       BM25 Retriever          │  │
│  │  ChromaDB + bge-base     │   │  NLTK stopwords + stemming    │  │
│  │  min similarity ≥ 0.30   │   │  metadata filtering           │  │
│  └────────────┬─────────────┘   └──────────────┬────────────────┘  │
│               │ top-20               top-20     │                   │
│               └──────────────┬──────────────────┘                   │
│                              ▼                                      │
│                 Reciprocal Rank Fusion (k=60)                       │
│                    top-20 fused candidates                          │
│                              │                                      │
│                              ▼                                      │
│               Cross-Encoder Re-Ranker                               │
│          (ms-marco-MiniLM-L-6-v2, local)                           │
│                    top-8 final chunks                               │
└──────────────────────────────┬──────────────────────────────────────┘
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
                     │   LLM (OpenRouter│  ◀── OPENROUTER_API_KEY
                     │   answer +       │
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
| **Three-stage Retrieval** | Dense + BM25 → RRF fusion → cross-encoder re-ranking |
| **BGE Embeddings** | `BAAI/bge-base-en-v1.5` (768-dim, 512-token context) — ~10% better retrieval vs MiniLM |
| **Sentence-aware Chunking** | NLTK `sent_tokenize` preserves sentence boundaries; tiktoken for accurate token counting |
| **Table-aware Chunking** | Tables chunked separately from prose, tagged `content_type=table` |
| **Smart BM25** | NLTK stopword removal + Porter stemming; respects metadata filters |
| **Similarity Threshold** | Dense results below 0.30 cosine similarity are discarded before fusion |
| **Multi-document** | Ingest any number of PDFs; filter by company, fiscal year, or doc type |
| **Citation Parsing** | Regex parses `[doc_name, section, Page N]` citations from LLM output |
| **Query Rewriting** | Co-reference resolution using conversation history |
| **Multi-turn Memory** | Per-session in-memory conversation history (last 10 turns) |
| **OCR Fallback** | Docling OCR handles scanned / image-heavy pages transparently |
| **Header/Footer Strip** | Auto-detects and removes repeated lines across pages |
| **Auto Metadata** | Company name and doc type auto-extracted via LLM |
| **RAGAS Evaluation** | faithfulness + answer_relevancy metrics out of the box |
| **Zero paid infra** | Runs fully locally — only a free OpenRouter API key needed |

---

## Tech Stack

| Layer | Library |
|---|---|
| Backend API | FastAPI + Uvicorn |
| LLM | OpenRouter (configurable model, free tier available) |
| Embeddings | `sentence-transformers` — `BAAI/bge-base-en-v1.5` (local, 768-dim) |
| Re-ranking | `sentence-transformers` — `cross-encoder/ms-marco-MiniLM-L-6-v2` (local) |
| Vector Store | ChromaDB (persistent, local disk) |
| Keyword Search | `rank-bm25` (BM25Okapi) + NLTK stopwords/stemming |
| Token Counting | `tiktoken` (cl100k_base encoding) |
| PDF Parsing | `pdfplumber` + Docling (OCR fallback) |
| NLP Utilities | `nltk` (sentence tokenization, stopwords, Porter stemmer) |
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

On first run, NLTK will automatically download `punkt_tab` and `stopwords` data. The embedding and re-ranking models (`bge-base-en-v1.5`, `ms-marco-MiniLM-L-6-v2`) are downloaded from HuggingFace and cached locally on first use.

### 4. Add your OpenRouter API key

```bash
cp .env.example .env
# Open .env and set:
# OPENROUTER_API_KEY=your_actual_key_here
```

Get a free key at [openrouter.ai](https://openrouter.ai).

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
      "chunk_index": 47,
      "content_type": "text",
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
│   ├── pdf_parser.py       # pdfplumber + Docling OCR hybrid extraction
│   ├── chunker.py          # Sentence-aware prose + row-aware table chunking
│   └── embedder.py         # bge-base-en-v1.5 embeddings + ChromaDB + registry
├── retrieval/
│   ├── __init__.py
│   ├── dense.py            # ChromaDB cosine search (min similarity threshold)
│   ├── bm25_retriever.py   # BM25Okapi with NLTK stopwords + stemming + filters
│   └── fusion.py           # RRF fusion → cross-encoder re-ranking
├── chain/
│   ├── __init__.py
│   ├── rewriter.py         # Query rewriting with conversation context
│   ├── prompt_builder.py   # Structured prompt assembly
│   └── rag_chain.py        # Full pipeline orchestration + session memory
├── api/
│   ├── __init__.py
│   └── main.py             # FastAPI app (ingest, query, documents, health)
├── eval/
│   ├── test_set.json        # Financial QA evaluation pairs
│   └── evaluate.py          # RAGAS evaluation script
├── frontend/
│   └── app.py               # Streamlit chat UI
├── data/
│   └── sample_docs/         # Place your PDFs here (gitignored)
├── chroma_store/            # Auto-created ChromaDB storage (gitignored)
├── registry.json            # Auto-created document registry
├── llm.py                   # Shared OpenRouter LLM client
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## Chunking Strategy

Two separate chunk streams are produced for each section:

**Prose chunks** (`content_type: text`):
- Text is sentence-tokenized with NLTK `sent_tokenize` — chunks always end on complete sentences
- Token limit of 400 tokens measured with `tiktoken` (fits `bge-base-en-v1.5`'s 512-token window)
- 2-sentence overlap between consecutive chunks for context continuity

**Table chunks** (`content_type: table`):
- Tables are never mixed with prose — they live in their own chunks
- Whole tables are kept intact when they fit within the 400-token limit
- Oversized tables are split row-by-row, never mid-row

Every chunk carries a `chunk_index` (global document position) enabling ordered reconstruction.

---

## Retrieval Pipeline

```
Query
  │
  ▼
Dense Search (bge-base-en-v1.5)     BM25 Search (NLTK-stemmed tokens)
  │  top-20, similarity ≥ 0.30       │  top-20, metadata-filtered
  └──────────────┬────────────────────┘
                 ▼
      Reciprocal Rank Fusion (k=60)
         20 fused candidates
                 │
                 ▼
      Cross-Encoder Re-Ranking
   (ms-marco-MiniLM-L-6-v2)
         top-8 final chunks
```

The cross-encoder scores each (query, chunk) pair jointly — capturing query-passage interaction that bi-encoder cosine similarity cannot. This is the highest-impact retrieval stage for precision.

---

## How to Run Evaluation

1. Ensure the API server is running and at least one PDF is ingested.
2. Run the evaluation script:

```bash
python eval/evaluate.py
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
- "How did EBITDA margins trend across quarters?"
- "Compare volume growth between Q1 and Q4."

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

## Known Limitations

- **Session memory is in-process**: All conversation history is lost on server restart. Use Redis for production.
- **BM25 index is in-memory**: Rebuilt on every startup from ChromaDB. For very large corpora, consider a persistent BM25 store.
- **Single-node ChromaDB**: Not horizontally scalable. Replace with a managed vector DB for production.
- **Re-ingestion required on model change**: If you swap the embedding model, delete `chroma_store/` and re-ingest all PDFs — embedding dimensions are model-specific.

## Future Improvements

- [ ] Support Excel and CSV financial data uploads
- [ ] Add user authentication (OAuth2 / JWT)
- [ ] Streaming responses (server-sent events) for better UX
- [ ] Document comparison across multiple filings
- [ ] Persistent Redis session store
- [ ] Sub-question decomposition for multi-hop financial queries
- [ ] Automatic financial chart/graph extraction and description
- [ ] CI/CD pipeline with GitHub Actions
- [ ] Docker Compose for one-command deployment
- [ ] Multi-language support for non-English financial documents

---

## License

MIT License — free to use, modify, and distribute.

---

*Built as a portfolio project demonstrating production-quality RAG system design.*
