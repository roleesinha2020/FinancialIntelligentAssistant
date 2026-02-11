# Week 1: Core RAG Foundation

A Retrieval-Augmented Generation (RAG) system for answering questions about SEC 10-K filings.

## What It Does

Ask questions about financial filings and get accurate, cited answers:

- "What are Tesla's main business risks?"
- "What was Apple's revenue last year?"
- "How does Microsoft describe their AI strategy?"

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      User Question                          │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   1. Embed Question                         │
│               (OpenAI text-embedding-3-small)               │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                 2. Search Vector Store                      │
│            (ChromaDB local / Pinecone cloud)                │
│                  Retrieve top 5 chunks                      │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│               3. Build Prompt with Context                  │
│           Question + Retrieved Chunks → Prompt              │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                   4. Generate Answer                        │
│                     (GPT-4 Turbo)                           │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                Answer + Source Citations                    │
└─────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Set Up Environment

```bash
cd week1_core_rag
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure API Keys

```bash
cp .env.example .env
```

Edit `.env` and add your OpenAI API key:
```
OPENAI_API_KEY=sk-your-key-here
```

### 3. Run the Pipeline

```bash
python run.py
```

This executes the full pipeline:
1. Downloads 5 SEC 10-K filings (AAPL, AMZN, GOOGL, MSFT, TSLA)
2. Processes and chunks the documents
3. Creates embeddings and stores in ChromaDB
4. Runs evaluation tests
5. Starts interactive chat mode

## Project Structure

```
week1_core_rag/
├── src/
│   ├── config.py         # Pydantic settings from .env
│   ├── download_data.py  # SEC EDGAR downloader
│   ├── ingestion.py      # HTML parsing & chunking
│   ├── vector_store.py   # ChromaDB/Pinecone storage
│   ├── rag_chain.py      # LangChain Q&A pipeline
│   └── evaluation.py     # Quality metrics
├── data/
│   ├── raw/              # Downloaded SEC filings
│   └── processed/        # Chunks & evaluation results
├── run.py                # Main entry point
├── requirements.txt      # Python dependencies
└── .env.example          # Environment template
```

## Module Reference

| Module | Purpose |
|--------|---------|
| `config.py` | Load and validate settings from `.env` |
| `download_data.py` | Fetch SEC filings with rate limiting |
| `ingestion.py` | Parse HTML, extract text, create chunks |
| `vector_store.py` | Manage embeddings and similarity search |
| `rag_chain.py` | Combine retrieval + LLM generation |
| `evaluation.py` | Measure retrieval and answer quality |

## Running Individual Steps

```bash
python run.py --download   # Download SEC filings only
python run.py --ingest     # Process documents and create vectors
python run.py --evaluate   # Run evaluation suite
python run.py --chat       # Start interactive chat
```

## Configuration Options

Key settings in `.env`:

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | Required | Your OpenAI API key |
| `VECTOR_STORE` | `chroma` | `chroma` (local) or `pinecone` (cloud) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `LLM_MODEL` | `gpt-4-turbo-preview` | OpenAI chat model |
| `CHUNK_SIZE` | `1000` | Characters per chunk |
| `RETRIEVAL_K` | `5` | Number of chunks to retrieve |

## Evaluation Metrics

After running, check `data/processed/evaluation_report.json`:

| Metric | Target | Description |
|--------|--------|-------------|
| Retrieval Accuracy | >60% | Correct company docs retrieved |
| Citation Rate | >70% | Answers mention source companies |
| Keyword Coverage | >50% | Expected terms in answers |

## Troubleshooting

**"No .env file found"**
```bash
cp .env.example .env
# Add your OPENAI_API_KEY
```

**"No documents found"**
```bash
python run.py --download
```

**SEC rate limit errors**
- The SEC API limits request frequency
- Wait a few minutes and retry
- Increase `SEC_RATE_LIMIT_DELAY` in `.env`

**ChromaDB errors**
- Delete `data/chroma_db/` and re-run `--ingest`

## Key Concepts

1. **RAG**: Retrieval-Augmented Generation - combining search with LLM generation
2. **Embeddings**: Converting text to numerical vectors for similarity search
3. **Chunking**: Breaking documents into retrievable segments
4. **Vector Search**: Finding semantically similar content

## What's Next

Week 2 adds production capabilities:
- Custom PyTorch/Hugging Face embeddings
- FastAPI REST API
- Docker deployment
- Advanced evaluation metrics
