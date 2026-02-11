# SEC Financial Intelligence Assistant

An AI-powered assistant for analyzing SEC 10-K filings using RAG (Retrieval-Augmented Generation), memory patterns, and multi-agent coordination.

## Overview

This project demonstrates a progressive build of a financial AI assistant across 4 weeks, each adding new capabilities:

| Week | Focus | Status |
|------|-------|--------|
| **1** | Core RAG Foundation | Complete |
| **2** | Production Hardening | Coming Soon |
| **3** | Memory Patterns | Coming Soon |
| **4** | Multi-Agent System | Coming Soon |

## Features

- **SEC 10-K Analysis**: Query financial filings from Apple, Amazon, Google, Microsoft, and Tesla
- **Intelligent Retrieval**: Semantic search using vector embeddings
- **Source Citations**: Answers include references to source documents
- **Interactive Chat**: Conversational interface for financial Q&A

## Project Structure

```
FinancialIntelligentAssistant/
├── week1_core_rag/           # Core RAG pipeline
│   ├── src/
│   │   ├── config.py         # Configuration management
│   │   ├── download_data.py  # SEC filing downloader
│   │   ├── ingestion.py      # Document processing
│   │   ├── vector_store.py   # Embedding storage
│   │   ├── rag_chain.py      # Q&A engine
│   │   └── evaluation.py     # Quality metrics
│   ├── data/                 # Downloaded and processed files
│   ├── run.py                # Main entry point
│   └── README.md             # Week 1 documentation
├── week2_production/         # Production API (Coming Soon)
├── week3_memory/             # Memory systems (Coming Soon)
├── week4_multiagent/         # Agent coordination (Coming Soon)
└── README.md
```

## Quick Start

```bash
# Clone and navigate to Week 1
cd week1_core_rag

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY

# Run the pipeline
python run.py
```

See [week1_core_rag/README.md](week1_core_rag/README.md) for detailed instructions.

## Tech Stack

| Component | Technology |
|-----------|------------|
| LLM Orchestration | LangChain |
| Embeddings | OpenAI text-embedding-3-small |
| LLM | GPT-4 Turbo |
| Vector Store | ChromaDB (local) / Pinecone (cloud) |
| Configuration | Pydantic Settings |

## Week-by-Week Breakdown

### Week 1: Core RAG (Current)
Build the foundation for document Q&A:
- Download and parse SEC 10-K HTML filings
- Chunk documents using semantic boundaries
- Generate embeddings and store in vector database
- Implement retrieval-augmented generation chain
- Basic evaluation metrics for quality assurance

### Week 2: Production Hardening
Transform into a production-ready service:
- Custom embeddings with PyTorch/Hugging Face
- FastAPI REST endpoints with Pydantic schemas
- Docker containerization
- Comprehensive evaluation framework

### Week 3: Memory Patterns
Add stateful conversation capabilities:
- Short-term memory (conversation history)
- Long-term memory (user preferences)
- Semantic memory (knowledge graphs)

### Week 4: Multi-Agent System
Orchestrate specialized AI agents:
- Research Agent: Information gathering
- Analysis Agent: Financial calculations
- Report Agent: Document generation
- Coordination patterns and consensus mechanisms

## Requirements

- Python 3.10+
- OpenAI API key
- (Optional) Pinecone API key for cloud vector storage

## License

MIT
