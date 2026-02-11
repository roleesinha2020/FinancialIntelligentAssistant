"""
Week 1: Core RAG Foundation
===========================
SEC Financial Intelligence Assistant - Core RAG implementation.

Modules:
- config: Configuration management with Pydantic Settings
- download_data: SEC filing downloader with retry logic
- ingestion: Document processing and chunking
- vector_store: Embedding storage (ChromaDB/Pinecone)
- rag_chain: Question-answering with retrieval
- evaluation: Quality metrics and testing
"""

from .config import get_settings, Settings

__all__ = ["get_settings", "Settings"]
