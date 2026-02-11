"""
Vector Store Module
===================
PURPOSE: Manages storing and searching document embeddings for RAG retrieval.

WHAT IT DOES:
1. Converts text chunks into numerical vectors (embeddings)
2. Stores vectors in a searchable database
3. Retrieves relevant documents based on semantic similarity to queries

SUPPORTED BACKENDS:
- ChromaDB: Free, local storage - great for development (no API key needed)
- Pinecone: Cloud-based - better for production (requires API key)

USAGE:
    manager = VectorStoreManager()
    vectorstore = manager.ingest_documents(chunks)
    results = vectorstore.similarity_search("What are Apple's risks?")
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Dict, Any

from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from loguru import logger

from config import get_settings


class VectorStoreBase(ABC):
    """Abstract base class for vector stores."""

    @abstractmethod
    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to the vector store."""
        pass

    @abstractmethod
    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Search for similar documents."""
        pass

    @abstractmethod
    def as_retriever(self, **kwargs):
        """Get a LangChain retriever."""
        pass


class ChromaVectorStore(VectorStoreBase):
    """
    Local vector store using ChromaDB.
    Free, no API key required, persists to disk.
    """

    def __init__(self, collection_name: str = "sec_filings"):
        from langchain_chroma import Chroma

        self.settings = get_settings()
        self.collection_name = collection_name

        self.embeddings = OpenAIEmbeddings(
            model=self.settings.embedding_model,
            openai_api_key=self.settings.openai_api_key
        )

        self.vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=self.embeddings,
            persist_directory=str(self.settings.chroma_persist_dir)
        )

        logger.info(f"ChromaDB initialized at {self.settings.chroma_persist_dir}")

    def add_documents(self, documents: List[Document]) -> None:
        """Add documents to ChromaDB."""
        logger.info(f"Adding {len(documents)} documents to ChromaDB...")
        self.vectorstore.add_documents(documents)
        logger.success(f"Added {len(documents)} documents")

    def similarity_search(self, query: str, k: int = 5) -> List[Document]:
        """Search for similar documents."""
        return self.vectorstore.similarity_search(query, k=k)

    def as_retriever(self, **kwargs):
        """Get a LangChain retriever."""
        search_kwargs = kwargs.get("search_kwargs", {"k": self.settings.retrieval_k})
        return self.vectorstore.as_retriever(search_kwargs=search_kwargs)


class VectorStoreManager:
    """Factory for creating and managing vector stores."""

    def __init__(self):
        self.settings = get_settings()
        self._vectorstore = None

    def get_vectorstore(self) -> VectorStoreBase:
        """Get or create the vector store."""
        if self._vectorstore is None:
            self._vectorstore = ChromaVectorStore()
        return self._vectorstore

    def ingest_documents(self, documents: List[Document]) -> VectorStoreBase:
        """Ingest documents into the vector store."""
        vectorstore = self.get_vectorstore()
        vectorstore.add_documents(documents)
        return vectorstore

    def test_retrieval(self, queries: List[str], k: int = 3) -> None:
        """Test retrieval with sample queries."""
        vectorstore = self.get_vectorstore()

        for query in queries:
            logger.info(f"\nQuery: {query}")
            results = vectorstore.similarity_search(query, k=k)

            for i, doc in enumerate(results, 1):
                company = doc.metadata.get("company", "Unknown")
                preview = doc.page_content[:100].replace("\n", " ")
                logger.info(f"  [{i}] {company}: {preview}...")


if __name__ == "__main__":
    from ingestion import SECDocumentProcessor

    processor = SECDocumentProcessor()
    chunks = processor.process_all_filings()

    if chunks:
        manager = VectorStoreManager()
        manager.ingest_documents(chunks)
        manager.test_retrieval(["What are Apple's business risks?"])
