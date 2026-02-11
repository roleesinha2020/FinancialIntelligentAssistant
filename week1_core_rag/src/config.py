"""
Configuration management using Pydantic Settings.
Handles environment variables with validation.
"""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field, field_validator
from typing import Literal, Optional
from pathlib import Path


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    # API Keys
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key for embeddings and LLM"
    )
    pinecone_api_key: str = Field(
        default="",
        description="Pinecone API key (optional if using ChromaDB)"
    )

    # Vector Store Configuration
    vector_store: Literal["chroma", "pinecone"] = Field(
        default="chroma",
        description="Vector store to use: 'chroma' (local) or 'pinecone' (cloud)"
    )
    chroma_persist_dir: Path = Field(
        default=Path("data/chroma_db"),
        description="Directory for ChromaDB persistence"
    )
    pinecone_index_name: str = Field(
        default="sec-rag-week1",
        description="Pinecone index name"
    )
    pinecone_environment: str = Field(
        default="us-east-1",
        description="Pinecone environment/region"
    )

    # Embedding Configuration
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="OpenAI embedding model to use"
    )
    embedding_dimension: int = Field(
        default=1536,
        description="Embedding dimension for the chosen model"
    )

    # LLM Configuration
    llm_model: str = Field(
        default="gpt-4-turbo-preview",
        description="OpenAI LLM model for generation"
    )
    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
        description="LLM temperature for generation"
    )
    llm_max_tokens: int = Field(
        default=1000,
        gt=0,
        description="Maximum tokens in LLM response"
    )

    # RAG Configuration
    chunk_size: int = Field(
        default=1000,
        gt=100,
        description="Size of document chunks in characters"
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Overlap between chunks in characters"
    )
    retrieval_k: int = Field(
        default=5,
        gt=0,
        le=20,
        description="Number of documents to retrieve"
    )

    # SEC API Configuration
    sec_user_agent: str = Field(
        default="FinancialAssistant research@example.com",
        description="User-Agent header for SEC EDGAR API"
    )
    sec_rate_limit_delay: float = Field(
        default=0.2,
        ge=0.1,
        description="Delay between SEC API requests (seconds)"
    )

    # Paths
    raw_data_dir: Path = Field(
        default=Path("data/raw"),
        description="Directory for raw SEC filings"
    )
    processed_data_dir: Path = Field(
        default=Path("data/processed"),
        description="Directory for processed data"
    )

    @field_validator("openai_api_key")
    @classmethod
    def validate_openai_key(cls, v: str) -> str:
        if v and not v.startswith("sk-"):
            raise ValueError("OpenAI API key should start with 'sk-'")
        return v

    @field_validator("pinecone_api_key")
    @classmethod
    def validate_pinecone_key(cls, v: str, info) -> str:
        # Only validate if using pinecone
        if info.data.get("vector_store") == "pinecone" and not v:
            raise ValueError("Pinecone API key required when using Pinecone vector store")
        return v

    def ensure_directories(self) -> None:
        """Create necessary directories if they don't exist."""
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.processed_data_dir.mkdir(parents=True, exist_ok=True)
        if self.vector_store == "chroma":
            self.chroma_persist_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()


def get_settings() -> Settings:
    """Get the global settings instance."""
    return settings
