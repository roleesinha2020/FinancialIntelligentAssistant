"""
Document processing and chunking for SEC filings.
Handles HTML parsing, text cleaning, and semantic chunking.
"""

import re
import json
from pathlib import Path
from typing import List, Optional
from dataclasses import dataclass, asdict

from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from loguru import logger

from config import get_settings


@dataclass
class ChunkMetadata:
    """Metadata for a document chunk."""
    company: str
    source_file: str
    filing_type: str
    chunk_id: int
    chunk_length: int
    section: Optional[str] = None


@dataclass
class ProcessingStats:
    """Statistics from document processing."""
    total_documents: int
    total_chunks: int
    avg_chunk_size: float
    companies_processed: List[str]


class SECDocumentProcessor:
    """
    Process SEC filings into chunks suitable for RAG.

    Handles:
    - HTML parsing and cleaning
    - Section detection (Risk Factors, MD&A, etc.)
    - Semantic chunking with overlap
    - Metadata extraction
    """

    # Common SEC 10-K sections
    SEC_SECTIONS = {
        "item 1a": "Risk Factors",
        "item 1": "Business Overview",
        "item 7": "Management Discussion",
        "item 7a": "Market Risk",
        "item 8": "Financial Statements",
    }

    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None
    ):
        self.settings = get_settings()

        self.chunk_size = chunk_size or self.settings.chunk_size
        self.chunk_overlap = chunk_overlap or self.settings.chunk_overlap

        # RecursiveCharacterTextSplitter breaks on semantic boundaries
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=["\n\n\n", "\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def clean_html(self, html_content: str) -> str:
        """
        Clean HTML content and extract readable text.

        Args:
            html_content: Raw HTML from SEC filing

        Returns:
            Cleaned text content
        """
        # Parse HTML
        soup = BeautifulSoup(html_content, "lxml")

        # Remove script and style elements
        for element in soup(["script", "style", "meta", "link"]):
            element.decompose()

        # Get text
        text = soup.get_text(separator="\n")

        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        text = "\n".join(line for line in lines if line)

        # Remove excessive newlines
        text = re.sub(r"\n{3,}", "\n\n", text)

        # Remove page numbers and artifacts
        text = re.sub(r"Page \d+( of \d+)?", "", text)
        text = re.sub(r"Table of Contents", "", text, flags=re.IGNORECASE)

        # Remove common HTML artifacts
        text = re.sub(r"&nbsp;?", " ", text)
        text = re.sub(r"&#\d+;", "", text)

        return text.strip()

    def detect_section(self, text: str) -> Optional[str]:
        """
        Detect which SEC section a chunk belongs to.

        Args:
            text: Chunk text content

        Returns:
            Section name if detected, None otherwise
        """
        text_lower = text.lower()[:500]  # Check first 500 chars

        for pattern, section_name in self.SEC_SECTIONS.items():
            if pattern in text_lower:
                return section_name

        return None

    def load_document(self, filepath: Path) -> Optional[Document]:
        """
        Load and parse a single SEC filing.

        Args:
            filepath: Path to HTML filing

        Returns:
            LangChain Document with content and metadata
        """
        logger.info(f"Loading {filepath.name}...")

        try:
            html_content = filepath.read_text(encoding="utf-8")
        except Exception as e:
            logger.error(f"Failed to read {filepath}: {e}")
            return None

        # Clean HTML
        text = self.clean_html(html_content)

        if len(text) < 100:
            logger.warning(f"Document {filepath.name} too short after cleaning")
            return None

        # Extract metadata from filename (e.g., "AAPL_10-K.html")
        parts = filepath.stem.split("_")
        company = parts[0] if parts else "UNKNOWN"
        filing_type = parts[1] if len(parts) > 1 else "10-K"

        return Document(
            page_content=text,
            metadata={
                "company": company,
                "source_file": filepath.name,
                "filing_type": filing_type,
                "original_length": len(text)
            }
        )

    def chunk_document(self, document: Document) -> List[Document]:
        """
        Split a document into chunks.

        Args:
            document: LangChain Document to chunk

        Returns:
            List of chunk Documents with metadata
        """
        chunks = self.splitter.split_documents([document])

        # Enhance metadata for each chunk
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_id"] = i
            chunk.metadata["chunk_length"] = len(chunk.page_content)

            # Try to detect section
            section = self.detect_section(chunk.page_content)
            if section:
                chunk.metadata["section"] = section

        return chunks

    def process_all_filings(
        self,
        raw_dir: Optional[Path] = None
    ) -> List[Document]:
        """
        Process all SEC filings in a directory.

        Args:
            raw_dir: Directory containing HTML filings

        Returns:
            List of chunk Documents from all filings
        """
        raw_path = raw_dir or self.settings.raw_data_dir

        if not raw_path.exists():
            logger.error(f"Directory not found: {raw_path}")
            return []

        all_chunks = []
        companies_processed = []

        for filepath in raw_path.glob("*.html"):
            document = self.load_document(filepath)
            if document:
                chunks = self.chunk_document(document)
                all_chunks.extend(chunks)
                companies_processed.append(document.metadata["company"])

        # Log statistics
        if all_chunks:
            avg_size = sum(c.metadata["chunk_length"] for c in all_chunks) / len(all_chunks)
            logger.info(f"Processed {len(companies_processed)} documents")
            logger.info(f"Created {len(all_chunks)} chunks")
            logger.info(f"Average chunk size: {avg_size:.0f} characters")
        else:
            logger.warning("No documents processed")

        return all_chunks

    def save_sample_chunks(
        self,
        chunks: List[Document],
        output_path: Optional[Path] = None,
        num_samples: int = 5
    ) -> None:
        """
        Save sample chunks for inspection.

        Args:
            chunks: List of chunk Documents
            output_path: Path to save JSON file
            num_samples: Number of samples to save
        """
        output_path = output_path or self.settings.processed_data_dir / "sample_chunks.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        samples = []
        for chunk in chunks[:num_samples]:
            samples.append({
                "content": chunk.page_content[:500] + "..." if len(chunk.page_content) > 500 else chunk.page_content,
                "metadata": chunk.metadata
            })

        with open(output_path, "w") as f:
            json.dump(samples, f, indent=2)

        logger.info(f"Sample chunks saved to {output_path}")


def main():
    """Process all SEC filings."""
    logger.add(
        "logs/ingestion_{time}.log",
        rotation="1 day",
        level="INFO"
    )

    processor = SECDocumentProcessor()
    chunks = processor.process_all_filings()

    if chunks:
        processor.save_sample_chunks(chunks)

        # Print summary by company
        companies = {}
        for chunk in chunks:
            company = chunk.metadata.get("company", "UNKNOWN")
            companies[company] = companies.get(company, 0) + 1

        logger.info("\nChunks by company:")
        for company, count in sorted(companies.items()):
            logger.info(f"  {company}: {count} chunks")

        logger.success("Processing complete!")
    else:
        logger.warning("No chunks created. Have you downloaded SEC filings first?")
        logger.info("Run: python src/download_data.py")


if __name__ == "__main__":
    main()
