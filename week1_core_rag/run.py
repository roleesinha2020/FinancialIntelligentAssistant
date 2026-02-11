#!/usr/bin/env python3
"""
Week 1 Runner Script
====================
PURPOSE: Single entry point to run the entire Week 1 RAG pipeline.

STEPS:
1. Download SEC filings from EDGAR
2. Process and chunk documents
3. Create vector store with embeddings
4. Run test queries
5. Execute evaluation suite
6. Start interactive chat mode

USAGE:
    python run.py              # Run everything
    python run.py --download   # Only download SEC filings
    python run.py --ingest     # Only process and ingest
    python run.py --evaluate   # Only run evaluation
    python run.py --chat       # Only start chat mode
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from loguru import logger


def setup_logging():
    """Configure logging."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    logger.add(
        log_dir / "run_{time}.log",
        rotation="1 day",
        retention="7 days",
        level="INFO"
    )


def download_filings():
    """Step 1: Download SEC filings."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 1: Downloading SEC Filings")
    logger.info("=" * 80)

    from download_data import SECDownloader, DEFAULT_COMPANIES

    with SECDownloader() as downloader:
        results = downloader.download_multiple(DEFAULT_COMPANIES)

    logger.info(f"Downloaded {len(results)}/{len(DEFAULT_COMPANIES)} filings")
    return len(results) > 0


def process_and_ingest():
    """Step 2 & 3: Process documents and create vector store."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 2: Processing Documents")
    logger.info("=" * 80)

    from ingestion import SECDocumentProcessor
    from vector_store import VectorStoreManager

    # Process documents
    processor = SECDocumentProcessor()
    chunks = processor.process_all_filings()

    if not chunks:
        logger.error("No documents found. Run with --download first.")
        return False

    processor.save_sample_chunks(chunks)

    logger.info("\n" + "=" * 80)
    logger.info("STEP 3: Creating Vector Store")
    logger.info("=" * 80)

    # Ingest into vector store
    manager = VectorStoreManager()
    manager.ingest_documents(chunks)

    # Test retrieval
    manager.test_retrieval([
        "What are Apple's main business risks?",
        "What was Amazon's revenue?",
    ])

    return True


def run_evaluation():
    """Step 4: Run evaluation suite."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 4: Running Evaluation")
    logger.info("=" * 80)

    from vector_store import VectorStoreManager
    from rag_chain import SECFinancialAssistant
    from evaluation import BasicRAGEvaluator

    manager = VectorStoreManager()
    vectorstore = manager.get_vectorstore()
    assistant = SECFinancialAssistant(vectorstore)

    evaluator = BasicRAGEvaluator()
    report = evaluator.run_evaluation(assistant)
    evaluator.save_report(report)

    return report.get("pass_rate", 0) >= 0.5


def start_chat():
    """Step 5: Start interactive chat."""
    logger.info("\n" + "=" * 80)
    logger.info("STEP 5: Interactive Chat Mode")
    logger.info("=" * 80)

    from vector_store import VectorStoreManager
    from rag_chain import SECFinancialAssistant

    manager = VectorStoreManager()
    vectorstore = manager.get_vectorstore()
    assistant = SECFinancialAssistant(vectorstore)

    assistant.interactive_session()


def run_full_pipeline():
    """Run the complete pipeline."""
    setup_logging()

    logger.info("\n" + "=" * 80)
    logger.info("SEC FINANCIAL INTELLIGENCE ASSISTANT - WEEK 1")
    logger.info("=" * 80)

    # Check for .env file
    env_file = Path(".env")
    if not env_file.exists():
        logger.warning("No .env file found!")
        logger.info("Copy .env.example to .env and add your OpenAI API key")
        logger.info("  cp .env.example .env")
        return

    # Step 1: Download
    if not download_filings():
        logger.warning("Download had issues, but continuing...")

    # Step 2 & 3: Process and Ingest
    if not process_and_ingest():
        logger.error("Processing failed. Exiting.")
        return

    # Step 4: Evaluate
    run_evaluation()

    # Step 5: Chat
    print("\n" + "=" * 80)
    print("Pipeline complete! Starting interactive mode...")
    print("=" * 80)

    start_chat()


def main():
    parser = argparse.ArgumentParser(
        description="Week 1 RAG Pipeline Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python run.py              # Run everything
    python run.py --download   # Only download SEC filings
    python run.py --ingest     # Only process and ingest
    python run.py --evaluate   # Only run evaluation
    python run.py --chat       # Only start chat mode
        """
    )

    parser.add_argument("--download", action="store_true", help="Download SEC filings")
    parser.add_argument("--ingest", action="store_true", help="Process and ingest documents")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation suite")
    parser.add_argument("--chat", action="store_true", help="Start interactive chat")

    args = parser.parse_args()

    setup_logging()

    # If specific step requested
    if args.download:
        download_filings()
    elif args.ingest:
        process_and_ingest()
    elif args.evaluate:
        run_evaluation()
    elif args.chat:
        start_chat()
    else:
        # Run full pipeline
        run_full_pipeline()


if __name__ == "__main__":
    main()
