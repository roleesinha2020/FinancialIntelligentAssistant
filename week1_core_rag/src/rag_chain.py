"""
RAG Chain Module
================
PURPOSE: Core question-answering engine combining retrieval + generation.

WHAT IT DOES:
1. Takes a user question about SEC filings
2. Retrieves relevant document chunks from vector store
3. Sends chunks + question to LLM (GPT-4) with financial analyst prompt
4. Returns answer with source citations

HOW RAG WORKS:
    User Question → Embed → Search Vector Store → Get Top K Chunks
    → Build Prompt with Context → LLM Generates Answer → Return with Sources

USAGE:
    assistant = SECFinancialAssistant(vectorstore)
    result = assistant.query("What are Tesla's business risks?")
    print(result["answer"])
"""

from typing import Dict, List
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from loguru import logger

from config import get_settings


def format_docs(docs):
    """Format retrieved documents into a single context string."""
    return "\n\n".join(doc.page_content for doc in docs)


class SECFinancialAssistant:
    """
    RAG-powered financial assistant for SEC filings.
    Answers questions using retrieved context from 10-K filings.
    """

    # Prompt template for financial analysis
    PROMPT_TEMPLATE = """You are a financial analyst assistant helping investors understand SEC filings.

Use the following context from SEC 10-K filings to answer the question accurately.

CRITICAL RULES:
1. Answer ONLY using information from the context below
2. ALWAYS cite which company's filing you're referencing
3. If you don't have enough information, say so explicitly
4. Be precise with numbers - include units (million, billion)
5. Never make up information

Context from SEC Filings:
{context}

Question: {question}

Professional Answer:"""

    def __init__(self, vectorstore):
        self.settings = get_settings()
        self.vectorstore = vectorstore

        # Initialize LLM
        self.llm = ChatOpenAI(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            openai_api_key=self.settings.openai_api_key
        )

        # Create retriever
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.settings.retrieval_k}
        )

        # Create prompt
        self.prompt = ChatPromptTemplate.from_template(self.PROMPT_TEMPLATE)

        # Create RAG chain using LCEL
        self.rag_chain = (
            {"context": self.retriever | format_docs, "question": RunnablePassthrough()}
            | self.prompt
            | self.llm
            | StrOutputParser()
        )

    def query(self, question: str) -> Dict:
        """
        Ask a question and get answer with sources.

        Args:
            question: Question about SEC filings

        Returns:
            Dict with question, answer, sources, and source_companies
        """
        logger.info(f"Processing: {question}")

        # Get source documents separately for citation
        source_docs = self.retriever.invoke(question)

        # Get answer from chain
        answer = self.rag_chain.invoke(question)

        # Extract unique companies from sources
        companies = list(set(
            doc.metadata.get("company", "Unknown")
            for doc in source_docs
        ))

        return {
            "question": question,
            "answer": answer,
            "sources": source_docs,
            "source_companies": companies
        }

    def print_result(self, result: Dict) -> None:
        """Pretty print a query result."""
        print("\n" + "=" * 80)
        print("QUESTION")
        print("=" * 80)
        print(result["question"])

        print("\n" + "=" * 80)
        print("ANSWER")
        print("=" * 80)
        print(result["answer"])

        print("\n" + "=" * 80)
        print("SOURCES")
        print("=" * 80)
        print(f"Companies: {', '.join(result['source_companies'])}")

        for i, doc in enumerate(result["sources"][:3], 1):
            company = doc.metadata.get("company", "Unknown")
            preview = doc.page_content[:120].replace("\n", " ")
            print(f"\n{i}. [{company}] {preview}...")

    def interactive_session(self) -> None:
        """Run interactive Q&A session."""
        print("\nSEC Financial Assistant (Week 1 Demo)")
        print("=" * 80)
        print("Ask questions about SEC filings. Type 'quit' to exit.\n")

        while True:
            question = input("You: ").strip()

            if question.lower() in ["quit", "exit", "q"]:
                print("Goodbye!")
                break

            if not question:
                continue

            try:
                result = self.query(question)
                self.print_result(result)
            except Exception as e:
                print(f"Error: {e}")


def main():
    """Demo the RAG chain."""
    from vector_store import VectorStoreManager

    logger.add("logs/rag_{time}.log", rotation="1 day", level="INFO")

    # Load vector store
    manager = VectorStoreManager()
    vectorstore = manager.get_vectorstore()

    # Create assistant
    assistant = SECFinancialAssistant(vectorstore)

    # Test queries
    test_questions = [
        "What are Tesla's main business risks?",
        "What was Microsoft's revenue in their latest filing?",
        "What are Apple's primary products?",
    ]

    print("Running test queries...\n")
    for question in test_questions:
        result = assistant.query(question)
        assistant.print_result(result)

    # Start interactive mode
    print("\n" + "=" * 80)
    print("Tests complete! Starting interactive mode...\n")
    assistant.interactive_session()


if __name__ == "__main__":
    main()
