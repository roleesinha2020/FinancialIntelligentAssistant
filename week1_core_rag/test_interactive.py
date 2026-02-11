#!/usr/bin/env python3
"""
Interactive Test Script
=======================
Simple script to test the RAG system manually.

USAGE:
    python test_interactive.py          # Run sample queries + chat
    python test_interactive.py --chat   # Skip samples, go straight to chat
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

def main():
    print("\n" + "=" * 60)
    print("SEC FINANCIAL ASSISTANT - Interactive Test")
    print("=" * 60)

    # Check for .env
    if not Path(".env").exists():
        print("\n⚠️  No .env file found!")
        print("   Run: cp .env.example .env")
        print("   Then add your OPENAI_API_KEY")
        return

    # Import after path setup
    from vector_store import VectorStoreManager
    from rag_chain import SECFinancialAssistant

    print("\n📦 Loading vector store...")
    try:
        manager = VectorStoreManager()
        vectorstore = manager.get_vectorstore()
    except Exception as e:
        print(f"\n❌ Failed to load vector store: {e}")
        print("\n   Have you run the ingestion step?")
        print("   Run: python run.py --download")
        print("   Then: python run.py --ingest")
        return

    print("🤖 Creating assistant...")
    assistant = SECFinancialAssistant(vectorstore)

    # Check if user wants to skip samples
    skip_samples = "--chat" in sys.argv

    if not skip_samples:
        # Run sample queries
        sample_queries = [
            "What are Apple's main products?",
            "What business risks does Tesla face?",
            "Does Microsoft mention cloud computing?",
        ]

        print("\n" + "=" * 60)
        print("SAMPLE QUERIES")
        print("=" * 60)

        for i, query in enumerate(sample_queries, 1):
            print(f"\n[{i}/{len(sample_queries)}] {query}")
            print("-" * 60)

            try:
                result = assistant.query(query)

                # Print answer (truncated if long)
                answer = result["answer"]
                if len(answer) > 500:
                    answer = answer[:500] + "..."
                print(f"\n📝 Answer:\n{answer}")

                # Print sources
                companies = ", ".join(result["source_companies"])
                print(f"\n📚 Sources: {companies}")

            except Exception as e:
                print(f"❌ Error: {e}")

            print()

    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE")
    print("=" * 60)
    print("Type your questions below. Commands:")
    print("  'quit' or 'q' - Exit")
    print("  'sources'     - Show full sources for last query")
    print("  'clear'       - Clear screen")
    print()

    last_result = None

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n👋 Goodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "q"]:
            print("👋 Goodbye!")
            break

        if user_input.lower() == "clear":
            print("\033[2J\033[H")  # Clear screen
            continue

        if user_input.lower() == "sources" and last_result:
            print("\n📚 Full Sources:")
            for i, doc in enumerate(last_result["sources"][:5], 1):
                company = doc.metadata.get("company", "Unknown")
                section = doc.metadata.get("section", "N/A")
                content = doc.page_content[:200].replace("\n", " ")
                print(f"\n[{i}] {company} ({section})")
                print(f"    {content}...")
            print()
            continue

        # Process query
        try:
            print("\n🔍 Searching...")
            result = assistant.query(user_input)
            last_result = result

            print(f"\n📝 Answer:\n{result['answer']}")
            print(f"\n📚 Sources: {', '.join(result['source_companies'])}")
            print()

        except Exception as e:
            print(f"\n❌ Error: {e}\n")


if __name__ == "__main__":
    main()
