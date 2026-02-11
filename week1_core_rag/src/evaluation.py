"""
Evaluation Module
=================
PURPOSE: Measures RAG system quality with automated tests.

WHAT IT DOES:
1. Runs predefined test questions against the RAG system
2. Checks if correct company documents were retrieved
3. Measures keyword coverage in answers
4. Tracks citation rate (did answer mention sources?)
5. Generates quality report with pass/fail metrics

KEY METRICS:
- Retrieval Accuracy: Were the right documents found?
- Citation Rate: Did answers reference source companies?
- Keyword Coverage: Were expected terms present?
- Answer Quality: Length and completeness checks

USAGE:
    evaluator = BasicRAGEvaluator()
    report = evaluator.run_evaluation(assistant)
    print(f"Pass rate: {report['pass_rate']:.1%}")
"""

from typing import List, Dict
import json
from dataclasses import dataclass, asdict
from pathlib import Path

from loguru import logger

from config import get_settings


@dataclass
class TestCase:
    """A test case for evaluation."""
    question: str
    expected_company: str
    should_mention: List[str]
    category: str


@dataclass
class TestResult:
    """Result from evaluating a test case."""
    question: str
    category: str
    correct_company: bool
    keyword_coverage: float
    has_citation: bool
    word_count: int
    passed: bool


class BasicRAGEvaluator:
    """Simple evaluation framework for Week 1."""

    def __init__(self):
        self.settings = get_settings()
        self.results: List[TestResult] = []

    def get_test_cases(self) -> List[TestCase]:
        """Create test cases with expected behavior."""
        return [
            TestCase(
                question="What are Apple's main products?",
                expected_company="AAPL",
                should_mention=["iPhone", "Mac", "iPad"],
                category="business_overview"
            ),
            TestCase(
                question="What was Amazon's revenue?",
                expected_company="AMZN",
                should_mention=["revenue", "billion"],
                category="financial_metrics"
            ),
            TestCase(
                question="What are Tesla's business risks?",
                expected_company="TSLA",
                should_mention=["risk"],
                category="risk_assessment"
            ),
            TestCase(
                question="Does Microsoft mention cloud services?",
                expected_company="MSFT",
                should_mention=["cloud", "Azure"],
                category="business_strategy"
            ),
            TestCase(
                question="What is Google's AI strategy?",
                expected_company="GOOGL",
                should_mention=["AI"],
                category="technology"
            ),
        ]

    def evaluate_retrieval(self, result: Dict, test_case: TestCase) -> bool:
        """Check if correct company was retrieved."""
        companies = [c.upper() for c in result.get("source_companies", [])]
        return test_case.expected_company.upper() in companies

    def evaluate_keywords(self, answer: str, should_mention: List[str]) -> float:
        """Calculate keyword coverage (0.0 to 1.0)."""
        if not should_mention:
            return 1.0

        answer_lower = answer.lower()
        found = sum(1 for term in should_mention if term.lower() in answer_lower)
        return found / len(should_mention)

    def evaluate_citation(self, answer: str, expected_company: str) -> bool:
        """Check if company was cited in answer."""
        answer_lower = answer.lower()
        company_lower = expected_company.lower()

        # Check for ticker or company name variations
        company_names = {
            "AAPL": ["apple"],
            "AMZN": ["amazon"],
            "TSLA": ["tesla"],
            "MSFT": ["microsoft"],
            "GOOGL": ["google", "alphabet"],
        }

        names_to_check = company_names.get(expected_company.upper(), [company_lower])
        return any(name in answer_lower for name in names_to_check)

    def evaluate_single(self, assistant, test_case: TestCase) -> TestResult:
        """Evaluate a single test case."""
        logger.info(f"Testing: {test_case.question[:50]}...")

        # Run query
        result = assistant.query(test_case.question)
        answer = result["answer"]

        # Evaluate
        correct_company = self.evaluate_retrieval(result, test_case)
        keyword_coverage = self.evaluate_keywords(answer, test_case.should_mention)
        has_citation = self.evaluate_citation(answer, test_case.expected_company)
        word_count = len(answer.split())

        # Determine pass/fail
        passed = (
            correct_company and
            keyword_coverage >= 0.5 and
            has_citation and
            50 < word_count < 500
        )

        return TestResult(
            question=test_case.question,
            category=test_case.category,
            correct_company=correct_company,
            keyword_coverage=keyword_coverage,
            has_citation=has_citation,
            word_count=word_count,
            passed=passed
        )

    def run_evaluation(self, assistant) -> Dict:
        """Run full evaluation suite."""
        test_cases = self.get_test_cases()
        self.results = []

        logger.info(f"\nRunning {len(test_cases)} test cases...")

        for test_case in test_cases:
            result = self.evaluate_single(assistant, test_case)
            self.results.append(result)

            status = "PASS" if result.passed else "FAIL"
            logger.info(f"  [{status}] {test_case.category}")

        return self.generate_report()

    def generate_report(self) -> Dict:
        """Generate evaluation report."""
        if not self.results:
            return {}

        total = len(self.results)
        passed = sum(1 for r in self.results if r.passed)

        retrieval_accuracy = sum(1 for r in self.results if r.correct_company) / total
        citation_rate = sum(1 for r in self.results if r.has_citation) / total
        avg_keyword_coverage = sum(r.keyword_coverage for r in self.results) / total

        report = {
            "total_tests": total,
            "passed": passed,
            "pass_rate": passed / total,
            "retrieval_accuracy": retrieval_accuracy,
            "citation_rate": citation_rate,
            "avg_keyword_coverage": avg_keyword_coverage,
            "results": [asdict(r) for r in self.results]
        }

        # Print summary
        print("\n" + "=" * 80)
        print("EVALUATION REPORT - WEEK 1")
        print("=" * 80)
        print(f"\nTotal Tests: {total}")
        print(f"Passed: {passed}/{total} ({passed/total:.0%})")
        print(f"\nMetrics:")
        print(f"  Retrieval Accuracy: {retrieval_accuracy:.0%}")
        print(f"  Citation Rate: {citation_rate:.0%}")
        print(f"  Keyword Coverage: {avg_keyword_coverage:.0%}")
        print("=" * 80)

        return report

    def save_report(self, report: Dict, output_path: Path = None) -> None:
        """Save report to JSON file."""
        output_path = output_path or self.settings.processed_data_dir / "evaluation_report.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, "w") as f:
            json.dump(report, f, indent=2)

        logger.info(f"Report saved to {output_path}")


def main():
    """Run evaluation on the RAG system."""
    from vector_store import VectorStoreManager
    from rag_chain import SECFinancialAssistant

    logger.add("logs/evaluation_{time}.log", rotation="1 day", level="INFO")

    # Load system
    manager = VectorStoreManager()
    vectorstore = manager.get_vectorstore()
    assistant = SECFinancialAssistant(vectorstore)

    # Run evaluation
    evaluator = BasicRAGEvaluator()
    report = evaluator.run_evaluation(assistant)
    evaluator.save_report(report)

    logger.success("Evaluation complete!")


if __name__ == "__main__":
    main()
