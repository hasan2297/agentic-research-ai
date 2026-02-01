"""Evaluation script to measure agent performance on test queries."""

import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Any
import time

from src.agent import ResearchAgent
from src.utils import calculate_success_metrics, save_json
from config.settings import get_settings

logger = logging.getLogger(__name__)


class AgentEvaluator:
    """Evaluate research agent on benchmark queries."""

    def __init__(self, test_queries_path: Path = None):
        """
        Initialize evaluator.

        Args:
            test_queries_path: Path to test queries JSON file
        """
        self.settings = get_settings()
        self.test_queries_path = test_queries_path or Path(__file__).parent / "test_queries.json"
        self.agent = None
        self.results = []

    def load_test_queries(self) -> list[dict]:
        """
        Load test queries from JSON file.

        Returns:
            list[dict]: List of test query dictionaries
        """
        if not self.test_queries_path.exists():
            logger.error(f"Test queries file not found: {self.test_queries_path}")
            return []

        with open(self.test_queries_path, 'r', encoding='utf-8') as f:
            queries = json.load(f)

        logger.info(f"Loaded {len(queries)} test queries")
        return queries

    def evaluate_query(self, query_item: dict) -> dict[str, Any]:
        """
        Evaluate agent on a single query.

        Args:
            query_item: Query dictionary with id, query, category, expected_topics

        Returns:
            dict: Evaluation result
        """
        query = query_item["query"]
        logger.info(f"Evaluating query {query_item['id']}: {query}")

        start_time = time.time()

        try:
            # Run agent
            result = self.agent.run(query)

            elapsed_time = time.time() - start_time

            # Check if expected topics are mentioned in the answer
            answer_lower = result.answer.lower()
            expected_topics = query_item.get("expected_topics", [])
            topics_found = [topic for topic in expected_topics if topic.lower() in answer_lower]

            topic_coverage = len(topics_found) / len(expected_topics) if expected_topics else 0.0

            # Build evaluation result
            eval_result = {
                "query_id": query_item["id"],
                "query": query,
                "category": query_item.get("category", "unknown"),
                "success": result.success,
                "iterations": result.iterations,
                "num_sources": len(result.sources),
                "num_tool_calls": len(result.tool_calls),
                "elapsed_time": round(elapsed_time, 2),
                "topic_coverage": round(topic_coverage * 100, 1),
                "topics_found": topics_found,
                "topics_expected": expected_topics,
                "answer_length": len(result.answer),
                "error": result.error_message,
                "timestamp": datetime.now().isoformat()
            }

            logger.info(
                f"Query {query_item['id']} completed: "
                f"success={result.success}, "
                f"iterations={result.iterations}, "
                f"time={elapsed_time:.2f}s, "
                f"topic_coverage={topic_coverage*100:.1f}%"
            )

            return eval_result

        except Exception as e:
            logger.error(f"Error evaluating query {query_item['id']}: {e}")
            elapsed_time = time.time() - start_time

            return {
                "query_id": query_item["id"],
                "query": query,
                "category": query_item.get("category", "unknown"),
                "success": False,
                "error": str(e),
                "elapsed_time": round(elapsed_time, 2),
                "timestamp": datetime.now().isoformat()
            }

    def run_evaluation(self, max_queries: int = None) -> dict[str, Any]:
        """
        Run evaluation on all test queries.

        Args:
            max_queries: Maximum number of queries to evaluate (None for all)

        Returns:
            dict: Evaluation metrics and results
        """
        logger.info("Starting evaluation...")

        # Initialize agent
        logger.info("Initializing research agent...")
        self.agent = ResearchAgent()

        # Load queries
        test_queries = self.load_test_queries()

        if not test_queries:
            logger.error("No test queries found")
            return {}

        # Limit queries if specified
        if max_queries:
            test_queries = test_queries[:max_queries]

        logger.info(f"Evaluating {len(test_queries)} queries...")

        # Evaluate each query
        self.results = []
        for i, query_item in enumerate(test_queries, 1):
            logger.info(f"\n{'='*80}")
            logger.info(f"Query {i}/{len(test_queries)}")
            logger.info(f"{'='*80}")

            result = self.evaluate_query(query_item)
            self.results.append(result)

            # Small delay between queries
            time.sleep(1)

        # Calculate aggregate metrics
        metrics = self._calculate_metrics()

        logger.info("\n" + "="*80)
        logger.info("EVALUATION COMPLETE")
        logger.info("="*80)
        logger.info(f"Success Rate: {metrics['success_rate']:.1f}%")
        logger.info(f"Average Iterations: {metrics['avg_iterations']:.2f}")
        logger.info(f"Average Time: {metrics['avg_time']:.2f}s")
        logger.info(f"Average Topic Coverage: {metrics['avg_topic_coverage']:.1f}%")

        return metrics

    def _calculate_metrics(self) -> dict[str, Any]:
        """
        Calculate aggregate metrics from results.

        Returns:
            dict: Metrics dictionary
        """
        if not self.results:
            return {}

        total = len(self.results)
        successful = sum(1 for r in self.results if r.get("success", False))
        failed = total - successful

        avg_iterations = sum(r.get("iterations", 0) for r in self.results) / total
        avg_time = sum(r.get("elapsed_time", 0) for r in self.results) / total
        avg_sources = sum(r.get("num_sources", 0) for r in self.results) / total
        avg_topic_coverage = sum(r.get("topic_coverage", 0) for r in self.results) / total

        # Category breakdown
        categories = {}
        for result in self.results:
            category = result.get("category", "unknown")
            if category not in categories:
                categories[category] = {"total": 0, "successful": 0}
            categories[category]["total"] += 1
            if result.get("success", False):
                categories[category]["successful"] += 1

        category_metrics = {
            cat: {
                "success_rate": (stats["successful"] / stats["total"] * 100) if stats["total"] > 0 else 0,
                "count": stats["total"]
            }
            for cat, stats in categories.items()
        }

        return {
            "total_queries": total,
            "successful_queries": successful,
            "failed_queries": failed,
            "success_rate": (successful / total * 100) if total > 0 else 0,
            "avg_iterations": round(avg_iterations, 2),
            "avg_time": round(avg_time, 2),
            "avg_sources": round(avg_sources, 2),
            "avg_topic_coverage": round(avg_topic_coverage, 1),
            "category_metrics": category_metrics,
            "timestamp": datetime.now().isoformat(),
            "results": self.results
        }

    def save_results(self, output_path: Path = None) -> None:
        """
        Save evaluation results to JSON file.

        Args:
            output_path: Path to output file
        """
        if not output_path:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = Path(__file__).parent.parent / "outputs" / f"evaluation_{timestamp}.json"

        output_path.parent.mkdir(parents=True, exist_ok=True)

        metrics = self._calculate_metrics()
        save_json(metrics, output_path)

        logger.info(f"Results saved to: {output_path}")

    def print_summary(self) -> None:
        """Print evaluation summary to console."""
        metrics = self._calculate_metrics()

        print("\n" + "="*80)
        print("EVALUATION SUMMARY")
        print("="*80)
        print(f"\nOverall Metrics:")
        print(f"  Total Queries: {metrics['total_queries']}")
        print(f"  Successful: {metrics['successful_queries']}")
        print(f"  Failed: {metrics['failed_queries']}")
        print(f"  Success Rate: {metrics['success_rate']:.1f}%")
        print(f"\nPerformance Metrics:")
        print(f"  Average Iterations: {metrics['avg_iterations']:.2f}")
        print(f"  Average Time: {metrics['avg_time']:.2f}s")
        print(f"  Average Sources: {metrics['avg_sources']:.2f}")
        print(f"  Average Topic Coverage: {metrics['avg_topic_coverage']:.1f}%")

        print(f"\nCategory Breakdown:")
        for category, stats in metrics['category_metrics'].items():
            print(f"  {category}: {stats['success_rate']:.1f}% ({stats['count']} queries)")

        print("\n" + "="*80)


def main():
    """Main function to run evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    evaluator = AgentEvaluator()

    # Run evaluation
    metrics = evaluator.run_evaluation(max_queries=10)

    # Print summary
    evaluator.print_summary()

    # Save results
    evaluator.save_results()


if __name__ == "__main__":
    main()
