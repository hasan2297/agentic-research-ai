"""Utility functions for the research agent."""

import logging
from pathlib import Path
from datetime import datetime
from typing import Any, Optional
import json


def setup_logging(
    log_level: str = "INFO",
    log_dir: Optional[Path] = None,
    log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration.

    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_dir: Directory for log files
        log_file: Name of log file (defaults to timestamped name)

    Returns:
        logging.Logger: Configured logger instance
    """
    logger = logging.getLogger("research_agent")
    logger.setLevel(getattr(logging, log_level.upper()))

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)

    # File handler (if log_dir provided)
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
        if not log_file:
            log_file = f"agent_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"

        file_handler = logging.FileHandler(log_dir / log_file)
        file_handler.setLevel(logging.DEBUG)
        file_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
        )
        file_handler.setFormatter(file_formatter)
        logger.addHandler(file_handler)

    return logger


def format_search_results(results: list[dict[str, Any]], max_results: int = 5) -> str:
    """
    Format search results into a readable string for LLM context.

    Args:
        results: List of search result dictionaries
        max_results: Maximum number of results to include

    Returns:
        str: Formatted search results
    """
    if not results:
        return "No search results found."

    formatted = []
    for i, result in enumerate(results[:max_results], 1):
        title = result.get("title", "No title")
        snippet = result.get("snippet", "No description")
        url = result.get("url", "")
        source = result.get("source", "unknown")

        formatted.append(
            f"{i}. [{source.upper()}] {title}\n"
            f"   {snippet}\n"
            f"   URL: {url}\n"
        )

    return "\n".join(formatted)


def truncate_text(text: str, max_length: int = 2000, suffix: str = "...") -> str:
    """
    Truncate text to maximum length.

    Args:
        text: Text to truncate
        max_length: Maximum length
        suffix: Suffix to add if truncated

    Returns:
        str: Truncated text
    """
    if len(text) <= max_length:
        return text

    return text[:max_length - len(suffix)] + suffix


def save_json(data: Any, file_path: Path) -> None:
    """
    Save data as JSON file.

    Args:
        data: Data to save (must be JSON serializable)
        file_path: Path to save file
    """
    file_path.parent.mkdir(parents=True, exist_ok=True)

    with open(file_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def load_json(file_path: Path) -> Any:
    """
    Load data from JSON file.

    Args:
        file_path: Path to JSON file

    Returns:
        Any: Loaded data
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def chunk_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200
) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Text to chunk
        chunk_size: Size of each chunk in characters
        chunk_overlap: Overlap between chunks in characters

    Returns:
        list[str]: List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)

        # Move start forward by (chunk_size - overlap)
        start += chunk_size - chunk_overlap

        # Prevent infinite loop for very small overlaps
        if start >= len(text) - chunk_overlap:
            break

    return chunks


def sanitize_query(query: str) -> str:
    """
    Sanitize user query by removing potentially harmful characters.

    Args:
        query: User input query

    Returns:
        str: Sanitized query
    """
    # Remove control characters
    sanitized = ''.join(char for char in query if ord(char) >= 32 or char in '\n\t')

    # Limit length
    sanitized = sanitized[:1000]

    # Strip whitespace
    sanitized = sanitized.strip()

    return sanitized


def calculate_success_metrics(results: list[dict[str, Any]]) -> dict[str, float]:
    """
    Calculate success metrics from a list of results.

    Args:
        results: List of result dictionaries with 'success' field

    Returns:
        dict: Metrics including success rate, average iterations, etc.
    """
    if not results:
        return {
            "success_rate": 0.0,
            "total_queries": 0,
            "successful_queries": 0,
            "failed_queries": 0,
            "avg_iterations": 0.0,
        }

    total = len(results)
    successful = sum(1 for r in results if r.get("success", False))
    failed = total - successful

    avg_iterations = sum(r.get("iterations", 0) for r in results) / total if total > 0 else 0

    return {
        "success_rate": (successful / total * 100) if total > 0 else 0.0,
        "total_queries": total,
        "successful_queries": successful,
        "failed_queries": failed,
        "avg_iterations": round(avg_iterations, 2),
    }
