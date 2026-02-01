#!/usr/bin/env python
"""Convenience script to run various components of the research agent."""

import sys
import subprocess
import argparse


def run_streamlit():
    """Run the Streamlit application."""
    print("Starting Streamlit application...")
    subprocess.run(["streamlit", "run", "main.py"])


def run_agent_test():
    """Run a test of the agent."""
    print("Running agent test...")
    subprocess.run([sys.executable, "-m", "src.agent"])


def run_evaluation():
    """Run the evaluation script."""
    print("Running evaluation...")
    subprocess.run([sys.executable, "-m", "tests.evaluate_metrics"])


def run_setup():
    """Run the setup script."""
    print("Running setup...")
    subprocess.run([sys.executable, "setup.py"])


def download_data():
    """Download ArXiv dataset."""
    print("Downloading ArXiv dataset...")
    subprocess.run([sys.executable, "-m", "tools.arxiv_loader"])


def index_data():
    """Index data into vector store."""
    print("Indexing data...")
    subprocess.run([sys.executable, "-m", "tools.rag_tool"])


def main():
    """Main function."""
    parser = argparse.ArgumentParser(
        description="Run various components of the Autonomous Research Agent"
    )
    parser.add_argument(
        "command",
        choices=["app", "test", "eval", "setup", "download", "index"],
        help="Command to run"
    )

    args = parser.parse_args()

    commands = {
        "app": run_streamlit,
        "test": run_agent_test,
        "eval": run_evaluation,
        "setup": run_setup,
        "download": download_data,
        "index": index_data,
    }

    if args.command in commands:
        commands[args.command]()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
