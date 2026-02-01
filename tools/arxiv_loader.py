"""ArXiv dataset loader and indexer for RAG system."""

import logging
from pathlib import Path
from typing import Optional
import json

from config.settings import get_settings

logger = logging.getLogger(__name__)


class ArxivLoader:
    """
    Loads and processes ArXiv CS papers dataset.

    Downloads papers from HuggingFace datasets and prepares them for indexing.
    """

    def __init__(self, data_dir: Optional[Path] = None, max_papers: Optional[int] = None):
        """
        Initialize ArXiv loader.

        Args:
            data_dir: Directory to store downloaded papers
            max_papers: Maximum number of papers to load
        """
        settings = get_settings()
        self.data_dir = data_dir or settings.arxiv_data_path
        self.max_papers = max_papers or settings.arxiv_max_papers
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_dataset(self) -> bool:
        """
        Download ArXiv dataset from HuggingFace.

        Returns:
            bool: True if successful, False otherwise
        """
        try:
            logger.info("Downloading ArXiv dataset from HuggingFace...")

            # Try to import datasets library
            try:
                from datasets import load_dataset
            except ImportError:
                logger.error(
                    "datasets library not installed. "
                    "Install with: pip install datasets"
                )
                return False

            # Load ArXiv dataset
            # Using a subset for demonstration - adjust as needed
            dataset = load_dataset(
                "scientific_papers",
                "arxiv",
                split=f"train[:{self.max_papers}]",
                trust_remote_code=True
            )

            logger.info(f"Loaded {len(dataset)} papers from ArXiv")

            # Save papers as JSON for later processing
            papers = []
            for idx, paper in enumerate(dataset):
                paper_data = {
                    "id": f"arxiv_{idx}",
                    "title": paper.get("article", "")[:200],  # First 200 chars as title
                    "abstract": paper.get("abstract", ""),
                    "content": paper.get("article", ""),
                    "section_names": paper.get("section_names", []),
                }
                papers.append(paper_data)

                # Save individual paper (optional)
                if idx < 10:  # Save first 10 as examples
                    paper_file = self.data_dir / f"paper_{idx}.json"
                    with open(paper_file, 'w', encoding='utf-8') as f:
                        json.dump(paper_data, f, indent=2)

            # Save all papers metadata
            metadata_file = self.data_dir / "papers_metadata.json"
            with open(metadata_file, 'w', encoding='utf-8') as f:
                json.dump(papers, f, indent=2)

            logger.info(f"Saved {len(papers)} papers to {self.data_dir}")
            return True

        except Exception as e:
            logger.error(f"Error downloading ArXiv dataset: {e}")
            return False

    def create_sample_dataset(self) -> bool:
        """
        Create a small sample dataset for testing when download fails.

        Returns:
            bool: True if successful
        """
        logger.info("Creating sample ArXiv dataset for testing...")

        sample_papers = [
            {
                "id": "arxiv_sample_1",
                "title": "Attention Is All You Need",
                "abstract": "The dominant sequence transduction models are based on complex recurrent "
                           "or convolutional neural networks that include an encoder and a decoder. "
                           "The best performing models also connect the encoder and decoder through "
                           "an attention mechanism. We propose a new simple network architecture, "
                           "the Transformer, based solely on attention mechanisms.",
                "content": "Full paper content about transformers and attention mechanisms...",
                "section_names": ["Introduction", "Background", "Model Architecture", "Experiments"]
            },
            {
                "id": "arxiv_sample_2",
                "title": "BERT: Pre-training of Deep Bidirectional Transformers",
                "abstract": "We introduce a new language representation model called BERT, which stands "
                           "for Bidirectional Encoder Representations from Transformers. Unlike recent "
                           "language representation models, BERT is designed to pre-train deep bidirectional "
                           "representations from unlabeled text by jointly conditioning on both left and right context.",
                "content": "Full paper content about BERT and bidirectional training...",
                "section_names": ["Introduction", "Related Work", "BERT", "Experiments", "Conclusion"]
            },
            {
                "id": "arxiv_sample_3",
                "title": "GPT-3: Language Models are Few-Shot Learners",
                "abstract": "Recent work has demonstrated substantial gains on many NLP tasks and benchmarks "
                           "by pre-training on a large corpus of text followed by fine-tuning on a specific task. "
                           "We show that scaling up language models greatly improves task-agnostic, few-shot performance.",
                "content": "Full paper content about GPT-3 and few-shot learning...",
                "section_names": ["Introduction", "Approach", "Results", "Discussion"]
            },
            {
                "id": "arxiv_sample_4",
                "title": "Deep Residual Learning for Image Recognition",
                "abstract": "Deeper neural networks are more difficult to train. We present a residual learning "
                           "framework to ease the training of networks that are substantially deeper than those used "
                           "previously. We explicitly reformulate the layers as learning residual functions with "
                           "reference to the layer inputs.",
                "content": "Full paper content about ResNet architecture...",
                "section_names": ["Introduction", "Related Work", "Deep Residual Learning", "Experiments"]
            },
            {
                "id": "arxiv_sample_5",
                "title": "Generative Adversarial Networks",
                "abstract": "We propose a new framework for estimating generative models via an adversarial process, "
                           "in which we simultaneously train two models: a generative model G that captures the data "
                           "distribution, and a discriminative model D that estimates the probability that a sample "
                           "came from the training data rather than G.",
                "content": "Full paper content about GANs and adversarial training...",
                "section_names": ["Introduction", "Adversarial Networks", "Experiments", "Conclusion"]
            }
        ]

        # Save sample papers
        for paper in sample_papers:
            paper_file = self.data_dir / f"{paper['id']}.json"
            with open(paper_file, 'w', encoding='utf-8') as f:
                json.dump(paper, f, indent=2)

        # Save metadata
        metadata_file = self.data_dir / "papers_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(sample_papers, f, indent=2)

        logger.info(f"Created {len(sample_papers)} sample papers in {self.data_dir}")
        return True

    def load_papers(self) -> list[dict]:
        """
        Load papers from local storage.

        Returns:
            list[dict]: List of paper dictionaries
        """
        metadata_file = self.data_dir / "papers_metadata.json"

        if not metadata_file.exists():
            logger.warning("No papers found. Creating sample dataset...")
            self.create_sample_dataset()

        try:
            with open(metadata_file, 'r', encoding='utf-8') as f:
                papers = json.load(f)

            logger.info(f"Loaded {len(papers)} papers from {metadata_file}")
            return papers

        except Exception as e:
            logger.error(f"Error loading papers: {e}")
            return []

    def get_paper_texts(self) -> list[str]:
        """
        Get all paper texts for indexing.

        Returns:
            list[str]: List of paper text content
        """
        papers = self.load_papers()
        texts = []

        for paper in papers:
            # Combine title, abstract, and content
            text = f"Title: {paper.get('title', '')}\n\n"
            text += f"Abstract: {paper.get('abstract', '')}\n\n"
            text += f"Content: {paper.get('content', '')}"
            texts.append(text)

        return texts

    def get_paper_metadata(self) -> list[dict]:
        """
        Get metadata for all papers.

        Returns:
            list[dict]: List of paper metadata
        """
        papers = self.load_papers()
        metadata = []

        for paper in papers:
            metadata.append({
                "id": paper.get("id", ""),
                "title": paper.get("title", ""),
                "source": "arxiv",
            })

        return metadata


def main():
    """Main function to download and prepare ArXiv dataset."""
    loader = ArxivLoader()

    # Try to download real dataset
    success = loader.download_dataset()

    if not success:
        # Fall back to sample dataset
        logger.info("Falling back to sample dataset creation")
        loader.create_sample_dataset()

    # Verify papers are loaded
    papers = loader.load_papers()
    logger.info(f"Total papers available: {len(papers)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
