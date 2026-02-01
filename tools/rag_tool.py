"""RAG (Retrieval-Augmented Generation) tool using FAISS or ChromaDB."""

import logging
from pathlib import Path
from typing import Any, Literal, Optional
from langchain_core.tools import Tool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings

from config.settings import get_settings
from .arxiv_loader import ArxivLoader

logger = logging.getLogger(__name__)


class RAGTool:
    """
    Retrieval-Augmented Generation tool for semantic search over ArXiv papers.

    Supports both FAISS and ChromaDB as vector store backends.
    """

    def __init__(
        self,
        vector_store_type: Optional[Literal["faiss", "chromadb"]] = None,
        embeddings_model: Optional[str] = None,
        vector_store_path: Optional[Path] = None
    ):
        """
        Initialize RAG tool.

        Args:
            vector_store_type: Type of vector store to use
            embeddings_model: Name of embeddings model
            vector_store_path: Path to vector store directory
        """
        settings = get_settings()
        self.vector_store_type = vector_store_type or settings.vector_store_type
        self.embeddings_model_name = embeddings_model or settings.embeddings_model
        self.vector_store_path = vector_store_path or settings.vector_store_path
        self.vector_store_path.mkdir(parents=True, exist_ok=True)

        # Initialize embeddings
        logger.info(f"Loading embeddings model: {self.embeddings_model_name}")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embeddings_model_name,
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )

        # Initialize vector store
        self.vectorstore = None
        self.is_indexed = False

    def create_or_load_vectorstore(self) -> None:
        """Create new vector store or load existing one."""
        if self.vector_store_type == "faiss":
            self._create_or_load_faiss()
        elif self.vector_store_type == "chromadb":
            self._create_or_load_chromadb()
        else:
            raise ValueError(f"Unsupported vector store type: {self.vector_store_type}")

    def _create_or_load_faiss(self) -> None:
        """Create or load FAISS vector store."""
        try:
            from langchain_community.vectorstores import FAISS

            faiss_index_path = self.vector_store_path / "faiss_index"

            # Try to load existing index
            if faiss_index_path.exists():
                logger.info("Loading existing FAISS index...")
                try:
                    self.vectorstore = FAISS.load_local(
                        str(faiss_index_path),
                        self.embeddings,
                        allow_dangerous_deserialization=True
                    )
                    self.is_indexed = True
                    logger.info("FAISS index loaded successfully")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load existing FAISS index: {e}")

            # Create new index
            logger.info("Creating new FAISS index...")
            self._index_documents_faiss()

        except ImportError:
            logger.error("FAISS not installed. Install with: pip install faiss-cpu")
            raise

    def _create_or_load_chromadb(self) -> None:
        """Create or load ChromaDB vector store."""
        try:
            from langchain_community.vectorstores import Chroma

            chroma_path = self.vector_store_path / "chroma_db"

            # Try to load existing collection
            if chroma_path.exists():
                logger.info("Loading existing ChromaDB collection...")
                try:
                    self.vectorstore = Chroma(
                        persist_directory=str(chroma_path),
                        embedding_function=self.embeddings
                    )
                    self.is_indexed = True
                    logger.info("ChromaDB collection loaded successfully")
                    return
                except Exception as e:
                    logger.warning(f"Failed to load existing ChromaDB: {e}")

            # Create new collection
            logger.info("Creating new ChromaDB collection...")
            self._index_documents_chromadb()

        except ImportError:
            logger.error("ChromaDB not installed. Install with: pip install chromadb")
            raise

    def _index_documents_faiss(self) -> None:
        """Index ArXiv documents using FAISS."""
        from langchain_community.vectorstores import FAISS

        # Load ArXiv papers
        loader = ArxivLoader()
        papers_text = loader.get_paper_texts()
        papers_metadata = loader.get_paper_metadata()

        if not papers_text:
            logger.error("No papers found to index")
            return

        # Split documents into chunks
        settings = get_settings()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
        )

        all_chunks = []
        all_metadata = []

        for text, metadata in zip(papers_text, papers_metadata):
            chunks = text_splitter.split_text(text)
            all_chunks.extend(chunks)
            # Repeat metadata for each chunk
            all_metadata.extend([metadata] * len(chunks))

        logger.info(f"Split {len(papers_text)} papers into {len(all_chunks)} chunks")

        # Create FAISS index
        self.vectorstore = FAISS.from_texts(
            texts=all_chunks,
            embedding=self.embeddings,
            metadatas=all_metadata
        )

        # Save index
        faiss_index_path = self.vector_store_path / "faiss_index"
        self.vectorstore.save_local(str(faiss_index_path))
        self.is_indexed = True

        logger.info(f"FAISS index created and saved to {faiss_index_path}")

    def _index_documents_chromadb(self) -> None:
        """Index ArXiv documents using ChromaDB."""
        from langchain_community.vectorstores import Chroma

        # Load ArXiv papers
        loader = ArxivLoader()
        papers_text = loader.get_paper_texts()
        papers_metadata = loader.get_paper_metadata()

        if not papers_text:
            logger.error("No papers found to index")
            return

        # Split documents into chunks
        settings = get_settings()
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
            length_function=len,
        )

        all_chunks = []
        all_metadata = []

        for text, metadata in zip(papers_text, papers_metadata):
            chunks = text_splitter.split_text(text)
            all_chunks.extend(chunks)
            all_metadata.extend([metadata] * len(chunks))

        logger.info(f"Split {len(papers_text)} papers into {len(all_chunks)} chunks")

        # Create ChromaDB collection
        chroma_path = self.vector_store_path / "chroma_db"
        self.vectorstore = Chroma.from_texts(
            texts=all_chunks,
            embedding=self.embeddings,
            metadatas=all_metadata,
            persist_directory=str(chroma_path)
        )

        self.is_indexed = True
        logger.info(f"ChromaDB collection created at {chroma_path}")

    def search(self, query: str, k: int = 5) -> list[dict[str, Any]]:
        """
        Search for relevant documents.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            list[dict]: Search results with content and metadata
        """
        if not self.vectorstore:
            logger.warning("Vector store not initialized. Creating it now...")
            self.create_or_load_vectorstore()

        if not self.vectorstore:
            logger.error("Failed to initialize vector store")
            return []

        try:
            # Perform similarity search
            results = self.vectorstore.similarity_search_with_score(query, k=k)

            formatted_results = []
            for doc, score in results:
                formatted_results.append({
                    "content": doc.page_content,
                    "metadata": doc.metadata,
                    "score": float(score),
                    "title": doc.metadata.get("title", "Unknown"),
                    "url": f"https://arxiv.org/abs/{doc.metadata.get('id', '')}",
                    "source": "arxiv"
                })

            logger.info(f"Found {len(formatted_results)} results for query: {query}")
            return formatted_results

        except Exception as e:
            logger.error(f"Error performing vector search: {e}")
            return []

    def as_langchain_tool(self) -> Tool:
        """
        Create a LangChain Tool wrapper.

        Returns:
            Tool: LangChain tool instance
        """
        def search_wrapper(query: str) -> str:
            """Wrapper function for LangChain tool."""
            results = self.search(query, k=5)

            if not results:
                return "No relevant papers found in the ArXiv database."

            # Format results as text
            formatted = []
            for i, result in enumerate(results, 1):
                formatted.append(
                    f"{i}. {result['title']}\n"
                    f"   {result['content'][:300]}...\n"
                    f"   Relevance Score: {result['score']:.4f}\n"
                    f"   URL: {result['url']}\n"
                )

            return "\n".join(formatted)

        return Tool(
            name="arxiv_search",
            description="Search ArXiv CS papers for academic research. "
                       "Useful for finding technical papers, algorithms, and research findings. "
                       "Input should be a search query string.",
            func=search_wrapper
        )


def create_rag_tool() -> RAGTool:
    """
    Factory function to create a RAG tool instance.

    Returns:
        RAGTool: Configured RAG tool
    """
    tool = RAGTool()
    tool.create_or_load_vectorstore()
    return tool


def main():
    """Main function to create and test the RAG tool."""
    logging.basicConfig(level=logging.INFO)

    rag_tool = create_rag_tool()

    # Test search
    test_query = "transformer architecture"
    results = rag_tool.search(test_query, k=3)

    print(f"\nSearch results for: '{test_query}'\n")
    for i, result in enumerate(results, 1):
        print(f"{i}. {result['title']}")
        print(f"   Score: {result['score']:.4f}")
        print(f"   Content preview: {result['content'][:200]}...")
        print()


if __name__ == "__main__":
    main()
