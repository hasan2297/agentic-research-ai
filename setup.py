"""Setup script for the Autonomous Research Agent project."""

import os
from pathlib import Path


def create_directories():
    """Create necessary project directories."""
    directories = [
        "data/arxiv_papers",
        "data/vectorstore",
        "logs",
        "outputs",
    ]

    base_dir = Path(__file__).parent

    for directory in directories:
        dir_path = base_dir / directory
        dir_path.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {dir_path}")


def setup_environment():
    """Set up environment file if it doesn't exist."""
    base_dir = Path(__file__).parent
    env_file = base_dir / ".env"
    env_example = base_dir / ".env.example"

    if not env_file.exists() and env_example.exists():
        print("\nCopying .env.example to .env...")
        with open(env_example, 'r') as src:
            content = src.read()
        with open(env_file, 'w') as dst:
            dst.write(content)
        print(f"Created {env_file}")
        print("\nIMPORTANT: Please edit .env and add your API keys!")
    elif env_file.exists():
        print(f"\n.env file already exists at {env_file}")
    else:
        print("\nWarning: .env.example not found!")


def check_ollama():
    """Check if Ollama is installed and running."""
    import subprocess

    print("\nChecking Ollama installation...")

    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print("[OK] Ollama is installed and running")

            # Check if llama3 is installed
            if "llama3" in result.stdout:
                print("[OK] llama3 model is available")
            else:
                print("\n[WARNING] llama3 model not found. Install with:")
                print("  ollama pull llama3")
        else:
            print("[WARNING] Ollama is installed but may not be running")
            print("  Start Ollama service and try again")

    except FileNotFoundError:
        print("[ERROR] Ollama not found. Please install from: https://ollama.ai")
    except subprocess.TimeoutExpired:
        print("[WARNING] Ollama command timed out. Is the service running?")
    except Exception as e:
        print(f"[WARNING] Error checking Ollama: {e}")


def download_arxiv_data():
    """Download and prepare ArXiv dataset."""
    print("\nSetting up ArXiv dataset...")

    try:
        from tools.arxiv_loader import ArxivLoader

        loader = ArxivLoader()

        # Try to download dataset
        print("Attempting to download ArXiv dataset...")
        success = loader.download_dataset()

        if not success:
            print("Download failed. Creating sample dataset instead...")
            loader.create_sample_dataset()

        print("[OK] ArXiv data ready")

    except Exception as e:
        print(f"[ERROR] Error setting up ArXiv data: {e}")


def setup_vectorstore():
    """Initialize vector store."""
    print("\nInitializing vector store...")

    try:
        from tools.rag_tool import create_rag_tool

        print("Creating vector store index...")
        rag_tool = create_rag_tool()
        print("[OK] Vector store initialized")

    except Exception as e:
        print(f"[ERROR] Error initializing vector store: {e}")
        print("You can initialize it later by running the tools manually")


def main():
    """Main setup function."""
    print("="*80)
    print("Autonomous Research Agent - Setup")
    print("="*80)

    # Create directories
    print("\n1. Creating project directories...")
    create_directories()

    # Setup environment
    print("\n2. Setting up environment file...")
    setup_environment()

    # Check Ollama
    print("\n3. Checking Ollama installation...")
    check_ollama()

    # Download ArXiv data
    print("\n4. Setting up ArXiv dataset...")
    try:
        download_arxiv_data()
    except Exception as e:
        print(f"Error: {e}")
        print("You can set up the dataset later by running:")
        print("  python -m tools.arxiv_loader")

    # Setup vector store
    print("\n5. Initializing vector store...")
    try:
        setup_vectorstore()
    except Exception as e:
        print(f"Error: {e}")
        print("You can initialize the vector store later by running:")
        print("  python -m tools.rag_tool")

    # Final instructions
    print("\n" + "="*80)
    print("Setup Complete!")
    print("="*80)
    print("\nNext steps:")
    print("1. Edit .env file with your API keys")
    print("2. Ensure Ollama is running with llama3 model")
    print("3. Run the application:")
    print("   streamlit run main.py")
    print("\nOr use Docker:")
    print("   docker-compose up --build")
    print("="*80)


if __name__ == "__main__":
    main()
