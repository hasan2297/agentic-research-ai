# Quick Start Guide

Get up and running with the Autonomous Research Agent in 5 minutes!

## Prerequisites

- Python 3.10 or higher
- Ollama installed locally
- Git

## Installation Steps

### 1. Clone the Repository

```bash
git clone <repository-url>
cd agentic-research-ai
```

### 2. Create Virtual Environment

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and Configure Ollama

Download Ollama from [https://ollama.ai](https://ollama.ai)

Pull the Llama3 model:

```bash
ollama pull llama3
```

Verify it's running:

```bash
ollama list
```

### 5. Set Up Environment Variables

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your favorite editor
# Add your API keys for Google Search and LangSmith (optional)
```

**Minimum required:**
- Set `OLLAMA_BASE_URL=http://localhost:11434`
- Set `OLLAMA_MODEL=llama3`

**Optional but recommended:**
- Get a Google API key from [Google Cloud Console](https://console.cloud.google.com/apis/credentials)
- Create a Custom Search Engine at [Programmable Search Engine](https://programmablesearchengine.google.com/)
- Get LangSmith API key from [LangSmith](https://smith.langchain.com/)

### 6. Run Setup Script

```bash
python setup.py
```

This will:
- Create necessary directories
- Download sample ArXiv dataset
- Initialize vector store
- Verify Ollama installation

### 7. Launch the Application

```bash
streamlit run main.py
```

The UI will open at [http://localhost:8501](http://localhost:8501)

## Docker Quick Start

If you prefer Docker:

```bash
# Start all services
docker-compose up --build

# Access the app at http://localhost:8501
```

**Note:** The first run will take a few minutes as it:
1. Pulls the Ollama image
2. Downloads the llama3 model (inside container)
3. Builds the application image
4. Initializes the vector store

To pull llama3 in the Ollama container:

```bash
docker exec -it research-agent-ollama ollama pull llama3
```

## First Query

Once the app is running:

1. Enter a question in the text area, for example:
   - "What are transformer architectures?"
   - "How does BERT differ from GPT?"
   - "Explain attention mechanisms in neural networks"

2. Click "Research" button

3. Watch the agent work through:
   - Planning the research strategy
   - Searching web and ArXiv papers
   - Reflecting on gathered information
   - Generating a comprehensive answer

4. Review the results:
   - Main answer
   - Sources used
   - Tool execution log

## Running Evaluation

To test the agent on benchmark queries:

```bash
python -m tests.evaluate_metrics
```

This will:
- Run 10 test queries
- Measure success rate, latency, and quality
- Save results to `outputs/evaluation_*.json`

## Troubleshooting

### Ollama Connection Error

```
Error: Could not connect to Ollama
```

**Solution:**
- Ensure Ollama is running: `ollama serve`
- Check OLLAMA_BASE_URL in .env matches your Ollama instance

### Import Errors

```
ModuleNotFoundError: No module named 'xxx'
```

**Solution:**
- Ensure virtual environment is activated
- Reinstall dependencies: `pip install -r requirements.txt`

### Vector Store Initialization Error

```
Error initializing vector store
```

**Solution:**
- Run setup script: `python setup.py`
- Or manually: `python -m tools.arxiv_loader` then `python -m tools.rag_tool`

### Google Search Not Working

```
Warning: Google API key not configured
```

**Solution:**
- The agent will use mock results for development
- For real search results, add GOOGLE_API_KEY and GOOGLE_CSE_ID to .env

### Out of Memory

**Solution:**
- Reduce MAX_ITERATIONS in .env
- Use a smaller embeddings model
- Increase Docker memory limit in docker-compose.yml

## Project Structure Overview

```
agentic-research-ai/
├── src/              # Core agent implementation
│   ├── agent.py     # LangGraph agent
│   ├── models.py    # Pydantic models
│   └── utils.py     # Utility functions
├── tools/           # Agent tools
│   ├── search_tool.py    # Google Search
│   ├── rag_tool.py       # Vector RAG
│   └── arxiv_loader.py   # ArXiv dataset
├── config/          # Configuration
├── tests/           # Evaluation scripts
├── main.py          # Streamlit UI
└── setup.py         # Setup script
```

## Next Steps

- Explore the [README.md](README.md) for detailed documentation
- Check out the code to understand how it works
- Customize the agent for your specific use case
- Add new tools or data sources
- Integrate with other LLM providers

## Getting Help

- Check the logs in `logs/` directory
- Enable debug logging by setting `log_level=DEBUG` in code
- Review LangSmith traces (if configured) at [smith.langchain.com](https://smith.langchain.com/)

Happy researching!
