# Autonomous Research Agent

An intelligent research agent built with LangGraph that can autonomously search, retrieve, and synthesize information from web sources and ArXiv research papers.

## Features

- **LangGraph Agent Orchestration**: State-based agent workflow with planning, execution, and reflection nodes
- **Local LLM Integration**: Uses Llama3 via Ollama for cost-effective local inference
- **Google Search API**: Real-time web search capabilities for current information
- **Vector RAG System**: FAISS/ChromaDB vector store for semantic search over ArXiv papers
- **Interactive UI**: Streamlit-based web interface for queries and results
- **Observability**: LangSmith integration for tracing and debugging agent behavior
- **Dockerized Deployment**: Easy deployment with Docker containerization
- **Evaluation Metrics**: Track task success rate on test query benchmark

## Architecture

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                      │
│              (User Input & Display)                 │
└───────────────────┬─────────────────────────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────┐
│              LangGraph Agent Core                   │
│  ┌──────────┐   ┌──────────┐   ┌──────────┐       │
│  │ Planning │──▶│   Tool   │──▶│Reflection│       │
│  │  (LLM)   │   │ Calling  │   │   Loop   │       │
│  └──────────┘   └──────────┘   └──────────┘       │
└───────────┬─────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────┐
│                  Tool Layer                         │
│  ┌──────────────┐        ┌──────────────┐          │
│  │ Google Search│        │  RAG System  │          │
│  │     API      │        │ (FAISS/Chroma)│         │
│  └──────────────┘        └──────────────┘          │
└─────────────────────────────────────────────────────┘
            │
            ▼
┌─────────────────────────────────────────────────────┐
│               Data Sources                          │
│  • Web Search Results                               │
│  • ArXiv CS Papers (HuggingFace Dataset)           │
└─────────────────────────────────────────────────────┘
```

## Project Structure

```
agentic-research-ai/
├── src/
│   ├── agent.py              # Core LangGraph agent implementation
│   ├── models.py             # Pydantic models and state definitions
│   └── utils.py              # Utility functions
├── tools/
│   ├── __init__.py
│   ├── search_tool.py        # Google Search API integration
│   ├── rag_tool.py           # Vector RAG with FAISS/ChromaDB
│   └── arxiv_loader.py       # ArXiv dataset loading and indexing
├── config/
│   ├── __init__.py
│   └── settings.py           # Configuration management
├── data/
│   ├── .gitkeep
│   └── arxiv_papers/         # Downloaded ArXiv papers
├── tests/
│   ├── __init__.py
│   ├── test_queries.json     # Benchmark test queries
│   └── test_agent.py         # Unit tests
├── main.py                   # Streamlit application entry point
├── Dockerfile                # Docker container definition
├── docker-compose.yml        # Multi-container orchestration
├── .env.example              # Environment variable template
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

## Prerequisites

- Python 3.10+
- Ollama installed locally with Llama3 model
- Google Search API key (free tier available)
- LangSmith API key (free tier available)
- Docker (optional, for containerized deployment)

## Installation

### Local Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd agentic-research-ai
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Install and start Ollama:
```bash
# Download from https://ollama.ai
ollama pull llama3
```

5. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

6. Download and index ArXiv dataset:
```bash
python -m tools.arxiv_loader
```

### Docker Setup

```bash
docker-compose up --build
```

## Configuration

Create a `.env` file with the following variables:

```env
# LLM Configuration
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=llama3

# Google Search API
GOOGLE_API_KEY=your_google_api_key
GOOGLE_CSE_ID=your_custom_search_engine_id

# LangSmith Tracing (Optional)
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=your_langsmith_api_key
LANGCHAIN_PROJECT=research-agent

# Vector Store
VECTOR_STORE_TYPE=faiss  # or chromadb
EMBEDDINGS_MODEL=sentence-transformers/all-MiniLM-L6-v2

# Agent Configuration
MAX_ITERATIONS=10
REFLECTION_ENABLED=true
```

## Usage

### Running the Streamlit UI

```bash
streamlit run main.py
```

Access the UI at `http://localhost:8501`

### API Usage

```python
from src.agent import ResearchAgent

agent = ResearchAgent()
result = agent.run("What are the latest advances in transformer architectures?")
print(result)
```

### Running Tests

```bash
pytest tests/
```

### Evaluation Metrics

Run benchmark evaluation:

```bash
python -m tests.evaluate_metrics
```

This will:
- Execute 10 test queries from `tests/test_queries.json`
- Track success rate, response quality, and latency
- Generate a metrics report

## How It Works

### Agent Workflow

1. **Planning Node**: The LLM analyzes the user query and creates an execution plan
2. **Tool Selection**: Agent determines which tools to use (web search, RAG, or both)
3. **Tool Execution**: Executes selected tools and gathers information
4. **Reflection Loop**: Evaluates if the gathered information is sufficient
5. **Response Generation**: Synthesizes final answer from collected data

### RAG System

The RAG tool:
- Uses ArXiv CS papers from HuggingFace datasets
- Embeddings generated with sentence-transformers
- FAISS for fast similarity search
- Returns top-k relevant paper excerpts for context

### LangSmith Integration

- Automatic trace logging for all agent runs
- View execution graphs and intermediate steps
- Debug tool calls and LLM reasoning
- Monitor performance metrics

## Metrics Dashboard

The system tracks:
- **Task Success Rate**: Percentage of queries answered successfully
- **Average Response Time**: End-to-end latency
- **Tool Usage Statistics**: Frequency of each tool invocation
- **Reflection Loop Count**: Average iterations per query
- **LLM Token Usage**: Total tokens consumed

## Technologies Used

- **LangGraph**: Agent orchestration and state management
- **LangChain**: LLM framework and tool integration
- **Ollama**: Local LLM inference (Llama3)
- **FAISS**: Vector similarity search
- **ChromaDB**: Alternative vector database
- **Streamlit**: Web UI framework
- **LangSmith**: Observability and tracing
- **Docker**: Containerization
- **HuggingFace Datasets**: ArXiv paper dataset

## Roadmap

- [ ] Add support for multiple LLM backends (OpenAI, Claude, etc.)
- [ ] Implement advanced RAG techniques (hybrid search, reranking)
- [ ] Add citation tracking and source verification
- [ ] Multi-turn conversation support
- [ ] Export research reports to PDF
- [ ] Advanced metrics and analytics dashboard

## License

MIT License

## Contributing

Contributions welcome! Please open an issue or submit a pull request.

## Acknowledgments

- ArXiv dataset from HuggingFace
- LangGraph team for the agent framework
- Ollama for local LLM inference
