"""Streamlit UI for the Autonomous Research Agent."""

import streamlit as st
import logging
from datetime import datetime
from pathlib import Path
import json

from src.agent import ResearchAgent
from src.models import ResearchResult
from config.settings import get_settings
from src.utils import calculate_success_metrics

# Page configuration
st.set_page_config(
    page_title="Autonomous Research Agent",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background-color: #e8f4f8;
        padding: 1rem;
        border-radius: 0.5rem;
        text-align: center;
    }
    .success-badge {
        background-color: #28a745;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
    }
    .error-badge {
        background-color: #dc3545;
        color: white;
        padding: 0.25rem 0.5rem;
        border-radius: 0.25rem;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)


def initialize_session_state():
    """Initialize Streamlit session state variables."""
    if 'agent' not in st.session_state:
        st.session_state.agent = None
    if 'history' not in st.session_state:
        st.session_state.history = []
    if 'current_result' not in st.session_state:
        st.session_state.current_result = None


def load_agent():
    """Load the research agent (with caching)."""
    if st.session_state.agent is None:
        with st.spinner("Initializing research agent..."):
            try:
                settings = get_settings()
                st.session_state.agent = ResearchAgent()
                st.success("Agent initialized successfully!")
            except Exception as e:
                st.error(f"Failed to initialize agent: {e}")
                return None
    return st.session_state.agent


def display_header():
    """Display the app header."""
    st.markdown('<div class="main-header">🔍 Autonomous Research Agent</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">AI-powered research assistant using LangGraph, Ollama, and RAG</div>',
        unsafe_allow_html=True
    )


def display_sidebar():
    """Display the sidebar with configuration and history."""
    with st.sidebar:
        st.header("⚙️ Configuration")

        settings = get_settings()

        # Display current settings
        st.subheader("Current Settings")
        st.text(f"LLM: {settings.ollama_model}")
        st.text(f"Vector Store: {settings.vector_store_type.upper()}")
        st.text(f"Max Iterations: {settings.max_iterations}")

        # API Keys status
        st.subheader("API Keys Status")
        api_status = settings.validate_api_keys()

        col1, col2 = st.columns(2)
        with col1:
            if api_status.get("google_api_key"):
                st.success("Google ✓")
            else:
                st.warning("Google ✗")

        with col2:
            if api_status.get("langsmith_api_key"):
                st.success("LangSmith ✓")
            else:
                st.info("LangSmith ✗")

        st.divider()

        # Query History
        st.header("📜 Query History")

        if st.session_state.history:
            st.text(f"Total queries: {len(st.session_state.history)}")

            # Calculate metrics
            metrics = calculate_success_metrics(st.session_state.history)
            st.metric("Success Rate", f"{metrics['success_rate']:.1f}%")
            st.metric("Avg Iterations", f"{metrics['avg_iterations']:.1f}")

            st.divider()

            # Display recent queries
            for i, item in enumerate(reversed(st.session_state.history[-5:])):
                with st.expander(f"Query {len(st.session_state.history) - i}"):
                    st.text(f"Q: {item['query'][:100]}...")
                    st.text(f"Success: {item['success']}")
                    st.text(f"Time: {item['timestamp']}")

        else:
            st.info("No queries yet. Start by entering a question above!")

        st.divider()

        # Clear history button
        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.current_result = None
            st.rerun()

        # Export history
        if st.session_state.history and st.button("💾 Export History"):
            history_json = json.dumps(st.session_state.history, indent=2, default=str)
            st.download_button(
                label="Download JSON",
                data=history_json,
                file_name=f"research_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )


def display_query_input():
    """Display the query input form."""
    st.header("💬 Ask a Research Question")

    # Example queries
    examples = [
        "What are the latest advances in transformer architectures?",
        "How do attention mechanisms work in neural networks?",
        "What is the difference between BERT and GPT models?",
        "Explain residual connections in deep learning",
        "What are generative adversarial networks?"
    ]

    # Example buttons
    st.subheader("Example Queries")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button(examples[0][:40] + "..."):
            st.session_state.example_query = examples[0]

    with col2:
        if st.button(examples[1][:40] + "..."):
            st.session_state.example_query = examples[1]

    with col3:
        if st.button(examples[2][:40] + "..."):
            st.session_state.example_query = examples[2]

    # Query input
    default_query = st.session_state.get('example_query', '')
    query = st.text_area(
        "Enter your question:",
        value=default_query,
        height=100,
        placeholder="Ask anything about AI, machine learning, computer science..."
    )

    # Advanced options
    with st.expander("Advanced Options"):
        col1, col2 = st.columns(2)
        with col1:
            max_iterations = st.slider("Max Iterations", 1, 20, 10)
        with col2:
            enable_reflection = st.checkbox("Enable Reflection", value=True)

    # Search button
    search_button = st.button("🔍 Research", type="primary", use_container_width=True)

    return query, search_button, max_iterations, enable_reflection


def display_result(result: ResearchResult):
    """Display the research result."""
    st.header("📊 Research Results")

    # Status and metrics
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        if result.success:
            st.markdown('<div class="success-badge">✓ SUCCESS</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="error-badge">✗ FAILED</div>', unsafe_allow_html=True)

    with col2:
        st.metric("Iterations", result.iterations)

    with col3:
        st.metric("Sources", len(result.sources))

    with col4:
        st.metric("Tool Calls", len(result.tool_calls))

    st.divider()

    # Display answer
    if result.success:
        st.subheader("📝 Answer")
        st.markdown(result.answer)

        st.divider()

        # Display sources
        if result.sources:
            st.subheader(f"📚 Sources ({len(result.sources)})")

            for i, source in enumerate(result.sources, 1):
                with st.expander(f"{i}. {source.title}"):
                    st.markdown(f"**Source:** {source.source.upper()}")
                    st.markdown(f"**URL:** [{source.url}]({source.url})")
                    st.markdown(f"**Snippet:**")
                    st.text(source.snippet)

        st.divider()

        # Display tool calls
        if result.tool_calls:
            st.subheader(f"🔧 Tool Execution Log ({len(result.tool_calls)})")

            for i, tool_call in enumerate(result.tool_calls, 1):
                with st.expander(f"{i}. {tool_call.tool_name}"):
                    st.json({
                        "tool": tool_call.tool_name,
                        "arguments": tool_call.arguments,
                        "timestamp": str(tool_call.timestamp)
                    })

    else:
        st.error(f"Error: {result.error_message}")


def main():
    """Main Streamlit app."""
    initialize_session_state()

    display_header()
    display_sidebar()

    # Query input section
    query, search_button, max_iterations, enable_reflection = display_query_input()

    # Process query
    if search_button and query.strip():
        agent = load_agent()

        if agent:
            # Update settings temporarily
            agent.settings.max_iterations = max_iterations
            agent.settings.reflection_enabled = enable_reflection

            # Run research
            with st.spinner("🤔 Researching your question..."):
                try:
                    result = agent.run(query)

                    # Store result
                    st.session_state.current_result = result

                    # Add to history
                    st.session_state.history.append({
                        "query": query,
                        "success": result.success,
                        "iterations": result.iterations,
                        "timestamp": result.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                    })

                except Exception as e:
                    st.error(f"Error during research: {e}")

    # Display current result
    if st.session_state.current_result:
        display_result(st.session_state.current_result)

    # Footer
    st.divider()
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 2rem;">
        <p>Powered by LangGraph, Ollama (Llama3), FAISS, and Streamlit</p>
        <p>Built with LangSmith tracing for observability</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    # Set up logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    main()
