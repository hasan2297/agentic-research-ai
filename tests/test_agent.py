"""Unit tests for the research agent."""

import pytest
from unittest.mock import Mock, patch
from src.agent import ResearchAgent
from src.models import AgentState, ResearchResult, SearchResult


class TestResearchAgent:
    """Test cases for ResearchAgent."""

    @pytest.fixture
    def mock_settings(self):
        """Mock settings for testing."""
        with patch('src.agent.get_settings') as mock:
            settings = Mock()
            settings.ollama_base_url = "http://localhost:11434"
            settings.ollama_model = "llama3"
            settings.temperature = 0.7
            settings.max_iterations = 10
            settings.logs_dir = Mock()
            mock.return_value = settings
            yield settings

    @pytest.fixture
    def mock_tools(self):
        """Mock tools for testing."""
        with patch('src.agent.create_search_tool') as mock_search, \
             patch('src.agent.create_rag_tool') as mock_rag:

            # Mock search tool
            search_tool = Mock()
            search_tool.search.return_value = [
                {
                    "title": "Test Result",
                    "snippet": "Test snippet",
                    "url": "https://test.com",
                    "source": "google"
                }
            ]
            mock_search.return_value = search_tool

            # Mock RAG tool
            rag_tool = Mock()
            rag_tool.search.return_value = [
                {
                    "title": "ArXiv Paper",
                    "content": "Test paper content",
                    "url": "https://arxiv.org/abs/test",
                    "source": "arxiv",
                    "score": 0.9
                }
            ]
            mock_rag.return_value = rag_tool

            yield search_tool, rag_tool

    def test_agent_initialization(self, mock_settings, mock_tools):
        """Test agent initializes correctly."""
        agent = ResearchAgent()

        assert agent is not None
        assert agent.settings == mock_settings
        assert agent.search_tool is not None
        assert agent.rag_tool is not None
        assert agent.graph is not None

    def test_planning_node(self, mock_settings, mock_tools):
        """Test planning node logic."""
        agent = ResearchAgent()

        state: AgentState = {
            "query": "What is transformer architecture?",
            "iteration": 0,
            "max_iterations": 10,
        }

        # Mock LLM response
        with patch.object(agent.llm, 'with_structured_output') as mock_llm:
            mock_plan = Mock()
            mock_plan.reasoning = "Need to search for information"
            mock_plan.next_action = "search_web"
            mock_llm.return_value.invoke.return_value = mock_plan

            result = agent._planning_node(state)

            assert "plan" in result
            assert "next_action" in result
            assert result["next_action"] == "search_web"
            assert result["iteration"] == 1

    def test_search_web_node(self, mock_settings, mock_tools):
        """Test web search node."""
        agent = ResearchAgent()
        search_tool, _ = mock_tools

        state: AgentState = {
            "query": "What is AI?",
            "iteration": 1,
        }

        result = agent._search_web_node(state)

        assert "tool_calls" in result
        assert "search_results" in result
        assert "context" in result
        assert len(result["tool_calls"]) > 0
        assert "WEB SEARCH RESULTS" in result["context"]

    def test_search_arxiv_node(self, mock_settings, mock_tools):
        """Test ArXiv search node."""
        agent = ResearchAgent()
        _, rag_tool = mock_tools

        state: AgentState = {
            "query": "What is transformer?",
            "iteration": 1,
        }

        result = agent._search_arxiv_node(state)

        assert "tool_calls" in result
        assert "search_results" in result
        assert "context" in result
        assert len(result["tool_calls"]) > 0
        assert "ARXIV SEARCH RESULTS" in result["context"]

    def test_reflection_node(self, mock_settings, mock_tools):
        """Test reflection node."""
        agent = ResearchAgent()

        state: AgentState = {
            "query": "What is AI?",
            "context": "AI is artificial intelligence.",
        }

        # Mock reflection response
        with patch.object(agent.llm, 'with_structured_output') as mock_llm:
            mock_reflection = Mock()
            mock_reflection.assessment = "Information is sufficient"
            mock_reflection.needs_more_info = False
            mock_llm.return_value.invoke.return_value = mock_reflection

            result = agent._reflection_node(state)

            assert "reflection" in result
            assert "needs_more_info" in result
            assert result["needs_more_info"] == False

    def test_response_node(self, mock_settings, mock_tools):
        """Test response generation node."""
        agent = ResearchAgent()

        state: AgentState = {
            "query": "What is AI?",
            "context": "AI is artificial intelligence that mimics human cognition.",
        }

        # Mock final answer
        with patch.object(agent.llm, 'with_structured_output') as mock_llm:
            mock_answer = Mock()
            mock_answer.answer = "AI is artificial intelligence."
            mock_llm.return_value.invoke.return_value = mock_answer

            result = agent._response_node(state)

            assert "answer" in result
            assert len(result["answer"]) > 0

    def test_max_iterations_limit(self, mock_settings, mock_tools):
        """Test that agent stops at max iterations."""
        agent = ResearchAgent()

        state: AgentState = {
            "query": "What is AI?",
            "iteration": 10,
            "max_iterations": 10,
        }

        with patch.object(agent.llm, 'with_structured_output') as mock_llm:
            mock_plan = Mock()
            mock_plan.reasoning = "Continue searching"
            mock_plan.next_action = "search_web"
            mock_llm.return_value.invoke.return_value = mock_plan

            result = agent._planning_node(state)

            # Should force finish when max iterations reached
            assert result["next_action"] == "finish"

    def test_route_after_planning(self, mock_settings, mock_tools):
        """Test routing logic after planning."""
        agent = ResearchAgent()

        test_cases = [
            ({"next_action": "search_web"}, "search_web"),
            ({"next_action": "search_arxiv"}, "search_arxiv"),
            ({"next_action": "reflect"}, "reflect"),
            ({"next_action": "finish"}, "finish"),
        ]

        for state, expected in test_cases:
            result = agent._route_after_planning(state)
            assert result == expected

    def test_route_after_reflection(self, mock_settings, mock_tools):
        """Test routing logic after reflection."""
        agent = ResearchAgent()

        # Should continue if needs more info and not at max iterations
        state1 = {"needs_more_info": True, "iteration": 5, "max_iterations": 10}
        assert agent._route_after_reflection(state1) == "continue"

        # Should finish if doesn't need more info
        state2 = {"needs_more_info": False, "iteration": 5}
        assert agent._route_after_reflection(state2) == "finish"

        # Should finish if at max iterations
        state3 = {"needs_more_info": True, "iteration": 10, "max_iterations": 10}
        assert agent._route_after_reflection(state3) == "finish"


class TestAgentState:
    """Test AgentState type."""

    def test_agent_state_creation(self):
        """Test creating agent state."""
        state: AgentState = {
            "query": "test query",
            "iteration": 0,
            "max_iterations": 10,
        }

        assert state["query"] == "test query"
        assert state["iteration"] == 0


class TestResearchResult:
    """Test ResearchResult model."""

    def test_research_result_creation(self):
        """Test creating research result."""
        result = ResearchResult(
            query="test query",
            answer="test answer",
            success=True
        )

        assert result.query == "test query"
        assert result.answer == "test answer"
        assert result.success == True
        assert result.iterations == 0
        assert len(result.sources) == 0

    def test_research_result_with_sources(self):
        """Test research result with sources."""
        source = SearchResult(
            title="Test",
            snippet="Test snippet",
            url="https://test.com",
            source="google"
        )

        result = ResearchResult(
            query="test",
            answer="answer",
            sources=[source],
            success=True
        )

        assert len(result.sources) == 1
        assert result.sources[0].title == "Test"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
