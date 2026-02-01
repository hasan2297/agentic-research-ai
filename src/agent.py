"""Core research agent implementation using LangGraph."""

import logging
from typing import Any, Literal
from datetime import datetime

from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import Tool

from config.settings import get_settings
from .models import (
    AgentState, Plan, Reflection, FinalAnswer,
    ResearchResult, ToolCall, SearchResult
)
from .utils import format_search_results, setup_logging
from tools.search_tool import create_search_tool
from tools.rag_tool import create_rag_tool

logger = logging.getLogger(__name__)


class ResearchAgent:
    """
    Autonomous research agent using LangGraph for orchestration.

    The agent follows a planning -> execution -> reflection loop:
    1. Planning: Analyze query and decide next action
    2. Tool Execution: Use web search or ArXiv RAG
    3. Reflection: Evaluate if more information is needed
    4. Response: Generate final answer
    """

    def __init__(self):
        """Initialize the research agent."""
        self.settings = get_settings()

        # Set up logging
        self.logger = setup_logging(
            log_dir=self.settings.logs_dir,
            log_level="INFO"
        )

        # Initialize LLM
        self.logger.info(f"Initializing Ollama LLM: {self.settings.ollama_model}")
        self.llm = ChatOllama(
            base_url=self.settings.ollama_base_url,
            model=self.settings.ollama_model,
            temperature=self.settings.temperature,
        )

        # Initialize tools
        self.logger.info("Initializing tools...")
        self.search_tool = create_search_tool()
        self.rag_tool = create_rag_tool()

        # Build graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """
        Build the LangGraph state graph.

        Returns:
            StateGraph: Compiled graph
        """
        # Create graph
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("planning", self._planning_node)
        workflow.add_node("search_web", self._search_web_node)
        workflow.add_node("search_arxiv", self._search_arxiv_node)
        workflow.add_node("reflection", self._reflection_node)
        workflow.add_node("response", self._response_node)

        # Set entry point
        workflow.set_entry_point("planning")

        # Add conditional edges from planning
        workflow.add_conditional_edges(
            "planning",
            self._route_after_planning,
            {
                "search_web": "search_web",
                "search_arxiv": "search_arxiv",
                "reflect": "reflection",
                "finish": "response"
            }
        )

        # Add edges from tool nodes to reflection
        workflow.add_edge("search_web", "reflection")
        workflow.add_edge("search_arxiv", "reflection")

        # Add conditional edges from reflection
        workflow.add_conditional_edges(
            "reflection",
            self._route_after_reflection,
            {
                "continue": "planning",
                "finish": "response"
            }
        )

        # Add edge from response to end
        workflow.add_edge("response", END)

        return workflow.compile()

    def _planning_node(self, state: AgentState) -> AgentState:
        """
        Planning node: Analyze query and decide next action.

        Args:
            state: Current agent state

        Returns:
            AgentState: Updated state with plan
        """
        self.logger.info("=== PLANNING NODE ===")

        query = state["query"]
        context = state.get("context", "")
        iteration = state.get("iteration", 0)

        # Create planning prompt
        system_prompt = """You are a research planning assistant. Analyze the user's query and current context to decide the next action.

Available actions:
- search_web: Search the web using Google for current information
- search_arxiv: Search ArXiv papers for academic research
- reflect: Evaluate if you have enough information
- finish: Generate final answer (only if you have sufficient information)

Consider:
1. What information is still needed?
2. Which source is most appropriate?
3. Have you already searched both sources?

You MUST respond with valid JSON in this exact format:
{
  "reasoning": "your step-by-step reasoning for the decision",
  "next_action": "search_web" OR "search_arxiv" OR "reflect" OR "finish",
  "search_query": "optional query to use for search, or null"
}"""

        user_prompt = f"""Query: {query}

Current context gathered:
{context if context else "No context yet"}

Iteration: {iteration + 1}/{self.settings.max_iterations}

What should be the next action?"""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            # Use structured output with Pydantic model
            structured_llm = self.llm.with_structured_output(Plan)
            plan = structured_llm.invoke(messages)

            self.logger.info(f"Plan: {plan.next_action} - {plan.reasoning}")

            state["plan"] = plan.reasoning
            state["next_action"] = plan.next_action
            state["iteration"] = iteration + 1

            # Check max iterations
            if iteration >= self.settings.max_iterations:
                self.logger.warning("Max iterations reached, forcing finish")
                state["next_action"] = "finish"

            return state

        except Exception as e:
            self.logger.error(f"Error in planning node: {e}")
            state["error"] = str(e)
            state["next_action"] = "finish"
            return state

    def _search_web_node(self, state: AgentState) -> AgentState:
        """
        Search web using Google.

        Args:
            state: Current agent state

        Returns:
            AgentState: Updated state with search results
        """
        self.logger.info("=== WEB SEARCH NODE ===")

        query = state["query"]

        try:
            # Perform search
            results = self.search_tool.search(query, num_results=5)

            # Convert to SearchResult objects
            search_results = [
                SearchResult(
                    title=r["title"],
                    snippet=r["snippet"],
                    url=r["url"],
                    source="google"
                )
                for r in results
            ]

            # Log tool call
            tool_call = ToolCall(
                tool_name="google_search",
                arguments={"query": query},
                result=results
            )

            # Update state
            if "tool_calls" not in state:
                state["tool_calls"] = []
            if "search_results" not in state:
                state["search_results"] = []

            state["tool_calls"].append(tool_call)
            state["search_results"].extend(search_results)

            # Add to context
            formatted = format_search_results(results)
            current_context = state.get("context", "")
            state["context"] = f"{current_context}\n\n[WEB SEARCH RESULTS]\n{formatted}"

            self.logger.info(f"Found {len(results)} web search results")

            return state

        except Exception as e:
            self.logger.error(f"Error in web search node: {e}")
            state["error"] = str(e)
            return state

    def _search_arxiv_node(self, state: AgentState) -> AgentState:
        """
        Search ArXiv papers using RAG.

        Args:
            state: Current agent state

        Returns:
            AgentState: Updated state with ArXiv results
        """
        self.logger.info("=== ARXIV SEARCH NODE ===")

        query = state["query"]

        try:
            # Perform RAG search
            results = self.rag_tool.search(query, k=5)

            # Convert to SearchResult objects
            search_results = [
                SearchResult(
                    title=r["title"],
                    snippet=r["content"][:300],
                    url=r["url"],
                    source="arxiv"
                )
                for r in results
            ]

            # Log tool call
            tool_call = ToolCall(
                tool_name="arxiv_search",
                arguments={"query": query},
                result=results
            )

            # Update state
            if "tool_calls" not in state:
                state["tool_calls"] = []
            if "search_results" not in state:
                state["search_results"] = []

            state["tool_calls"].append(tool_call)
            state["search_results"].extend(search_results)

            # Add to context
            formatted = format_search_results(
                [{"title": r.title, "snippet": r.snippet, "url": r.url, "source": r.source}
                 for r in search_results]
            )
            current_context = state.get("context", "")
            state["context"] = f"{current_context}\n\n[ARXIV SEARCH RESULTS]\n{formatted}"

            self.logger.info(f"Found {len(results)} ArXiv results")

            return state

        except Exception as e:
            self.logger.error(f"Error in ArXiv search node: {e}")
            state["error"] = str(e)
            return state

    def _reflection_node(self, state: AgentState) -> AgentState:
        """
        Reflection node: Evaluate if more information is needed.

        Args:
            state: Current agent state

        Returns:
            AgentState: Updated state with reflection
        """
        self.logger.info("=== REFLECTION NODE ===")

        query = state["query"]
        context = state.get("context", "")

        system_prompt = """You are a research quality evaluator. Assess whether the gathered information is sufficient to answer the user's query comprehensively.

Consider:
1. Is the information relevant to the query?
2. Is there enough depth and detail?
3. Are multiple perspectives or sources represented?
4. Are there any gaps in the information?

You MUST respond with valid JSON in this exact format:
{
  "assessment": "your detailed assessment of the information quality",
  "needs_more_info": true OR false,
  "reasoning": "your reasoning for why more info is or isn't needed",
  "suggested_action": "optional suggestion for next action, or null"
}"""

        user_prompt = f"""Query: {query}

Gathered information:
{context}

Is this information sufficient to provide a comprehensive answer?"""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            # Use structured output
            structured_llm = self.llm.with_structured_output(Reflection)
            reflection = structured_llm.invoke(messages)

            self.logger.info(f"Reflection: needs_more_info={reflection.needs_more_info}")
            self.logger.info(f"Assessment: {reflection.assessment}")

            state["reflection"] = reflection.assessment
            state["needs_more_info"] = reflection.needs_more_info

            return state

        except Exception as e:
            self.logger.error(f"Error in reflection node: {e}")
            state["error"] = str(e)
            state["needs_more_info"] = False
            return state

    def _response_node(self, state: AgentState) -> AgentState:
        """
        Response node: Generate final answer.

        Args:
            state: Current agent state

        Returns:
            AgentState: Updated state with answer
        """
        self.logger.info("=== RESPONSE NODE ===")

        query = state["query"]
        context = state.get("context", "")

        system_prompt = """You are a research assistant providing comprehensive answers based on gathered information.

Generate a well-structured answer that:
1. Directly addresses the user's query
2. Synthesizes information from multiple sources
3. Provides specific details and examples
4. Acknowledges any limitations or gaps

You MUST respond with valid JSON in this exact format:
{
  "answer": "your comprehensive answer to the query",
  "key_points": ["point 1", "point 2", "point 3"],
  "confidence": "high" OR "medium" OR "low"
}

Be clear, accurate, and informative."""

        user_prompt = f"""Query: {query}

Information gathered:
{context}

Please provide a comprehensive answer to the query."""

        try:
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt)
            ]

            # Use structured output
            structured_llm = self.llm.with_structured_output(FinalAnswer)
            final_answer = structured_llm.invoke(messages)

            self.logger.info("Generated final answer")

            state["answer"] = final_answer.answer

            return state

        except Exception as e:
            self.logger.error(f"Error in response node: {e}")
            state["error"] = str(e)
            state["answer"] = f"Error generating response: {e}"
            return state

    def _route_after_planning(self, state: AgentState) -> Literal["search_web", "search_arxiv", "reflect", "finish"]:
        """Route to next node after planning."""
        return state.get("next_action", "finish")

    def _route_after_reflection(self, state: AgentState) -> Literal["continue", "finish"]:
        """Route to next node after reflection."""
        if state.get("needs_more_info", False) and state.get("iteration", 0) < self.settings.max_iterations:
            return "continue"
        return "finish"

    def run(self, query: str) -> ResearchResult:
        """
        Run the research agent on a query.

        Args:
            query: User query

        Returns:
            ResearchResult: Final result with answer and metadata
        """
        self.logger.info(f"Starting research for query: {query}")

        # Initialize state
        initial_state: AgentState = {
            "query": query,
            "iteration": 0,
            "max_iterations": self.settings.max_iterations,
            "tool_calls": [],
            "search_results": [],
            "context": "",
        }

        try:
            # Run graph
            final_state = self.graph.invoke(initial_state)

            # Create result
            result = ResearchResult(
                query=query,
                answer=final_state.get("answer", "No answer generated"),
                sources=final_state.get("search_results", []),
                tool_calls=final_state.get("tool_calls", []),
                iterations=final_state.get("iteration", 0),
                success=not bool(final_state.get("error")),
                error_message=final_state.get("error")
            )

            self.logger.info(f"Research completed in {result.iterations} iterations")

            return result

        except Exception as e:
            self.logger.error(f"Error running agent: {e}")
            return ResearchResult(
                query=query,
                answer="",
                success=False,
                error_message=str(e)
            )


def main():
    """Main function for testing the agent."""
    logging.basicConfig(level=logging.INFO)

    agent = ResearchAgent()

    test_query = "What are the latest advances in transformer architectures?"
    result = agent.run(test_query)

    print("\n" + "="*80)
    print(f"Query: {result.query}")
    print("="*80)
    print(f"\nAnswer:\n{result.answer}")
    print(f"\nIterations: {result.iterations}")
    print(f"Success: {result.success}")
    print(f"\nSources used: {len(result.sources)}")


if __name__ == "__main__":
    main()
