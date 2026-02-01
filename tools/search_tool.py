"""Google Search API integration for web search capabilities."""

import logging
from typing import Any, Optional
import requests
from langchain_core.tools import Tool
from pydantic import BaseModel, Field

from config.settings import get_settings

logger = logging.getLogger(__name__)


class GoogleSearchInput(BaseModel):
    """Input schema for Google Search tool."""

    query: str = Field(description="The search query string")
    num_results: int = Field(default=5, description="Number of results to return")


class GoogleSearchTool:
    """
    Google Custom Search API integration.

    Provides web search capabilities using Google's Custom Search JSON API.
    Requires GOOGLE_API_KEY and GOOGLE_CSE_ID to be set in environment.
    """

    def __init__(self, api_key: Optional[str] = None, cse_id: Optional[str] = None):
        """
        Initialize Google Search tool.

        Args:
            api_key: Google API key (uses config if not provided)
            cse_id: Custom Search Engine ID (uses config if not provided)
        """
        settings = get_settings()
        self.api_key = api_key or settings.google_api_key
        self.cse_id = cse_id or settings.google_cse_id
        self.base_url = "https://www.googleapis.com/customsearch/v1"

        if not self.api_key or self.api_key == "your_google_api_key_here":
            logger.warning("Google API key not configured. Search functionality will be limited.")

        if not self.cse_id or self.cse_id == "your_custom_search_engine_id_here":
            logger.warning("Google CSE ID not configured. Search functionality will be limited.")

    def search(self, query: str, num_results: int = 5) -> list[dict[str, Any]]:
        """
        Perform a Google search.

        Args:
            query: Search query string
            num_results: Number of results to return (max 10 per request)

        Returns:
            list[dict]: List of search results with title, snippet, and URL
        """
        if not self.api_key or not self.cse_id:
            logger.error("Google Search API not configured properly")
            return self._get_mock_results(query, num_results)

        try:
            params = {
                "key": self.api_key,
                "cx": self.cse_id,
                "q": query,
                "num": min(num_results, 10)  # API limit is 10 per request
            }

            logger.info(f"Searching Google for: {query}")
            response = requests.get(self.base_url, params=params, timeout=10)
            response.raise_for_status()

            data = response.json()
            items = data.get("items", [])

            results = []
            for item in items[:num_results]:
                results.append({
                    "title": item.get("title", ""),
                    "snippet": item.get("snippet", ""),
                    "url": item.get("link", ""),
                    "source": "google"
                })

            logger.info(f"Found {len(results)} results for query: {query}")
            return results

        except requests.exceptions.RequestException as e:
            logger.error(f"Error performing Google search: {e}")
            return self._get_mock_results(query, num_results)

        except Exception as e:
            logger.error(f"Unexpected error in Google search: {e}")
            return []

    def _get_mock_results(self, query: str, num_results: int) -> list[dict[str, Any]]:
        """
        Return mock results when API is not configured (for development/testing).

        Args:
            query: Search query
            num_results: Number of mock results

        Returns:
            list[dict]: Mock search results
        """
        logger.warning("Returning mock search results (API not configured)")

        mock_results = [
            {
                "title": f"Mock Result 1 for '{query}'",
                "snippet": f"This is a mock search result for the query: {query}. "
                          "Configure Google API key and CSE ID for real results.",
                "url": "https://example.com/1",
                "source": "google"
            },
            {
                "title": f"Mock Result 2 for '{query}'",
                "snippet": f"Another mock result related to {query}. "
                          "This demonstrates the search result format.",
                "url": "https://example.com/2",
                "source": "google"
            },
            {
                "title": f"Mock Result 3 for '{query}'",
                "snippet": f"Third mock result for {query}. "
                          "Real results will come from Google Custom Search API.",
                "url": "https://example.com/3",
                "source": "google"
            }
        ]

        return mock_results[:num_results]

    def as_langchain_tool(self) -> Tool:
        """
        Create a LangChain Tool wrapper.

        Returns:
            Tool: LangChain tool instance
        """
        def search_wrapper(query: str) -> str:
            """Wrapper function for LangChain tool."""
            results = self.search(query, num_results=5)

            if not results:
                return "No search results found."

            # Format results as text
            formatted = []
            for i, result in enumerate(results, 1):
                formatted.append(
                    f"{i}. {result['title']}\n"
                    f"   {result['snippet']}\n"
                    f"   URL: {result['url']}\n"
                )

            return "\n".join(formatted)

        return Tool(
            name="google_search",
            description="Search the web using Google. "
                       "Useful for finding current information, news, and general knowledge. "
                       "Input should be a search query string.",
            func=search_wrapper
        )


def create_search_tool() -> GoogleSearchTool:
    """
    Factory function to create a Google Search tool instance.

    Returns:
        GoogleSearchTool: Configured search tool
    """
    return GoogleSearchTool()
