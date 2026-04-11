import os
import json
import asyncio
from agents.mcp_tools.mcp_client import MCPToolClient

class TavilySearchAgent:
    """
    Performs web search using Tavily API through an MCP (Model Context Protocol) tool server.
    
    Instead of calling Tavily directly, this agent communicates with a local MCP server
    that exposes Tavily search as a standardized MCP tool. This demonstrates the MCP
    integration pattern: tools are served via MCP servers and consumed via MCP clients.
    """
    def __init__(self):
        """Initialize the Tavily search agent with MCP server path."""
        # Path to the MCP server script (relative to project root)
        self.mcp_server_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "mcp_tools",
            "tavily_mcp_server.py"
        )

    def search_tavily(self, query: str) -> str:
        """
        Perform a general web search using Tavily API via MCP protocol.
        
        Spawns the MCP Tavily server as a subprocess, connects via stdio,
        calls the 'tavily_web_search' tool, and returns formatted results.
        
        Args:
            query: The search query string.
            
        Returns:
            Formatted string of search results (title, url, content, score).
        """
        try:
            # Strip any surrounding quotes from the query
            query = query.strip('"\'')
            
            # Call the MCP tool asynchronously
            mcp_client = MCPToolClient(self.mcp_server_path)
            raw_result = asyncio.run(
                mcp_client.call_tool("tavily_web_search", {"query": query, "max_results": 5})
            )
            
            # Parse the JSON response from MCP server
            search_results = json.loads(raw_result)
            
            # Check for errors
            if isinstance(search_results, dict) and "error" in search_results:
                return f"Error retrieving web search results: {search_results['error']}"
            
            # Format results in the same format as the original implementation
            if len(search_results):
                return "\n".join([
                    "title: " + str(res.get("title", "")) + " - " +
                    "url: " + str(res.get("url", "")) + " - " +
                    "content: " + str(res.get("content", "")) + " - " +
                    "score: " + str(res.get("score", 0.0))
                    for res in search_results
                ])
            return "No relevant results found."
            
        except Exception as e:
            return f"Error retrieving web search results: {e}"