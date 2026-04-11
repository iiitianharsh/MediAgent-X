"""
MCP Server for Tavily Web Search

This module exposes the Tavily web search API as an MCP (Model Context Protocol) tool.
It runs as a standalone stdio-based MCP server that can be connected to by any MCP client.

Usage:
    python tavily_mcp_server.py
"""

import os
import json
from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP

# Load environment variables
load_dotenv()

# Initialize the MCP server
mcp = FastMCP(
    name="tavily-search-server",
    description="MCP server that provides web search capabilities using Tavily API for medical information retrieval"
)


@mcp.tool()
def tavily_web_search(query: str, max_results: int = 5) -> str:
    """
    Perform a web search using the Tavily API.
    
    This tool searches the web for relevant information based on the provided query.
    It is particularly useful for finding recent medical developments, current health
    information, and time-sensitive medical data.
    
    Args:
        query: The search query string to look up on the web.
        max_results: Maximum number of search results to return (default: 5).
        
    Returns:
        A JSON string containing search results with title, URL, content, and relevance score.
    """
    from tavily import TavilyClient
    
    tavily_api_key = os.getenv("TAVILY_API_KEY")
    if not tavily_api_key:
        return json.dumps({"error": "TAVILY_API_KEY environment variable is not set."})
    
    try:
        client = TavilyClient(api_key=tavily_api_key)
        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="basic"
        )
        
        results = []
        for result in response.get("results", []):
            results.append({
                "title": result.get("title", ""),
                "url": result.get("url", ""),
                "content": result.get("content", ""),
                "score": result.get("score", 0.0)
            })
        
        return json.dumps(results, indent=2)
    
    except Exception as e:
        return json.dumps({"error": f"Error performing Tavily search: {str(e)}"})


if __name__ == "__main__":
    # Run the MCP server using stdio transport
    mcp.run(transport="stdio")
