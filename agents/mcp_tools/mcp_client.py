"""
MCP Client for connecting to MCP Tool Servers

This module provides an async client wrapper that spawns an MCP server
as a subprocess, connects via stdio transport, and allows calling tools
exposed by the server.

Usage:
    from agents.mcp_tools.mcp_client import MCPToolClient
    
    async def example():
        client = MCPToolClient("agents/mcp_tools/tavily_mcp_server.py")
        result = await client.call_tool("tavily_web_search", {"query": "medical news"})
        print(result)
"""

import sys
import json
from typing import Any, Dict, Optional
from contextlib import AsyncExitStack

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPToolClient:
    """
    Async MCP client that connects to an MCP tool server via stdio transport.
    
    This client spawns the MCP server as a subprocess and communicates with it
    through stdin/stdout using the MCP protocol.
    """
    
    def __init__(self, server_script_path: str):
        """
        Initialize the MCP client.
        
        Args:
            server_script_path: Path to the MCP server Python script.
        """
        self.server_script_path = server_script_path
        self.session: Optional[ClientSession] = None
        self._exit_stack = AsyncExitStack()
    
    async def connect(self):
        """
        Connect to the MCP server by spawning it as a subprocess.
        
        Sets up stdio transport and initializes the MCP client session.
        """
        server_params = StdioServerParameters(
            command=sys.executable,  # Use the same Python interpreter
            args=[self.server_script_path],
        )
        
        # Create stdio transport
        stdio_transport = await self._exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        read_stream, write_stream = stdio_transport
        
        # Create and initialize the client session
        self.session = await self._exit_stack.enter_async_context(
            ClientSession(read_stream, write_stream)
        )
        await self.session.initialize()
    
    async def list_tools(self) -> list:
        """
        List all tools available on the connected MCP server.
        
        Returns:
            List of available tool descriptions.
        """
        if not self.session:
            raise RuntimeError("Not connected. Call connect() first.")
        
        response = await self.session.list_tools()
        return response.tools
    
    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """
        Call a tool on the MCP server.
        
        This is a convenience method that handles the full lifecycle:
        connect → call tool → disconnect.
        
        Args:
            tool_name: Name of the MCP tool to invoke.
            arguments: Dictionary of arguments to pass to the tool.
            
        Returns:
            The text content returned by the tool.
        """
        try:
            await self.connect()
            
            # Call the tool
            result = await self.session.call_tool(tool_name, arguments)
            
            # Extract text content from the result
            if result.content:
                # MCP returns content as a list of content blocks
                return result.content[0].text
            return ""
        
        finally:
            await self.disconnect()
    
    async def disconnect(self):
        """Disconnect from the MCP server and clean up resources."""
        await self._exit_stack.aclose()
        self.session = None
