"""Je connecte l'agent au serveur MCP avec le client officiel MCP.

Le serveur est MCPServer et le client est ClientSession, tous les
deux fournis par le package officiel mcp.
"""

from contextlib import asynccontextmanager

from langchain_core.tools import StructuredTool
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import create_model


def _tool_result_text(result) -> str:
    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))
    return "\n".join(parts)


@asynccontextmanager
async def load_mcp_tools(url: str):
    """Je découvre les outils MCP, puis je les expose à LangGraph."""
    async with streamable_http_client(url) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            listing = await session.list_tools()
            tools = []

            for mcp_tool in listing.tools:
                properties = (mcp_tool.input_schema or {}).get("properties", {})
                fields = {name: (str, ...) for name in properties}
                args_schema = create_model(f"{mcp_tool.name}_args", **fields)

                async def call_mcp_tool(_name=mcp_tool.name, **kwargs):
                    result = await session.call_tool(_name, kwargs)
                    return _tool_result_text(result)

                tools.append(
                    StructuredTool.from_function(
                        coroutine=call_mcp_tool,
                        name=mcp_tool.name,
                        description=mcp_tool.description or mcp_tool.name,
                        args_schema=args_schema,
                    )
                )

            yield tools
