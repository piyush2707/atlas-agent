"""A tiny MCP server used only by the tests."""

from mcp.server.mcpserver import MCPServer

server = MCPServer("fake")


@server.tool()
def add(a: int, b: int) -> str:
    """Add two numbers."""
    return str(a + b)


@server.tool()
async def slow() -> str:
    """Takes a while."""
    import asyncio

    await asyncio.sleep(5)
    return "late"


@server.tool()
def boom() -> str:
    """Always fails."""
    raise RuntimeError("kaboom")


@server.tool()
def show_env(name: str) -> str:
    """Return an environment variable, or 'unset'."""
    import os

    return os.environ.get(name, "unset")


if __name__ == "__main__":
    server.run("stdio")
