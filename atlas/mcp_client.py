"""Connect to MCP servers and expose their tools to the agent.

Servers are started as local subprocesses (stdio). The MCP SDK is async while the
agent is plain synchronous code, so the connections live on a small event loop
running in a background thread.

Anything an MCP server tells us (tool names, descriptions, results) is untrusted.
Tools from servers ask for approval unless you mark that server as trusted.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import re
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .safety import clip
from .tools import Tool, ToolError

MAX_SERVERS = 10
MAX_TOOLS_PER_SERVER = 50
MAX_DESCRIPTION_CHARS = 800
MAX_RESULT_CHARS = 30_000
MAX_CONFIG_BYTES = 100_000
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
ENV_REF_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


class McpConfigError(ValueError):
    """The MCP config file is invalid."""


@dataclass(frozen=True)
class ServerSpec:
    name: str
    command: str
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    trusted: bool = False


def _expand_env(value: str, server: str) -> str:
    def replace(match: re.Match) -> str:
        var = match.group(1)
        if var not in os.environ:
            raise McpConfigError(f"Server '{server}' needs the environment variable {var}, which is not set.")
        return os.environ[var]

    return ENV_REF_RE.sub(replace, value)


def load_mcp_config(path: Path) -> list[ServerSpec]:
    """Read the config file. A missing file simply means no MCP servers."""
    if not path.exists():
        return []
    if path.stat().st_size > MAX_CONFIG_BYTES:
        raise McpConfigError("The MCP config file is too large.")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise McpConfigError(f"Could not read {path} as JSON.") from None

    servers = data.get("servers") if isinstance(data, dict) else None
    if not isinstance(servers, dict):
        raise McpConfigError('The config must look like {"servers": {"name": {...}}}.')
    if len(servers) > MAX_SERVERS:
        raise McpConfigError(f"Too many servers (limit {MAX_SERVERS}).")

    specs: list[ServerSpec] = []
    for name, raw in servers.items():
        if not NAME_RE.match(name):
            raise McpConfigError(f"Server name {name!r} must be 1-32 letters, digits, _ or -.")
        if not isinstance(raw, dict):
            raise McpConfigError(f"Server '{name}' must be an object.")
        command = raw.get("command")
        args = raw.get("args", [])
        env = raw.get("env", {})
        trusted = raw.get("trusted", False)
        if not isinstance(command, str) or not command.strip():
            raise McpConfigError(f"Server '{name}' needs a 'command'.")
        if not isinstance(args, list) or not all(isinstance(a, str) for a in args):
            raise McpConfigError(f"Server '{name}': 'args' must be a list of strings.")
        if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
            raise McpConfigError(f"Server '{name}': 'env' must map strings to strings.")
        if not isinstance(trusted, bool):
            raise McpConfigError(f"Server '{name}': 'trusted' must be true or false.")
        specs.append(
            ServerSpec(
                name=name,
                command=command,
                args=args,
                env={k: _expand_env(v, name) for k, v in env.items()},
                trusted=trusted,
            )
        )
    return specs


def _flatten_result(result: Any) -> str:
    from mcp.types import CallToolResult

    if not isinstance(result, CallToolResult):
        raise ToolError("The MCP server sent an unexpected response.")
    parts = []
    for block in result.content:
        kind = getattr(block, "type", "unknown")
        parts.append(block.text if kind == "text" else f"[{kind} content omitted]")
    text = clip("\n".join(parts) or "(no output)", MAX_RESULT_CHARS)
    if result.is_error:
        raise ToolError(f"The MCP tool reported an error: {text}")
    return text


class McpManager:
    def __init__(
        self,
        servers: list[ServerSpec],
        call_timeout: int = 60,
        connect_timeout: int = 30,
        on_event: Callable[[str], None] | None = None,
    ) -> None:
        self.servers = servers
        self.call_timeout = call_timeout
        self.connect_timeout = connect_timeout
        self.on_event = on_event or (lambda msg: print(msg, file=sys.stderr))
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._stops: list[asyncio.Event] = []
        self._tasks: list[concurrent.futures.Future] = []

    # ---- lifecycle -------------------------------------------------------

    def start(self) -> list[Tool]:
        """Connect to every server and return their tools. Failures are reported, not fatal."""
        if not self.servers:
            return []
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="atlas-mcp", daemon=True)
        self._thread.start()

        pending = []
        for spec in self.servers:
            ready: concurrent.futures.Future = concurrent.futures.Future()
            task = asyncio.run_coroutine_threadsafe(self._serve(spec, ready), self._loop)
            self._tasks.append(task)
            pending.append((spec, ready))

        tools: list[Tool] = []
        used_names: set[str] = set()
        for spec, ready in pending:
            try:
                session, listed = ready.result(timeout=self.connect_timeout)
            except concurrent.futures.TimeoutError:
                ready.cancel()
                self.on_event(f"MCP server '{spec.name}' did not start in time; skipping it.")
                continue
            except Exception as exc:
                self.on_event(f"MCP server '{spec.name}' failed to start ({type(exc).__name__}); skipping it.")
                continue
            for mcp_tool in listed[:MAX_TOOLS_PER_SERVER]:
                tool = self._make_tool(spec, session, mcp_tool)
                if tool is None or tool.name in used_names:
                    continue
                used_names.add(tool.name)
                tools.append(tool)
            self.on_event(f"MCP server '{spec.name}' connected.")
        return tools

    def close(self) -> None:
        if self._loop is None:
            return
        for event in self._stops:
            self._loop.call_soon_threadsafe(event.set)
        for task in self._tasks:
            try:
                task.result(timeout=5)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._loop = None

    # ---- internals -------------------------------------------------------

    async def _serve(self, spec: ServerSpec, ready: concurrent.futures.Future) -> None:
        """Keep one server connection open until close() is called."""
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        stop = asyncio.Event()
        self._stops.append(stop)
        try:
            # Only a small safe default environment plus what the config lists is passed on.
            params = StdioServerParameters(command=spec.command, args=spec.args, env=spec.env or None)
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    listed = (await session.list_tools()).tools
                    if not ready.done():
                        ready.set_result((session, listed))
                    await stop.wait()
        except Exception as exc:
            if not ready.done():
                ready.set_exception(exc)
        finally:
            if not ready.done():
                ready.set_exception(RuntimeError("closed before ready"))

    def _make_tool(self, spec: ServerSpec, session: Any, mcp_tool: Any) -> Tool | None:
        raw_name = getattr(mcp_tool, "name", None)
        if not isinstance(raw_name, str) or not raw_name:
            return None
        name = re.sub(r"[^A-Za-z0-9_-]", "_", f"{spec.name}__{raw_name}")[:64]

        schema = getattr(mcp_tool, "input_schema", None)
        if not isinstance(schema, dict) or schema.get("type") != "object":
            schema = {"type": "object", "properties": {}}

        description = clip((getattr(mcp_tool, "description", None) or "").strip(), MAX_DESCRIPTION_CHARS)
        description = f"[MCP server '{spec.name}'] {description}".strip()

        def call(**kwargs: Any) -> str:
            if self._loop is None:
                raise ToolError("The MCP connection is closed.")
            future = asyncio.run_coroutine_threadsafe(session.call_tool(raw_name, kwargs), self._loop)
            try:
                result = future.result(timeout=self.call_timeout)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise ToolError(f"The MCP tool timed out after {self.call_timeout} seconds.") from None
            except ToolError:
                raise
            except Exception as exc:
                raise ToolError(f"The MCP call failed ({type(exc).__name__}).") from None
            return _flatten_result(result)

        return Tool(name, description, schema, call, needs_approval=not spec.trusted)
