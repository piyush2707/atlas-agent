"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from .agent import Agent
from .config import Config
from .mcp_client import McpConfigError, McpManager, load_mcp_config
from .tools import default_tools


def _ask_approval(name: str, args: dict) -> bool:
    print(f"\nAtlas wants to run: {name}", file=sys.stderr)
    for key, value in args.items():
        shown = str(value)
        if len(shown) > 600:
            shown = shown[:600] + "\n...[truncated]"
        print(f"  {key}:\n{shown}", file=sys.stderr)
    try:
        answer = input("Allow? [y/N] ").strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


def _run(agent: Agent, config: Config, task_words: list[str]) -> int:
    import anthropic

    def run_one(task: str) -> None:
        try:
            print(agent.run(task))
        except anthropic.APIError as exc:
            print(f"API error: {type(exc).__name__}", file=sys.stderr)

    if task_words:
        run_one(" ".join(task_words))
        return 0

    print(f"Atlas ready. Workspace: {config.workspace}. Type 'exit' to quit.", file=sys.stderr)
    while True:
        try:
            task = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if task.lower() in ("exit", "quit"):
            return 0
        if task:
            run_one(task)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas", description="A small general-purpose AI agent.")
    parser.add_argument("task", nargs="*", help="What you want done. Leave empty for interactive mode.")
    args = parser.parse_args(argv)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("ANTHROPIC_API_KEY is not set. Export it in your shell first.", file=sys.stderr)
        return 1

    try:
        config = Config.from_env()
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1

    try:
        servers = load_mcp_config(config.mcp_config_path)
    except McpConfigError as exc:
        print(f"MCP config error: {exc}", file=sys.stderr)
        return 1

    import anthropic

    mcp = McpManager(servers, call_timeout=config.mcp_call_timeout)
    try:
        tools = default_tools(config.workspace, config.exec_timeout) + mcp.start()
        agent = Agent(client=anthropic.Anthropic(), config=config, tools=tools, approve=_ask_approval)
        return _run(agent, config, args.task)
    finally:
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
