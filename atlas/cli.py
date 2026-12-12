"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from .agent import Agent
from .config import Config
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

    import anthropic

    agent = Agent(
        client=anthropic.Anthropic(),
        config=config,
        tools=default_tools(config.workspace, config.exec_timeout),
        approve=_ask_approval,
    )

    def run_one(task: str) -> None:
        try:
            print(agent.run(task))
        except anthropic.APIError as exc:
            print(f"API error: {type(exc).__name__}", file=sys.stderr)

    if args.task:
        run_one(" ".join(args.task))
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


if __name__ == "__main__":
    raise SystemExit(main())
