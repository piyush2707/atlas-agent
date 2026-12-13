"""Command line entry point."""

from __future__ import annotations

import argparse
import os
import sys

from .agent import Agent
from .config import Config
from .mcp_client import McpConfigError, McpManager, load_mcp_config
from .memory import MemoryStore, make_memory_tools
from .skills import load_skills, make_skill_tool, skills_prompt
from .tools import default_tools
from .tools.python_exec import DockerSandbox, SandboxError, check_docker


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


def _prepare_sandbox(config: Config) -> tuple[DockerSandbox | None, str | None]:
    """Returns (sandbox, problem). If Docker was requested, any problem stops the start."""
    if config.sandbox != "docker":
        return None, None
    box = DockerSandbox(config.sandbox_image, config.sandbox_memory, config.sandbox_cpus)
    try:
        box.validate()
        problem = check_docker(box, on_event=lambda m: print(m, file=sys.stderr))
    except SandboxError as exc:
        problem = str(exc)
    return (box if problem is None else None), problem


def _inspect(args: argparse.Namespace) -> int:
    """Look at or clear saved notes, and list skills. These never call the API."""
    try:
        config = Config.from_env()
    except ValueError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 1
    if args.list_skills:
        skills, warnings = load_skills(config.skills_dir)
        for warning in warnings:
            print(f"Warning: {warning}", file=sys.stderr)
        for skill in skills:
            print(f"{skill.name}: {skill.description}")
        if not skills:
            print("(no skills installed)")
    store = MemoryStore(config.memory_file)
    if args.show_memory:
        notes = store.list()
        if store.corrupt:
            print("The memory file is damaged.", file=sys.stderr)
            return 1
        for note in notes:
            print(f"[{note.id}] {note.created}  {note.text}")
        if not notes:
            print("(no saved notes)")
    if args.clear_memory:
        count = len(store.list())
        if count == 0 and not store.corrupt:
            print("(no saved notes)")
        else:
            try:
                answer = input(f"Delete the memory file ({count} notes)? [y/N] ").strip().lower()
            except EOFError:
                answer = ""
            if answer in ("y", "yes"):
                store.clear()
                print("Memory cleared.")
            else:
                print("Nothing was deleted.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="atlas", description="A small general-purpose AI agent.")
    parser.add_argument("task", nargs="*", help="What you want done. Leave empty for interactive mode.")
    parser.add_argument("--show-memory", action="store_true", help="Print saved notes and exit.")
    parser.add_argument("--clear-memory", action="store_true", help="Delete all saved notes (asks first) and exit.")
    parser.add_argument("--list-skills", action="store_true", help="List installed skills and exit.")
    args = parser.parse_args(argv)

    if args.show_memory or args.clear_memory or args.list_skills:
        return _inspect(args)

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

    sandbox, problem = _prepare_sandbox(config)
    if problem:
        # Fail closed: never silently run code without the isolation you asked for.
        print(f"Sandbox error: {problem}", file=sys.stderr)
        return 1
    if sandbox:
        print(f"Code runs in Docker ({sandbox.image}), with no network.", file=sys.stderr)

    skills, skill_warnings = load_skills(config.skills_dir)
    for warning in skill_warnings:
        print(f"Warning: {warning}", file=sys.stderr)
    store = MemoryStore(config.memory_file)
    if store.list() == [] and store.corrupt:
        print("Warning: the memory file is damaged; notes are off until you fix or delete it.", file=sys.stderr)

    import anthropic

    mcp = McpManager(servers, call_timeout=config.mcp_call_timeout)
    try:
        tools = default_tools(config.workspace, config.exec_timeout, sandbox) + mcp.start()
        tools += make_memory_tools(store)
        skill_tool = make_skill_tool(skills)
        if skill_tool is not None:
            tools.append(skill_tool)
        agent = Agent(
            client=anthropic.Anthropic(),
            config=config,
            tools=tools,
            approve=_ask_approval,
            extra_system=skills_prompt(skills),
            context_provider=store.prompt_block,
        )
        return _run(agent, config, args.task)
    finally:
        mcp.close()


if __name__ == "__main__":
    raise SystemExit(main())
