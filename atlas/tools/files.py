"""File tools. Everything is locked to the workspace folder."""

from __future__ import annotations

from pathlib import Path

from ..safety import clip, resolve_in_workspace
from .base import Tool, ToolError

MAX_READ_CHARS = 100_000
MAX_WRITE_CHARS = 200_000
MAX_LIST_ITEMS = 200


def make_file_tools(workspace: Path) -> list[Tool]:
    def read_file(path: str) -> str:
        target = resolve_in_workspace(workspace, path)
        if not target.is_file():
            raise ToolError("File not found.")
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            raise ToolError("Could not read that file.") from None
        return clip(text, MAX_READ_CHARS)

    def write_file(path: str, content: str) -> str:
        if not isinstance(content, str):
            raise ToolError("content must be text.")
        if len(content) > MAX_WRITE_CHARS:
            raise ToolError(f"Content is too large (limit {MAX_WRITE_CHARS} characters).")
        target = resolve_in_workspace(workspace, path)
        if target == workspace.resolve() or target.is_dir():
            raise ToolError("That path is a folder, not a file.")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
        except OSError:
            raise ToolError("Could not write that file.") from None
        return f"Wrote {len(content)} characters to {path}."

    def list_files(path: str = ".") -> str:
        target = resolve_in_workspace(workspace, path)
        if not target.is_dir():
            raise ToolError("Folder not found.")
        names = []
        for item in sorted(target.iterdir()):
            names.append(item.name + ("/" if item.is_dir() else ""))
            if len(names) >= MAX_LIST_ITEMS:
                names.append("...[list truncated]")
                break
        return "\n".join(names) if names else "(empty folder)"

    return [
        Tool(
            "read_file",
            "Read a text file from the workspace. Paths are relative to the workspace.",
            {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
            read_file,
        ),
        Tool(
            "write_file",
            "Create or overwrite a text file in the workspace. Paths are relative to the workspace.",
            {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
            write_file,
            needs_approval=True,
        ),
        Tool(
            "list_files",
            "List files and folders in a workspace folder (default: the workspace root).",
            {"type": "object", "properties": {"path": {"type": "string"}}},
            list_files,
        ),
    ]
