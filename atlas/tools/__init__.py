from __future__ import annotations

from pathlib import Path

from .base import Tool, ToolError
from .files import make_file_tools
from .python_exec import make_python_tool
from .web import make_web_tool


def default_tools(workspace: Path, exec_timeout: int) -> list[Tool]:
    return [*make_file_tools(workspace), make_python_tool(workspace, exec_timeout), make_web_tool()]


__all__ = ["Tool", "ToolError", "default_tools"]
