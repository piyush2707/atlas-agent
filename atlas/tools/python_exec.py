"""Run Python code in a separate process with limits.

Honest note: this is a speed bump, not a real sandbox. The code can still touch
anything your user account can. Every run needs approval, and for untrusted use
you should run the whole agent inside Docker or a VM.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from pathlib import Path

from ..safety import clip
from .base import Tool, ToolError

MAX_CODE_CHARS = 50_000
MAX_OUTPUT_CHARS = 20_000
MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024  # 1 GB
FILE_SIZE_LIMIT_BYTES = 20 * 1024 * 1024  # 20 MB


def _limits(timeout: int):
    def apply() -> None:
        import resource

        for which, value in (
            (resource.RLIMIT_CPU, timeout + 5),
            (resource.RLIMIT_AS, MEMORY_LIMIT_BYTES),
            (resource.RLIMIT_FSIZE, FILE_SIZE_LIMIT_BYTES),
        ):
            try:
                resource.setrlimit(which, (value, value))
            except (ValueError, OSError):
                pass  # not supported on this system; the timeout still applies

    return apply


def make_python_tool(workspace: Path, timeout: int) -> Tool:
    def run_python(code: str) -> str:
        if not isinstance(code, str) or not code.strip():
            raise ToolError("code is required.")
        if len(code) > MAX_CODE_CHARS:
            raise ToolError("Code is too long.")

        # Fresh, minimal environment: API keys and other secrets are not passed on.
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(workspace),
            "PYTHONIOENCODING": "utf-8",
            "LANG": "C.UTF-8",
        }
        posix = os.name == "posix"
        try:
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", code],
                cwd=str(workspace),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=posix,
                preexec_fn=_limits(timeout) if posix else None,
            )
        except OSError:
            raise ToolError("Could not start Python.") from None

        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if posix:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            else:
                proc.kill()
            proc.communicate()
            raise ToolError(f"Timed out after {timeout} seconds.") from None

        text = clip(out.decode("utf-8", errors="replace"), MAX_OUTPUT_CHARS)
        return f"exit code {proc.returncode}\n{text}" if text else f"exit code {proc.returncode}\n(no output)"

    return Tool(
        "run_python",
        "Run Python 3 code and return its output (stdout and stderr). The working "
        "directory is the workspace. Use print() to see results. Standard library only "
        "unless packages are installed. Use it to calculate, process data, or check your work.",
        {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        run_python,
        needs_approval=True,
    )
