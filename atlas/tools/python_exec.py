"""Run Python code, either in a local subprocess or inside a locked-down Docker container.

Honest note: the local mode is a speed bump, not a real sandbox. The code can still
touch anything your user account can. Every run needs approval. For anything you do
not fully trust, turn on the Docker sandbox (ATLAS_SANDBOX=docker).
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from ..safety import clip
from .base import Tool, ToolError

MAX_CODE_CHARS = 50_000
MAX_OUTPUT_BYTES = 200_000  # hard cap while reading, so an output flood can't fill memory
MAX_OUTPUT_CHARS = 20_000  # what the model gets to see
MEMORY_LIMIT_BYTES = 1024 * 1024 * 1024  # 1 GB (local mode)
FILE_SIZE_LIMIT_BYTES = 20 * 1024 * 1024  # 20 MB (local mode)

_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/:@-]{0,200}$")
_MEMORY_RE = re.compile(r"^[1-9][0-9]{0,5}[kmg]$", re.IGNORECASE)
_CPUS_RE = re.compile(r"^[0-9]{1,2}(\.[0-9]{1,2})?$")

# The docker command-line client only gets what it needs to find your Docker setup.
# Your API keys and other secrets are not passed to it.
_DOCKER_ENV_KEYS = (
    "PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT",
    "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH", "XDG_RUNTIME_DIR", "SYSTEMROOT",
)


class SandboxError(Exception):
    """The Docker sandbox is misconfigured or unavailable."""


@dataclass(frozen=True)
class DockerSandbox:
    image: str = "python:3.12-slim"
    memory: str = "512m"
    cpus: str = "1"
    pids: int = 128

    def validate(self) -> None:
        # Strict patterns also stop anything that could be read as a command-line option.
        if not _IMAGE_RE.match(self.image):
            raise SandboxError("Invalid sandbox image name.")
        if not _MEMORY_RE.match(self.memory):
            raise SandboxError("Sandbox memory must look like 512m or 1g.")
        if not _CPUS_RE.match(self.cpus) or float(self.cpus) <= 0:
            raise SandboxError("Sandbox CPUs must be a positive number like 1 or 0.5.")
        if not 16 <= self.pids <= 4096:
            raise SandboxError("Sandbox process limit must be between 16 and 4096.")


def _docker_env() -> dict[str, str]:
    return {k: os.environ[k] for k in _DOCKER_ENV_KEYS if k in os.environ}


def docker_command(workspace: Path, box: DockerSandbox, name: str) -> list[str]:
    """Build the docker command. The code itself is sent on stdin, not on the command line."""
    box.validate()
    root = str(workspace.resolve())
    if any(ch in root for ch in ',"\n'):
        raise SandboxError("The workspace path contains characters Docker cannot mount safely.")
    # Run as your own user so files written to the workspace stay yours.
    if hasattr(os, "getuid") and os.getuid() != 0:
        user = f"{os.getuid()}:{os.getgid()}"
    else:
        user = "65534:65534"
    return [
        "docker", "run", "--rm", "-i",
        "--name", name,
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--pids-limit", str(box.pids),
        "--memory", box.memory,
        "--memory-swap", box.memory,
        "--cpus", box.cpus,
        "--user", user,
        "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
        "--mount", f"type=bind,src={root},dst=/workspace",
        "--workdir", "/workspace",
        "-e", "HOME=/tmp",
        "-e", "PYTHONIOENCODING=utf-8",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        box.image,
        "python", "-I", "-",
    ]


def check_docker(box: DockerSandbox, on_event: Callable[[str], None] | None = None) -> str | None:
    """Return a problem description, or None if Docker is ready. Downloads the image if needed."""
    env = _docker_env()

    def run(args: list[str], timeout: int = 20) -> subprocess.CompletedProcess:
        return subprocess.run(["docker", *args], capture_output=True, timeout=timeout, env=env)

    try:
        if run(["version", "--format", "{{.Server.Version}}"]).returncode != 0:
            return "Docker is installed, but its engine is not running (or you lack permission to use it)."
        if run(["image", "inspect", box.image]).returncode != 0:
            if on_event:
                on_event(f"Downloading Docker image {box.image} (one time only)...")
            if run(["pull", box.image], timeout=900).returncode != 0:
                return f"Could not download the image {box.image}. Check your connection, or run: docker pull {box.image}"
    except FileNotFoundError:
        return "Docker is not installed or not on your PATH."
    except subprocess.TimeoutExpired:
        return "Docker did not respond in time."
    return None


def _supervise(
    proc: subprocess.Popen,
    stdin_data: bytes | None,
    timeout: int,
    kill: Callable[[], None],
) -> tuple[bytes, str, int]:
    """Collect output with a hard size cap and a deadline. Returns (output, status, exit code)."""
    buf = bytearray()
    overflow = threading.Event()

    def feed() -> None:
        try:
            if proc.stdin is not None:
                if stdin_data is not None:
                    proc.stdin.write(stdin_data)
                proc.stdin.close()
        except OSError:
            pass  # the process exited before reading everything

    def drain() -> None:
        total = 0
        while True:
            chunk = proc.stdout.read1(4096)  # type: ignore[union-attr]
            if not chunk:
                return
            total += len(chunk)
            if total > MAX_OUTPUT_BYTES:
                overflow.set()
                return
            buf.extend(chunk)

    deadline = time.monotonic() + timeout
    threading.Thread(target=feed, daemon=True).start()
    reader = threading.Thread(target=drain, daemon=True)
    reader.start()

    status = "ok"
    while True:
        reader.join(0.05)
        if overflow.is_set():
            status = "overflow"
            break
        if not reader.is_alive():
            break
        if time.monotonic() >= deadline:
            status = "timeout"
            break

    if status == "ok":
        try:
            proc.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            status = "timeout"
    if status != "ok":
        kill()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    reader.join(1)
    return bytes(buf), status, proc.returncode if proc.returncode is not None else -9


def make_python_tool(workspace: Path, timeout: int, sandbox: DockerSandbox | None = None) -> Tool:
    posix = os.name == "posix"
    if sandbox is not None:
        sandbox.validate()

    def limits() -> None:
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

    def start_local(code: str) -> tuple[subprocess.Popen, bytes | None, Callable[[], None]]:
        # Fresh, minimal environment: API keys and other secrets are not passed on.
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(workspace),
            "PYTHONIOENCODING": "utf-8",
            "LANG": "C.UTF-8",
        }
        proc = subprocess.Popen(
            [sys.executable, "-I", "-c", code],
            cwd=str(workspace),
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            start_new_session=posix,
            preexec_fn=limits if posix else None,
        )

        def kill() -> None:
            try:
                if posix:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except (ProcessLookupError, OSError):
                pass

        return proc, None, kill

    def start_docker(code: str) -> tuple[subprocess.Popen, bytes | None, Callable[[], None]]:
        assert sandbox is not None
        name = f"atlas-{uuid.uuid4().hex[:12]}"
        env = _docker_env()
        proc = subprocess.Popen(
            docker_command(workspace, sandbox, name),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            env=env,
        )

        def kill() -> None:
            # Killing the docker client alone would leave the container running.
            try:
                subprocess.run(["docker", "kill", name], capture_output=True, timeout=10, env=env)
            except (OSError, subprocess.SubprocessError):
                pass
            try:
                proc.kill()
            except OSError:
                pass

        return proc, code.encode("utf-8"), kill

    def run_python(code: str) -> str:
        if not isinstance(code, str) or not code.strip():
            raise ToolError("code is required.")
        if len(code) > MAX_CODE_CHARS:
            raise ToolError("Code is too long.")
        try:
            proc, stdin_data, kill = (start_docker if sandbox else start_local)(code)
        except SandboxError as exc:
            raise ToolError(str(exc)) from None
        except OSError:
            raise ToolError("Could not start Docker." if sandbox else "Could not start Python.") from None

        out, status, returncode = _supervise(proc, stdin_data, timeout, kill)
        if status == "timeout":
            raise ToolError(f"Timed out after {timeout} seconds.")
        text = clip(out.decode("utf-8", errors="replace"), MAX_OUTPUT_CHARS) or "(no output)"
        if status == "overflow":
            text += "\n[Output limit reached; the program was stopped.]"
        return f"exit code {returncode}\n{text}"

    where = (
        "It runs inside an isolated Docker container with no network access, so it cannot "
        "download anything or install packages."
        if sandbox
        else "Standard library only unless packages are installed."
    )
    return Tool(
        "run_python",
        "Run Python 3 code and return its output (stdout and stderr). The working directory "
        f"is the workspace. Use print() to see results. {where} "
        "Use it to calculate, process data, or check your work.",
        {"type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"]},
        run_python,
        needs_approval=True,
    )
