"""Settings come from environment variables. Nothing secret is stored here."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _int_env(name: str, default: int, low: int, high: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"{name} must be a whole number, got {raw!r}") from None
    if not low <= value <= high:
        raise ValueError(f"{name} must be between {low} and {high}, got {value}")
    return value


@dataclass(frozen=True)
class Config:
    model: str
    workspace: Path
    max_steps: int
    max_total_tokens: int
    exec_timeout: int
    max_output_tokens: int = 4096
    mcp_config_path: Path = Path("atlas.mcp.json")
    mcp_call_timeout: int = 60
    sandbox: str = "none"
    sandbox_image: str = "python:3.12-slim"
    sandbox_memory: str = "512m"
    sandbox_cpus: str = "1"
    skills_dir: Path = Path("skills")
    memory_file: Path = Path("atlas_memory.json")

    @classmethod
    def from_env(cls) -> "Config":
        sandbox = os.environ.get("ATLAS_SANDBOX", "none").strip().lower()
        if sandbox not in ("none", "docker"):
            raise ValueError(f"ATLAS_SANDBOX must be 'none' or 'docker', got {sandbox!r}")
        workspace = Path(os.environ.get("ATLAS_WORKSPACE", "./workspace")).expanduser()
        workspace.mkdir(parents=True, exist_ok=True)
        return cls(
            model=os.environ.get("ATLAS_MODEL", "claude-sonnet-5-5"),
            workspace=workspace.resolve(),
            max_steps=_int_env("ATLAS_MAX_STEPS", 20, 1, 100),
            max_total_tokens=_int_env("ATLAS_MAX_TOTAL_TOKENS", 200_000, 1_000, 5_000_000),
            exec_timeout=_int_env("ATLAS_EXEC_TIMEOUT", 30, 1, 300),
            mcp_config_path=Path(os.environ.get("ATLAS_MCP_CONFIG", "atlas.mcp.json")).expanduser(),
            mcp_call_timeout=_int_env("ATLAS_MCP_TIMEOUT", 60, 1, 600),
            sandbox=sandbox,
            sandbox_image=os.environ.get("ATLAS_SANDBOX_IMAGE", "python:3.12-slim").strip(),
            sandbox_memory=os.environ.get("ATLAS_SANDBOX_MEMORY", "512m").strip(),
            sandbox_cpus=os.environ.get("ATLAS_SANDBOX_CPUS", "1").strip(),
            skills_dir=Path(os.environ.get("ATLAS_SKILLS_DIR", "skills")).expanduser(),
            memory_file=Path(os.environ.get("ATLAS_MEMORY_FILE", "atlas_memory.json")).expanduser(),
        )
