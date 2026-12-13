import os
import stat
import sys

import pytest

from atlas.cli import main
from atlas.config import Config
from atlas.tools import ToolError, default_tools
from atlas.tools.python_exec import (
    DockerSandbox,
    SandboxError,
    _docker_env,
    check_docker,
    docker_command,
)

BOX = DockerSandbox()


# ---- the docker command --------------------------------------------------


def test_command_has_the_isolation_flags(tmp_path):
    cmd = docker_command(tmp_path, BOX, "atlas-test")
    joined = " ".join(cmd)
    for needle in (
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 128",
        "--memory 512m",
        "--memory-swap 512m",
        "--cpus 1",
        "--rm",
    ):
        assert needle in joined
    assert cmd[-4:] == ["python:3.12-slim", "python", "-I", "-"]
    assert f"src={tmp_path.resolve()},dst=/workspace" in joined


def test_command_passes_no_host_environment(tmp_path):
    cmd = docker_command(tmp_path, BOX, "atlas-test")
    env_values = [cmd[i + 1] for i, a in enumerate(cmd) if a == "-e"]
    assert sorted(v.split("=")[0] for v in env_values) == ["HOME", "PYTHONDONTWRITEBYTECODE", "PYTHONIOENCODING"]


@pytest.mark.parametrize(
    "box",
    [
        DockerSandbox(image="-v /:/host"),
        DockerSandbox(image="has space"),
        DockerSandbox(image=""),
        DockerSandbox(memory="lots"),
        DockerSandbox(memory="0m"),
        DockerSandbox(cpus="0"),
        DockerSandbox(cpus="-1"),
        DockerSandbox(pids=5),
    ],
)
def test_bad_sandbox_settings_rejected(tmp_path, box):
    with pytest.raises(SandboxError):
        docker_command(tmp_path, box, "x")
    with pytest.raises(SandboxError):
        default_tools(tmp_path, 5, box)


def test_workspace_path_with_comma_rejected(tmp_path):
    bad = tmp_path / "a,b"
    bad.mkdir()
    with pytest.raises(SandboxError):
        docker_command(bad, BOX, "x")


def test_docker_client_env_has_no_secrets(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    monkeypatch.setenv("SOME_OTHER_SECRET", "x")
    env = _docker_env()
    assert "ANTHROPIC_API_KEY" not in env and "SOME_OTHER_SECRET" not in env and "PATH" in env


# ---- a fake `docker` so the supervision logic can be tested without Docker ----

FAKE = """#!/bin/sh
D="$(dirname "$0")"
case "$1" in
  version) [ -f "$D/down" ] && exit 1; echo 27.0.0; exit 0;;
  image) [ -f "$D/noimage" ] && exit 1; exit 0;;
  pull) [ -f "$D/pullfail" ] && exit 1; rm -f "$D/noimage"; echo pulled >> "$D/log"; exit 0;;
  kill) echo "kill $2" >> "$D/log"; exit 0;;
  run) echo "$@" > "$D/lastrun"; exec PYTHON -I - ;;
esac
exit 2
"""


@pytest.fixture
def fake_docker(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    script = bin_dir / "docker"
    script.write_text(FAKE.replace("PYTHON", sys.executable))
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return bin_dir


def test_check_docker_ready(fake_docker):
    assert check_docker(BOX) is None


def test_check_docker_engine_down(fake_docker):
    (fake_docker / "down").write_text("")
    assert "not running" in check_docker(BOX)


def test_check_docker_not_installed(tmp_path, monkeypatch):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert "not installed" in check_docker(BOX)


def test_check_docker_pulls_missing_image(fake_docker):
    (fake_docker / "noimage").write_text("")
    events = []
    assert check_docker(BOX, on_event=events.append) is None
    assert "pulled" in (fake_docker / "log").read_text()
    assert events and "Downloading" in events[0]


def test_check_docker_pull_failure(fake_docker):
    (fake_docker / "noimage").write_text("")
    (fake_docker / "pullfail").write_text("")
    assert "Could not download" in check_docker(BOX)


def tool(tmp_path, timeout=5, box=BOX):
    return {t.name: t for t in default_tools(tmp_path, timeout, box)}["run_python"]


def test_docker_mode_runs_code_and_keeps_it_off_the_command_line(fake_docker, tmp_path):
    out = tool(tmp_path).func(code="print('SECRET_MARKER', 6 * 7)")
    assert "exit code 0" in out and "SECRET_MARKER 42" in out
    assert "SECRET_MARKER" not in (fake_docker / "lastrun").read_text()


def test_docker_mode_timeout_kills_the_container(fake_docker, tmp_path):
    with pytest.raises(ToolError) as exc:
        tool(tmp_path, timeout=1).func(code="import time; time.sleep(10)")
    assert "Timed out" in str(exc.value)
    assert "kill atlas-" in (fake_docker / "log").read_text()


def test_docker_mode_output_flood_is_capped(fake_docker, tmp_path):
    code = "import sys\nwhile True:\n    sys.stdout.write('x' * 10000)\n"
    out = tool(tmp_path, timeout=10).func(code=code)
    assert "Output limit reached" in out
    assert "kill atlas-" in (fake_docker / "log").read_text()


# ---- local mode: the output-flood fix ------------------------------------


def test_local_output_flood_is_capped_and_fast(tmp_path):
    import time

    code = "import sys\nwhile True:\n    sys.stdout.write('x' * 10000)\n"
    start = time.monotonic()
    out = tool(tmp_path, timeout=20, box=None).func(code=code)
    assert "Output limit reached" in out
    assert time.monotonic() - start < 10
    assert len(out) < 25_000


# ---- config and CLI --------------------------------------------------------


def test_sandbox_defaults_to_off(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_WORKSPACE", str(tmp_path))
    monkeypatch.delenv("ATLAS_SANDBOX", raising=False)
    assert Config.from_env().sandbox == "none"


def test_bad_sandbox_value_rejected(monkeypatch, tmp_path):
    monkeypatch.setenv("ATLAS_WORKSPACE", str(tmp_path))
    monkeypatch.setenv("ATLAS_SANDBOX", "maybe")
    with pytest.raises(ValueError):
        Config.from_env()


def test_cli_refuses_to_start_without_docker(monkeypatch, tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("ATLAS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("ATLAS_SANDBOX", "docker")
    monkeypatch.setenv("ATLAS_MCP_CONFIG", str(tmp_path / "none.json"))
    assert main(["hello"]) == 1
    assert "Sandbox error" in capsys.readouterr().err


def test_cli_rejects_bad_image_name(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "x")
    monkeypatch.setenv("ATLAS_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setenv("ATLAS_SANDBOX", "docker")
    monkeypatch.setenv("ATLAS_SANDBOX_IMAGE", "--privileged")
    monkeypatch.setenv("ATLAS_MCP_CONFIG", str(tmp_path / "none.json"))
    assert main(["hello"]) == 1
    assert "Sandbox error" in capsys.readouterr().err
