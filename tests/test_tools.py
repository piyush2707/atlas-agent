import pytest

from atlas.safety import SafetyError
from atlas.tools import ToolError, default_tools


def tool(tmp_path, name, timeout=5):
    return {t.name: t for t in default_tools(tmp_path, timeout)}[name]


def test_write_then_read(tmp_path):
    tool(tmp_path, "write_file").func(path="notes/a.txt", content="hello")
    assert tool(tmp_path, "read_file").func(path="notes/a.txt") == "hello"


def test_write_outside_blocked(tmp_path):
    with pytest.raises(SafetyError):
        tool(tmp_path, "write_file").func(path="../evil.txt", content="x")


def test_read_missing(tmp_path):
    with pytest.raises(ToolError):
        tool(tmp_path, "read_file").func(path="nope.txt")


def test_write_too_large(tmp_path):
    with pytest.raises(ToolError):
        tool(tmp_path, "write_file").func(path="big.txt", content="x" * 300_000)


def test_list_files(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "f.txt").write_text("x")
    out = tool(tmp_path, "list_files").func()
    assert "d/" in out and "f.txt" in out


def test_python_runs(tmp_path):
    out = tool(tmp_path, "run_python").func(code="print(2+2)")
    assert "exit code 0" in out and "4" in out


def test_python_timeout(tmp_path):
    with pytest.raises(ToolError):
        tool(tmp_path, "run_python", timeout=1).func(code="import time; time.sleep(10)")


def test_python_does_not_see_secrets(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    out = tool(tmp_path, "run_python").func(code="import os; print(os.environ.get('ANTHROPIC_API_KEY'))")
    assert "sk-secret-value" not in out and "None" in out


def test_python_error_reported(tmp_path):
    out = tool(tmp_path, "run_python").func(code="raise ValueError('boom')")
    assert "exit code 1" in out and "boom" in out


def test_fetch_blocks_private(tmp_path):
    with pytest.raises(SafetyError):
        tool(tmp_path, "fetch_url").func(url="http://127.0.0.1:8000/")
