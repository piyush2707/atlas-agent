import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from atlas.agent import Agent
from atlas.config import Config
from atlas.mcp_client import McpConfigError, McpManager, ServerSpec, load_mcp_config
from atlas.tools import ToolError, default_tools

SERVER = str(Path(__file__).with_name("fake_mcp_server.py"))


def spec(name="fake", trusted=False, env=None, command=None, args=None):
    return ServerSpec(
        name=name,
        command=command or sys.executable,
        args=args if args is not None else [SERVER],
        env=env or {},
        trusted=trusted,
    )


@pytest.fixture
def connected():
    events = []
    manager = McpManager([spec()], call_timeout=2, connect_timeout=30, on_event=events.append)
    tools = {t.name: t for t in manager.start()}
    yield manager, tools, events
    manager.close()


# ---- config file ---------------------------------------------------------


def write(tmp_path, data):
    path = tmp_path / "mcp.json"
    path.write_text(json.dumps(data) if not isinstance(data, str) else data)
    return path


def test_missing_config_means_no_servers(tmp_path):
    assert load_mcp_config(tmp_path / "nope.json") == []


def test_valid_config_and_env_expansion(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_TOKEN", "abc123")
    path = write(tmp_path, {"servers": {"s1": {"command": "x", "args": ["a"], "env": {"T": "${MY_TOKEN}"}, "trusted": True}}})
    (s,) = load_mcp_config(path)
    assert s.name == "s1" and s.args == ["a"] and s.env == {"T": "abc123"} and s.trusted is True


def test_untrusted_by_default(tmp_path):
    (s,) = load_mcp_config(write(tmp_path, {"servers": {"s1": {"command": "x"}}}))
    assert s.trusted is False


@pytest.mark.parametrize(
    "data",
    [
        "not json",
        [],
        {"servers": []},
        {"servers": {"bad name!": {"command": "x"}}},
        {"servers": {"s": {"command": ""}}},
        {"servers": {"s": {}}},
        {"servers": {"s": {"command": "x", "args": "nope"}}},
        {"servers": {"s": {"command": "x", "env": {"A": 1}}}},
        {"servers": {"s": {"command": "x", "trusted": "yes"}}},
        {"servers": {"s": {"command": "x", "env": {"A": "${DEFINITELY_NOT_SET_12345}"}}}},
        {"servers": {f"s{i}": {"command": "x"} for i in range(11)}},
    ],
)
def test_bad_configs_rejected(tmp_path, data):
    with pytest.raises(McpConfigError):
        load_mcp_config(write(tmp_path, data))


def test_missing_env_error_does_not_leak_values(tmp_path):
    with pytest.raises(McpConfigError) as exc:
        load_mcp_config(write(tmp_path, {"servers": {"s": {"command": "x", "env": {"A": "${DEFINITELY_NOT_SET_12345}"}}}}))
    assert "DEFINITELY_NOT_SET_12345" in str(exc.value)


# ---- live connection to a fake server -----------------------------------


def test_tools_are_namespaced(connected):
    _, tools, events = connected
    assert {"fake__add", "fake__boom", "fake__show_env", "fake__slow"} <= set(tools)
    assert tools["fake__add"].description.startswith("[MCP server 'fake']")
    assert any("connected" in e for e in events)


def test_call_works(connected):
    _, tools, _ = connected
    assert tools["fake__add"].func(a=2, b=3) == "5"


def test_server_error_becomes_tool_error(connected):
    _, tools, _ = connected
    with pytest.raises(ToolError):
        tools["fake__boom"].func()


def test_bad_arguments_become_tool_error(connected):
    _, tools, _ = connected
    with pytest.raises(ToolError):
        tools["fake__add"].func(a="x", b="y")


def test_untrusted_tools_need_approval(connected):
    _, tools, _ = connected
    assert all(t.needs_approval for t in tools.values())


def test_trusted_server_skips_approval():
    m = McpManager([spec(trusted=True)], call_timeout=2, on_event=lambda e: None)
    try:
        assert all(not t.needs_approval for t in m.start())
    finally:
        m.close()


def test_call_timeout(connected):
    _, tools, _ = connected
    with pytest.raises(ToolError) as exc:
        tools["fake__slow"].func()
    assert "timed out" in str(exc.value)


def test_secrets_not_passed_to_servers(monkeypatch):
    # The key must not reach a server unless the config explicitly lists it.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret-value")
    m = McpManager([spec()], call_timeout=5, on_event=lambda e: None)
    try:
        tools = {t.name: t for t in m.start()}
        assert tools["fake__show_env"].func(name="ANTHROPIC_API_KEY") == "unset"
    finally:
        m.close()


def test_config_env_reaches_server():
    m = McpManager([spec(env={"HELLO": "world"})], call_timeout=5, on_event=lambda e: None)
    try:
        tools = {t.name: t for t in m.start()}
        assert tools["fake__show_env"].func(name="HELLO") == "world"
    finally:
        m.close()


def test_broken_server_is_skipped_not_fatal():
    events = []
    m = McpManager(
        [spec(name="broken", command="/definitely/not/a/real/command", args=[]), spec()],
        call_timeout=2,
        connect_timeout=30,
        on_event=events.append,
    )
    try:
        names = {t.name for t in m.start()}
        assert "fake__add" in names and not any(n.startswith("broken__") for n in names)
        assert any("broken" in e and "failed" in e for e in events)
    finally:
        m.close()


def test_no_servers_is_fine():
    m = McpManager([], on_event=lambda e: None)
    assert m.start() == []
    m.close()


def test_call_after_close_is_clean_error():
    m = McpManager([spec()], call_timeout=2, on_event=lambda e: None)
    tools = {t.name: t for t in m.start()}
    m.close()
    with pytest.raises(ToolError):
        tools["fake__add"].func(a=1, b=1)


# ---- through the agent ---------------------------------------------------


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls, self.messages = list(replies), [], self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def test_agent_denies_untrusted_mcp_tool_by_default(connected, tmp_path):
    _, tools, _ = connected
    call = NS(type="tool_use", name="fake__add", input={"a": 1, "b": 2}, id="t1")
    replies = [
        NS(content=[call], stop_reason="tool_use", usage=None),
        NS(content=[NS(type="text", text="ok")], stop_reason="end_turn", usage=None),
    ]
    cfg = Config(model="m", workspace=tmp_path, max_steps=5, max_total_tokens=10_000, exec_timeout=5)
    agent = Agent(FakeClient(replies), cfg, default_tools(tmp_path, 5) + list(tools.values()), on_event=lambda m: None)
    agent.run("add")
    sent = agent.client.calls[1]["messages"][-1]["content"][0]
    assert sent["is_error"] and "not approve" in sent["content"]


def test_agent_runs_mcp_tool_when_approved(connected, tmp_path):
    _, tools, _ = connected
    call = NS(type="tool_use", name="fake__add", input={"a": 1, "b": 2}, id="t1")
    replies = [
        NS(content=[call], stop_reason="tool_use", usage=None),
        NS(content=[NS(type="text", text="ok")], stop_reason="end_turn", usage=None),
    ]
    cfg = Config(model="m", workspace=tmp_path, max_steps=5, max_total_tokens=10_000, exec_timeout=5)
    agent = Agent(
        FakeClient(replies), cfg, default_tools(tmp_path, 5) + list(tools.values()),
        approve=lambda n, a: True, on_event=lambda m: None,
    )
    agent.run("add")
    sent = agent.client.calls[1]["messages"][-1]["content"][0]
    assert not sent["is_error"] and "3" in sent["content"]
