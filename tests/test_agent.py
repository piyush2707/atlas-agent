from types import SimpleNamespace as NS

from atlas.agent import Agent
from atlas.config import Config
from atlas.tools import default_tools


def cfg(tmp_path, **kw):
    base = dict(model="m", workspace=tmp_path, max_steps=5, max_total_tokens=10_000, exec_timeout=5)
    base.update(kw)
    return Config(**base)


def tool_use(name, args, id="t1"):
    return NS(type="tool_use", name=name, input=args, id=id)


def reply(content, stop="end_turn", tokens=10):
    return NS(content=content, stop_reason=stop, usage=NS(input_tokens=tokens, output_tokens=tokens))


class FakeClient:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.replies.pop(0)


def make(tmp_path, replies, approve=None, **kw):
    c = cfg(tmp_path, **kw)
    return Agent(FakeClient(replies), c, default_tools(tmp_path, 5), approve=approve, on_event=lambda m: None)


def test_tool_then_answer(tmp_path):
    (tmp_path / "a.txt").write_text("data")
    agent = make(
        tmp_path,
        [reply([tool_use("read_file", {"path": "a.txt"})], "tool_use"), reply([NS(type="text", text="done")])],
    )
    assert agent.run("read it") == "done"
    sent = agent.client.calls[1]["messages"][-1]["content"][0]
    assert sent["tool_use_id"] == "t1" and "data" in sent["content"] and not sent["is_error"]


def test_approval_required_by_default(tmp_path):
    agent = make(
        tmp_path,
        [reply([tool_use("write_file", {"path": "x.txt", "content": "hi"})], "tool_use"), reply([NS(type="text", text="ok")])],
    )
    agent.run("write")
    assert not (tmp_path / "x.txt").exists()
    assert agent.client.calls[1]["messages"][-1]["content"][0]["is_error"]


def test_approval_granted(tmp_path):
    agent = make(
        tmp_path,
        [reply([tool_use("write_file", {"path": "x.txt", "content": "hi"})], "tool_use"), reply([NS(type="text", text="ok")])],
        approve=lambda n, a: True,
    )
    agent.run("write")
    assert (tmp_path / "x.txt").read_text() == "hi"


def test_bad_tool_and_args_do_not_crash(tmp_path):
    agent = make(
        tmp_path,
        [
            reply([tool_use("nope", {}, "a"), tool_use("read_file", {"wrong": 1}, "b"), tool_use("read_file", "str", "c")], "tool_use"),
            reply([NS(type="text", text="fine")]),
        ],
    )
    assert agent.run("x") == "fine"
    results = agent.client.calls[1]["messages"][-1]["content"]
    assert all(r["is_error"] for r in results) and len(results) == 3


def test_step_limit(tmp_path):
    loop = [reply([tool_use("list_files", {})], "tool_use") for _ in range(10)]
    out = make(tmp_path, loop, max_steps=3).run("x")
    assert "step limit" in out


def test_token_budget(tmp_path):
    loop = [reply([tool_use("list_files", {})], "tool_use", tokens=500) for _ in range(10)]
    out = make(tmp_path, loop, max_total_tokens=1000).run("x")
    assert "token budget" in out


def test_max_tokens_note(tmp_path):
    out = make(tmp_path, [reply([NS(type="text", text="partial")], "max_tokens")]).run("x")
    assert "cut off" in out
