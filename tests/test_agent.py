"""Tests for the loop's control flow, with a stubbed model.

These exercise the parts most likely to break silently: pause_turn resumption,
refusal handling, and not sending tool_results for server-side tools.
"""

from types import SimpleNamespace

import pytest

from src.agent.session import Session


def block(**kw):
    return SimpleNamespace(**kw)


def response(content, stop_reason, **extra):
    return SimpleNamespace(
        content=content,
        stop_reason=stop_reason,
        usage=SimpleNamespace(
            input_tokens=10,
            output_tokens=5,
            cache_read_input_tokens=0,
            cache_creation_input_tokens=0,
        ),
        **extra,
    )


class RecordingRenderer:
    def __init__(self):
        self.notices = []
        self.tool_results = []
        self.tool_details = []
        self.waits = 0
        self.usage = None

    def on_waiting(self): self.waits += 1
    def on_thinking_delta(self, text): pass
    def on_text_delta(self, text): pass
    def on_block_start(self, kind, name): pass

    def on_tool_result(self, name, result, ok, tool_input=None, elapsed=0.0):
        self.tool_results.append((name, ok))
        self.tool_details.append((tool_input, elapsed))

    def on_notice(self, message): self.notices.append(message)
    def on_turn_end(self, cost, usage): self.usage = usage


@pytest.fixture
def agent(workspace, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test-not-a-real-key")
    from src.agent.loop import Agent

    renderer = RecordingRenderer()
    a = Agent(
        renderer=renderer,
        approve=lambda command, reason: False,
        session=Session(),
        cwd=str(workspace),
    )
    a.memory.enabled = False  # keep tests off the vector store
    a.renderer = renderer
    monkeypatch.setattr(a.session, "save", lambda: None)
    return a


class TestRunTurn:
    def test_plain_answer_is_returned(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent, "_request", lambda: response([block(type="text", text="42")], "end_turn")
        )
        assert agent.run_turn("what is 6 times 7") == "42"

    def test_pause_turn_is_resumed_not_treated_as_final(self, agent, monkeypatch):
        """A paused server-tool turn must continue, not silently truncate."""
        calls = []

        def fake():
            calls.append(1)
            if len(calls) == 1:
                return response([block(type="text", text="searching")], "pause_turn")
            return response([block(type="text", text="done")], "end_turn")

        monkeypatch.setattr(agent, "_request", fake)
        out = agent.run_turn("look something up")
        assert len(calls) == 2, "the paused turn was not resumed"
        assert "done" in out

    def test_runaway_pausing_stops_and_warns(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent, "_request", lambda: response([block(type="text", text="x")], "pause_turn")
        )
        agent.run_turn("loop forever")
        assert any("pausing" in n for n in agent.renderer.notices)

    def test_refusal_is_surfaced_without_reading_content(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response([], "refusal", stop_details=SimpleNamespace(category="cyber")),
        )
        out = agent.run_turn("something disallowed")
        assert "declined" in out and "cyber" in out

    def test_max_tokens_warns_about_truncation(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent, "_request", lambda: response([block(type="text", text="cut")], "max_tokens")
        )
        agent.run_turn("write forever")
        assert any("cut off" in n for n in agent.renderer.notices)

    def test_client_tool_result_is_fed_back(self, agent, monkeypatch, workspace):
        target = workspace / "x.txt"
        target.write_text("contents")
        calls = []

        def fake():
            calls.append(1)
            if len(calls) == 1:
                return response(
                    [block(type="tool_use", id="t1", name="read_file",
                           input={"path": str(target)})],
                    "tool_use",
                )
            return response([block(type="text", text="read it")], "end_turn")

        monkeypatch.setattr(agent, "_request", fake)
        agent.run_turn("read x.txt")

        results = [m for m in agent.session.messages if m["role"] == "user"
                   and isinstance(m["content"], list)]
        assert len(results) == 1
        assert results[0]["content"][0]["tool_use_id"] == "t1"
        assert "contents" in results[0]["content"][0]["content"]

    def test_renderer_gets_what_the_survey_plate_shows(self, agent, monkeypatch, workspace):
        """The index line needs the tool's input and time; the footer needs real usage."""
        target = workspace / "x.txt"
        target.write_text("contents")
        replies = iter([
            response([block(type="tool_use", id="t1", name="read_file",
                            input={"path": str(target)})], "tool_use"),
            response([block(type="text", text="done")], "end_turn"),
        ])
        monkeypatch.setattr(agent, "_request", lambda: next(replies))
        agent.run_turn("read x.txt")

        assert agent.renderer.waits == 2  # once before each model request
        tool_input, elapsed = agent.renderer.tool_details[0]
        assert tool_input == {"path": str(target)} and elapsed >= 0
        assert agent.renderer.usage.input_tokens == 10

    def test_failing_tool_is_marked_is_error(self, agent, monkeypatch):
        calls = []

        def fake():
            calls.append(1)
            if len(calls) == 1:
                return response(
                    [block(type="tool_use", id="t1", name="read_file",
                           input={"path": "/etc/passwd"})],
                    "tool_use",
                )
            return response([block(type="text", text="blocked")], "end_turn")

        monkeypatch.setattr(agent, "_request", fake)
        agent.run_turn("read /etc/passwd")
        results = [m for m in agent.session.messages if m["role"] == "user"
                   and isinstance(m["content"], list)]
        assert results[0]["content"][0]["is_error"] is True

    def test_server_tool_blocks_get_no_tool_result(self, agent, monkeypatch):
        """web_search resolves server-side; sending a tool_result for it is a 400."""
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response(
                [
                    block(type="server_tool_use", id="s1", name="web_search", input={"query": "x"}),
                    block(type="web_search_tool_result", tool_use_id="s1", content=[]),
                    block(type="text", text="found it"),
                ],
                "end_turn",
            ),
        )
        agent.run_turn("search the web")
        tool_result_msgs = [
            m for m in agent.session.messages
            if m["role"] == "user" and isinstance(m["content"], list)
        ]
        assert tool_result_msgs == []

    def test_interrupted_tool_leaves_no_unanswered_tool_use(self, agent, monkeypatch):
        """Ctrl-C mid-tool must not leave a tool_use the API will reject (issue #2)."""
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response(
                [
                    block(type="tool_use", id="t1", name="read_file", input={}),
                    block(type="tool_use", id="t2", name="run_command", input={}),
                ],
                "tool_use",
            ),
        )

        def fake_dispatch(name, tool_input, ctx):
            if name == "run_command":
                raise KeyboardInterrupt
            return "first result", True

        monkeypatch.setattr("src.agent.loop.dispatch", fake_dispatch)
        saves = []
        # Record what is unanswered at the moment of saving, so a save that
        # happens before the repair fails the test.
        monkeypatch.setattr(
            agent.session, "save",
            lambda: saves.append(unanswered_tool_uses(agent.session.messages)),
        )

        with pytest.raises(KeyboardInterrupt):
            agent.run_turn("read then run")

        last = agent.session.messages[-1]
        assert last["role"] == "user"
        by_id = {r["tool_use_id"]: r for r in last["content"]}
        assert set(by_id) == {"t1", "t2"}
        assert by_id["t1"]["content"] == "first result"
        assert not by_id["t1"].get("is_error")
        assert by_id["t2"]["is_error"] is True
        assert saves == [[]], "the repaired session must be saved so --resume sees it"

    def test_turn_after_interrupt_has_valid_history(self, agent, monkeypatch):
        calls = []

        def fake():
            calls.append(1)
            if len(calls) == 1:
                return response(
                    [block(type="tool_use", id="t1", name="run_command", input={})],
                    "tool_use",
                )
            return response([block(type="text", text="ok")], "end_turn")

        def interrupt(name, tool_input, ctx):
            raise KeyboardInterrupt

        monkeypatch.setattr(agent, "_request", fake)
        monkeypatch.setattr("src.agent.loop.dispatch", interrupt)
        with pytest.raises(KeyboardInterrupt):
            agent.run_turn("run it")

        assert agent.run_turn("never mind") == "ok"
        assert unanswered_tool_uses(agent.session.messages) == []

    def test_crash_outside_the_tool_also_keeps_history_valid(self, agent, monkeypatch):
        """The repair covers any exception mid-round, not only Ctrl-C in dispatch."""
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response(
                [block(type="tool_use", id="t1", name="read_file", input={})], "tool_use"
            ),
        )
        monkeypatch.setattr("src.agent.loop.dispatch", lambda *a: ("fine", True))

        def broken_render(name, result, ok, **_):
            raise RuntimeError("terminal went away")

        monkeypatch.setattr(agent.renderer, "on_tool_result", broken_render)
        with pytest.raises(RuntimeError):
            agent.run_turn("read it")
        assert unanswered_tool_uses(agent.session.messages) == []
        # The tool finished, so the model gets its real output, not "interrupted".
        result = agent.session.messages[-1]["content"][0]
        assert result["content"] == "fine"
        assert not result.get("is_error")

    def test_tools_after_the_interrupted_one_are_reported_as_not_run(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response(
                [
                    block(type="tool_use", id="t1", name="read_file", input={}),
                    block(type="tool_use", id="t2", name="run_command", input={}),
                    block(type="tool_use", id="t3", name="write_file", input={}),
                ],
                "tool_use",
            ),
        )

        def fake_dispatch(name, tool_input, ctx):
            if name == "run_command":
                raise KeyboardInterrupt
            return "done", True

        monkeypatch.setattr("src.agent.loop.dispatch", fake_dispatch)
        with pytest.raises(KeyboardInterrupt):
            agent.run_turn("three tools")

        by_id = {r["tool_use_id"]: r for r in agent.session.messages[-1]["content"]}
        assert "partly run" in by_id["t2"]["content"]
        assert by_id["t3"]["content"].startswith("Not run")
        assert by_id["t3"]["is_error"] is True

    def test_failed_save_does_not_hide_the_interrupt(self, agent, monkeypatch):
        monkeypatch.setattr(
            agent,
            "_request",
            lambda: response(
                [block(type="tool_use", id="t1", name="run_command", input={})], "tool_use"
            ),
        )

        def interrupt(name, tool_input, ctx):
            raise KeyboardInterrupt

        def disk_full():
            raise OSError("No space left on device")

        monkeypatch.setattr("src.agent.loop.dispatch", interrupt)
        monkeypatch.setattr(agent.session, "save", disk_full)
        with pytest.raises(KeyboardInterrupt):
            agent.run_turn("run it")
        assert unanswered_tool_uses(agent.session.messages) == []

    def test_tool_call_cut_off_by_max_tokens_is_answered_next_turn(self, agent, monkeypatch):
        calls = []

        def fake():
            calls.append(1)
            if len(calls) == 1:
                return response(
                    [block(type="tool_use", id="t1", name="write_file", input={})],
                    "max_tokens",
                )
            return response([block(type="text", text="ok")], "end_turn")

        monkeypatch.setattr(agent, "_request", fake)
        agent.run_turn("write a huge file")
        sent = []
        monkeypatch.setattr(
            agent, "_request",
            lambda: sent.append(unanswered_tool_uses(agent.session.messages))
            or response([block(type="text", text="ok")], "end_turn"),
        )
        agent.run_turn("try again")
        assert sent == [[]], "the next request must not carry an unanswered tool_use"

    def test_memory_note_from_an_unanswered_turn_is_dropped(self, agent, monkeypatch):
        """A system note must be last or followed by an assistant turn."""
        agent.session.add_user("first question")
        agent.session.add_system("recalled memory")  # Ctrl-C hit while streaming
        monkeypatch.setattr(
            agent, "_request", lambda: response([block(type="text", text="ok")], "end_turn")
        )
        agent.run_turn("second question")
        roles = [m["role"] for m in agent.session.messages]
        assert ("system", "user") not in zip(roles, roles[1:])


def _field(item, name):
    return item.get(name) if isinstance(item, dict) else getattr(item, name, None)


def unanswered_tool_uses(messages):
    """tool_use ids with no tool_result in the very next message, as the API requires."""
    missing = []
    for i, m in enumerate(messages):
        if m["role"] != "assistant" or not isinstance(m["content"], list):
            continue
        ids = {_field(b, "id") for b in m["content"] if _field(b, "type") == "tool_use"}
        nxt = messages[i + 1]["content"] if i + 1 < len(messages) else []
        answered = {_field(r, "tool_use_id") for r in nxt} if isinstance(nxt, list) else set()
        missing += sorted(ids - answered)
    return missing


class TestSession:
    def test_roundtrip_through_disk(self, tmp_path, monkeypatch):
        from src.models import config as config_mod

        monkeypatch.setattr(config_mod, "SESSION_DIR", tmp_path)
        monkeypatch.setattr("src.agent.session.SESSION_DIR", tmp_path)
        s = Session()
        s.add_user("hello")
        s.save()
        again = Session.load(s.id)
        assert again.messages[0]["content"] == "hello"
        assert again.title == "hello"

    def test_saved_file_is_private_to_the_user(self, tmp_path, monkeypatch):
        import stat

        monkeypatch.setattr("src.agent.session.SESSION_DIR", tmp_path)
        s = Session()
        s.add_user("hello")
        s.save()
        assert stat.S_IMODE(s.path.stat().st_mode) == 0o600

    def test_secrets_in_tool_output_are_redacted_on_disk_only(self, tmp_path, monkeypatch):
        monkeypatch.setattr("src.agent.session.SESSION_DIR", tmp_path)
        key = "sk-ant-api03-FAKEFAKEFAKEFAKEFAKE"
        s = Session()
        s.add_user("read .env")
        s.add_tool_results([{"type": "tool_result", "tool_use_id": "t1",
                             "content": f"ANTHROPIC_API_KEY={key}"}])
        s.save()
        assert key not in s.path.read_text()
        # The live conversation is untouched; only the copy on disk is masked.
        assert key in s.messages[-1]["content"][0]["content"]

    def test_drop_system_messages_leaves_the_rest(self):
        s = Session()
        s.add_user("hi")
        s.add_system("context")
        s.add_user("again")
        s.drop_system_messages()
        assert [m["role"] for m in s.messages] == ["user", "user"]
