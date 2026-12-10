"""The survey-plate renderer: literal text, Markdown answers, index lines, footer."""

import io
import re
from types import SimpleNamespace

import pytest
from rich.console import Console

import src.utils.render as render
from src.utils.render import ConsoleRenderer, console

USAGE = SimpleNamespace(input_tokens=1000, output_tokens=50,
                        cache_read_input_tokens=3000, cache_creation_input_tokens=0)


@pytest.fixture
def tty(monkeypatch):
    """A colour terminal 80 columns wide that writes into a buffer."""
    con = Console(file=io.StringIO(), force_terminal=True, width=80,
                  color_system="truecolor", theme=render.THEME)
    monkeypatch.setattr(render, "console", con)
    return con


def plain(con) -> str:
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", con.file.getvalue())


def test_tool_result_with_brackets_prints_literally():
    with console.capture() as cap:
        ConsoleRenderer().on_tool_result("run_command", "$ grep -rn '[/]' src  (ok)", True)
    assert "[/]" in cap.get()


def test_notice_with_brackets_prints_literally():
    with console.capture() as cap:
        ConsoleRenderer().on_notice("model said [bold]hi[/]")
    assert "[bold]hi[/]" in cap.get()


def test_answer_is_rendered_as_markdown_in_a_terminal(tty):
    r = ConsoleRenderer()
    # Check the settled answer only: no throttled live frames (those get erased
    # on screen, but stay in this raw buffer).
    r._drawn = float("inf")
    for chunk in ["Use **bold", "** and `co", "de` here.\n\n", "A literal [bold] tag."]:
        r.on_text_delta(chunk)
    r.on_turn_end(0.01, USAGE)
    out = plain(tty)
    assert "bold" in out and "**" not in out and "`" not in out
    assert "[bold]" in out


class _KeepNothingLive:
    """Stands in for rich's Live: only what is printed for good stays."""
    def __init__(self, *a, **k): pass
    def start(self): pass
    def stop(self): pass
    def update(self, *a, **k): pass


STREAM_DOC = (
    "Results:\n\n| step | status |\n|---|---|\n"
    + "".join(f"| step {i} | ok |\n" for i in range(14))
    + "| a much wider final step name | done |\n\n"
    "## Fix\n\n```python\ndef f():\n\n    return 1\n```\n\n"
    "1. first\n\n   still the first item\n2. second\n\nEnd."
)


def _settled_output(tty, monkeypatch, step):
    monkeypatch.setattr(render, "Live", _KeepNothingLive)
    clock = iter(range(10**9))
    monkeypatch.setattr(render.time, "monotonic", lambda: next(clock))  # redraw every delta
    r = ConsoleRenderer()
    for i in range(0, len(STREAM_DOC), step):
        r.on_text_delta(STREAM_DOC[i:i + step])
    r.on_turn_end(0.0, None)
    out = plain(tty)
    tty.file.seek(0)
    tty.file.truncate()
    return out


def test_streamed_answer_settles_exactly_like_a_one_shot_render(tty, monkeypatch):
    """Lines printed for good must never be a draft: a table that widens later
    or a paragraph that re-wraps would otherwise stay broken in scrollback."""
    whole = _settled_output(tty, monkeypatch, len(STREAM_DOC))
    assert _settled_output(tty, monkeypatch, 5) == whole
    assert "a much wider final step name" in whole and "still the first item" in whole


def test_answer_is_written_raw_when_piped(capsys):
    r = ConsoleRenderer()
    r.on_text_delta("Use **bold** here.")
    r.on_turn_end(0.0, None)
    assert "**bold**" in capsys.readouterr().out


def test_tool_line_fits_the_terminal_width(tty):
    ConsoleRenderer().on_tool_result("run_command", "x" * 300, True,
                                     tool_input={"command": "y" * 300}, elapsed=1.2)
    out = plain(tty)
    assert all(len(line.rstrip()) <= 78 for line in out.splitlines())
    assert "shell" in out and "1.2s" in out


def test_every_rule_stops_at_the_title_rule(tty, monkeypatch):
    """Right edges line up with the brass rule, two columns in from the edge."""
    monkeypatch.setattr(tty, "input", lambda prompt="": "n")
    r = ConsoleRenderer()
    r._drawn = float("inf")
    r.on_tool_result("read_file", "48 lines", True, tool_input={"path": "a.toml"}, elapsed=0.1)
    r.approve("make", "not on the allowlist")
    r.on_text_delta("## Fix\n\nok")
    r.on_turn_end(0.0, USAGE)
    assert max(len(line.rstrip()) for line in plain(tty).splitlines()) <= 78


ESCAPES = "\x1b]52;c;ZXZpbA==\x07\x1b[6n\x9b31m\u202e"  # clipboard write, input injection, CSI, bidi


def _obeyed(con) -> bool:
    """True if any hostile sequence reached the terminal as live bytes."""
    raw = con.file.getvalue()
    # Not \x1b[2K: rich emits that itself when it redraws the live answer.
    return any(s in raw for s in ("\x1b]52", "\x1b[6n", "\x9b", "\u202e"))


def test_answer_cannot_drive_the_terminal(tty):
    r = ConsoleRenderer()
    r.on_text_delta("copied " + ESCAPES)
    r.on_turn_end(0.0, USAGE)
    assert not _obeyed(tty) and "\\x1b]52" in plain(tty)


def test_tool_output_cannot_drive_the_terminal(tty):
    ConsoleRenderer().on_tool_result("web_fetch", "page " + ESCAPES, True,
                                     tool_input={"url": "https://x.test/" + ESCAPES})
    assert not _obeyed(tty)


def test_approval_shows_hidden_characters_instead_of_obeying_them(tty, monkeypatch):
    monkeypatch.setattr(tty, "input", lambda prompt="": "n")
    ConsoleRenderer().approve("npm publish\x1b[2K\x1b[1G npm test", "not allowlisted")
    assert not _obeyed(tty) and "npm publish\\x1b[2K" in plain(tty)


def test_failed_tool_is_marked(tty):
    ConsoleRenderer().on_tool_result("run_command", "boom", False, tool_input={"command": "make"})
    assert "✕" in plain(tty)


def test_index_line_does_not_repeat_the_subject(tty):
    ConsoleRenderer().on_tool_result("read_file", "/Users/x/strata/Cargo.toml (lines 1-48 of 48)", True,
                                     tool_input={"path": "Cargo.toml"})
    out = plain(tty)
    assert "lines 1-48 of 48" in out and "/Users/x" not in out


def test_index_line_shows_the_first_hit_not_just_a_header(tty):
    ConsoleRenderer().on_tool_result("search_text", "1 matches:\nsrc/sstable.rs:212: use bloom;", True,
                                     tool_input={"pattern": "bloom"})
    assert "src/sstable.rs:212" in plain(tty)


def test_survey_verb_holds_then_rotates():
    assert render.survey_verb(0.0) == render.survey_verb(2.9)  # steady between redraws
    assert render.survey_verb(0.0) != render.survey_verb(3.0)  # then moves on
    assert render.survey_verb(0.0) == render.survey_verb(3.0 * len(render.SURVEY_VERBS))


def test_scale_bar_shows_any_use_at_all():
    assert "▄" in render.scale_bar(18_400, 1_000_000, width=20).plain


def test_scale_bar_inks_the_share_of_context_used():
    bar = render.scale_bar(500_000, 1_000_000, width=20)
    assert sum(ch in "▀▄" for ch in bar.plain) == 10


def test_footer_names_the_figure_and_cache_share(tty):
    r = ConsoleRenderer()
    r.figure = 3
    r.on_turn_end(0.0213, USAGE)
    out = plain(tty)
    assert "FIG. 3" in out and "75% from cache" in out  # 3000 of 4000 prompt tokens


def test_approval_is_a_halt_mark(tty, monkeypatch):
    monkeypatch.setattr(tty, "input", lambda prompt="": "y")
    assert ConsoleRenderer().approve("cargo build | tail", "contains shell operators") is True
    out = plain(tty)
    assert "H A L T" in out and "cargo build | tail" in out
