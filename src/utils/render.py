"""Terminal rendering: the survey plate.

Atlas lays a session out like a plate in a printed atlas rather than the usual
boxed CLI. Tracked capitals and hairlines give the structure, leader dots tie
each tool to its measured result, and a scale bar shows the context window.
Italic is Atlas's own voice; capitals and right-aligned numbers are measures.

Model and tool text never goes through rich's markup parser, so a stray bracket
in the output cannot be read as a style tag.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

from rich.console import Console, Group
from rich.live import Live
from rich.markdown import CodeBlock, Heading, Markdown
from rich.padding import Padding
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.theme import Theme

from src.models.config import CONFIG
from src.utils.guardrails import visible

# The palette, in one place. Brass is Atlas, sepia labels, hairlines structure,
# vermilion is the only alarm colour.
BRASS = "#D9A441"
SEPIA = "#8C7A55"
HAIR = "#4A4234"
VERM = "#D2553A"
CODE_THEME = "gruvbox-dark"

THEME = Theme({
    "markdown.h1": f"bold {BRASS}", "markdown.h2": f"bold {BRASS}",
    "markdown.h3": f"bold {BRASS}", "markdown.h4": f"bold {BRASS}",
    "markdown.code": BRASS, "markdown.item.number": SEPIA, "markdown.item.bullet": SEPIA,
    "markdown.link": f"underline {BRASS}", "markdown.link_url": SEPIA,
    "markdown.block_quote": f"italic {SEPIA}", "markdown.hr": HAIR,
})

console = Console(theme=THEME, highlight=False)

TOOL_ICON = {
    "read_file": "read",
    "write_file": "write",
    "edit_file": "edit",
    "list_dir": "ls",
    "find_files": "find",
    "search_text": "grep",
    "run_command": "shell",
    "remember": "note",
    "recall": "recall",
    "forget": "forget",
    "workspace_info": "info",
    "web_search": "search",
    "web_fetch": "fetch",
}
# The input field that best names what a tool call is about.
SUBJECT_KEYS = ("command", "path", "pattern", "query", "url", "text", "memory_id")

NEEDLE = "↑↗→↘↓↙←↖"
MARGIN = "  ▏ "
# While an answer streams, finished Markdown blocks are printed for good and only
# the block still being written is redrawn, as a window of its last LIVE_TAIL lines.
LIVE_TAIL = 8


SURVEY_VERBS = ("sighting", "triangulating", "levelling", "taking bearings",
                "plotting", "chaining")


def survey_verb(seconds: float) -> str:
    """The word beside the compass needle: holds for 3 s, then moves on."""
    return SURVEY_VERBS[int(seconds // 3) % len(SURVEY_VERBS)]


def caps(word: str) -> str:
    """Tracked capitals, the plate's label voice: 'fix' -> 'F I X'."""
    return " ".join(word.upper())


def _short(n: float) -> str:
    """18_400 -> '18.4k', 1_000_000 -> '1M'."""
    for size, unit in ((1_000_000, "M"), (1_000, "k")):
        if n >= size:
            return f"{n / size:.3g}{unit}"
    return str(int(n))


def _clip(text: str, width: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= width else text[: max(0, width - 1)] + "…"


def scale_bar(used: int, total: int, width: int = 30) -> Text:
    """A map scale bar whose inked segments are the share of context used."""
    inked = min(width, max(1 if used else 0, round(width * used / total))) if total else 0
    bar = Text("0 ", style=SEPIA)
    for i in range(width):
        if i < inked:
            bar.append("▀" if i % 2 else "▄", BRASS)
        else:
            bar.append("─", HAIR)
    bar.append(f" {_short(total)}", SEPIA)
    return bar


def title_plate(plate: int, cwd: str, memories: int | None) -> Group:
    """The session's title block: wordmark, plate number, rule, legend."""
    title = Text.assemble((f"  {caps('atlas')}", f"bold {BRASS}"),
                          ("   a survey instrument for your machine", f"italic {SEPIA}"))
    number = Text(f"PLATE Nº {plate:03d}", style=SEPIA)
    gap = console.width - 2 - title.cell_len - number.cell_len
    head = Text.assemble(title, " " * gap, number) if gap >= 2 else title

    home = str(Path.home())
    here = "~" + cwd[len(home):] if cwd.startswith(home) else cwd
    legend = Table.grid(padding=(0, 3))
    for _ in range(4):
        legend.add_column()
    legend.add_row(Text("SURVEY", SEPIA), here,
                   Text("INSTRUMENT", SEPIA), f"{CONFIG.model} · {CONFIG.effort}")
    legend.add_row(Text("ON FILE", SEPIA),
                   "memory off" if memories is None else f"{memories} memories",
                   Text("LEGEND", SEPIA), "/help  ctrl-c")
    legend.add_row(Text("CONTEXT", SEPIA), scale_bar(0, CONFIG.context_window), "", "")
    return Group(head, Text("  " + "━" * (console.width - 4), style=BRASS),
                 Padding(legend, (0, 0, 0, 2)), Text(""))


class _PlateHeading(Heading):
    """'## Fix' -> 'F I X ──────': tracked capitals and a hairline."""

    def __rich_console__(self, console, options):
        words = self.text.plain.strip()
        label = caps(words) if len(words) * 2 < options.max_width - 8 else words.upper()
        rule = "─" * max(4, options.max_width - len(label) - 4)
        yield Text.assemble((label + "  ", f"bold {BRASS}"), (rule, HAIR))


class _PlateCode(CodeBlock):
    """A fenced block: a tracked language label and the code set in, no frame."""

    def __rich_console__(self, console, options):
        if self.lexer_name not in ("", "text", "default"):
            yield Text(caps(self.lexer_name), style=SEPIA)
        code = Syntax(str(self.text).rstrip(), self.lexer_name, theme=self.theme,
                      background_color="default", word_wrap=True)
        yield Padding(code, (0, 0, 0, 2))


class PlateMarkdown(Markdown):
    elements = {**Markdown.elements, "fence": _PlateCode, "code_block": _PlateCode,
                "heading_open": _PlateHeading}


class _Needle:
    """The working line: a compass needle swinging beside a survey verb."""

    def __init__(self) -> None:
        self.start = time.monotonic()

    def __rich__(self) -> Text:
        t = time.monotonic() - self.start
        return Text.assemble(
            (f"    {NEEDLE[int(t * 8) % len(NEEDLE)]} ", BRASS),
            (survey_verb(t), f"italic {BRASS}"),
            (f"  {t:.1f}s", SEPIA),
            ("    ctrl-c to stop", HAIR),
        )


def _summary(result: str, subject: str) -> str:
    """The one line of a tool's output worth putting on its index entry."""
    lines = [line for line in (result or "").strip().splitlines() if line.strip()]
    if not lines:
        return ""
    first = lines[0]
    # "3 matches:" is only a header; show the first hit with it.
    if first.endswith(":") and len(lines) > 1:
        first = f"{first[:-1]} · {lines[1].strip()}"
    # "/abs/path/Cargo.toml (lines 1-48)" repeats the subject; keep the rest.
    head, _, rest = first.partition(" ")
    if subject and rest and head.endswith(Path(subject).name):
        first = rest.strip("() ")
    return first


def _settled_end(md: str, start: int) -> int:
    """How far past `start` the Markdown can no longer change as more streams in.

    That is up to a blank line outside a code fence, once the next line has begun
    unindented. An indented line may still belong to the block above (a list item's
    second paragraph), so it does not settle anything.
    """
    # ponytail: link reference definitions ("[1]: url") arriving after the text
    # that uses them are missed by blocks already printed. LLM answers rarely use them.
    cut, pos, fence, blank_end = start, start, False, None
    for line in md[start:].splitlines(keepends=True):
        if blank_end is not None and line.strip():
            if not line[0].isspace():
                cut = blank_end
            blank_end = None
        if not line.endswith("\n"):
            break  # still being written
        pos += len(line)
        if line.lstrip().startswith(("```", "~~~")):
            fence = not fence
        elif not fence and not line.strip():
            blank_end = pos
    return cut


def leader(left: Text, right: Text, indent: int = 4) -> Text:
    """An atlas index entry: 'read  Cargo.toml ········ 48 lines'."""
    fill = console.width - indent - left.cell_len - right.cell_len - 4
    return Text.assemble(" " * indent, left, " ", ("·" * max(2, fill), HAIR), " ", right)


class ConsoleRenderer:
    """Streams a turn to the terminal as a survey plate."""

    def __init__(self, show_thinking: bool = False) -> None:
        self.show_thinking = show_thinking
        self.figure = 1  # set by the REPL before each turn
        self._mode: str | None = None  # "thinking" | "text" | None
        self._working: Live | None = None
        self._live: Live | None = None
        self._md = ""
        self._cut = 0  # self._md[:self._cut] is printed for good
        self._drawn = 0.0

    # -- the working needle -------------------------------------------------

    def _start_working(self) -> None:
        if self._working is None and console.is_terminal:
            self._working = Live(_Needle(), console=console, transient=True,
                                 refresh_per_second=8)
            self._working.start()

    def _stop_working(self) -> None:
        if self._working is not None:
            self._working.stop()
            self._working = None

    # -- the answer, streamed as Markdown inside the margin rule ------------

    def _render(self, md: str) -> list[Text]:
        """Markdown as lines inside the margin rule, spaced from blocks already
        printed the way rich spaces blocks within one document."""
        if not md.strip():
            return []
        options = console.options.update_width(max(20, console.width - len(MARGIN)))
        rendered = console.render_lines(PlateMarkdown(md, code_theme=CODE_THEME),
                                        options, pad=False)
        # Lists and tables already open with a blank line; everything else needs one.
        opens_blank = not "".join(seg.text for seg in rendered[0]).strip()
        lines = [Text(MARGIN, HAIR)] if self._cut and not opens_blank else []
        for segments in rendered:
            line = Text()
            line.append(MARGIN, HAIR)
            for seg in segments:
                line.append(seg.text, seg.style)
            lines.append(line)
        return lines

    def _draw(self, final: bool = False) -> None:
        cut = len(self._md) if final else _settled_end(self._md, self._cut)
        if cut > self._cut:
            for line in self._render(self._md[self._cut:cut]):
                console.print(line)  # finished blocks, for good
            self._cut = cut
        tail = [] if final else self._render(self._md[self._cut:])
        self._live.update(Group(*tail[-LIVE_TAIL:]), refresh=True)

    def _end_answer(self) -> None:
        if self._live is not None:
            self._draw(final=True)
            self._live.stop()
            self._live = None
        else:
            sys.stdout.write("\n")
            sys.stdout.flush()

    def _settle(self) -> None:
        """Stop whatever is animating and close any open block."""
        self._stop_working()
        if self._mode == "text":
            self._end_answer()
        elif self._mode == "thinking":
            console.print()
        self._mode = None

    def close(self) -> None:
        """Leave the terminal clean, e.g. after Ctrl-C mid-turn."""
        self._settle()

    # -- loop callbacks ------------------------------------------------------

    def on_waiting(self) -> None:
        self._settle()
        self._start_working()

    def on_block_start(self, kind: str, name: str | None) -> None:
        if kind == "server_tool_use" and name:
            self._settle()
            label = TOOL_ICON.get(name, name)
            console.print(leader(Text(f"{label:<8}", SEPIA), Text("on Anthropic's servers", SEPIA)))
            self._start_working()
        elif kind == "tool_use":
            self._settle()
            self._start_working()

    def on_thinking_delta(self, text: str) -> None:
        if not self.show_thinking:
            return
        if self._mode != "thinking":
            self._settle()
            self._mode = "thinking"
            console.print(Text("    thinking", style=f"italic {SEPIA}"))
        console.print(Text(visible(text), style=f"italic {HAIR}"), end="", soft_wrap=True)

    def on_text_delta(self, text: str) -> None:
        text = visible(text)  # also when piped: `atlas -p ... | cat` reaches a terminal
        if self._mode != "text":
            self._settle()
            self._mode = "text"
            self._md = ""
            if console.is_terminal:
                console.print()
                self._cut = 0
                self._live = Live(console=console, auto_refresh=False, transient=True)
                self._live.start()
        self._md += text
        if self._live is None:  # piped: the raw Markdown is the useful form
            sys.stdout.write(text)
            sys.stdout.flush()
            return
        now = time.monotonic()
        if now - self._drawn > 0.08:
            self._draw()
            self._drawn = now

    def on_tool_result(self, name: str, result: str, ok: bool,
                       tool_input: dict | None = None, elapsed: float = 0.0) -> None:
        self._settle()
        label = TOOL_ICON.get(name, name)
        subject = next((str(tool_input[k]) for k in SUBJECT_KEYS
                        if tool_input and tool_input.get(k)), "")
        summary = visible(_summary(result, subject))
        subject = visible(subject)
        took = f"   {elapsed:.1f}s" if elapsed >= 0.05 else ""
        mark = "" if ok else "✕ "
        # indent, label column, the space-dots-space join, right margin, mark
        room = max(8, console.width - 4 - 8 - 4 - 2 - len(mark) - len(took))
        subject = _clip(subject, room * 2 // 5)
        summary = _clip(summary, room - len(subject))
        colour = SEPIA if ok else VERM
        left = Text.assemble((f"{label:<8}", colour), (subject, "default"))
        right = Text.assemble((mark, VERM), (summary, "default" if ok else VERM), (took, HAIR))
        console.print(leader(left, right))

    def on_notice(self, message: str) -> None:
        self._settle()
        console.print(Text.assemble(("    NOTE  ", SEPIA), (visible(message), "default")))

    def on_turn_end(self, cost: float, usage: Any) -> None:
        self._settle()
        if not console.is_terminal:
            return
        fig = Text(f"  FIG. {self.figure}  ", style=SEPIA)
        if usage is None:
            console.print(Text.assemble(fig, (f"${cost:.4f} this session", SEPIA)))
            return
        read = getattr(usage, "cache_read_input_tokens", 0) or 0
        prompt = read + (getattr(usage, "input_tokens", 0) or 0) \
            + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
        measures = Text.assemble(
            fig, (f"${cost:.4f}", "default"), (" · ", HAIR),
            (f"{_short(prompt)} in context", "default"), (" · ", HAIR),
            (f"{read / prompt if prompt else 0:.0%} from cache", "default"),
        )
        bar = scale_bar(prompt, CONFIG.context_window, 20)
        gap = console.width - measures.cell_len - bar.cell_len - 2
        console.print()
        if gap >= 2:
            console.print(Text.assemble(measures, " " * gap, bar))
        else:
            console.print(measures)

    def approve(self, command: str, reason: str) -> bool:
        """Ask the user before an unrecognized shell command or a memory save."""
        self._settle()
        console.print()
        console.print(Text.assemble(
            ("    ⚑ ", f"bold {VERM}"), (caps("halt"), f"bold {VERM}"),
            ("  needs your mark  ", f"italic {VERM}"),
            ("─" * max(4, console.width - 34), VERM),
        ))
        console.print(Text.assemble(("      ", ""), (visible(command), "bold")))
        console.print(Text(f"      {visible(reason)}", style=f"italic {SEPIA}"))
        try:
            answer = console.input(Text.assemble(("      mark it?  ", VERM), ("y / N  ", SEPIA)))
        except (EOFError, KeyboardInterrupt):
            console.print()
            return False
        console.print()
        return answer.strip().lower() in {"y", "yes"}
