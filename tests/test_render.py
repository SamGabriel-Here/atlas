"""Tool output and errors are printed literally, never parsed as rich markup."""

from src.utils.render import ConsoleRenderer, console


def test_tool_result_with_brackets_prints_literally():
    with console.capture() as cap:
        ConsoleRenderer().on_tool_result("run_command", "$ grep -rn '[/]' src  (ok)", True)
    assert "[/]" in cap.get()


def test_notice_with_brackets_prints_literally():
    with console.capture() as cap:
        ConsoleRenderer().on_notice("model said [bold]hi[/]")
    assert "[bold]hi[/]" in cap.get()
