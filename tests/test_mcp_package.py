"""``brainlayer.mcp`` loads its tools on first use, and nobody who uses the package can tell."""

from __future__ import annotations

import importlib
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

import brainlayer.mcp
from brainlayer.mcp import _shared, tools

SRC = Path(__file__).resolve().parents[1] / "src"


def _python(code: str) -> str:
    done = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def test_the_search_code_does_not_load_the_mcp_sdk():
    loaded = "print([m for m in ('mcp', 'mcp.types', 'mcp_types', 'brainlayer.mcp.tools') if m in sys.modules])"
    assert _python(f"import sys, brainlayer.mcp._shared, brainlayer.mcp.search_handler; {loaded}") == "[]"
    assert _python(f"import sys; from brainlayer.mcp import _shared; {loaded}") == "[]"


def test_names_come_from_tools_on_first_use():
    assert _python("from brainlayer.mcp import call_tool, list_tools; print(call_tool.__module__)") == (
        "brainlayer.mcp.tools"
    )
    assert _python("import brainlayer.mcp as m; print(m.search_handler.__name__)") == "brainlayer.mcp.search_handler"
    assert brainlayer.mcp.call_tool is tools.call_tool
    assert "call_tool" in dir(brainlayer.mcp)


def test_an_unknown_name_is_still_an_attribute_error():
    with pytest.raises(AttributeError, match="'brainlayer.mcp' has no attribute 'nothing'"):
        brainlayer.mcp.nothing
    with pytest.raises(ImportError):
        from brainlayer.mcp import nothing  # noqa: F401


def test_a_replaced_handler_is_the_one_that_runs_and_comes_back(monkeypatch):
    original = tools._brain_recall

    with patch("brainlayer.mcp._brain_recall") as replacement:
        assert tools._brain_recall is replacement
    assert tools._brain_recall is original and "_brain_recall" not in vars(brainlayer.mcp)

    with monkeypatch.context() as context:
        context.setattr(brainlayer.mcp, "_brain_recall", None)
        context.setattr(brainlayer.mcp, "_brain_recall", max)  # a second replacement of one name
        assert tools._brain_recall is brainlayer.mcp._brain_recall is max
    assert tools._brain_recall is original and "_brain_recall" not in vars(brainlayer.mcp)


def test_a_replaced_module_of_tools_comes_back():
    original = tools.asyncio
    with patch("brainlayer.mcp.asyncio") as replacement:
        assert tools.asyncio is replacement
    assert tools.asyncio is original


def test_a_reload_inside_a_replacement_keeps_the_original():
    original = tools._brain_recall
    with patch("brainlayer.mcp._brain_recall"):
        importlib.reload(sys.modules["brainlayer.mcp"])
        assert tools._brain_recall is not original
    assert tools._brain_recall is original


def test_plain_answers_stay_inside_their_block():
    from mcp.types import CallToolResult, TextContent

    with _shared.plain_results():
        plain, error = _shared._text_content("found"), _shared._error_result("broken")
    assert plain == _shared.PlainText("found")
    assert error == _shared.PlainResult([_shared.PlainText("broken")], is_error=True)

    assert _shared._text_content("found") == TextContent(type="text", text="found")
    result = _shared._error_result("broken")
    assert isinstance(result, CallToolResult) and result.is_error and result.content[0].text == "broken"


def test_a_failed_block_still_ends_the_plain_answers():
    with pytest.raises(ValueError), _shared.plain_results():
        raise ValueError
    assert type(_shared._text_content("found")).__name__ == "TextContent"
