"""BrainLayer MCP library: the tool handlers and palette live in ``tools``, loaded on first use.

The search helper needs two modules of this package, ``_shared`` and ``search_handler``. ``tools``
imports the MCP SDK for its types, 0.35 s that the helper would pay before its first answer, so
importing the package alone does not load it. ``from brainlayer.mcp import call_tool`` and
``brainlayer.mcp.call_tool`` work as before.
"""

import importlib
import importlib.util
import sys
from types import ModuleType
from typing import Any


def _tools() -> ModuleType:
    # Spelled out: scripts/ci/crash_sweep_gate.py follows imports by reading the source.
    return importlib.import_module("brainlayer.mcp.tools")


_originals: dict[str, Any] = globals().get("_originals", {})  # a reload keeps what is replaced


class _Package(ModuleType):
    """This package, with the names of ``tools`` readable and replaceable here.

    ``tools`` looks its handlers up in its own namespace, so a handler replaced here is replaced
    there too, and deleting the replacement brings the original back. Without that a test's
    ``patch("brainlayer.mcp._brain_recall")`` would silently never be called.
    """

    def __getattr__(self, name: str) -> Any:
        if not name.startswith("__"):
            if importlib.util.find_spec(f"{__name__}.{name}") is not None:
                return importlib.import_module(f"{__name__}.{name}")
            tools = _tools()
            if hasattr(tools, name):
                return getattr(tools, name)
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        super().__setattr__(name, value)
        if name.startswith("__") or (isinstance(value, ModuleType) and value.__name__ == f"{__name__}.{name}"):
            return  # the import system, not a replacement
        tools = _tools()
        if name in vars(tools):
            _originals.setdefault(name, vars(tools)[name])
            setattr(tools, name, value)

    def __delattr__(self, name: str) -> None:
        super().__delattr__(name)
        if name in _originals:
            setattr(_tools(), name, _originals.pop(name))

    def __dir__(self) -> list[str]:
        return sorted({*super().__dir__(), *dir(_tools())})


sys.modules[__name__].__class__ = _Package
