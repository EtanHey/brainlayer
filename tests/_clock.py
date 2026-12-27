"""Override clock functions on a consumer without changing other threads' stdlib time."""

from types import SimpleNamespace


def patch_clock(monkeypatch, module, **overrides):
    for name in overrides:
        getattr(module.time, name)  # Reject typos just like monkeypatch.setattr.
    # Copy the current binding so successive overrides also preserve fixture clocks.
    monkeypatch.setattr(module, "time", SimpleNamespace(**(vars(module.time) | overrides)))
