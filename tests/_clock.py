"""Override clock functions on a consumer without changing other threads' stdlib time."""

from types import SimpleNamespace


def patch_clock(monkeypatch, module, **overrides):
    for name in overrides:
        getattr(module.time, name)  # Reject typos just like monkeypatch.setattr.
    # Copy the current binding so successive overrides also preserve fixture clocks.
    monkeypatch.setattr(module, "time", SimpleNamespace(**(vars(module.time) | overrides)))


def service_exit_clock(monkeypatch, maintenance):
    """Advance only maintenance's directly imported service polling clock.

    The caller passes the module: conftest reaches this file, and an import here would make
    the crash sweep gate count everything maintenance imports as sweep input.
    """
    elapsed = 0.0

    def sleep(seconds):
        nonlocal elapsed
        elapsed += seconds
        if elapsed > 46:
            raise AssertionError("service exit polling exceeded its deadline")

    def monotonic():
        return elapsed

    monkeypatch.setattr(maintenance, "monotonic", monotonic)
    monkeypatch.setattr(maintenance, "sleep", sleep)
    return monotonic
