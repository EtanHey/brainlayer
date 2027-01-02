"""Journal launcher plist transitions that change policy keys, or an allowed per-label key, only."""

import hashlib
import plistlib

POLICY_KEYS = frozenset({"ProcessType", "Nice", "LowPriorityIO", "SoftResourceLimits"})
CALENDAR_KEY = "StartCalendarInterval"
# Keys one launcher may also change in place, beside the policy keys. A maintenance schedule edit
# (#1928 moved 03:15 to 14:00) needs only stop, replace and bootstrap under the maintenance-idle locks,
# which the reconcile path already does. These keys must exist on both sides of the transition.
RECONCILABLE_KEYS = {"com.brainlayer.maintenance": frozenset({CALENDAR_KEY})}


def validate_calendar_interval(interval: object) -> None:
    """Require a daily clock time in every entry."""
    entries = interval if isinstance(interval, list) else [interval]
    if not entries or not all(
        isinstance(entry, dict)
        and entry.keys() == {"Hour", "Minute"}
        and type(entry["Hour"]) is int
        and 0 <= entry["Hour"] <= 23
        and type(entry["Minute"]) is int
        and 0 <= entry["Minute"] <= 59
        for entry in entries
    ):
        raise ValueError(
            "invalid StartCalendarInterval: every schedule must specify only integer Hour (0-23) and Minute (0-59)"
        )


def _validate_launcher_calendar(launcher):
    if CALENDAR_KEY in launcher:
        validate_calendar_interval(launcher[CALENDAR_KEY])


DISPATCH_OPTION = "--dispatch-schedules"
DISPATCH_INTERVAL = 60


def dispatch_launcher(document):
    args = document.get("ProgramArguments", [])
    return (
        document.get("Label") == "com.brainlayer.maintenance"
        and isinstance(args, list)
        and "maintenance-calendar" in args
        and args[-1:] == [DISPATCH_OPTION]
        and type(document.get("StartInterval")) is int
        and document["StartInterval"] == DISPATCH_INTERVAL
    )


def _allowed_keys(label, before, after, inactive_calendar):
    required = RECONCILABLE_KEYS.get(label, frozenset())
    if inactive_calendar and label in RECONCILABLE_KEYS and CALENDAR_KEY not in before and CALENDAR_KEY not in after:
        required = frozenset()
    if not required <= before.keys() or not required <= after.keys():
        raise ValueError("launcher configuration changed; explicit replan required")
    # Only this exact addition can convert an owned legacy calendar to a dispatcher.
    if (
        dispatch_launcher(after)
        and "StartInterval" not in before
        and after["ProgramArguments"][:-1] == before.get("ProgramArguments")
        and DISPATCH_OPTION not in before["ProgramArguments"]
    ):
        return POLICY_KEYS | required | {"StartInterval", "ProgramArguments"}
    return POLICY_KEYS | required


def _transition(previous, prepared, *, inactive_calendar=False):
    """Return a verifiable reconcilable-key transition, or raise for any other edit."""
    files = {}
    diff = {}
    for label, new in prepared.items():
        name = f"{label}.plist"
        old = bytes.fromhex(previous["published_files"][name])
        before, after = plistlib.loads(old), plistlib.loads(new)
        if before.get("Label") != label or after.get("Label") != label:
            raise ValueError(f"launcher identity changed: {label}")
        # Validate even equal schedules: plist booleans and floats can compare equal to integers.
        _validate_launcher_calendar(before)
        _validate_launcher_calendar(after)
        allowed = _allowed_keys(label, before, after, inactive_calendar)
        old_fixed = {key: value for key, value in before.items() if key not in allowed}
        new_fixed = {key: value for key, value in after.items() if key not in allowed}
        if old_fixed != new_fixed:
            raise ValueError("launcher configuration changed; explicit replan required")
        changes = {
            key: {"old": before.get(key), "new": after.get(key)}
            for key in sorted(allowed)
            if before.get(key) != after.get(key)
        }
        if changes:
            files[name] = {
                "old_bytes": old.hex(),
                "new_bytes": new.hex(),
                "old_sha256": hashlib.sha256(old).hexdigest(),
                "new_sha256": hashlib.sha256(new).hexdigest(),
            }
            diff[label] = changes
    if not diff:
        return None
    return {"files": files, "diff": diff}


def transition(previous, prepared, *, inactive_calendar=False):
    """Collect reconcilable changes per launcher (policy keys plus RECONCILABLE_KEYS for its label).

    A launcher whose other keys differ from its published bytes is left out, not refused:
    the existing journal checks own that case (a restart fallback pins a different daemon than
    the requested configuration, and a real configuration change must still refuse there).
    """
    files, diff = {}, {}
    for label, new in prepared.items():
        try:
            one = _transition(previous, {label: new}, inactive_calendar=inactive_calendar)
        except ValueError as failure:
            if "explicit replan required" in str(failure):
                continue
            raise
        if one:
            files.update(one["files"])
            diff.update(one["diff"])
    return {"files": files, "diff": diff} if diff else None


def validate(pending, *, inactive_calendar=False):
    """Validate journal custody without consulting mutable templates."""
    if set(pending) != {"files", "diff"} or set(pending["files"]) != {f"{label}.plist" for label in pending["diff"]}:
        raise ValueError("invalid launcher policy journal")
    for name, item in pending["files"].items():
        old, new = bytes.fromhex(item["old_bytes"]), bytes.fromhex(item["new_bytes"])
        if hashlib.sha256(old).hexdigest() != item["old_sha256"]:
            raise ValueError("invalid old launcher policy hash")
        if hashlib.sha256(new).hexdigest() != item["new_sha256"]:
            raise ValueError("invalid new launcher policy hash")
        label = name.removesuffix(".plist")
        candidate = _transition(
            {"published_files": {name: old.hex()}}, {label: new}, inactive_calendar=inactive_calendar
        )
        if candidate != {"files": {name: item}, "diff": {label: pending["diff"][label]}}:
            raise ValueError("invalid launcher policy transition")
