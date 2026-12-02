"""Journal launcher plist transitions that change policy keys, an allowed per-label key, or adopt the job app."""

import hashlib
import plistlib
from pathlib import Path

from .consolidation_plan import LAUNCHER_TITLES

POLICY_KEYS = frozenset({"ProcessType", "Nice", "LowPriorityIO", "SoftResourceLimits"})
# Keys one launcher may also change in place, beside the policy keys. A maintenance schedule edit
# (#1928 moved 03:15 to 14:00) needs only stop, replace and bootstrap under the maintenance-idle locks,
# which the reconcile path already does. Every other key, and these keys on any other launcher,
# still refuses with "explicit replan required".
RECONCILABLE_KEYS = {"com.brainlayer.maintenance": frozenset({"StartCalendarInterval"})}


# The installer's own job-app adoption (rendered_launchers(..., job_apps=True) -> job_app_program): ProgramArguments[0]
# moves from the named wrapper to the job app's JobLauncher and the app's bundle id is appended to
# AssociatedBundleIdentifiers; nothing else changes. App names and folder are the Golems job-apps manifest entries
# for these labels (`name`, `appsDir`); they are pinned here so journal validation never reads a mutable manifest.
# A different app path, argument or bundle id still refuses with "explicit replan required".
JOB_APP_KEYS = frozenset({"ProgramArguments", "AssociatedBundleIdentifiers"})
JOB_APP_FOLDER = "Library/Application Support/Golems/Jobs.noindex"
JOB_APP_NAMES = {
    "com.brainlayer.daemon": "Daemon (BrainLayer)",
    "com.brainlayer.maintenance": "Maintenance (BrainLayer)",
}


def reconcilable_keys(label):
    """Return the keys a launcher may change through the journaled reconcile path."""
    return POLICY_KEYS | RECONCILABLE_KEYS.get(label, frozenset())


def job_app_adoption(label, before, after):
    """True only when after is exactly the installer's job-app patch of before's named wrapper."""
    if label not in JOB_APP_NAMES:
        return False
    old_args, new_args = before.get("ProgramArguments"), after.get("ProgramArguments")
    if (
        not isinstance(old_args, list)
        or not isinstance(new_args, list)
        or not old_args
        or not isinstance(old_args[0], str)
    ):
        return False
    wrapper = Path(old_args[0])
    if len(wrapper.parents) < 4:
        return False
    home = wrapper.parents[3]
    if old_args[0] != str(home / ".local/lib/brainlayer" / LAUNCHER_TITLES[label]):
        return False
    launcher = home / JOB_APP_FOLDER / f"{JOB_APP_NAMES[label]}.app" / "Contents/MacOS/JobLauncher"
    if new_args != [str(launcher), *old_args[1:]]:
        return False
    old_ids = before.get("AssociatedBundleIdentifiers", [])
    return isinstance(old_ids, list) and after.get("AssociatedBundleIdentifiers") == list(
        dict.fromkeys([*old_ids, f"{label}.app"])
    )


def _transition(previous, prepared):
    """Return a verifiable reconcilable-key transition, or raise for any other edit."""
    files = {}
    diff = {}
    for label, new in prepared.items():
        name = f"{label}.plist"
        old = bytes.fromhex(previous["published_files"][name])
        before, after = plistlib.loads(old), plistlib.loads(new)
        if before.get("Label") != label or after.get("Label") != label:
            raise ValueError(f"launcher identity changed: {label}")
        allowed = reconcilable_keys(label)
        if job_app_adoption(label, before, after):
            allowed |= JOB_APP_KEYS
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


def transition(previous, prepared):
    """Collect reconcilable changes per launcher (policy keys, RECONCILABLE_KEYS, the installer's job-app adoption).

    A launcher whose other keys differ from its published bytes is left out, not refused:
    the existing journal checks own that case (a restart fallback pins a different daemon than
    the requested configuration, and a real configuration change must still refuse there).
    """
    files, diff = {}, {}
    for label, new in prepared.items():
        try:
            one = _transition(previous, {label: new})
        except ValueError as failure:
            if "explicit replan required" in str(failure):
                continue
            raise
        if one:
            files.update(one["files"])
            diff.update(one["diff"])
    return {"files": files, "diff": diff} if diff else None


def validate(pending):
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
        candidate = _transition({"published_files": {name: old.hex()}}, {label: new})
        if candidate != {"files": {name: item}, "diff": {label: pending["diff"][label]}}:
            raise ValueError("invalid launcher policy transition")
