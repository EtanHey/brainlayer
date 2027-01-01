"""Refresh existing supervisor scripts from the installer's own copy mapping."""

import hashlib
import json
import os
import re
import stat
import sys
import tempfile

from .consolidation_plan import read_owned

# The watchdog is refreshed directly, outside the migration-only helpers below.
FLEET_WATCHDOG_SHA256 = "0858779c9496b875a5c94849601095dc7402f0297e4fe82c2041ff516c7603c6"

# Add each current SHA-256 and retain tagged versions. The first four backup-daily
# and first jsonl-backup hashes cover unfilled __BRAINLAYER_DIR_VALUE__ templates.
# Old installers expanded them locally, so those rendered copies still require review.
RELEASED_HELPERS = {
    "backup-daily.sh": {
        "f509c8b681886a4033e6cc991ecb28dc3eb114dd1efbe837f30432b2e7c76106",
        "eed870402558b7ed361f9e4adc24306a7ab7c7918712bcfec627328a2608a575",
        "78c1f4f4d11424d56980873307b3b5b448c644da27efc94ffadb001a1278c1f8",
        "e7eb1f0c0fcff096457d298bc4b9d3ea07d0fd3e715bb6f52f48771815755ea3",
        "d7a17df9d41a71ee47ea0f7e385de46e710bfbc0e6b5c3889795e22e59be642e",
    },
    "brainlayer-env-run.sh": {
        "b480fbc56b3fa78f935580d0532631d5d916b37f4d0a819cc73fa225a44b61d4",
        "d1badfb129d731d92d3f207be990dc64e0c3ffbf4ea991552960d074098f93a3",
        "f6b7990453d6a8c0e0c5fe69f58eda69ad4a2fc2893c6f2805657c1898abdbbb",
        "92faa751253e28d5b3d96b4841da4ac3c1e3659d30fc9ae3108dfe0541f14472",
        "3eb36537c0631d6555607c8ff8eaef97b413e6a2a8e5a3252fc3c095823c0086",
    },
    "jsonl-backup.sh": {
        "fd91a32b2d9d5de02b90224dc1ed9fb72b7105b1190400c3a1728e57185b1295",
        "5cf99d9a86a939024e62c1f676dc2aabf52d45c9e28d492e20eea94fdc967a90",
        "6215e6ee60e1a794d001ad3a46fcca2177aa46c5a07e3232e3884539f08948f1",
    },
    "BrainLayer Daemon": {
        "dba05cf32044bf75f79aab6c6bc7eea0f1be4f918e8c101f8be42f02fbf2cbc8",
    },
    "BrainLayer Maintenance": {
        "dba05cf32044bf75f79aab6c6bc7eea0f1be4f918e8c101f8be42f02fbf2cbc8",
    },
}


def script_payload(source):
    raw = read_owned(source)
    if re.search(rb"__[A-Z_]+__", raw):
        raise ValueError(f"unrendered install placeholder in {source.name}")
    return raw


def script_sources(templates):
    # install.sh is shipped beside the payloads. Its literal lib destinations are
    # the mapping; variable display-name wrappers are generated, not script copies.
    names = re.findall(r'="\$BRAINLAYER_LIB_DIR/([A-Za-z0-9_.-]+)"', read_owned(templates / "install.sh").decode())
    sources = {}
    for name in sorted(set(names)):
        source = templates / name
        if not source.exists():
            source = templates.parent / name  # Source-tree-only payload layout.
        sources[name] = source
    return sources


def _snapshot(directory, name):
    fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("not a regular file")
        if info.st_uid != os.getuid():
            raise ValueError("not owned by current user")
        if info.st_nlink != 1:
            raise ValueError("hard-linked file")
        return info, stream.read()


def _identity(info):
    # A read can advance atime; it does not change the entry's publication identity.
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_uid,
        info.st_nlink,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


def _replace(lib, directory, name, raw, previous, mode):
    fd, staging = tempfile.mkstemp(prefix=".refresh-", dir=lib)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(raw)
            os.fchmod(stream.fileno(), mode)
            stream.flush()
            os.fsync(stream.fileno())
        if previous is None:
            os.link(staging, name, dst_dir_fd=directory)
        else:
            try:
                info, old = _snapshot(directory, name)
            except OSError as exc:
                raise ValueError(f"cannot recheck {name}: {exc}") from exc

            if _identity(info) != _identity(previous[0]) or old != previous[1]:
                raise ValueError("destination changed during refresh")
            # Accepted same-user identity-to-replace window: replace swaps the
            # entry, never writes through a link. Installer/migration locks serialize us.
            os.replace(staging, name, dst_dir_fd=directory)
        os.fsync(directory)
    finally:
        try:
            os.unlink(staging)
        except FileNotFoundError:
            pass  # os.replace consumed the staging name.


def refresh_script_copies(lib, templates):
    """Caller holds installer/migration locks and validates lib's parent custody."""
    results = {}
    directory = os.open(lib, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        receipt = "script-copy-refresh.json"
        try:
            previous_receipt = _snapshot(directory, receipt)
        except FileNotFoundError:
            previous_receipt = None
        for name, source in script_sources(templates).items():
            try:
                previous = _snapshot(directory, name)
            except FileNotFoundError:
                results[name] = {"status": "missing"}
                continue
            except (OSError, ValueError) as exc:
                results[name] = {"status": "refused", "reason": str(exc)}
                print(f"refused {name}: {exc}", flush=True)
                continue
            try:
                raw = script_payload(source)
                old = hashlib.sha256(previous[1]).hexdigest()[:8]
                new = hashlib.sha256(raw).hexdigest()[:8]
                status = "same" if previous[1] == raw else "refreshed"
                if status == "refreshed":
                    if name in RELEASED_HELPERS:
                        raise ValueError("helper changed after migration; rerun consolidate")
                    _replace(lib, directory, name, raw, previous, stat.S_IMODE(previous[0].st_mode))
                results[name] = {"status": status, "old": old, "new": new}
                if status == "refreshed":
                    print(f"refreshed {name} {old} -> {new}", flush=True)
            except (OSError, ValueError) as exc:
                results[name] = {"status": "refused", "reason": str(exc)}
                print(f"refused {name}: {exc}", flush=True)
        raw_receipt = json.dumps(results, indent=2).encode()
        if previous_receipt is None or previous_receipt[1] != raw_receipt:
            _replace(lib, directory, receipt, raw_receipt, previous_receipt, 0o600)
    finally:
        os.close(directory)
    return results


def clean_helper_staging(lib):
    """Under installer and migration locks, discard only owned mkstemp peers."""
    directory = os.open(lib, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in os.listdir(directory):
            if not re.fullmatch(r"\.refresh-[a-z0-9_]{8}", name):
                continue
            info = os.stat(name, dir_fd=directory, follow_symlinks=False)
            if stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1:
                os.unlink(name, dir_fd=directory)
    finally:
        os.close(directory)


def helper_plan(lib, helpers):
    """Validate the whole set before even creating missing helpers."""
    missing, changes = [], {}
    for name, raw in helpers.items():
        path = lib / name
        if not os.path.lexists(path):
            missing.append((path, raw))
            continue
        existing = read_owned(path)
        digest = hashlib.sha256(existing).hexdigest()
        if stat.S_IMODE(path.stat().st_mode) != 0o755 or (existing != raw and digest not in RELEASED_HELPERS[name]):
            raise RuntimeError(
                f"helper differs; explicit operator reconciliation required: {path} (sha256={digest}). "
                "Save local edits, restore the released helper with mode 0755 and rerun consolidate."
            )
        if existing != raw:
            changes[name] = [existing.hex(), raw.hex()]
    return missing, changes


class HelperConflict(RuntimeError):
    """A destination no longer matches either side of its journal entry."""

    def __init__(self, path, reason):
        super().__init__(
            f"{path} untouched ({reason}). Save local edits, restore the installed release's "
            "helper with mode 0755 and retry the operation."
        )


def restore_helpers(home, changes):
    """Automatic rollback must still revive services and restore unaffected peers."""
    for name, pair in (changes or {}).items():
        try:
            publish_helpers(home, {name: pair}, restore=True)
        except HelperConflict as exc:
            print(f"Rollback left {exc}", file=sys.stderr, flush=True)


def publish_helpers(home, changes, *, restore=False, check_only=False, helpers=None):
    """Replay either direction of a migration journal, including a partially renamed set."""
    if not changes:
        return
    lib = home / ".local/lib/brainlayer"
    if lib.resolve() != lib.absolute():
        raise ValueError("linked helper directory refused")
    directory = os.open(lib, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(directory)
        if info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError("helper directory custody refused")
        if restore and check_only:
            clean_helper_staging(lib)
        pending = []
        for name, pair in changes.items():
            before, after = map(bytes.fromhex, pair)
            if name not in RELEASED_HELPERS or hashlib.sha256(before).hexdigest() not in RELEASED_HELPERS[name]:
                raise ValueError("unknown helper preimage")
            if (
                not restore
                and after != (helpers or {}).get(name)
                and hashlib.sha256(after).hexdigest() not in RELEASED_HELPERS[name]
            ):
                raise ValueError("unknown helper target")
            try:
                previous = _snapshot(directory, name)
                if stat.S_IMODE(previous[0].st_mode) != 0o755 or previous[1] not in (before, after):
                    raise ValueError("helper changed during migration")
            except (OSError, ValueError) as exc:
                raise HelperConflict(lib / name, exc) from exc
            target = before if restore else after
            if previous[1] != target:
                pending.append((name, target, previous))
        if check_only:
            return
        for name, target, previous in pending:
            try:
                _replace(lib, directory, name, target, previous, 0o755)
            except ValueError as exc:
                raise HelperConflict(lib / name, exc) from exc
    finally:
        os.close(directory)
