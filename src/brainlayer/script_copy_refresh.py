"""Refresh existing supervisor scripts from the installer's own copy mapping."""

import hashlib
import json
import os
import re
import stat
import tempfile

from .consolidation_plan import read_owned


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
            info, old = _snapshot(directory, name)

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


def refresh_script_copies(lib, templates, *, undo=None):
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
                    _replace(lib, directory, name, raw, previous, stat.S_IMODE(previous[0].st_mode))
                    if undo is not None:
                        undo.append((name, previous, _snapshot(directory, name)))
                results[name] = {"status": status, "old": old, "new": new}
                if status == "refreshed":
                    print(f"refreshed {name} {old} -> {new}", flush=True)
            except (OSError, ValueError) as exc:
                results[name] = {"status": "refused", "reason": str(exc)}
                print(f"refused {name}: {exc}", flush=True)
        raw_receipt = json.dumps(results, indent=2).encode()
        if previous_receipt is None or previous_receipt[1] != raw_receipt:
            _replace(lib, directory, receipt, raw_receipt, previous_receipt, 0o600)
            if undo is not None:
                undo.append((receipt, previous_receipt, _snapshot(directory, receipt)))
    finally:
        os.close(directory)
    return results


def restore_script_copies(lib, undo):
    """Undo only entries still identical to this attempt's atomic publications."""
    directory = os.open(lib, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name, previous, published in reversed(undo):
            if previous is None:
                current = _snapshot(directory, name)
                if _identity(current[0]) != _identity(published[0]) or current[1] != published[1]:
                    raise ValueError("refresh receipt changed before rollback")
                os.unlink(name, dir_fd=directory)
                os.fsync(directory)
            else:
                _replace(lib, directory, name, previous[1], published, stat.S_IMODE(previous[0].st_mode))
        undo.clear()
    finally:
        os.close(directory)
