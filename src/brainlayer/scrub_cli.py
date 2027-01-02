"""Streaming output filter and local, value-free credential hash index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import sys
import tempfile
import tomllib
from pathlib import Path

from brainlayer.personal_numbers import PersonalNumberFilter
from brainlayer.pipeline.secret_scrub import (
    MAX_KNOWN_LENGTHS_PER_ANCHOR,
    MAX_KNOWN_VALUE_LENGTH,
    KnownValueIndex,
    _provider_redactions,
    redact_known_values,
    redact_with_known_values,
)

_SECRET_SEGMENTS = {"key", "token", "secret", "password", "api", "auth", "access", "credential", "pat", "authorization"}
_LONG_SECRET_WORDS = ("token", "secret", "password", "passwd", "credential")
_SAFE_NAME = re.compile(r"[A-Za-z0-9_.-]{1,64}\Z")


def _secret_name(name: str) -> bool:
    name = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", name)
    name = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    segments = set(re.split(r"[_ .-]+", name.lower()))
    return bool(
        _SECRET_SEGMENTS.intersection(segments)
        or "apikey" in segments
        or any(word in segment for segment in segments - {"tokenizer"} for word in _LONG_SECRET_WORDS)
    )


def index_path() -> Path:
    return Path(os.environ.get("BRAINLAYER_SCRUB_INDEX", "~/.config/brainlayer/known-secret-hashes.json")).expanduser()


def default_sources() -> list[Path]:
    home = Path.home()
    paths = set((home / ".config/golems").glob("*.env"))
    paths.update((home / ".config/golems").glob("*.env.*"))
    paths.update((home / ".config/brainlayer").glob("*.env"))
    paths.update((home / ".claude.json", home / ".codex/config.toml"))
    roots = os.environ.get("BRAINLAYER_SCRUB_PROJECT_ROOTS", str(home / "Gits")).split(os.pathsep)
    for root in roots:
        if root:
            paths.update(Path(root).expanduser().glob("*/.mcp.json"))
    return sorted(path for path in paths if path.is_file())


def _mapping(value):
    if not isinstance(value, dict):
        raise ValueError("invalid source")
    return value


def _server_values(group, server_key, sections):
    for server in _mapping(_mapping(group).get(server_key, {})).values():
        for section in sections:
            for name, value in _mapping(_mapping(server).get(section, {})).items():
                if isinstance(value, str):
                    yield name, value


def _json_values(stream):
    data = _mapping(json.load(stream))
    yield from _server_values(data, "mcpServers", ("env", "headers"))
    for group in _mapping(data.get("projects", {})).values():
        yield from _server_values(group, "mcpServers", ("env", "headers"))


def _toml_values(stream):
    yield from _server_values(tomllib.loads(stream.read()), "mcp_servers", ("env", "http_headers"))


def _without_shell_comment(raw):
    quote = None
    escaped = False
    word_start = True  # at the value's start, or right after unescaped whitespace outside quotes
    for i, char in enumerate(raw):
        if escaped:
            escaped = False
        elif char == chr(92) and quote != "'":
            escaped = True
        elif char == quote:
            quote = None
        elif quote is None:
            if char in ("'", '"'):
                quote = char
            elif char == "#" and word_start:
                return raw[:i]
            elif char.isspace():
                word_start = True
                continue
        word_start = False
    return raw


def _env_values(stream, skipped_lines):
    for number, line in enumerate(stream, 1):
        line = line.strip()
        if line.startswith("export "):
            line = line[7:].lstrip()
        name, sep, raw = line.partition("=")
        name = name.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            continue
        try:
            raw = _without_shell_comment(raw.strip())
            parsed = shlex.split(raw, comments=False, posix=True)
            full = shlex.shlex(raw, posix=True)
            full.commenters = ""
            full.whitespace = ""
            full.whitespace_split = True
            decoded = "".join(full).rstrip()
        except ValueError:
            skipped_lines.append(number)
            continue
        yield name, parsed[0] if parsed else ""
        if decoded and (not parsed or decoded != parsed[0]):
            yield name, decoded


def _source_values(path: Path, skipped_lines: list[int]):
    with path.open(encoding="utf-8", errors="surrogateescape") as stream:
        if path.suffix == ".json":
            yield from _json_values(stream)
        elif path.suffix == ".toml":
            yield from _toml_values(stream)
        else:
            yield from _env_values(stream, skipped_lines)


def _eligible(name: str, value: str) -> bool:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[-.][\w.-]+)?", value):
        return False
    if len(value) < 16 or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return False
    return bool(_secret_name(name) or _provider_redactions(value))


def _safe_name(name: str, index: KnownValueIndex) -> str:
    if (
        not _SAFE_NAME.fullmatch(name)
        or _provider_redactions(name, embedded=True)
        or redact_known_values(name, index)[1]
    ):
        return "<unprintable name>"
    return name


def _value_candidates(value):
    candidates = value.splitlines()
    parts = value.split(None, 1)
    if len(parts) == 2 and parts[0].lower() in {"bearer", "basic", "token"}:
        candidates.append(parts[1].strip())
    return candidates


def _index_values(values, filename, lengths):
    entries, names = [], []
    skipped = 0
    for name, value in values:
        if not _eligible(name, value):
            continue
        candidates = _value_candidates(value)
        for candidate in dict.fromkeys(candidates):
            if len(candidate) < 16:
                continue
            bucket = lengths.setdefault(candidate[:4], set())
            if len(candidate) > MAX_KNOWN_VALUE_LENGTH or (
                len(candidate) not in bucket and len(bucket) >= MAX_KNOWN_LENGTHS_PER_ANCHOR
            ):
                skipped += 1
                continue
            bucket.add(len(candidate))
            entries.append(
                {
                    "sha256": hashlib.sha256(candidate.encode("utf-8", "surrogateescape")).hexdigest(),
                    "length": len(candidate),
                    "anchor": candidate[:4],
                    "source": (filename, name),
                }
            )
            names.append(name)
    return entries, names, skipped


def build_index(sources: list[Path]) -> list[dict]:
    entries: list[dict] = []
    summaries = []
    lengths: dict[str, set[int]] = {}
    readable = 0
    for ordinal, path in enumerate(sources, 1):
        skipped_lines: list[int] = []
        try:
            values = list(_source_values(path, skipped_lines))
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            summaries.append((ordinal, path.name, type(exc).__name__, [], 0, 0))
            continue
        readable += 1
        new_entries, names, skipped = _index_values(values, path.name, lengths)
        entries.extend(new_entries)
        summaries.append((ordinal, path.name, None, names, skipped, len(skipped_lines)))
    prepared = KnownValueIndex(entries)
    for entry in entries:
        filename, name = entry["source"]
        entry["source"] = f"{_safe_name(filename, prepared)}:{_safe_name(name, prepared)}"
    for ordinal, filename, error, names, skipped, skipped_line_count in summaries:
        if error:
            print(f"Source {ordinal}: skipped {_safe_name(filename, prepared)} ({error})")
        else:
            print(
                f"Source {ordinal}: {len(names)} indexed: "
                + ", ".join(sorted({_safe_name(n, prepared) for n in names}))
            )
            if skipped_line_count:
                print(f"Source {ordinal}: skipped {skipped_line_count} malformed env lines (ValueError)")
            if skipped:
                print(f"Source {ordinal}: skipped {skipped} values exceeding index limits")
    if not readable:
        raise ValueError("no readable sources")
    if not entries:
        print("Warning: index contains 0 entries", file=sys.stderr)
    return entries


def write_index(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=".scrub-index-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            os.fchmod(stream.fileno(), 0o600)
            json.dump(entries, stream, ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_index(path: Path) -> KnownValueIndex:
    with path.open(encoding="utf-8") as stream:
        entries = json.load(stream)
    if not isinstance(entries, list):
        raise ValueError("invalid index")
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or set(entry) != {"sha256", "length", "anchor", "source"}
            or not isinstance(entry["sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
            or type(entry["length"]) is not int
            or not 16 <= entry["length"] <= MAX_KNOWN_VALUE_LENGTH
            or not isinstance(entry["anchor"], str)
            or len(entry["anchor"]) != 4
            or not isinstance(entry["source"], str)
        ):
            raise ValueError("invalid index")
    return KnownValueIndex(entries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="rebuild the local credential hash index")
    parser.add_argument("--source", action="append", type=Path, help="replace default sources; repeat for each file")
    parser.add_argument("--strict", action="store_true", help="exit 78 without output if the index is unusable")
    parser.add_argument(
        "--all-numbers", action="store_true", help="also mask runs of seven or more digits except dates"
    )
    args = parser.parse_args()
    if args.index and args.all_numbers:
        parser.error("--all-numbers is only available in filter mode")
    if args.source and not args.index:
        parser.error("--source requires --index")
    try:
        if args.index:
            write_index(index_path(), build_index(args.source if args.source is not None else default_sources()))
            return 0
        try:
            index = load_index(index_path())
            if not index.by_anchor:
                raise ValueError("empty index")
        except (OSError, ValueError, TypeError, RecursionError):
            print("Warning: index unavailable; run brainlayer-scrub --index", file=sys.stderr)
            if args.strict:
                return 78
            index = KnownValueIndex([])
        numbers = PersonalNumberFilter(all_numbers=args.all_numbers, distinct_keys=True)
        for line in sys.stdin.buffer:
            text = line.decode("utf-8", "surrogateescape")
            text = numbers.mask(redact_with_known_values(text, index), original=text)
            sys.stdout.buffer.write(text.encode("utf-8", "surrogateescape"))
            sys.stdout.buffer.flush()
        return 0
    except BrokenPipeError:
        fd = os.open(os.devnull, os.O_WRONLY)
        os.dup2(fd, sys.stdout.fileno())
        os.close(fd)
        return 0
    except (OSError, ValueError, TypeError, RecursionError):
        # Exception messages can contain credentials from malformed source files.
        print("Error: scrub operation failed; check source/index syntax and permissions", file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
