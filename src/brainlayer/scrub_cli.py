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

from brainlayer.pipeline.secret_scrub import (
    MAX_KNOWN_LENGTHS_PER_ANCHOR,
    MAX_KNOWN_VALUE_LENGTH,
    KnownValueIndex,
    _provider_redactions,
    redact_known_values,
    scrub_secrets,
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


def _source_values(path: Path, skipped_lines: list[int]):
    with path.open(encoding="utf-8", errors="surrogateescape") as stream:
        if path.suffix in {".json", ".toml"}:
            data = tomllib.loads(stream.read()) if path.suffix == ".toml" else json.load(stream)
            if not isinstance(data, dict):
                raise ValueError("invalid source")
            groups = [data]
            if path.suffix == ".json":
                projects = data.get("projects", {})
                if not isinstance(projects, dict):
                    raise ValueError("invalid source")
                groups.extend(projects.values())
            for group in groups:
                if not isinstance(group, dict):
                    raise ValueError("invalid source")
                servers = group.get("mcp_servers" if path.suffix == ".toml" else "mcpServers", {})
                if not isinstance(servers, dict):
                    raise ValueError("invalid source")
                for server in servers.values():
                    if not isinstance(server, dict):
                        raise ValueError("invalid source")
                    sections = ("env", "http_headers") if path.suffix == ".toml" else ("env", "headers")
                    for section in sections:
                        values = server.get(section, {})
                        if not isinstance(values, dict):
                            raise ValueError("invalid source")
                        for name, value in values.items():
                            if isinstance(value, str):
                                yield name, value
        else:
            for number, line in enumerate(stream, 1):
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:].lstrip()
                name, sep, raw = line.partition("=")
                name = name.strip()
                if not sep or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    continue
                # Keep the consumer's first-word form and the full decoded credential.
                # Comments are parsed before quotes, so apostrophes inside them are inert.
                try:
                    try:
                        parsed = shlex.split(raw.strip(), comments=False, posix=True)
                    except ValueError:
                        parsed = shlex.split(raw.strip(), comments=True, posix=True)
                    full = shlex.shlex(raw.strip(), posix=True)
                    full.whitespace = ""
                    full.whitespace_split = True
                    decoded = "".join(full).rstrip()
                except ValueError:
                    skipped_lines.append(number)
                    continue
                yield name, parsed[0] if parsed else ""
                if decoded and (not parsed or decoded != parsed[0]):
                    yield name, decoded


def _eligible(name: str, value: str) -> bool:
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}(?:[-.][\w.-]+)?", value):
        return False
    if len(value) < 16 or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return False
    if value.startswith(("/", "~/", "./", "../", "\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
        return False
    return bool(_secret_name(name) or _provider_redactions(value))


def _safe_name(name: str, index: KnownValueIndex) -> str:
    if not _SAFE_NAME.fullmatch(name) or redact_known_values(name, index)[1]:
        return "<unprintable name>"
    return name


def build_index(sources: list[Path]) -> list[dict]:
    entries: list[dict] = []
    summaries = []
    lengths: dict[str, set[int]] = {}
    readable = 0
    for ordinal, path in enumerate(sources, 1):
        names: list[str] = []
        skipped = 0
        skipped_lines: list[int] = []
        try:
            values = list(_source_values(path, skipped_lines))
        except (OSError, ValueError, TypeError, RecursionError) as exc:
            summaries.append((ordinal, path.name, type(exc).__name__, [], 0, 0))
            continue
        readable += 1
        for name, value in values:
            if not _eligible(name, value):
                continue
            candidates = value.splitlines()
            if value.lower().startswith(("bearer ", "basic ", "token ")):
                candidates.append(value.partition(" ")[2])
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
                        "source": (path.name, name),
                    }
                )
                names.append(name)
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
    args = parser.parse_args()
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
        for line in sys.stdin.buffer:
            text = line.decode("utf-8", "surrogateescape")
            text, _ = redact_known_values(text, index)
            text = scrub_secrets(text).text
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
