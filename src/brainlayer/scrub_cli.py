"""Streaming output filter and local, value-free credential hash index."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
import tomllib
from pathlib import Path
from urllib.parse import urlsplit

from brainlayer.pipeline.secret_scrub import (
    _LABEL_KEYWORD,
    KnownValueIndex,
    _provider_redactions,
    redact_known_values,
    scrub_secrets,
)

_NAME = re.compile(rf"{_LABEL_KEYWORD}|credential|pat", re.IGNORECASE)
_ENV = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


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


def _source_values(path: Path):
    with path.open(encoding="utf-8", errors="surrogateescape") as stream:
        if path.suffix in {".json", ".toml"}:
            data = tomllib.loads(stream.read()) if path.suffix == ".toml" else json.load(stream)
            if not isinstance(data, dict):
                raise ValueError("invalid source")
            servers = data.get("mcp_servers" if path.suffix == ".toml" else "mcpServers", {})
            if not isinstance(servers, dict):
                raise ValueError("invalid source")
            for server in servers.values():
                if not isinstance(server, dict):
                    raise ValueError("invalid source")
                for section in ("env",) if path.suffix == ".toml" else ("env", "headers"):
                    values = server.get(section, {})
                    if not isinstance(values, dict):
                        raise ValueError("invalid source")
                    for name, value in values.items():
                        if isinstance(value, str):
                            yield name, value
        else:
            for line in stream:
                if match := _ENV.match(line):
                    name, value = match.groups()
                    if value.startswith(('"', "'")):
                        quote = value[0]
                        end = value.find(quote, 1)
                        if end == -1 or (value[end + 1 :].strip() and not value[end + 1 :].lstrip().startswith("#")):
                            raise ValueError("invalid source")
                        value = value[1:end]
                    else:
                        value = re.split(r"\s+#", value, maxsplit=1)[0].rstrip()
                    yield name, value


def _eligible(name: str, value: str) -> bool:
    if len(value) < 16 or value.lower() in {"true", "false"} or re.fullmatch(r"[+-]?\d+(?:\.\d+)?", value):
        return False
    if value.startswith(("/", "~/", "./", "../", "\\")) or re.match(r"^[A-Za-z]:[\\/]", value):
        return False
    if "://" in value:
        url = urlsplit(value)
        if not (url.username or url.password):
            return False
    return bool(_NAME.search(name) or _provider_redactions(value))


def build_index(sources: list[Path]) -> list[dict]:
    entries: list[dict] = []
    for ordinal, path in enumerate(sources, 1):
        names: list[str] = []
        for name, value in _source_values(path):
            if _eligible(name, value):
                entries.append(
                    {
                        "sha256": hashlib.sha256(value.encode("utf-8", "surrogateescape")).hexdigest(),
                        "length": len(value),
                        "anchor": value[:4],
                        "source": f"{path.name}:{name}",
                    }
                )
                names.append(name)
        # Only names and counts. Never echo a path supplied by the caller or source contents.
        print(f"Source {ordinal}: {len(names)} indexed: " + ", ".join(sorted(set(names))))
    return entries


def write_index(path: Path, entries: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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
            or entry["length"] < 16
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
    try:
        if args.index:
            write_index(index_path(), build_index(args.source if args.source is not None else default_sources()))
            return 0
        try:
            index = load_index(index_path())
        except (OSError, ValueError, TypeError, RecursionError):
            print("Warning: index unavailable; run brainlayer-scrub --index", file=sys.stderr)
            if args.strict:
                return 78
            index = KnownValueIndex([])
        for line in sys.stdin.buffer:
            text = line.decode("utf-8", "surrogateescape")
            text, _ = redact_known_values(scrub_secrets(text).text, index)
            sys.stdout.buffer.write(text.encode("utf-8", "surrogateescape"))
            sys.stdout.buffer.flush()
        return 0
    except BrokenPipeError:
        return 0
    except (OSError, ValueError, TypeError, RecursionError):
        # Exception messages can contain credentials from malformed source files.
        print("Error: scrub operation failed; check source/index syntax and permissions", file=sys.stderr)
        return 78


if __name__ == "__main__":
    raise SystemExit(main())
