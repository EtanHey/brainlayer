"""Is the model on this disk the one revision of bge-large-en-v1.5 that ``bge_direct`` implements?

``bge_direct`` has the model's settings written into it. So it takes one published revision, byte for
byte: every small file is compared with its published hash, and a file the publisher did not ship is
refused, because sentence_transformers may read it. Otherwise a setting changed on this disk would be
ignored here and give other vectors, which would be stored for good. Whatever differs raises
``NotThisModel`` with the reason and the caller loads it the general way.

The weights are 1.3 GB, too much to hash at every start. The start compares the name and the size of
the file they come from; ``check_weights`` hashes them in full, once per file, in the background.

Standard library only, and local only: nothing here downloads.
"""

from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

WEIGHTS = "model.safetensors"
MAX_TOKENS = 512
PAD_ID = 0
PAD_TOKEN = "[PAD]"
NORM_EPSILON = 1e-12


@dataclass(frozen=True)
class KnownModel:
    """One published revision of a model: its files by SHA-256, and the sizes of its network."""

    name: str
    revision: str
    files: dict[str, str]
    weights_sha256: str
    weights_bytes: int
    hidden: int
    layers: int
    heads: int
    feed_forward: int
    vocabulary: int
    token_types: int = 2


KNOWN = KnownModel(
    "BAAI/bge-large-en-v1.5",
    revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    files={
        "1_Pooling/config.json": "e54c164a07274f2eb45bb724f54a79d1efcc90c41573887cd9a29aeee0597352",
        "config.json": "446712fac367857b4b1302762fe1cd7bfa8b3c4b77b4dc5d77c4025407660896",
        "config_sentence_transformers.json": "940d5f50db195fa6e5e6a4f122c095f77880de259d74b14a65779ed48bdd7c56",
        "modules.json": "84e40c8e006c9b1d6c122e02cba9b02458120b5fb0c87b746c41e0207cf642cf",
        "sentence_bert_config.json": "84e39fda68ccbff05bfa723ae9c0e70e23e2ec373b76e0f8c6e71af72a693cbf",
        "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
        "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
        "tokenizer_config.json": "9261e7d79b44c8195c1cada2b453e55b00aeb81e907a6664974b4d7776172ab3",
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
    },
    weights_sha256="45e1954914e29bd74080e6c1510165274ff5279421c89f76c418878732f64ae7",
    weights_bytes=1_340_616_616,
    hidden=1024,
    layers=24,
    heads=16,
    feed_forward=4096,
    vocabulary=30522,
)

# The rest of that revision, which a complete download has too. With model.safetensors there, no
# vector depends on them: transformers opens pytorch_model.bin only without it, the ONNX file needs
# backend="onnx", and the README becomes the model card.
UNREAD = frozenset({"README.md", ".gitattributes", "pytorch_model.bin", "onnx/model.onnx"})


class NotThisModel(Exception):
    """The model on this disk is not the one ``bge_direct`` implements; the message says why."""


def _cache_dir() -> Path:
    """Where sentence_transformers looks for downloaded models, read at the time of the call."""
    explicit = (
        os.environ.get("SENTENCE_TRANSFORMERS_HOME")
        or os.environ.get("HF_HUB_CACHE")
        or os.environ.get("HUGGINGFACE_HUB_CACHE")
    )
    if explicit:
        return Path(os.path.expandvars(os.path.expanduser(explicit)))
    home = os.environ.get("HF_HOME") or os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache"), "huggingface"
    )
    return Path(os.path.expandvars(os.path.expanduser(home))) / "hub"


def _folder_in_use(model_name: str) -> Path:
    """The folder of the revision sentence_transformers would load; OSError without a download."""
    repository = _cache_dir() / f"models--{model_name.replace('/', '--')}"
    return repository / "snapshots" / (repository / "refs" / "main").read_text(encoding="utf-8").strip()


def checked_folder(model_name: str, known: KnownModel) -> Path:
    """The folder of ``known`` on this disk; ``NotThisModel`` with the reason otherwise."""
    if model_name != known.name:
        raise NotThisModel(f"only {known.name} is known")
    try:
        folder = _folder_in_use(model_name)
    except OSError:
        raise NotThisModel("the model is not on this disk yet") from None
    if folder.name != known.revision:
        raise NotThisModel(f"the model on this disk is revision {folder.name[:40]!r}, not {known.revision}")
    for name, digest in known.files.items():
        try:
            content = (folder / name).read_bytes()
        except OSError as exc:  # a link to a file that is gone, too
            raise NotThisModel(f"{name} cannot be read ({type(exc).__name__})") from None
        if hashlib.sha256(content).hexdigest() != digest:
            raise NotThisModel(f"{name} is not the published file")
    for path in folder.rglob("*"):
        name = path.relative_to(folder).as_posix()
        if name in known.files or name == WEIGHTS or name in UNREAD or path.name == ".DS_Store":
            continue
        if path.is_symlink() or not path.is_dir():
            raise NotThisModel(f"{name} is not one of the published files")
    try:
        # The cache links to a large file and names it by its SHA-256.
        blob, size = Path(os.readlink(folder / WEIGHTS)).name, (folder / WEIGHTS).stat().st_size
    except OSError as exc:
        raise NotThisModel(f"{WEIGHTS} is not a link to a file of the cache ({type(exc).__name__})") from None
    if (blob, size) != (known.weights_sha256, known.weights_bytes):
        raise NotThisModel(f"{WEIGHTS} is not the published file: {size} bytes, named {blob[:12]}")
    return folder


# --- damaged weights: searches go on, but no vector of theirs is stored ----------------------------

_damaged = False  # until this process ends: it may still hold the bad weights after a new download


def _result(weights: Path, word: str) -> Path:
    """An empty file that remembers ``word`` about exactly this weights file, for every process."""
    cache, now = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"), weights.stat()
    return cache / "brainlayer" / f"model-weights-{word}-{now.st_ino}-{now.st_size}-{now.st_mtime_ns}"


def check_weights() -> None:
    """Hash the weights in full, once per file, on a thread of its own.

    That thread keeps the priority of its process. A thread at background priority gets no processor
    on an overloaded Mac, and when it stops while it holds Python's lock, every search stops with it.
    """
    global _damaged
    try:
        weights = checked_folder(KNOWN.name, KNOWN) / WEIGHTS
        intact, damaged = _result(weights, "intact"), _result(weights, "damaged")
        if damaged.exists():
            _damaged = True
            return
        if intact.exists():
            return
        with open(weights, "rb") as source:
            matches = hashlib.file_digest(source, "sha256").hexdigest() == KNOWN.weights_sha256
        if not matches:
            _damaged = True
            logger.error("%s is damaged: no passage is embedded until it is replaced", weights)
        intact.parent.mkdir(parents=True, exist_ok=True)
        (intact if matches else damaged).touch()
    except (NotThisModel, OSError) as exc:
        logger.info("model weights not checked: %s", exc)


def refuse_damaged_weights(model_name: str) -> None:
    """Raise before a passage is embedded with weights that ``check_weights`` found damaged."""
    global _damaged
    if model_name != KNOWN.name:
        return
    try:
        _damaged = _damaged or _result(_folder_in_use(model_name) / WEIGHTS, "damaged").exists()
    except OSError:
        pass  # no weights file there, so nothing was found out about one
    if _damaged:
        raise RuntimeError(f"no passage is embedded: {WEIGHTS} of {model_name} is damaged; replace it, then restart")
