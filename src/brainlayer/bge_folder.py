"""Is the model on this disk the one revision of bge-large-en-v1.5 that ``bge_direct`` implements?

``bge_direct`` has the model's settings written into it and reads two files: the tokenizer and the
weights. So it takes one published revision, by its name in the model cache, and no other: a setting
changed in a later revision would give other vectors, which would be stored for good. Whatever is
not that revision raises ``NotThisModel`` with the reason and the caller loads it the general way.

Damaged files of the right revision: the tokenizer is compared by its hash here; weights that are
missing, cut off or of another shape fail to load, and the caller goes the general way as well.

Standard library only, and local only: nothing here downloads.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path

MAX_TOKENS = 512
PAD_ID = 0
PAD_TOKEN = "[PAD]"
NORM_EPSILON = 1e-12


@dataclass(frozen=True)
class KnownModel:
    """One published revision of a model, and the sizes of its network."""

    name: str
    revision: str
    tokenizer_sha256: str
    hidden: int
    layers: int
    heads: int
    feed_forward: int
    vocabulary: int
    token_types: int = 2


KNOWN = KnownModel(
    "BAAI/bge-large-en-v1.5",
    revision="d4aa6901d3a41ba39fb536a557fa166f842b0e09",
    tokenizer_sha256="d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    hidden=1024,
    layers=24,
    heads=16,
    feed_forward=4096,
    vocabulary=30522,
)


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


def checked_folder(model_name: str, known: KnownModel) -> Path:
    """The folder of ``known`` on this disk; ``NotThisModel`` with the reason otherwise."""
    if model_name != known.name:
        raise NotThisModel(f"only {known.name} is known")
    repository = _cache_dir() / f"models--{model_name.replace('/', '--')}"
    try:
        # The revision sentence_transformers would load; the folder below is that revision's own.
        revision = (repository / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        raise NotThisModel("the model is not on this disk yet") from None
    if revision != known.revision:
        raise NotThisModel(f"the model on this disk is revision {revision[:40]!r}, not {known.revision}")
    folder = repository / "snapshots" / known.revision
    try:
        tokenizer = (folder / "tokenizer.json").read_bytes()
    except OSError as exc:
        raise NotThisModel(f"tokenizer.json cannot be read ({type(exc).__name__})") from None
    if hashlib.sha256(tokenizer).hexdigest() != known.tokenizer_sha256:
        raise NotThisModel("tokenizer.json is damaged: it is not the published file")
    return folder
