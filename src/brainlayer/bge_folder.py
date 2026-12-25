"""Is the bge-large-en-v1.5 folder on this disk exactly the model ``bge_direct`` implements?

``bge_direct`` runs the model without ``sentence_transformers``. It is only right for one layout, so
everything that could change a vector is checked here first, from the model's own files. A difference
raises ``NotThisModel`` with the reason and the caller loads the model the general way.

Standard library only, and local only: this runs before torch is imported and never downloads.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MAX_TOKENS = 512
PAD_ID = 0
PAD_TOKEN = "[PAD]"
NORM_EPSILON = 1e-12


@dataclass(frozen=True)
class KnownModel:
    """The name and sizes of the model; everything else about it is fixed below."""

    name: str
    hidden: int
    layers: int
    heads: int
    feed_forward: int
    vocabulary: int
    token_types: int = 2


KNOWN = KnownModel("BAAI/bge-large-en-v1.5", hidden=1024, layers=24, heads=16, feed_forward=4096, vocabulary=30522)

# Settings that would change the computation and that the known folder leaves at these values.
_CONFIG_DEFAULTS = {
    "position_embedding_type": "absolute",
    "is_decoder": False,
    "add_cross_attention": False,
    "chunk_size_feed_forward": 0,
}
_MODULES = [
    ("", "sentence_transformers.models.Transformer"),
    ("1_Pooling", "sentence_transformers.models.Pooling"),
    ("2_Normalize", "sentence_transformers.models.Normalize"),
]
_TOKENIZER_CONFIG = {
    "tokenizer_class": "BertTokenizer",
    "do_lower_case": True,
    "strip_accents": None,
    "tokenize_chinese_chars": True,
    "model_max_length": MAX_TOKENS,
}
_SPECIAL_TOKENS = {0: "[PAD]", 100: "[UNK]", 101: "[CLS]", 102: "[SEP]", 103: "[MASK]"}
_NORMALIZER = {
    "type": "BertNormalizer",
    "clean_text": True,
    "handle_chinese_chars": True,
    "strip_accents": None,
    "lowercase": True,
}
_ONE_TEXT = [
    {"SpecialToken": {"id": "[CLS]", "type_id": 0}},
    {"Sequence": {"id": "A", "type_id": 0}},
    {"SpecialToken": {"id": "[SEP]", "type_id": 0}},
]


class NotThisModel(Exception):
    """The model on this disk is not the one ``bge_direct`` implements; the message says why."""


def weight_shapes(known: KnownModel) -> dict[str, tuple[int, ...]]:
    """The weights the network needs, by the names they have in the model file."""
    hidden, feed_forward = known.hidden, known.feed_forward
    wide, norm = (hidden, hidden), (hidden,)
    shapes = {
        "embeddings.word_embeddings.weight": (known.vocabulary, hidden),
        "embeddings.position_embeddings.weight": (MAX_TOKENS, hidden),
        "embeddings.token_type_embeddings.weight": (known.token_types, hidden),
        "embeddings.LayerNorm.weight": norm,
        "embeddings.LayerNorm.bias": norm,
    }
    for number in range(known.layers):
        layer = f"encoder.layer.{number}"
        for part in ("attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense"):
            shapes[f"{layer}.{part}.weight"] = wide
            shapes[f"{layer}.{part}.bias"] = norm
        shapes[f"{layer}.intermediate.dense.weight"] = (feed_forward, hidden)
        shapes[f"{layer}.intermediate.dense.bias"] = (feed_forward,)
        shapes[f"{layer}.output.dense.weight"] = (hidden, feed_forward)
        shapes[f"{layer}.output.dense.bias"] = norm
        for part in ("attention.output.LayerNorm", "output.LayerNorm"):
            shapes[f"{layer}.{part}.weight"] = norm
            shapes[f"{layer}.{part}.bias"] = norm
    return shapes


# In the file, and without effect on a vector: the tanh pooler and the positions 0 to 511.
_UNUSED_WEIGHTS = {"pooler.dense.weight", "pooler.dense.bias", "embeddings.position_ids"}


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


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise NotThisModel(f"{path.name} is missing") from None
    except (OSError, ValueError) as exc:
        raise NotThisModel(f"{path.name} cannot be read ({type(exc).__name__})") from None


def _expect(what: str, found: Any, wanted: Any) -> None:
    if found != wanted:
        raise NotThisModel(f"{what} is {str(found)[:80]!r}, not {str(wanted)[:80]!r}")


def _check_network(folder: Path, known: KnownModel) -> None:
    config = _read_json(folder / "config.json")
    fixed = {
        "model_type": "bert",
        "hidden_act": "gelu",
        "hidden_size": known.hidden,
        "num_hidden_layers": known.layers,
        "num_attention_heads": known.heads,
        "intermediate_size": known.feed_forward,
        "vocab_size": known.vocabulary,
        "type_vocab_size": known.token_types,
        "max_position_embeddings": MAX_TOKENS,
        "pad_token_id": PAD_ID,
        "layer_norm_eps": NORM_EPSILON,
        "torch_dtype": "float32",
    }
    for key, wanted in fixed.items():
        _expect(f"config.json {key}", config.get(key), wanted)
    for key, wanted in _CONFIG_DEFAULTS.items():
        _expect(f"config.json {key}", config.get(key, wanted), wanted)
    if (folder / "adapter_config.json").exists():
        raise NotThisModel("the folder has an adapter")


def _check_steps(folder: Path, known: KnownModel) -> None:
    modules = [(module.get("path"), module.get("type")) for module in _read_json(folder / "modules.json")]
    _expect("modules.json", modules, _MODULES)
    text = _read_json(folder / "sentence_bert_config.json")
    _expect("sentence_bert_config.json", text, {"max_seq_length": MAX_TOKENS, "do_lower_case": True})
    general = _read_json(folder / "config_sentence_transformers.json")
    for key in ("prompts", "default_prompt_name", "truncate_dim"):
        if general.get(key):
            raise NotThisModel(f"config_sentence_transformers.json sets {key}")
    pooling = _read_json(folder / "1_Pooling" / "config.json")
    _expect("pooling size", pooling.get("word_embedding_dimension"), known.hidden)
    modes = sorted(key for key, value in pooling.items() if key.startswith("pooling_mode") and value)
    _expect("pooling", modes, ["pooling_mode_cls_token"])


def _check_tokenizer(folder: Path, known: KnownModel) -> None:
    config = _read_json(folder / "tokenizer_config.json")
    for key, wanted in _TOKENIZER_CONFIG.items():
        _expect(f"tokenizer_config.json {key}", config.get(key), wanted)
    tokenizer = _read_json(folder / "tokenizer.json")
    added = {token["id"]: token["content"] for token in tokenizer.get("added_tokens") or []}
    _expect("tokenizer.json added tokens", added, _SPECIAL_TOKENS)
    _expect("tokenizer.json normalizer", tokenizer.get("normalizer"), _NORMALIZER)
    _expect("tokenizer.json pre-tokenizer", tokenizer.get("pre_tokenizer"), {"type": "BertPreTokenizer"})
    template = tokenizer.get("post_processor") or {}
    _expect("tokenizer.json template", template.get("single"), _ONE_TEXT)
    model = tokenizer.get("model") or {}
    _expect("tokenizer.json model", model.get("type"), "WordPiece")
    _expect("tokenizer.json unknown token", model.get("unk_token"), "[UNK]")
    _expect("tokenizer.json word part prefix", model.get("continuing_subword_prefix"), "##")
    _expect("tokenizer.json longest word", model.get("max_input_chars_per_word"), 100)
    vocabulary = model.get("vocab") or {}
    _expect("tokenizer.json vocabulary size", len(vocabulary), known.vocabulary)
    for number, token in _SPECIAL_TOKENS.items():
        _expect(f"tokenizer.json number of {token}", vocabulary.get(token), number)


def _check_weights(folder: Path, known: KnownModel) -> None:
    try:
        with open(folder / "model.safetensors", "rb") as file:
            (length,) = struct.unpack("<Q", file.read(8))
            if length > 10_000_000:
                raise NotThisModel("model.safetensors has no readable header")
            header = json.loads(file.read(length))
    except FileNotFoundError:
        raise NotThisModel("model.safetensors is missing") from None
    except (OSError, ValueError, struct.error) as exc:
        raise NotThisModel(f"model.safetensors cannot be read ({type(exc).__name__})") from None
    header.pop("__metadata__", None)
    wanted = weight_shapes(known)
    found = {name: (entry["dtype"], tuple(entry["shape"])) for name, entry in header.items()}
    for name, shape in wanted.items():
        _expect(f"weight {name}", found.get(name), ("F32", shape))
    unknown = sorted(set(found) - set(wanted) - _UNUSED_WEIGHTS)
    if unknown:
        raise NotThisModel(f"model.safetensors has {len(unknown)} unknown weights, first {unknown[0]}")


def checked_folder(model_name: str, known: KnownModel) -> Path:
    """The folder of ``model_name`` on this disk, checked; ``NotThisModel`` with the reason otherwise."""
    if model_name != known.name:
        raise NotThisModel(f"only {known.name} is known")
    repository = _cache_dir() / f"models--{model_name.replace('/', '--')}"
    try:
        revision = (repository / "refs" / "main").read_text(encoding="utf-8").strip()
    except OSError:
        raise NotThisModel("the model is not on this disk yet") from None
    folder = repository / "snapshots" / revision
    if not revision or not folder.is_dir():
        raise NotThisModel("the model is not on this disk yet")
    for check in (_check_network, _check_steps, _check_tokenizer, _check_weights):
        check(folder, known)
    return folder
