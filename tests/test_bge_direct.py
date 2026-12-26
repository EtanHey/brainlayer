"""bge-large-en-v1.5 on torch alone: the same bytes as sentence_transformers, or the way back to it.

The unmarked tests run a tiny model with invented weights in the real folder layout. The marked
ones compare the real model with sentence_transformers, byte for byte.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import threading
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from brainlayer import bge_folder, embeddings
from brainlayer.bge_folder import KnownModel, NotThisModel, checked_folder

NAME = embeddings.DEFAULT_MODEL
WORDS = ["the", "search", "helper", "answers", "note", "##s", "a", "b", "c", "."]
TEXTS = ["the helper answers", "", "   ", "notes " * 700, "a b c.", "the search helper answers notes. " * 9]


def _write(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content), encoding="utf-8")


def _vocabulary() -> dict[str, int]:
    special = {number: token for token, number in (("[PAD]", 0), ("[UNK]", 100), ("[CLS]", 101), ("[SEP]", 102))}
    special[103] = "[MASK]"
    names = [special.get(number, f"[unused{number}]") for number in range(104)] + WORDS
    return {name: number for number, name in enumerate(names)}


def _tokenizer() -> dict:
    vocabulary = _vocabulary()
    flags = {"single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True}
    special = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")

    def piece(name: str) -> dict:
        return {"SpecialToken": {"id": name, "type_id": 0}}

    one = [piece("[CLS]"), {"Sequence": {"id": "A", "type_id": 0}}, piece("[SEP]")]
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [{"id": vocabulary[token], "content": token, **flags} for token in special],
        "normalizer": {
            "type": "BertNormalizer",
            "clean_text": True,
            "handle_chinese_chars": True,
            "strip_accents": None,
            "lowercase": True,
        },
        "pre_tokenizer": {"type": "BertPreTokenizer"},
        "post_processor": {
            "type": "TemplateProcessing",
            "single": one,
            "pair": [*one, {"Sequence": {"id": "B", "type_id": 1}}, {"SpecialToken": {"id": "[SEP]", "type_id": 1}}],
            "special_tokens": {
                token: {"id": token, "ids": [vocabulary[token]], "tokens": [token]} for token in ("[CLS]", "[SEP]")
            },
        },
        "decoder": {"type": "WordPiece", "prefix": "##", "cleanup": True},
        "model": {
            "type": "WordPiece",
            "unk_token": "[UNK]",
            "continuing_subword_prefix": "##",
            "max_input_chars_per_word": 100,
            "vocab": vocabulary,
        },
    }


SIZES = {"hidden": 8, "layers": 3, "heads": 2, "feed_forward": 16, "vocabulary": 104 + len(WORDS)}
# ``write_model`` fills in the hashes of what it writes.
TINY = KnownModel(NAME, revision="a19" * 13 + "0", files={}, weights_sha256="", weights_bytes=0, **SIZES)


def _save_weights(folder: Path, known: KnownModel) -> None:
    import torch
    from safetensors.torch import save_file

    from brainlayer.bge_direct import _Network

    torch.manual_seed(19)
    with torch.device("meta"):
        names = _Network(known).state_dict()
    weights = {name: torch.randn(weight.shape) for name, weight in names.items()}
    weights["pooler.dense.weight"] = torch.zeros(known.hidden, known.hidden)  # the real file has a pooler nobody uses
    save_file(weights, os.fspath(folder / "model.safetensors"))


def _into_the_cache(folder: Path) -> dict[str, tuple[str, int]]:
    """Move every file among the blobs and leave a link, as a download does: its SHA-256 and size."""
    blobs, files = folder.parents[1] / "blobs", {}
    blobs.mkdir()
    for path in [path for path in sorted(folder.rglob("*")) if path.is_file()]:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        files[path.relative_to(folder).as_posix()] = (digest, path.stat().st_size)
        path.rename(blobs / digest)
        path.symlink_to(os.path.relpath(blobs / digest, path.parent))
    return files


def write_model(home: Path, known: KnownModel = TINY) -> tuple[Path, KnownModel]:
    """An invented model in the cache of this HOME, in the layout of the real one, and its hashes."""
    repository = home / ".cache/huggingface/hub" / f"models--{NAME.replace('/', '--')}"
    (repository / "refs").mkdir(parents=True)
    (repository / "refs/main").write_text(known.revision)
    folder = repository / "snapshots" / known.revision
    _write(
        folder / "config.json",
        {
            "architectures": ["BertModel"],
            "model_type": "bert",
            "hidden_act": "gelu",
            "hidden_size": known.hidden,
            "num_hidden_layers": known.layers,
            "num_attention_heads": known.heads,
            "intermediate_size": known.feed_forward,
            "vocab_size": known.vocabulary,
            "type_vocab_size": 2,
            "max_position_embeddings": 512,
            "pad_token_id": 0,
            "layer_norm_eps": 1e-12,
            "torch_dtype": "float32",
            "position_embedding_type": "absolute",
        },
    )
    kinds = (("", "Transformer"), ("1_Pooling", "Pooling"), ("2_Normalize", "Normalize"))
    _write(
        folder / "modules.json",
        [
            {"idx": i, "name": str(i), "path": path, "type": f"sentence_transformers.models.{kind}"}
            for i, (path, kind) in enumerate(kinds)
        ],
    )
    _write(folder / "sentence_bert_config.json", {"max_seq_length": 512, "do_lower_case": True})
    _write(folder / "config_sentence_transformers.json", {"__version__": {"pytorch": "1.13.0"}})
    _write(
        folder / "1_Pooling/config.json",
        {"word_embedding_dimension": known.hidden, "pooling_mode_cls_token": True, "pooling_mode_mean_tokens": False},
    )
    _write(
        folder / "tokenizer_config.json",
        {
            "tokenizer_class": "BertTokenizer",
            "do_lower_case": True,
            "strip_accents": None,
            "tokenize_chinese_chars": True,
            "model_max_length": 512,
            "cls_token": "[CLS]",
            "sep_token": "[SEP]",
            "pad_token": "[PAD]",
            "unk_token": "[UNK]",
            "mask_token": "[MASK]",
        },
    )
    _write(folder / "tokenizer.json", _tokenizer())
    _write(folder / "special_tokens_map.json", {"cls_token": "[CLS]", "sep_token": "[SEP]", "pad_token": "[PAD]"})
    (folder / "vocab.txt").write_text("\n".join(_vocabulary()) + "\n", encoding="utf-8")
    _save_weights(folder, known)
    files = _into_the_cache(folder)
    digest, size = files.pop("model.safetensors")
    (folder / "README.md").write_text("nobody reads this one")
    hashes = {name: digest for name, (digest, _) in files.items()}
    return folder, dataclasses.replace(known, files=hashes, weights_sha256=digest, weights_bytes=size)


@pytest.fixture
def folder(monkeypatch) -> Path:
    for name in ("SENTENCE_TRANSFORMERS_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)  # a marked test may run with the real cache exported
    path, known = write_model(Path.home())
    monkeypatch.setattr(bge_folder, "KNOWN", known)
    monkeypatch.setattr(bge_folder, "_damaged", False)
    return path


@pytest.fixture
def general(monkeypatch) -> list[dict]:
    """sentence_transformers as a stand-in that records every load; these tests may load a model."""
    loads: list[dict] = []

    class SentenceTransformer:
        def __init__(self, model_name, **options):
            loads.append({"model": model_name, **options})

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = SentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.delenv(embeddings.FORBID_MODEL_LOAD_ENV, raising=False)
    return loads


# --- the way back ---------------------------------------------------------------------------------


def _loads_the_general_way(general, caplog) -> str:
    """Load the model; the one line that says why it went the general way."""
    with caplog.at_level(logging.WARNING, logger="brainlayer"):
        embeddings.EmbeddingModel(device="cpu")._load_model()

    assert general == [{"model": NAME, "device": "cpu"}]
    (line,) = [record.getMessage() for record in caplog.records]
    assert NAME in line
    return line


def test_another_revision_loads_the_general_way(folder, general, caplog):
    other = folder.with_name("b20" * 13 + "0")  # a download puts it beside the known one
    shutil.copytree(folder, other, symlinks=True)
    (folder.parents[1] / "refs/main").write_text(other.name)

    assert f"revision '{other.name}', not {TINY.revision}" in _loads_the_general_way(general, caplog)


FILES = sorted(bge_folder.KNOWN.files)


def test_the_invented_model_has_the_files_of_the_real_one(folder):
    assert sorted(bge_folder.KNOWN.files) == FILES


@pytest.mark.parametrize("name", FILES)
def test_the_known_revision_with_one_file_edited_loads_the_general_way(folder, general, caplog, name):
    with open(folder / name, "a", encoding="utf-8") as file:
        file.write(" ")

    assert f"{name} is not the published file" in _loads_the_general_way(general, caplog)


@pytest.mark.parametrize("name", FILES)
def test_the_known_revision_with_one_link_into_nowhere_loads_the_general_way(folder, general, caplog, name):
    (folder / name).resolve().unlink()

    assert f"{name} cannot be read (FileNotFoundError)" in _loads_the_general_way(general, caplog)


CLS_ID = {"id": "[CLS]", "ids": [100], "tokens": ["[CLS]"]}
# With the revision kept: sentence_transformers follows these, or may in some version, and
# ``bge_direct`` would ignore them. The two reviews of #2045 found them.
CHANGED_SETTINGS = {
    "mean pooling": ("1_Pooling/config.json", ["pooling_mode_mean_tokens"], True),
    "no normalising": ("modules.json", [2, "type"], "sentence_transformers.models.Dropout"),
    "upper case kept": ("tokenizer_config.json", ["do_lower_case"], False),
    "a shorter cut": ("sentence_bert_config.json", ["max_seq_length"], 256),
    "a prompt": ("config_sentence_transformers.json", ["default_prompt_name"], "query"),
    "half precision": ("config.json", ["dtype"], "float16"),
    "double precision": ("config.json", ["dtype"], "float64"),
    "another attention": ("config.json", ["attn_implementation"], "eager"),
    "padding on the left": ("tokenizer_config.json", ["padding_side"], "left"),
    "cutting on the left": ("tokenizer_config.json", ["truncation_side"], "left"),
    "special tokens split": ("tokenizer_config.json", ["split_special_tokens"], True),
    "more special tokens": ("tokenizer_config.json", ["additional_special_tokens"], ["note"]),
    "its own cut": ("tokenizer.json", ["truncation"], {"max_length": 8, "stride": 0}),
    "its own padding": ("tokenizer.json", ["padding"], {"pad_id": 1, "direction": "Left"}),
    "another id for [CLS]": ("tokenizer.json", ["post_processor", "special_tokens", "[CLS]"], CLS_ID),
    "another kind of model": ("config_sentence_transformers.json", ["model_type"], "SparseEncoder"),
    "another input to normalise": ("2_Normalize/config.json", ["module_input_name"], "token_embeddings"),
    "an adapter": ("adapter_config.json", ["peft_type"], "LORA"),
}


@pytest.mark.parametrize("change", CHANGED_SETTINGS)
def test_the_known_revision_with_a_changed_setting_loads_the_general_way(folder, general, caplog, change):
    name, keys, value = CHANGED_SETTINGS[change]
    content = json.loads((folder / name).read_text()) if (folder / name).exists() else {}
    part = content
    for key in keys[:-1]:
        part = part[key]
    part[keys[-1]] = value
    _write(folder / name, content)

    line = _loads_the_general_way(general, caplog)
    assert f"{name} is not the published file" in line or f"{name} is not one of the published files" in line


# Everything the publisher has in this revision (huggingface.co file list, read 26 Dec 2026). A first
# load through sentence_transformers fetches a part of it, ``snapshot_download`` all of it.
COMPLETE = {*FILES, "model.safetensors", "README.md", ".gitattributes", "pytorch_model.bin", "onnx/model.onnx"}


def _complete_download(folder: Path) -> None:
    for name in COMPLETE:
        if not (folder / name).exists():
            (folder / name).parent.mkdir(exist_ok=True)
            (folder / name).write_bytes(b"sentence_transformers does not read this one")
    assert {path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file()} == COMPLETE


def test_a_complete_download_loads_the_short_way(folder, general, caplog):
    _complete_download(folder)

    assert type(embeddings.EmbeddingModel(device="cpu")._load_model()).__name__ == "DirectBGE"
    assert general == [] and caplog.records == []


@pytest.mark.parametrize(
    "name", ["adapter_model.safetensors", "onnx/config.json", "pytorch_model.bin.index.json", ".x"]
)
def test_a_complete_download_with_one_unknown_file_loads_the_general_way(folder, general, caplog, name):
    _complete_download(folder)
    (folder / name).write_text("{}")

    assert f"{name} is not one of the published files" in _loads_the_general_way(general, caplog)


def test_a_folder_that_is_a_link_loads_the_general_way(folder, general, caplog, tmp_path):
    (folder / "2_Normalize").symlink_to(tmp_path)
    assert "2_Normalize is not one of the published files" in _loads_the_general_way(general, caplog)


def _replace_weights(folder: Path, content: bytes, name: str) -> None:
    blob = folder.parents[1] / "blobs" / name
    blob.write_bytes(content)
    (folder / "model.safetensors").unlink()
    (folder / "model.safetensors").symlink_to(blob)


def _copy_instead_of_link(folder: Path) -> None:
    content = (folder / "model.safetensors").read_bytes()
    (folder / "model.safetensors").unlink()
    (folder / "model.safetensors").write_bytes(content)


def _same_size(folder: Path) -> bytes:
    return b"\xff" * (folder / "model.safetensors").stat().st_size


WEIGHTS_FILES = {
    "gone": (lambda folder: (folder / "model.safetensors").unlink(), "model.safetensors is not a link"),
    "a link into nowhere": (
        lambda folder: (folder / "model.safetensors").resolve().unlink(),
        "model.safetensors is not a link to a file of the cache (FileNotFoundError)",
    ),
    "a copy, not a link": (_copy_instead_of_link, "model.safetensors is not a link"),
    "another name": (lambda folder: _replace_weights(folder, _same_size(folder), "b" * 64), "named bbbbbbbbbbbb"),
    "half a download": (
        lambda folder: os.truncate(folder / "model.safetensors", 64),
        "model.safetensors is not the published file: 64 bytes",
    ),
    "right name and size, no weights inside": (
        lambda folder: (folder / "model.safetensors").write_bytes(_same_size(folder)),
        "SafetensorError",
    ),
}


@pytest.mark.parametrize("weights", WEIGHTS_FILES)
def test_the_known_revision_with_other_weights_loads_the_general_way(folder, general, caplog, weights):
    change, words = WEIGHTS_FILES[weights]
    change(folder)

    assert words in _loads_the_general_way(general, caplog)


def test_a_model_that_is_not_on_the_disk_yet_is_still_downloaded(general, caplog):
    embeddings.EmbeddingModel(device="cpu")._load_model()

    assert general == [{"model": NAME, "device": "cpu"}], "local_files_only would stop the download"
    assert "the model is not on this disk yet" in caplog.text


def test_another_model_name_loads_the_general_way(folder, general, caplog):
    embeddings.EmbeddingModel("BAAI/bge-small-en-v1.5", device="cpu")._load_model()

    assert general == [{"model": "BAAI/bge-small-en-v1.5", "device": "cpu"}]
    assert f"only {NAME} is known" in caplog.text


def test_an_error_while_loading_goes_the_general_way(folder, general, caplog, monkeypatch):
    from brainlayer import bge_direct

    def broken(*_args):
        raise ImportError("No module named 'safetensors'")

    monkeypatch.setattr(bge_direct, "DirectBGE", broken)
    embeddings.EmbeddingModel(device="cpu")._load_model()

    assert general == [{"model": NAME, "device": "cpu"}]
    assert "ImportError: No module named 'safetensors'" in caplog.text


@pytest.mark.parametrize("name", ["SENTENCE_TRANSFORMERS_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"])
def test_the_model_is_found_where_a_setting_puts_the_cache(folder, tmp_path, monkeypatch, name):
    os.rename(folder.parents[2], tmp_path / "elsewhere")
    with pytest.raises(NotThisModel, match="not on this disk yet"):
        checked_folder(NAME, bge_folder.KNOWN)

    monkeypatch.setenv(name, os.fspath(tmp_path / "elsewhere"))
    assert checked_folder(NAME, bge_folder.KNOWN).is_relative_to(tmp_path / "elsewhere")


def test_the_model_is_found_under_hf_home(folder, tmp_path, monkeypatch):
    os.rename(folder.parents[3], tmp_path / "hf")
    monkeypatch.setenv("HF_HOME", os.fspath(tmp_path / "hf"))
    assert checked_folder(NAME, bge_folder.KNOWN).is_relative_to(tmp_path / "hf")


# --- the short way keeps what embeddings.py promises ----------------------------------------------


def test_the_known_folder_loads_without_sentence_transformers(folder, general, caplog):
    model = embeddings.EmbeddingModel(device="cpu")
    vector = model.embed_query("the helper")

    assert general == [] and caplog.records == []
    assert len(vector) == 8 and abs(sum(x * x for x in vector) - 1) < 1e-5
    assert NAME in embeddings._loaded_model_names


def test_the_guard_against_model_loads_holds(folder):
    with pytest.raises(RuntimeError, match="[Ee]mbedding"):
        embeddings.EmbeddingModel(device="cpu")._load_model()


def test_the_guard_holds_for_the_model_itself(folder):
    from brainlayer.bge_direct import DirectBGE

    with pytest.raises(RuntimeError, match=embeddings.FORBID_MODEL_LOAD_ENV):
        DirectBGE(folder, "cpu", TINY)


def test_the_memory_cap_is_set_before_the_weights_load(folder, general, monkeypatch):
    from brainlayer import bge_direct

    order = []
    monkeypatch.setattr(embeddings, "apply_mps_memory_cap", lambda: order.append("cap"))
    monkeypatch.setattr(bge_direct, "DirectBGE", lambda _folder, device, _known: order.append(device) or object())

    embeddings.EmbeddingModel(device="mps")._load_model()
    assert order == ["cap", "mps"]


def test_a_batch_over_the_memory_cap_is_split(folder, general, monkeypatch):
    model = embeddings.EmbeddingModel(device="cpu")
    direct = model._load_model()
    whole = model.embed_texts(TEXTS[:4], 1)
    sizes, encode_batch = [], direct._encode_batch

    def capped(texts):
        sizes.append(len(texts))
        if len(texts) > 2:
            raise RuntimeError("MPS backend out of memory (MPS allocated: 1 GB)")
        return encode_batch(texts)

    monkeypatch.setattr(direct, "_encode_batch", capped)
    monkeypatch.setattr(embeddings, "_empty_mps_cache", lambda: None)
    model._resolved_device = "mps"

    np.testing.assert_allclose(model.embed_texts(TEXTS[:4], 16), whole, atol=1e-5)
    assert sizes == [4, 2, 2]


def test_a_reload_after_an_unload_gives_the_same_bytes(folder, general, monkeypatch):
    model = embeddings.EmbeddingModel(device="cpu")
    before = model.embed_texts(TEXTS, 16)
    assert model.unload() and not model.loaded

    assert model.embed_texts(TEXTS, 16) == before
    assert general == []


def test_vectors_come_back_in_the_order_of_the_texts(folder, general):
    direct = embeddings.EmbeddingModel(device="cpu")._load_model()
    alone = np.concatenate([direct.encode([text]) for text in TEXTS])

    for batch_size in (1, 2, 16):
        np.testing.assert_allclose(direct.encode(TEXTS, batch_size=batch_size), alone, atol=1e-5)
    assert len(direct.encode([])) == 0


def test_a_text_is_cut_at_512_tokens(folder, general):
    direct = embeddings.EmbeddingModel(device="cpu")._load_model()
    long, cut = "note " * 900, "note " * 510  # [CLS] and [SEP] are the other two

    assert direct.encode([long]).tobytes() == direct.encode([cut]).tobytes()
    assert direct.encode([long]).tobytes() != direct.encode(["note " * 509]).tobytes()


def test_a_batch_pauses_before_every_layer_and_keeps_every_byte(folder, general):
    """#2035 on this network: searches get in between the layers, and nobody's vector changes."""
    model = embeddings.EmbeddingModel(device="cpu")
    plain, question = model.embed_texts(TEXTS, 16), model.embed_query("search")
    nested = []

    paused = model.embed_texts(TEXTS, 16, between_steps=lambda: nested.append(model.embed_query("search")))

    assert paused == plain
    assert nested == [question] * TINY.layers
    model.embed_texts(TEXTS, 16)
    assert len(nested) == TINY.layers, "the hooks must be gone after the batch"


def test_an_abandoned_batch_leaves_the_model_usable(folder, general):
    model = embeddings.EmbeddingModel(device="cpu")
    plain = model.embed_texts(TEXTS, 16)

    def leave():
        raise ConnectionError("the client left")

    with pytest.raises(RuntimeError, match="Failed to embed text batch"):
        model.embed_texts(TEXTS, 16, between_steps=leave)
    assert model.embed_texts(TEXTS, 16) == plain


# --- damaged weights ------------------------------------------------------------------------------


def _check_weights() -> None:
    """On a thread of its own, as in the helper."""
    thread = threading.Thread(target=bge_folder.check_weights)
    thread.start()
    thread.join(30)
    assert not thread.is_alive()


def _damage(folder: Path) -> None:
    """Other numbers in one weight: every name, shape and size stays."""
    with open(folder / "model.safetensors", "r+b") as file:
        file.seek(-64, os.SEEK_END)
        file.write(b"\x00\x00\x80\x3f" * 16)


def test_damaged_weights_answer_searches_but_embed_no_passage(folder, general, caplog, monkeypatch):
    _damage(folder)
    model = embeddings.EmbeddingModel(device="cpu")
    assert len(model.embed_texts(["a note"])) == 1, "nobody knows yet"
    _check_weights()

    assert "is damaged" in caplog.text and general == []
    assert len(model.embed_query("the helper")) == 8
    with pytest.raises(RuntimeError, match="model.safetensors of .* is damaged"):
        model.embed_texts(["a note"])

    monkeypatch.setattr(bge_folder, "_damaged", False)  # another process, which never hashed the file
    with pytest.raises(RuntimeError, match="model.safetensors of .* is damaged"):
        embeddings.EmbeddingModel(device="cpu").embed_texts(["a note"])


def test_a_new_download_is_trusted_by_a_new_process_only(folder, general, monkeypatch):
    good = (folder / "model.safetensors").read_bytes()
    _damage(folder)
    _check_weights()
    model = embeddings.EmbeddingModel(device="cpu")
    with pytest.raises(RuntimeError, match="is damaged"):
        model.embed_texts(["a note"])

    (folder / "model.safetensors").resolve().unlink()
    (folder / "model.safetensors").resolve().write_bytes(good)
    with pytest.raises(RuntimeError, match="is damaged"):
        model.embed_texts(["a note"])  # it still holds the weights it loaded before

    monkeypatch.setattr(bge_folder, "_damaged", False)
    _check_weights()
    assert len(embeddings.EmbeddingModel(device="cpu").embed_texts(["a note"])) == 1


def test_a_process_that_only_found_the_mark_refuses_after_a_new_download_too(folder, general, monkeypatch):
    good = (folder / "model.safetensors").read_bytes()
    _damage(folder)
    _check_weights()
    monkeypatch.setattr(bge_folder, "_damaged", False)  # another process: it loads the bad weights,
    model = embeddings.EmbeddingModel(device="cpu")
    model.embed_query("the helper")
    _check_weights()  # finds the mark, and has embedded no passage yet when the new file arrives

    (folder / "model.safetensors").resolve().unlink()
    (folder / "model.safetensors").resolve().write_bytes(good)
    with pytest.raises(RuntimeError, match="is damaged"):
        model.embed_texts(["a note"])


def test_intact_weights_are_hashed_once_per_file(folder, monkeypatch):
    hashed, file_digest = [], hashlib.file_digest
    monkeypatch.setattr(hashlib, "file_digest", lambda file, name: hashed.append(name) or file_digest(file, name))
    _check_weights()
    _check_weights()
    assert len(hashed) == 1

    os.utime((folder / "model.safetensors").resolve(), (1, 1))
    _check_weights()
    assert len(hashed) == 2 and not bge_folder._damaged


def test_the_check_keeps_the_priority_of_its_thread(folder, monkeypatch):
    lowered = []
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(os, "setpriority", lambda *args: lowered.append(args))
    _check_weights()
    assert bge_folder._result(folder / "model.safetensors", "intact").exists() and lowered == []


def test_no_code_lowers_one_thread_of_a_process():
    """Such a thread can stop with Python's lock in its hands, and every search waits for it (26 Dec 2026)."""
    root, found = Path(__file__).resolve().parents[1], []
    lowers_a_thread = re.compile(r"setpriority\(\s*3\b|PRIO_DARWIN_THREAD|pthread_set_qos_class_self_np")
    assert lowers_a_thread.search("os.setpriority(3, 0, 0x1000)")
    for path in (path for name in ("src", "scripts", "hooks") for path in (root / name).rglob("*.py")):
        if lowers_a_thread.search(path.read_text(encoding="utf-8")):
            found.append(path.relative_to(root).as_posix())
    assert found == []


def test_the_helper_checks_the_weights_once_after_its_first_answer(tmp_path, monkeypatch):
    from brainlayer.brainbar_hybrid_helper import HybridSearchHelper

    events = []

    class Connection:
        def sendall(self, _payload):
            events.append("answer")

    helper = HybridSearchHelper(tmp_path / "h.sock", tmp_path / "invented.db")
    monkeypatch.setattr(helper, "_dispatch_with_deadline", lambda _request, _conn: {"ok": True})
    monkeypatch.setattr(bge_folder, "check_weights", lambda: events.append("check"))
    for method in ("status", "brain_search", "brain_search"):
        helper._answer(Connection(), {"method": method})
        for thread in threading.enumerate():
            if thread.name == "brainlayer-check-weights":
                thread.join(10)
    assert events == ["answer", "answer", "check", "answer"]


# --- against sentence_transformers ----------------------------------------------------------------


def _general_model(folder: Path, device: str):
    import sentence_transformers

    return sentence_transformers.SentenceTransformer(os.fspath(folder), device=device, local_files_only=True)


@pytest.mark.embedding_model
def test_the_tiny_model_has_the_bytes_of_sentence_transformers(folder):
    direct, general = embeddings.EmbeddingModel(device="cpu")._load_model(), _general_model(folder, "cpu")

    assert type(direct).__name__ == "DirectBGE"
    for batch_size in (1, 2, 16):
        ours = direct.encode(TEXTS, batch_size=batch_size)
        theirs = general.encode(TEXTS, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        assert ours.dtype == theirs.dtype and ours.tobytes() == theirs.tobytes(), f"batches of {batch_size}"


@pytest.fixture
def real_folder(monkeypatch) -> Path:
    """The downloaded model of whoever runs the tests; HOME hides it from every other test."""
    if not (os.environ.get("HF_HOME") or os.environ.get("HF_HUB_CACHE")):
        home = Path(os.environ["BRAINLAYER_TEST_PROTECTED_HOME"])
        monkeypatch.setenv("HF_HOME", os.fspath(home / ".cache/huggingface"))
    return checked_folder(NAME, bge_folder.KNOWN)


@pytest.mark.embedding_model
def test_the_real_model_has_the_bytes_of_sentence_transformers(real_folder):
    texts = [
        "what pauses",
        "",
        " \n ",
        "שלום עולם",
        "the [MASK] answers [SEP]",
        "ΟΔΟΣ",
        "def f(x):\n    return x[0]\n",
        "a long note. " * 300,
    ]
    device = "cpu"
    direct, general = embeddings.EmbeddingModel(device=device)._load_model(), _general_model(real_folder, device)

    assert type(direct).__name__ == "DirectBGE"
    for batch_size in (1, 2, 16):
        ours = direct.encode(texts, batch_size=batch_size)
        theirs = general.encode(texts, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=False)
        assert ours.tobytes() == theirs.tobytes(), f"batches of {batch_size}"


@pytest.mark.embedding_model
def test_the_real_model_keeps_every_byte_when_a_batch_pauses(real_folder):
    """The #2035 check of test_search_during_passage_batch, on the short way and on each device."""
    notes = [f"note {i} about paused batches. " * (1 + (i * 11) % 60) for i in range(16)]
    for device in sorted({"cpu", embeddings.default_device()}):
        model = embeddings.EmbeddingModel(device=device)
        assert type(model._load_model()).__name__ == "DirectBGE"
        plain, question = model.embed_texts(notes, 16), model.embed_query("what pauses")
        nested = []
        paused = model.embed_texts(notes, 16, between_steps=lambda: nested.append(model.embed_query("what pauses")))
        assert paused == plain and nested == [question] * 24
        model.unload()
