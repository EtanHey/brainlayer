"""bge-large-en-v1.5 on torch alone: the same bytes as sentence_transformers, or the way back to it.

The unmarked tests run a tiny model with invented weights in the real folder layout. The marked
ones compare the real model with sentence_transformers, byte for byte.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from brainlayer import bge_folder, embeddings
from brainlayer.bge_folder import KnownModel, NotThisModel, checked_folder, weight_shapes

NAME = embeddings.DEFAULT_MODEL
WORDS = ["the", "search", "helper", "answers", "note", "##s", "a", "b", "c", "."]
TINY = KnownModel(NAME, hidden=8, layers=3, heads=2, feed_forward=16, vocabulary=104 + len(WORDS))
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


def _save_weights(folder: Path, change=None, known: KnownModel = TINY) -> None:
    import torch
    from safetensors.torch import save_file

    torch.manual_seed(19)
    weights = {name: torch.randn(shape) for name, shape in weight_shapes(known).items()}
    weights["pooler.dense.weight"] = torch.zeros(known.hidden, known.hidden)  # the real file has a pooler nobody uses
    if change is not None:
        change(weights)
    save_file(weights, os.fspath(folder / "model.safetensors"))


def write_model(home: Path, known: KnownModel = TINY) -> Path:
    """An invented model in the cache of this HOME, in the layout of the real one."""
    repository = home / ".cache/huggingface/hub" / f"models--{NAME.replace('/', '--')}"
    (repository / "refs").mkdir(parents=True)
    (repository / "refs/main").write_text("abc")
    folder = repository / "snapshots/abc"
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
    _save_weights(folder, known=known)
    return folder


@pytest.fixture
def folder(monkeypatch) -> Path:
    for name in ("SENTENCE_TRANSFORMERS_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)  # a marked test may run with the real cache exported
    monkeypatch.setattr(bge_folder, "KNOWN", TINY)
    return write_model(Path.home())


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


def _edit(name: str, **changes):
    def edit(folder: Path) -> None:
        path = folder / name
        _write(path, {**json.loads(path.read_text()), **changes})

    return edit


def _edit_tokenizer(part: str, **changes):
    def edit(folder: Path) -> None:
        path = folder / "tokenizer.json"
        content = json.loads(path.read_text())
        content[part].update(changes)
        _write(path, content)

    return edit


def _weights(change):
    return lambda folder: _save_weights(folder, change)


def _half_precision(weights) -> None:
    weights["encoder.layer.1.output.dense.bias"] = weights["encoder.layer.1.output.dense.bias"].half()


def _other_shape(weights) -> None:
    weights["embeddings.LayerNorm.bias"] = weights["embeddings.LayerNorm.bias"][:4].clone()


def _without_normalising(folder: Path) -> None:
    _write(folder / "modules.json", json.loads((folder / "modules.json").read_text())[:2])


def _without_mask_token(folder: Path) -> None:
    content = _tokenizer()
    content["added_tokens"].pop()
    _write(folder / "tokenizer.json", content)


REASONS = {
    "another type": (_edit("config.json", model_type="roberta"), "config.json model_type is 'roberta'"),
    "another activation": (_edit("config.json", hidden_act="relu"), "config.json hidden_act is 'relu'"),
    "more layers": (_edit("config.json", num_hidden_layers=4), "config.json num_hidden_layers is '4'"),
    "another norm epsilon": (_edit("config.json", layer_norm_eps=1e-5), "config.json layer_norm_eps"),
    "relative positions": (_edit("config.json", position_embedding_type="relative_key"), "position_embedding_type"),
    "no config": (lambda folder: (folder / "config.json").unlink(), "config.json is missing"),
    "broken config": (lambda folder: (folder / "config.json").write_text("{"), "config.json cannot be read"),
    "a config that is no object": (lambda folder: _write(folder / "config.json", []), "AttributeError"),
    "an adapter": (lambda folder: _write(folder / "adapter_config.json", {}), "adapter"),
    "no normalising step": (_without_normalising, "modules.json is"),
    "another length cut": (_edit("sentence_bert_config.json", max_seq_length=256), "sentence_bert_config.json is"),
    "a default prompt": (
        _edit("config_sentence_transformers.json", default_prompt_name="query"),
        "config_sentence_transformers.json sets default_prompt_name",
    ),
    "a shorter vector": (_edit("config_sentence_transformers.json", truncate_dim=4), "sets truncate_dim"),
    "mean pooling": (
        _edit("1_Pooling/config.json", pooling_mode_cls_token=False, pooling_mode_mean_tokens=True),
        "pooling is",
    ),
    "two poolings": (_edit("1_Pooling/config.json", pooling_mode_max_tokens=True), "pooling is"),
    "a cased tokenizer": (_edit("tokenizer_config.json", do_lower_case=False), "tokenizer_config.json do_lower_case"),
    "another normalizer": (_edit_tokenizer("normalizer", strip_accents=False), "tokenizer.json normalizer"),
    "another pre-tokenizer": (_edit_tokenizer("pre_tokenizer", type="Whitespace"), "tokenizer.json pre-tokenizer"),
    "another template": (_edit_tokenizer("post_processor", single=[]), "tokenizer.json template"),
    "another tokenizer model": (_edit_tokenizer("model", type="BPE"), "tokenizer.json model"),
    "another vocabulary": (_edit_tokenizer("model", vocab={"[PAD]": 0}), "tokenizer.json vocabulary size"),
    "fewer special tokens": (_without_mask_token, "tokenizer.json added tokens"),
    "no weights file": (lambda folder: (folder / "model.safetensors").unlink(), "model.safetensors is missing"),
    "a cut-off weights file": (
        lambda folder: (folder / "model.safetensors").write_bytes(b"abc"),
        "model.safetensors cannot be read",
    ),
    "not a weights file": (
        lambda folder: (folder / "model.safetensors").write_bytes(b"\xff" * 64),
        "model.safetensors has no readable header",
    ),
    "a missing weight": (
        _weights(lambda weights: weights.pop("encoder.layer.2.output.dense.weight")),
        "weight encoder.layer.2.output.dense.weight is 'None'",
    ),
    "a weight of another shape": (_weights(_other_shape), "weight embeddings.LayerNorm.bias is"),
    "a weight of another precision": (_weights(_half_precision), "weight encoder.layer.1.output.dense.bias is"),
    "an unknown weight": (
        _weights(lambda weights: weights.update({"extra.gate": weights["embeddings.LayerNorm.bias"].clone()})),
        "1 unknown weights, first extra.gate",
    ),
}


@pytest.mark.parametrize("reason", REASONS)
def test_any_difference_loads_the_general_way_and_one_line_says_why(folder, general, caplog, reason):
    change, words = REASONS[reason]
    change(folder)

    with caplog.at_level(logging.WARNING, logger="brainlayer"):
        embeddings.EmbeddingModel(device="cpu")._load_model()

    assert general == [{"model": NAME, "device": "cpu"}]
    lines = [record.getMessage() for record in caplog.records]
    assert len(lines) == 1 and words in lines[0] and NAME in lines[0], lines


def test_a_model_that_is_not_on_the_disk_yet_is_still_downloaded(general, caplog):
    embeddings.EmbeddingModel(device="cpu")._load_model()

    assert general == [{"model": NAME, "device": "cpu"}], "local_files_only would stop the download"
    assert "the model is not on this disk yet" in caplog.text


def test_a_download_without_its_files_counts_as_not_on_the_disk(folder):
    (folder.parents[1] / "refs/main").write_text("another")
    with pytest.raises(NotThisModel, match="not on this disk yet"):
        checked_folder(NAME, TINY)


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
        checked_folder(NAME, TINY)

    monkeypatch.setenv(name, os.fspath(tmp_path / "elsewhere"))
    assert checked_folder(NAME, TINY).is_relative_to(tmp_path / "elsewhere")


def test_the_model_is_found_under_hf_home(folder, tmp_path, monkeypatch):
    os.rename(folder.parents[3], tmp_path / "hf")
    monkeypatch.setenv("HF_HOME", os.fspath(tmp_path / "hf"))
    assert checked_folder(NAME, TINY).is_relative_to(tmp_path / "hf")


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
    texts = ["what pauses", "", " \n ", "שלום עולם", "def f(x):\n    return x[0]\n", "a long note. " * 300]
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
