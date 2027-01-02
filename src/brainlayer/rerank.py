"""Local inference for one pinned Ettin cross-encoder. No Hub or torch import at module scope."""

from __future__ import annotations

import hashlib
import logging
import math
import os
import re
import threading
import time
from bisect import bisect_right
from collections import Counter
from heapq import merge
from itertools import chain
from pathlib import Path

from .bge_folder import _cache_dir

MODEL = "cross-encoder/ettin-reranker-32m-v1"
REVISION = "b33e5ceb5110773ea9cf5e00c9bedc83a8c2afdd"
HASHES = {
    "1_Pooling/config.json": "1abc669193fef51cb822e0449ab0094bc3d2dec748248ab9be3337c05b63129a",
    "2_Dense/config.json": "7b05383c156a6eab3ed8f979fb7377d927f7b74eccb704116cffca12beb781a4",
    "2_Dense/model.safetensors": "ae4d8431b8ed8afeda16dd51608c4cb7e0f810724a91423dbbb867c047285000",
    "3_LayerNorm/config.json": "34c215bb2c779a0f7ee1a80c3b435c4f063e7176a8986c89a6c61c08fcf20692",
    "3_LayerNorm/model.safetensors": "3e8b5ae0d2716b538d0cdd8664bef438f20a09a1b79654fc09f19560197d3274",
    "4_Dense/config.json": "7336df458b11aaeacc6fe0f6eb22273233a77a9ff2c448c11ee04cf20b46086f",
    "4_Dense/model.safetensors": "03aa39279659756a52fb02cd569b97f2d1fb0d8036ab74d45c4736f358389e01",
    "config.json": "a851a8c90dda8258ab60841d26cd68b69ce2e7950cf26cf7e61c8d30f9487cb9",
    "config_sentence_transformers.json": "58704a86e4fe20f511de172ce623498c68991abfa7b330740d642d8e049affb7",
    "model.safetensors": "1fb540f3ad6cd4d4e4c5cfe3be48586f1fd50ae80578f2d430d1b74f5d52d95e",
    "modules.json": "d8394ab6c24cb0fb80229dafb886fac022ff489e757e3e6ed7d69603d5ae5942",
    "sentence_bert_config.json": "3084164002c0bca01b0259c5327123803fce32e660a57feb93184ffead186fc8",
    "tokenizer.json": "28c5e078e4c52aa37cf0e6de1a212878f3dbd58dd1c70466298efe0b6b86db35",
    "tokenizer_config.json": "2b85302525d8c528a9e1fbaea2733472bd00d4755eae881441c8c52b90e2d600",
}


def folder() -> Path:
    return _cache_dir() / ("models--" + MODEL.replace("/", "--")) / "snapshots" / REVISION


_hash_lock = threading.Lock()
_digests: dict[tuple[int, int, int, int], str] = {}


def _digest(path: Path) -> str:
    with _hash_lock, path.open("rb") as stream:
        stat = os.fstat(stream.fileno())
        key = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        if key not in _digests:
            digest = hashlib.sha256()
            while block := stream.read(1024 * 1024):
                digest.update(block)
            _digests[key] = digest.hexdigest()
        return _digests[key]


class WrongHash(ValueError):
    pass


def check(fetch: bool = False) -> Path:
    root = folder()
    if fetch:
        from huggingface_hub import hf_hub_download

        for name in HASHES:
            hf_hub_download(MODEL, name, revision=REVISION, token=False, cache_dir=_cache_dir())
    for name, expected in HASHES.items():
        if _digest(root / name) == expected:
            continue
        if fetch:
            hf_hub_download(MODEL, name, revision=REVISION, token=False, cache_dir=_cache_dir(), force_download=True)
            if _digest(root / name) == expected:
                continue
        raise WrongHash(f"Wrong SHA-256 for {name}")
    return root


_WORD = re.compile(r"\w+")
# Bound tokenizer and regex work even for pasted transcripts. Keep both ends.
_EDGE_CHARS = 16384
# Leave ample space for 256 tokens, but never tokenize a whole pasted transcript per pair.
_QUESTION_CHARS = 2048


def _window_starts(positions, room, last):
    # Both streams are sorted. Visit each start once, preferring the old window on ties.
    context = ((max(0, min(pos - room // 4, last)), False) for pos, _ in positions)
    aligned = ((min(pos, last), True) for pos, _ in positions)
    previous = -1
    for start, extra in merge(chain([(0, False)], context), aligned):
        if start != previous:
            yield start, extra
            previous = start


def _better_passage(weight, extra, best, best_extra):
    return weight > best + 1e-9 or (best_extra and not extra and abs(weight - best) <= 1e-9)


def _best_start(offsets, hits, weights, room):
    """Sweep candidate windows left to right. Each hit enters and leaves once."""
    if len(offsets) <= room:
        return math.fsum(weights[w] for w in dict.fromkeys(w for _, w in hits)), 0, False
    starts = [a for a, _ in offsets]
    positions = [(max(0, bisect_right(starts, char) - 1), word) for char, word in hits]
    counts = Counter()
    left = right = at = 0
    score = 0.0
    best = -1.0
    best_extra = False
    for start, extra in _window_starts(positions, room, len(starts) - room):
        while right < len(positions) and positions[right][0] < start + room:
            word = positions[right][1]
            if not counts[word]:
                score += weights[word]
            counts[word] += 1
            right += 1
        while left < right and positions[left][0] < start:
            word = positions[left][1]
            counts[word] -= 1
            if not counts[word]:
                score -= weights[word]
            left += 1
        if _better_passage(score, extra, best, best_extra):
            best, at, best_extra = score, start, extra
    return best, starts[at] if at else 0, best_extra


def parts(tokenizer, question, texts):
    """Choose a matching passage per note, weighting words by document frequency."""
    question = question[:_EDGE_CHARS]
    want = {w for m in _WORD.finditer(question) if len(w := m.group().casefold()) >= 2}
    selected = []
    regions = []
    frequency = Counter()
    for index, text in enumerate(texts):
        chunks = [text] if len(text) <= 2 * _EDGE_CHARS else [text[:_EDGE_CHARS], text[-_EDGE_CHARS:]]
        selected.append(chunks[0])
        seen = set()
        for chunk in chunks:
            hits = [(m.start(), w) for m in _WORD.finditer(chunk) if (w := m.group().casefold()) in want]
            seen.update(w for _, w in hits)
            if hits:
                regions.append((index, chunk, hits))
        frequency.update(seen)
    weights = {w: math.log1p(len(texts) / count) for w, count in frequency.items()}
    encoded = iter(tokenizer.encode_batch([question] + [chunk for _, chunk, _ in regions], add_special_tokens=False))
    room = max(64, 253 - len(next(encoded).offsets))
    best = [(-1.0, False)] * len(texts)
    for (index, chunk, hits), encoding in zip(regions, encoded):
        weight, offset, extra = _best_start(encoding.offsets, hits, weights, room)
        if _better_passage(weight, extra, *best[index]):
            selected[index] = chunk[offset:]
            best[index] = weight, extra
    return selected


class Scorer:
    def __init__(self, device: str):
        from .embeddings import apply_mps_memory_cap, guard_embedding_model_load

        guard_embedding_model_load(MODEL)
        root = check()
        import torch
        from safetensors.torch import load_file
        from tokenizers import Tokenizer

        if device == "mps":
            apply_mps_memory_cap(torch)
        self.device = device
        self.tokenizer = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.plain = Tokenizer.from_file(str(root / "tokenizer.json"))
        self.plain.no_truncation()
        self.plain.no_padding()
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=50283, pad_token="[PAD]")
        dtype = torch.float16 if device == "mps" else torch.float32

        def load(part):
            return {
                k: v.to(device=device, dtype=dtype) for k, v in load_file(root / part / "model.safetensors").items()
            }

        self.weights = load("")
        self.pool = load("2_Dense")
        self.norm = load("3_LayerNorm")
        self.head = load("4_Dense")
        # Both attention types use the same rotary frequencies. Compute in float32.
        pos = torch.arange(256)
        angles = torch.outer(pos.float(), 1.0 / (160000.0 ** (torch.arange(0, 64, 2).float() / 64)))
        angles = torch.cat((angles, angles), dim=-1)
        self.cos = angles.cos().to(device)
        self.sin = angles.sin().to(device)
        self.local = ((pos[:, None] - pos).abs() <= 64).to(device)

    def score(self, question: str, texts: list[str]) -> list[float]:
        import torch

        if not texts:
            return []
        with torch.inference_mode():
            return self._forward(question, texts)

    def _encode(self, question, texts):
        texts = parts(self.plain, question, texts)
        question = question[:_QUESTION_CHARS]
        return self.tokenizer.encode_batch([(question, t) for t in texts])

    def _forward(self, question, texts):
        import torch
        from torch.nn import functional as F

        encoded = self._encode(question, texts)
        ids = torch.tensor([e.ids for e in encoded], device=self.device)
        valid = torch.tensor([e.attention_mask for e in encoded], device=self.device, dtype=torch.bool)[
            :, None, None, :
        ]
        batch, length = ids.shape
        local = valid & self.local[:length, :length]

        def rotate(x):
            first, second = x.float().chunk(2, dim=-1)
            return (x.float() * self.cos[:length] + torch.cat((-second, first), dim=-1) * self.sin[:length]).to(x.dtype)

        w = self.weights

        def norm(x, key):
            return F.layer_norm(x, (384,), w[key + ".weight"])

        x = norm(F.embedding(ids, w["embeddings.tok_embeddings.weight"]), "embeddings.norm")
        for i in range(10):
            prefix = f"layers.{i}."
            hidden = norm(x, prefix + "attn_norm") if i else x
            qkv = F.linear(hidden, w[prefix + "attn.Wqkv.weight"]).view(batch, length, 3, 6, 64)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
            attn = F.scaled_dot_product_attention(rotate(q), rotate(k), v, attn_mask=local if i % 3 else valid)
            x = x + F.linear(attn.transpose(1, 2).reshape(batch, length, 384), w[prefix + "attn.Wo.weight"])
            a, b = F.linear(norm(x, prefix + "mlp_norm"), w[prefix + "mlp.Wi.weight"]).chunk(2, dim=-1)
            x = x + F.linear(F.gelu(a) * b, w[prefix + "mlp.Wo.weight"])
        cls = norm(x[:, 0], "final_norm")
        pooled = F.gelu(F.linear(cls, self.pool["linear.weight"]))
        pooled = F.layer_norm(pooled, (384,), self.norm["norm.weight"], self.norm["norm.bias"])
        return F.linear(pooled, self.head["linear.weight"], self.head["linear.bias"]).flatten().tolist()


class _Switch:
    def __init__(self):
        self.stamp = None
        self.value = None
        self.error = None
        self.last = True
        self.lock = threading.Lock()

    @staticmethod
    def _stamp(path):
        info = path.stat()
        return (path, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)

    def read(self):
        from .number_mask import env_file_path, setting_in

        name = "BRAINLAYER_RERANK"
        with self.lock:
            path = Path(env_file_path())
            try:
                try:
                    stamp = self._stamp(path)
                except FileNotFoundError:
                    self.stamp = self.value = None
                else:
                    if stamp != self.stamp:
                        value = setting_in(path.read_bytes(), name)
                        if stamp != self._stamp(path):
                            raise OSError("settings changed during read")
                        self.value, self.stamp = value, stamp
            except OSError as exc:
                self.error = type(exc).__name__
                return self.last
            value = os.getenv(name, "") if self.value is None else self.value
            self.last = value.strip().lower() != "off"
            self.error = None
            return self.last


_switch = _Switch()


def enabled() -> bool:
    return _switch.read()


def availability() -> dict[str, str]:
    if not enabled():
        return {"state": "off"}
    try:
        root = folder()
        if not root.is_dir():
            return {"state": "absent"}
        if not all((root / name).is_file() for name in HASHES):
            return {"state": "absent"}
        return {"state": "unchecked"}
    except Exception as exc:
        return {"state": "failed", "cause": type(exc).__name__}


class Resident:
    """Owned by TieredEmbedder. All model transitions run under its lock."""

    def __init__(self, clock=time.monotonic, backoff=0):
        self.clock = clock
        self.backoff = backoff
        self.retry_at = 0.0
        self.mps_retry_at = 0.0
        self.cpu = None
        self.mps = None
        self.failures = {}
        self.logged = set()

    def status(self):
        if not enabled():
            result = {"state": "off"}
        elif self.cpu or self.mps:
            result = {"state": "loaded", "device": "mps" if self.mps else "cpu"}
            for device, failure in self.failures.items():
                result[device + "_failure"] = failure
        elif self.failures:
            result = dict(next(reversed(self.failures.values())))
        else:
            result = availability()
        if _switch.error:
            result["settings_error"] = _switch.error
        return result

    def available(self, device="cpu"):
        if not enabled():
            return False
        if device == "mps":
            return self.clock() >= self.mps_retry_at and (
                self.mps is not None or self.cpu is not None or availability()["state"] != "absent"
            )
        return self.clock() >= self.retry_at and (self.cpu is not None or availability()["state"] != "absent")

    def warm(self, device):
        if not self.available(device):
            return
        if device == "mps" and self.mps is not None:
            return
        try:
            # Trigger first-use kernels before a real question reaches the helper.
            from .search_repo import _RERANK_CLOSEST, _RERANK_MERGED

            self.score(device, "orchard", ["green tree " * 130] * (_RERANK_MERGED + _RERANK_CLOSEST), warming=True)
        except Exception:
            # score recorded the failure. Embedding must remain available.
            return

    def score(self, device, question, texts, *, warming=False):
        phase = "load"
        try:
            model = self.mps if device == "mps" else self.cpu
            if model is None:
                model = Scorer(device)
            phase = "warmup" if warming else "score"
            scores = model.score(question, texts)
            if len(scores) != len(texts) or not all(map(math.isfinite, scores)):
                raise ValueError("Invalid reranker scores")
        except Exception as exc:
            cause = f"{phase} {type(exc).__name__}"
            self.failures[device] = {"state": "failed", "cause": cause, "device": device}
            if device == "mps":
                self.mps = None
                self.mps_retry_at = self.clock() + self.backoff
            else:
                self.retry_at = self.clock() + self.backoff
                self.cpu = None
            if cause not in self.logged:
                self.logged.add(cause)
                logging.getLogger(__name__).warning("Local reranking unavailable (%s)", cause)
            if device == "mps" and not warming and self.cpu is not None:
                return self.score("cpu", question, texts)
            raise
        if device == "mps":
            self.mps = model
        else:
            self.cpu = model
        self.failures.pop(device, None)
        return scores
