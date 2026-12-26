"""bge-large-en-v1.5 on torch and the tokenizer library, without ``sentence_transformers``.

Importing ``sentence_transformers`` brings in transformers, scipy, sklearn and sympy: 2 to 3 seconds
before the search helper can answer its first question. This module reads the same files and runs the
same torch operations, in the same order and on the same shapes, so its vectors can be compared with
every stored one. ``bge_folder.checked_folder`` decides whether it may be used.

It keeps the part of the ``SentenceTransformer`` interface that ``embeddings.py`` uses: ``encode``,
``device``, and ``model[0].auto_model.encoder.layer``, whose layers a passage batch pauses between.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer
from torch import nn

from .bge_folder import MAX_TOKENS, NORM_EPSILON, PAD_ID, PAD_TOKEN, KnownModel
from .embeddings import guard_embedding_model_load


# torch fills a new layer with random numbers. Here every weight comes from the file, and only
# imagining that step (the network is built without memory) would import 0.2 s more of torch.
class _Linear(nn.Linear):
    def reset_parameters(self) -> None:
        pass


class _LayerNorm(nn.LayerNorm):
    def reset_parameters(self) -> None:
        pass


class _Embedding(nn.Embedding):
    def reset_parameters(self) -> None:
        pass


# The attribute names below are the weight names in the model file.


class _Embeddings(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.word_embeddings = _Embedding(known.vocabulary, known.hidden)
        self.position_embeddings = _Embedding(MAX_TOKENS, known.hidden)
        self.token_type_embeddings = _Embedding(known.token_types, known.hidden)
        self.LayerNorm = _LayerNorm(known.hidden, eps=NORM_EPSILON)

    def forward(self, token_ids: torch.Tensor, type_ids: torch.Tensor) -> torch.Tensor:
        positions = torch.arange(token_ids.shape[1], device=token_ids.device)[None, :]
        embedded = self.word_embeddings(token_ids) + self.token_type_embeddings(type_ids)
        return self.LayerNorm(embedded + self.position_embeddings(positions))


class _SelfAttention(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.heads = known.heads
        self.query = _Linear(known.hidden, known.hidden)
        self.key = _Linear(known.hidden, known.hidden)
        self.value = _Linear(known.hidden, known.hidden)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        batch, length, size = hidden.shape
        heads = (batch, length, self.heads, size // self.heads)
        attended = F.scaled_dot_product_attention(
            self.query(hidden).view(heads).transpose(1, 2),
            self.key(hidden).view(heads).transpose(1, 2),
            self.value(hidden).view(heads).transpose(1, 2),
            attn_mask=mask,
            scale=heads[-1] ** -0.5,
        )
        return attended.transpose(1, 2).contiguous().reshape(batch, length, size)


class _AddAndNorm(nn.Module):
    def __init__(self, size: int, known: KnownModel) -> None:
        super().__init__()
        self.dense = _Linear(size, known.hidden)
        self.LayerNorm = _LayerNorm(known.hidden, eps=NORM_EPSILON)

    def forward(self, hidden: torch.Tensor, before: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(self.dense(hidden) + before)


class _Attention(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.self = _SelfAttention(known)
        self.output = _AddAndNorm(known.hidden, known)


class _Intermediate(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.dense = _Linear(known.hidden, known.feed_forward)


class _Layer(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.attention = _Attention(known)
        self.intermediate = _Intermediate(known)
        self.output = _AddAndNorm(known.feed_forward, known)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
        hidden = self.attention.output(self.attention.self(hidden, mask), hidden)
        return self.output(F.gelu(self.intermediate.dense(hidden)), hidden)


class _Encoder(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.layer = nn.ModuleList(_Layer(known) for _ in range(known.layers))


class _Network(nn.Module):
    def __init__(self, known: KnownModel) -> None:
        super().__init__()
        self.embeddings = _Embeddings(known)
        self.encoder = _Encoder(known)

    def forward(self, token_ids: torch.Tensor, type_ids: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
        """One unit vector per text: the last hidden state of its first token, normalised."""
        hidden = self.embeddings(token_ids, type_ids)
        mask = None
        if not kept.all():
            batch, length = kept.shape
            mask = kept.bool()[:, None, None, :].expand(batch, -1, length, length)
        for layer in self.encoder.layer:
            hidden = layer(hidden, mask)
        # contiguous: normalising a strided view differs in the last bit on the graphics chip.
        return F.normalize(hidden[:, 0].contiguous(), p=2, dim=-1)


class _Transformer:
    def __init__(self, network: _Network, tokenizer) -> None:
        self.auto_model = network
        self.tokenizer = tokenizer


class DirectBGE:
    """The loaded model."""

    def __init__(self, folder: Path, device: str, known: KnownModel):
        guard_embedding_model_load(known.name)
        tokenizer = Tokenizer.from_file(os.fspath(folder / "tokenizer.json"))
        tokenizer.enable_truncation(MAX_TOKENS)
        tokenizer.enable_padding(pad_id=PAD_ID, pad_token=PAD_TOKEN)

        with torch.device("meta"):
            network = _Network(known)
        with safe_open(os.fspath(folder / "model.safetensors"), framework="pt", device="cpu") as weights:
            # assign: on the processor the weights stay a clean mapping of the file.
            network.load_state_dict({name: weights.get_tensor(name) for name in network.state_dict()}, assign=True)
        self.device = torch.device(device)
        self._transformer = _Transformer(network.requires_grad_(False).to(self.device), tokenizer)

    def __getitem__(self, index: int) -> _Transformer:
        return (self._transformer,)[index]

    @torch.inference_mode()
    def _encode_batch(self, texts: list[str]) -> np.ndarray:
        tokens = self._transformer.tokenizer.encode_batch(texts)

        def tensor(rows: list[list[int]]) -> torch.Tensor:
            return torch.tensor(rows).to(self.device)

        vectors = self._transformer.auto_model(
            tensor([text.ids for text in tokens]),
            tensor([text.type_ids for text in tokens]),
            tensor([text.attention_mask for text in tokens]),
        )
        return vectors.cpu().numpy()

    def encode(
        self,
        texts: list[str],
        batch_size: int = 32,
        *,
        convert_to_numpy: bool = True,
        show_progress_bar: bool | None = None,
    ) -> np.ndarray:
        """Vectors in the order of ``texts``. Longest first, as ``sentence_transformers`` groups them:
        which texts share a batch decides its padding, and the padding shows in the last bits."""
        if isinstance(texts, str) or not convert_to_numpy:
            raise TypeError("encode takes a list of texts and returns numpy vectors")
        if not texts:
            return np.array([])
        order = np.argsort([-len(text) for text in texts])
        batches = [
            self._encode_batch([texts[i] for i in order[start : start + batch_size]])
            for start in range(0, len(texts), batch_size)
        ]
        return np.concatenate(batches)[np.argsort(order)]
