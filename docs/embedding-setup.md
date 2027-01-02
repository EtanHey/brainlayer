# Embedding Setup for Style Analysis

**StyleDistance** is the best model for style analysis. It clusters by *how* you write (formality, emoji, punctuation, phrasing)—not by topic. General embeddings (Qwen3, bge-m3) cluster by content; they're worse for style.

## Usage

```bash
brainlayer analyze-evolution --use-embeddings
```

## Setup

- **Install**: `pip install "brainlayer[style]"`. `sentence-transformers` is already in the base install; the `style` extra adds ChromaDB, which `--use-embeddings` needs
- **Messages**: it loads WhatsApp messages from this Mac when it finds them, and the exports you name with `--claude-export`, `--instagram` or `--gemini`. Without `--gemini` it takes a Takeout ZIP from `data/google-takeout` in the checkout, if there is one. If the file you name is missing, it only takes a ZIP there with `-11-` in its name; if the file cannot be read, it says so and goes on without it. With no messages it stops
- **Ollama**: the analysis itself runs on a local Ollama model
- **First run**: Downloads `StyleDistance/mstyledistance` to `~/.cache/huggingface/` (~500MB)
- **Auth**: None for public models. If rate limited: `huggingface-cli login` (same as ml-training-pipeline)
- **Env**: `HF_TOKEN` used automatically if set

## What it writes

`--use-embeddings` clears its own ChromaDB collection and builds it again. It stores the first
2,000 characters of each message and computes the embedding from up to 8,000. It does this before it asks you to confirm the Ollama analysis, so answering no does
not undo it. The collection is separate from the memory store, which stays in SQLite.

## Hardware

- **M1 Pro 32GB**: Runs comfortably
- **Storage**: ~500MB model
- **Embedding time**: ~30–60 min per 100K messages
