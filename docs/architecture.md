# Architecture

BrainLayer is a Python package with a macOS app, BrainBar, that serves it to agents. Indexing, search
and the memory store run locally and need no outside service.

Some parts use the network: nightly backups to your Google Drive once the jobs are installed and Drive
is authorized, BrainBar's update check on GitHub, a model download on first use, and telemetry if you
set it up. Note text that a search returns goes to the agent that asked, which may send it to its
model provider. The [README](https://github.com/EtanHey/brainlayer#what-stays-on-your-mac-and-what-can-leave-it)
lists what each one sends and how to keep the backups off.

## Overview

```mermaid
graph TD
    subgraph Sources
        A1["Claude Code<br/>~/.claude/projects/*.jsonl"]
        A2["WhatsApp<br/>exported .txt"]
        A3["YouTube<br/>transcripts"]
        A4["Markdown<br/>.md files"]
        A5["Claude Desktop<br/>JSON export"]
        A6["Manual<br/>brain_store MCP tool"]
    end

    subgraph Pipeline
        B1["Extract<br/>parse conversations"]
        B2["Classify<br/>content type + value"]
        B3["Chunk<br/>AST-aware splitting"]
        B4["Embed<br/>bge-large-en-v1.5"]
    end

    subgraph Storage
        C["SQLite + sqlite-vec<br/>~/.local/share/brainlayer/brainlayer.db"]
    end

    subgraph Post-Processing
        D3["Brain Graph<br/>Leiden clustering"]
    end

    subgraph Interfaces
        E1["MCP Server<br/>BrainBar socket via UNIX-CONNECT:/tmp/brainbar.sock"]
        E2["CLI<br/>brainlayer direct SQLite"]
        E4["TUI Dashboard"]
    end

    A1 & A2 & A3 & A4 & A5 --> B1
    A6 --> C
    B1 --> B2 --> B3 --> B4 --> C
    C --> D3
    C --> E1 & E2 & E4
```

LLM chunk and session enrichment is retired. Existing metadata and session analysis
remain readable; the local knowledge graph remains available.
History: [retirement details](enrichment.md).

## Pipeline Stages

### Stage 1: Extract

Parses source files into individual messages with metadata.

- **Claude Code**: JSONL conversation files from `~/.claude/projects/`
- **Content-addressable storage**: System prompts are deduplicated via SHA-256 hash
- **Session detection**: Groups messages into sessions by ID and temporal proximity

### Stage 2: Classify

Each message is classified by content type and value:

| Type | Value | Action |
|------|-------|--------|
| `ai_code` | HIGH | Preserve verbatim |
| `stack_trace` | HIGH | Preserve exact (never split) |
| `user_message` | HIGH | Preserve |
| `assistant_text` | MEDIUM | Preserve |
| `file_read` | MEDIUM | Context-dependent |
| `git_diff` | MEDIUM | Extract changed entities |
| `build_log` | LOW | Summarize |
| `dir_listing` | LOW | Structure only |
| `noise` | SKIP | Filter out |

### Stage 3: Chunk

Splits content into indexable chunks (~500 tokens):

- **AST-aware chunking** with tree-sitter for code
- **Sentence-boundary splitting** for prose
- **Stack traces are never split**
- **10-20% overlap** between chunks for context continuity

### Stage 4: Embed

Generates vector embeddings:

- **Model**: `bge-large-en-v1.5`, run on torch directly (`bge_direct.py`); any other model folder loads via sentence-transformers
- **Dimensions**: 1024
- **Acceleration**: MPS on Apple Silicon, CPU elsewhere
- **Load time**: ~8s (vs ~30s with Ollama embeddings)

### Stage 5: Index

Stores chunks with metadata in SQLite + sqlite-vec:

- **WAL mode** for concurrent reads
- **`busy_timeout = 5000ms`** for multi-process safety
- **Metadata**: project, content_type, source_file, char_count, created_at, source

## Search

BrainLayer uses hybrid search — combining semantic similarity with keyword matching.

### Semantic Search

Vector similarity search using sqlite-vec. The query is embedded with the same bge-large model, then matched against stored chunk embeddings.

### Keyword Search

FTS5 full-text search on chunk content. Catches exact matches that semantic search might miss (specific function names, error codes, etc.).

### Reciprocal Rank Fusion (RRF)

Both result sets are merged using RRF: `score = Σ 1/(k + rank_i)` where k=60. This produces better results than either search alone.

## Storage

Everything lives in a single SQLite database file:

```
~/.local/share/brainlayer/brainlayer.db
```

Size scales with the corpus, dominated by the 1024-dim embeddings. The dev machine's database holds
763K chunks in ~15GB. A WAL file sits alongside it and can grow large between checkpoints.

Key tables:

- **chunks** — content, embeddings, metadata, historical enrichment fields
- **chunks_vec** — sqlite-vec virtual table for vector search
- **chunks_fts** — FTS5 virtual table for keyword search
- **session_context** — session metadata (project, branch, plan)
- **session_enrichments** — historical session-level analysis results (read compatibility)
- **prompts** — deduplicated system prompts (SHA-256 keyed)

## Concurrency

Multiple processes can safely access the database:

- **WAL mode** allows concurrent readers
- **busy_timeout = 5000ms** waits for write locks
- **Retry logic** with backoff on `SQLITE_BUSY`
- **Per-worker connections** for local indexing and other retained writers
