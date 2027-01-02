"""Stage 3: Chunk content using AST-aware splitting for code.

Content-type-aware chunking with different minimum sizes:
- user_message: 15 chars (short questions can be valuable)
- assistant_text: 50 chars (technical explanations can be concise)
- ai_code: 30 chars (code can be short but meaningful)
- stack_trace: 0 (always keep)
- tool outputs: 50 chars
"""

import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

# tree-sitter for AST parsing
try:
    import tree_sitter_languages

    HAS_TREE_SITTER = True
except ImportError:
    HAS_TREE_SITTER = False

from .classify import ClassifiedContent, ContentType, ContentValue


@dataclass
class Chunk:
    """A chunk of content ready for embedding."""

    content: str
    content_type: ContentType
    value: ContentValue
    metadata: dict[str, Any]
    char_count: int
    # Original character range before sentence whitespace is normalized. Never persisted.
    source_span: tuple[int, int] | None = None


# Bump when parsing, classification, chunking, or admission changes positional output.
# Pin reviewed outputs by version in test_r2_pipeline_golden_admitted_output.
INDEX_PIPELINE_VERSION = 1

# Target chunk size in characters (research suggests ~500 tokens ≈ 2000 chars)
TARGET_CHUNK_SIZE = 2000
MAX_CHUNK_SIZE = 4000

# Content-type-aware minimum chunk sizes
# Note: Most filtering happens in classify.py, but this is a safety net
MIN_CHUNK_SIZES = {
    ContentType.USER_MESSAGE: 15,  # Short questions can be valuable
    ContentType.ASSISTANT_TEXT: 80,  # Explanations need context
    ContentType.AI_CODE: 30,  # Code can be short but meaningful
    ContentType.STACK_TRACE: 0,  # Always keep stack traces
    ContentType.FILE_READ: 50,  # Tool outputs need context
    ContentType.BUILD_LOG: 50,
    ContentType.DIRECTORY_LISTING: 50,
    ContentType.GIT_DIFF: 50,
    ContentType.CONFIG: 30,
}
DEFAULT_MIN_CHUNK_SIZE = 50


def _get_min_chunk_size(content_type: ContentType) -> int:
    """Get minimum chunk size for a content type."""
    return MIN_CHUNK_SIZES.get(content_type, DEFAULT_MIN_CHUNK_SIZE)


def chunk_content(classified: ClassifiedContent) -> list[Chunk]:
    """
    Chunk classified content appropriately based on type.

    - Code: AST-aware chunking with tree-sitter
    - Stack traces: Never split (preserve exact)
    - Conversation: Turn-based with overlap
    - Large tool outputs: Observation masking or summarization marker

    Uses content-type-aware minimum sizes to preserve short but valuable content.
    """
    content = classified.content
    content_type = classified.content_type

    # Get content-type-aware minimum size
    min_size = _get_min_chunk_size(content_type)

    # Skip content that's too short for its type
    if len(content.strip()) < min_size:
        return []

    # Never split stack traces
    if content_type == ContentType.STACK_TRACE:
        return [
            Chunk(
                content=content,
                content_type=content_type,
                value=classified.value,
                metadata=classified.metadata,
                char_count=len(content),
            )
        ]

    # AI-generated code: AST-aware chunking
    if content_type == ContentType.AI_CODE:
        return _chunk_code(classified)

    # Large tool outputs: Use observation masking
    if content_type in (
        ContentType.FILE_READ,
        ContentType.BUILD_LOG,
        ContentType.DIRECTORY_LISTING,
    ):
        if len(content) > MAX_CHUNK_SIZE:
            return _mask_large_output(classified)

    # Default: simple character-based chunking with overlap
    return _chunk_text(classified)


def _chunk_code(classified: ClassifiedContent) -> list[Chunk]:
    """
    AST-aware chunking for code content.

    Uses tree-sitter to identify semantic boundaries (functions, classes).
    Falls back to line-based chunking if tree-sitter unavailable.
    """
    content = classified.content
    chunks = []

    # Extract code blocks from markdown
    code_blocks = _extract_code_blocks(content)

    for lang, code in code_blocks:
        if HAS_TREE_SITTER and lang:
            # Try AST-based chunking
            ast_chunks = _ast_chunk(code, lang)
            if ast_chunks:
                for chunk_text in ast_chunks:
                    chunks.append(
                        Chunk(
                            content=chunk_text,
                            content_type=classified.content_type,
                            value=classified.value,
                            metadata={**classified.metadata, "language": lang},
                            char_count=len(chunk_text),
                        )
                    )
                continue

        # Fallback: line-based chunking
        line_chunks = _line_based_chunk(code)
        for chunk_text in line_chunks:
            chunks.append(
                Chunk(
                    content=chunk_text,
                    content_type=classified.content_type,
                    value=classified.value,
                    metadata={**classified.metadata, "language": lang or "unknown"},
                    char_count=len(chunk_text),
                )
            )

    # Also include any text outside code blocks
    non_code = _extract_non_code(content)
    if non_code.strip():
        chunks.append(
            Chunk(
                content=non_code,
                content_type=ContentType.ASSISTANT_TEXT,
                value=ContentValue.MEDIUM,
                metadata=classified.metadata,
                char_count=len(non_code),
            )
        )

    return (
        chunks
        if chunks
        else [
            Chunk(
                content=content,
                content_type=classified.content_type,
                value=classified.value,
                metadata=classified.metadata,
                char_count=len(content),
            )
        ]
    )


def _ast_chunk(code: str, language: str) -> list[str] | None:
    """Use tree-sitter to chunk code at semantic boundaries."""
    if not HAS_TREE_SITTER:
        return None

    try:
        parser = tree_sitter_languages.get_parser(language)
        tree = parser.parse(code.encode())

        chunks = []
        current_chunk = []
        current_size = 0

        def traverse(node):
            nonlocal current_chunk, current_size

            # Top-level definitions are natural chunk boundaries
            if node.type in (
                "function_definition",
                "function_declaration",
                "class_definition",
                "class_declaration",
                "method_definition",
                "method_declaration",
                "interface_declaration",
                "type_alias_declaration",
            ):
                text = code[node.start_byte : node.end_byte]

                # If adding this would exceed max, start new chunk
                if current_size + len(text) > MAX_CHUNK_SIZE and current_chunk:
                    chunks.append("\n".join(current_chunk))
                    current_chunk = []
                    current_size = 0

                current_chunk.append(text)
                current_size += len(text)
                return  # Don't traverse children

            # Recurse into children
            for child in node.children:
                traverse(child)

        traverse(tree.root_node)

        # Don't forget the last chunk
        if current_chunk:
            chunks.append("\n".join(current_chunk))

        return chunks if chunks else None

    except Exception as e:
        logger.debug(f"AST parsing failed for {language}: {e}")
        return None


def _line_based_chunk(text: str) -> list[str]:
    return [text[start:end] for start, end in line_spans(text)]


def line_spans(text: str) -> list[tuple[int, int]]:
    """Keep the two-line overlap in source coordinates, even for identical lines."""
    spans = []
    starts = []
    offset = 0
    for line in text.split("\n"):
        if starts and offset - starts[0] + len(line) + 1 > TARGET_CHUNK_SIZE:
            spans.append((starts[0], offset - 1))
            starts = starts[-2:] if len(starts) > 2 else []
        starts.append(offset)
        offset += len(line) + 1
    spans.append((starts[0], len(text)))
    return spans


def _split_at_sentences(text: str, target_size: int = TARGET_CHUNK_SIZE) -> list[str]:
    return [piece for piece, _, _ in _sentence_pieces(text, target_size)]


def _sentence_pieces(text: str, target_size: int):
    """Yield normalized text and its original start and end offsets."""
    separators = re.compile(r"(?<=[.!?])\s+")
    if not separators.search(text):
        for start, end in line_spans(text):
            yield text[start:end], start, end
        return

    current = []
    size = start = sentence_start = previous_end = 0
    for boundary in separators.finditer(text):
        sentence = text[sentence_start : boundary.start()]
        if current and size + len(sentence) + 1 > target_size:
            yield " ".join(current), start, previous_end
            current = []
            size = 0
            start = sentence_start
        current.append(sentence)
        size += len(sentence) + 1
        previous_end = boundary.start()
        sentence_start = boundary.end()
    last = text[sentence_start:]
    if size + len(last) + 1 > target_size:
        yield " ".join(current), start, previous_end
        current = []
        start = sentence_start
    yield " ".join([*current, last]), start, len(text)


def _chunk_text(classified: ClassifiedContent) -> list[Chunk]:
    """Text chunking that respects paragraph and sentence boundaries."""
    content = classified.content

    if len(content) <= TARGET_CHUNK_SIZE:
        return [
            Chunk(
                content=content,
                content_type=classified.content_type,
                value=classified.value,
                metadata=classified.metadata,
                char_count=len(content),
            )
        ]

    chunks = []

    def append(piece, start, end, count):
        chunks.append(Chunk(piece, classified.content_type, classified.value, classified.metadata, count, (start, end)))

    start = offset = 0
    for para in content.split("\n\n"):
        para_size = len(para) + 2
        if offset > start and offset - start + para_size > TARGET_CHUNK_SIZE:
            append(content[start : offset - 2], start, offset - 2, offset - start)
            start = offset
        if para_size > TARGET_CHUNK_SIZE:
            for piece, left, right in _sentence_pieces(para, TARGET_CHUNK_SIZE):
                append(piece, offset + left, offset + right, len(piece))
            start = offset + para_size
        offset += para_size
    if offset > start:
        append(content[start:], start, len(content), offset - start)

    return chunks


def _mask_large_output(classified: ClassifiedContent) -> list[Chunk]:
    """
    Apply observation masking to large tool outputs.

    Research shows this often performs as well as LLM summarization.
    """
    content = classified.content
    line_count = content.count("\n") + 1

    # Create a masked summary
    first_lines = "\n".join(content.split("\n")[:5])
    last_lines = "\n".join(content.split("\n")[-3:])

    elided_count = max(0, line_count - 8)
    masked = f"{first_lines}\n\n[... {elided_count} lines elided ...]\n\n{last_lines}"

    return [
        Chunk(
            content=masked,
            content_type=classified.content_type,
            value=ContentValue.LOW,
            metadata={**classified.metadata, "masked": True, "original_lines": line_count},
            char_count=len(masked),
        )
    ]


def _extract_code_blocks(text: str) -> list[tuple[str | None, str]]:
    """Extract code blocks from markdown-formatted text."""
    pattern = r"```(\w+)?\n(.*?)```"
    matches = re.findall(pattern, text, re.DOTALL)

    return [(lang or None, code.strip()) for lang, code in matches]


def _extract_non_code(text: str) -> str:
    """Extract text that's not inside code blocks."""
    return re.sub(r"```\w*\n.*?```", "", text, flags=re.DOTALL).strip()
