"""Pipeline stages for processing Claude Code conversations."""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .chunk import chunk_content
    from .classify import classify_content
    from .extract import extract_system_prompts
    from .extract_markdown import classify_by_path, extract_markdown_content, find_markdown_files, parse_markdown
    from .sanitize import Replacement, SanitizeConfig, Sanitizer, SanitizeResult
    from .semantic_style import SemanticStyleAnalysis, SemanticStyleAnalyzer, TopicCluster, analyze_semantic_style


__all__ = [
    "extract_system_prompts",
    "classify_content",
    "chunk_content",
    # Markdown extraction
    "find_markdown_files",
    "parse_markdown",
    "classify_by_path",
    "extract_markdown_content",
    # Semantic style analysis
    "SemanticStyleAnalyzer",
    "SemanticStyleAnalysis",
    "TopicCluster",
    "analyze_semantic_style",
    # PII sanitization
    "Sanitizer",
    "SanitizeConfig",
    "SanitizeResult",
    "Replacement",
    # build_external_prompt remains an explicit lazy import. Including it here
    # preserves the established explicit-import-only compatibility contract.
]


_EXPORT_MODULES = {
    "chunk_content": "chunk",
    "classify_content": "classify",
    "extract_system_prompts": "extract",
    **dict.fromkeys(
        ("classify_by_path", "extract_markdown_content", "find_markdown_files", "parse_markdown"), "extract_markdown"
    ),
    **dict.fromkeys(("Replacement", "SanitizeConfig", "Sanitizer", "SanitizeResult"), "sanitize"),
    **dict.fromkeys(
        ("SemanticStyleAnalysis", "SemanticStyleAnalyzer", "TopicCluster", "analyze_semantic_style"), "semantic_style"
    ),
    "build_external_prompt": "enrichment_prompts",
}


def __getattr__(name: str):
    """Keep public exports without loading unrelated pipeline stages."""
    if name in _EXPORT_MODULES:
        value = getattr(import_module(f".{_EXPORT_MODULES[name]}", __name__), name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
