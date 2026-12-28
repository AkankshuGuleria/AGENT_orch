"""Repository discovery, language extractors, and incremental indexing pipeline."""

from agent_orch.indexing.discovery import (
    compute_state_fingerprint,
    detect_language,
    discover_repository_files,
)
from agent_orch.indexing.pipeline import IndexingPipeline

__all__ = [
    "IndexingPipeline",
    "compute_state_fingerprint",
    "detect_language",
    "discover_repository_files",
]
