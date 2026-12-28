"""Security-filtered repository discovery and language detection."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pathspec import PathSpec

from agent_orch.models import IndexerTier
from agent_orch.security.filters import (
    DEFAULT_EXCLUDED_DIRS,
    is_binary_bytes,
    is_secret_path,
)

MAX_INDEX_FILE_BYTES = 1_048_576  # 1 MiB ceiling for textual indexing

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".ts": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".sql": "sql",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hxx": "cpp",
    ".cs": "csharp",
    ".gd": "gdscript",
    ".tscn": "godot-scene",
    ".tres": "godot-resource",
    ".md": "markdown",
    ".markdown": "markdown",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".ini": "ini",
    ".cfg": "ini",
    ".sh": "shell",
    ".ps1": "powershell",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".txt": "text",
}

SPECIAL_FILENAME_LANGUAGE_MAP: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "cmakelists.txt": "cmake",
    "project.godot": "godot-project",
    "go.mod": "go-mod",
    "cargo.toml": "toml",
    "pyproject.toml": "toml",
    "package.json": "json",
}


@dataclass(frozen=True)
class DiscoveredFile:
    """Validated repository text file ready for incremental indexing."""

    rel_path: str
    abs_path: Path
    sha256: str
    size_bytes: int
    mtime_ns: int
    language: str
    content: str
    line_count: int


@dataclass
class DiscoveryReport:
    """Result of walking a project root safely."""

    files: list[DiscoveredFile]
    skipped_secret: int = 0
    skipped_ignored: int = 0
    skipped_binary: int = 0
    skipped_large: int = 0
    skipped_outside_root: int = 0


def detect_language(rel_path: str) -> str:
    """Detect source language from extension or canonical filename."""
    lower_name = Path(rel_path).name.lower()
    if lower_name in SPECIAL_FILENAME_LANGUAGE_MAP:
        return SPECIAL_FILENAME_LANGUAGE_MAP[lower_name]
    ext = Path(lower_name).suffix
    return EXTENSION_LANGUAGE_MAP.get(ext, "text")


def indexer_tier_for_language(language: str, *, tree_sitter_active: bool = False) -> IndexerTier:
    """Map a language to its primary built-in Agent_Orch indexer tier."""
    if language == "python":
        return IndexerTier.STRUCTURAL_AST
    if language == "godot-scene":
        return IndexerTier.SCENE_READER
    if tree_sitter_active:
        return IndexerTier.TREE_SITTER
    if language in {"typescript", "tsx", "javascript", "jsx", "sql", "gdscript"}:
        return IndexerTier.STRUCTURAL_LEX
    return IndexerTier.TEXT_FALLBACK


def compute_state_fingerprint(file_hashes: dict[str, str]) -> str:
    """Compute a deterministic SHA-256 over sorted `(rel_path, sha256)` manifest entries."""
    hasher = hashlib.sha256()
    for rel_path in sorted(file_hashes):
        hasher.update(rel_path.encode("utf-8"))
        hasher.update(b"\x00")
        hasher.update(file_hashes[rel_path].encode("ascii"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _load_gitignore_spec(project_root: Path) -> PathSpec[Any] | None:
    gitignore = project_root / ".gitignore"
    if gitignore.is_symlink() or not gitignore.is_file():
        return None
    try:
        lines = gitignore.read_text(encoding="utf-8", errors="replace").splitlines()
        return PathSpec.from_lines("gitignore", lines)
    except OSError:
        return None


def _ignored(path: Path, rules: tuple[tuple[Path, PathSpec[Any]], ...], suffix: str = "") -> bool:
    """The closest .gitignore with a matching rule wins, including negations."""
    for parent, spec in reversed(rules):
        match = spec.check_file(path.relative_to(parent).as_posix() + suffix)
        if match.include is not None:
            return bool(match.include)
    return False


def discover_repository_files(project_root: Path) -> DiscoveryReport:
    """Walk `project_root` safely while filtering secrets, ignores, symlinks, and binaries."""
    resolved_root = Path(os.path.realpath(project_root))
    rules: dict[Path, tuple[tuple[Path, PathSpec[Any]], ...]] = {}
    report = DiscoveryReport(files=[])

    for dirpath, dirnames, filenames in os.walk(resolved_root, followlinks=False):
        current_dir = Path(dirpath)
        inherited = rules.get(current_dir.parent, ())
        spec = _load_gitignore_spec(current_dir)
        rules[current_dir] = inherited + ((current_dir, spec),) if spec else inherited

        kept_dirs: list[str] = []
        for dname in sorted(dirnames):
            if dname in DEFAULT_EXCLUDED_DIRS:
                report.skipped_ignored += 1
                continue
            cand_dir = current_dir / dname
            if cand_dir.is_symlink() or cand_dir.is_junction():
                report.skipped_outside_root += 1
                continue
            if is_secret_path(dname)[0]:
                report.skipped_secret += 1
                continue
            if _ignored(cand_dir, rules[current_dir], "/"):
                report.skipped_ignored += 1
                continue
            kept_dirs.append(dname)
        dirnames[:] = kept_dirs

        for fname in sorted(filenames):
            cand_file = current_dir / fname
            if cand_file.is_symlink():
                # A harmless-looking alias may point at an excluded credential file.
                report.skipped_outside_root += 1
                continue
            if not cand_file.is_file():
                continue

            rel_path = cand_file.relative_to(resolved_root).as_posix()
            secret, _reason = is_secret_path(rel_path)
            if secret:
                report.skipped_secret += 1
                continue

            if _ignored(cand_file, rules[current_dir]):
                report.skipped_ignored += 1
                continue

            try:
                stat = cand_file.stat()
            except OSError:
                continue

            if stat.st_size > MAX_INDEX_FILE_BYTES:
                report.skipped_large += 1
                continue

            try:
                raw = cand_file.read_bytes()
            except OSError:
                continue

            if is_binary_bytes(raw[:8192]):
                report.skipped_binary += 1
                continue

            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                report.skipped_binary += 1
                continue

            sha256 = hashlib.sha256(raw).hexdigest()
            line_count = text.count("\n") + (1 if text and not text.endswith("\n") else 0)
            language = detect_language(rel_path)
            report.files.append(
                DiscoveredFile(
                    rel_path=rel_path,
                    abs_path=cand_file,
                    sha256=sha256,
                    size_bytes=stat.st_size,
                    mtime_ns=stat.st_mtime_ns,
                    language=language,
                    content=text,
                    line_count=line_count,
                )
            )

    return report
