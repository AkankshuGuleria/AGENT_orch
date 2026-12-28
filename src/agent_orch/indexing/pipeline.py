"""Atomic incremental indexing pipeline, local import resolution, search, trace, and impact."""

from __future__ import annotations

import hashlib
import json
import time
from collections import deque
from pathlib import Path
from typing import Any

from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.indexing.discovery import (
    DiscoveredFile,
    compute_state_fingerprint,
    discover_repository_files,
    indexer_tier_for_language,
)
from agent_orch.indexing.gdscript_fallback import extract_gdscript_fallback
from agent_orch.indexing.godot_scene import extract_tscn_facts
from agent_orch.indexing.jsts_structural import extract_jsts_facts
from agent_orch.indexing.python_ast import extract_python_facts
from agent_orch.indexing.sql_structural import extract_sql_facts
from agent_orch.indexing.treesitter_provider import TreeSitterProvider
from agent_orch.models import (
    CartographCapability,
    DiagnosticRecord,
    EdgeRecord,
    FileRecord,
    IndexStats,
    ProjectRecord,
    SearchHit,
    SymbolRecord,
    ToolAvailability,
    utc_now_iso,
)
from agent_orch.registry.service import (
    compute_repo_and_worktree_identity,
    detect_git_state,
    detect_tech_stack,
)
from agent_orch.security.filters import (
    SecurityBoundaryError,
    is_secret_path,
    redact_secrets,
)
from agent_orch.storage.repository import FileBundleMutation, WorkspaceRepository

_CARTOGRAPH_LANGUAGES = frozenset({"python", "typescript", "tsx"})
_CONFIG_FILES_FOR_CACHE = ("tsconfig.json", "package.json", "project.godot", ".gitignore")


def _load_tsconfig_aliases(content: str) -> dict[str, list[str]]:
    try:
        raw = json.loads(content)
    except (json.JSONDecodeError, RecursionError):
        return {}
    comp = raw.get("compilerOptions", {}) if isinstance(raw, dict) else {}
    paths = comp.get("paths", {}) if isinstance(comp, dict) else {}
    base_url = str(comp.get("baseUrl", ".")).strip("./") if isinstance(comp, dict) else ""
    out: dict[str, list[str]] = {}
    if isinstance(paths, dict):
        for pat, targets in paths.items():
            if isinstance(pat, str) and isinstance(targets, list):
                cleaned: list[str] = []
                for tgt in targets:
                    if isinstance(tgt, str):
                        joined = f"{base_url}/{tgt}" if base_url else tgt
                        cleaned.append(joined.replace("\\", "/").lstrip("./"))
                if cleaned:
                    out[pat] = cleaned
    return out


def _resolve_import_target_file(
    source_file: str,
    target_spec: str,
    all_paths: set[str],
    tsconfig_aliases: dict[str, list[str]],
) -> str | None:
    """Resolve unambiguous intra-repository Python/JS/TS imports to `rel_path`."""
    if not target_spec:
        return None
    src_dir = Path(source_file).parent

    # 1. Explicit relative JS/TS path (`./foo`, `../bar`)
    if target_spec.startswith(".") and ("/" in target_spec or target_spec in {".", ".."}):
        norm_base = Path((src_dir / target_spec).as_posix())
        # Normalize `..` lexically safely
        parts: list[str] = []
        for p in norm_base.parts:
            if p in {"", "."}:
                continue
            if p == "..":
                if parts:
                    parts.pop()
            else:
                parts.append(p)
        base_str = "/".join(parts)
        candidates = [
            base_str,
            *(f"{base_str}{ext}" for ext in (".ts", ".tsx", ".js", ".jsx", ".mts", ".mjs", ".py")),
            *(f"{base_str}/index{ext}" for ext in (".ts", ".tsx", ".js", ".jsx")),
        ]
        for cand in candidates:
            if cand in all_paths:
                return cand

    # 2. tsconfig path alias (e.g. `@/*` -> `src/*`)
    for pat, targets in tsconfig_aliases.items():
        if pat.endswith("/*") and target_spec.startswith(pat[:-1]):
            suffix = target_spec[len(pat[:-1]) :]
            for tgt_pat in targets:
                base_str = (
                    tgt_pat[:-1] + suffix if tgt_pat.endswith("/*") else f"{tgt_pat}/{suffix}"
                ).lstrip("/")
                for ext in (
                    "",
                    ".ts",
                    ".tsx",
                    ".js",
                    ".jsx",
                    "/index.ts",
                    "/index.tsx",
                    "/index.js",
                ):
                    cand = f"{base_str}{ext}"
                    if cand in all_paths:
                        return cand

    # 3. Python relative import (`.models`, `..utils`) or dotted module (`src.orders.pricing`)
    if target_spec.startswith("."):
        dots = len(target_spec) - len(target_spec.lstrip("."))
        mod_part = target_spec[dots:].replace(".", "/")
        base_dir = src_dir
        for _ in range(max(0, dots - 1)):
            base_dir = base_dir.parent
        rel_base = (
            (base_dir / mod_part).as_posix().lstrip("./") if mod_part else base_dir.as_posix()
        )
        for cand in (f"{rel_base}.py", f"{rel_base}/__init__.py"):
            if cand in all_paths:
                return cand
    elif "." in target_spec and "/" not in target_spec:
        mod_path = target_spec.replace(".", "/")
        for prefix in ("", "src/"):
            for cand in (f"{prefix}{mod_path}.py", f"{prefix}{mod_path}/__init__.py"):
                if cand in all_paths:
                    return cand

    return None


def _compute_config_fingerprint(discovered: list[DiscoveredFile]) -> str:
    hasher = hashlib.sha256()
    by_path = {f.rel_path: f.sha256 for f in discovered}
    for name in _CONFIG_FILES_FOR_CACHE:
        hasher.update(f"{name}:{by_path.get(name, '')}\n".encode())
    return hasher.hexdigest()[:16]


class IndexingPipeline:
    """Orchestrates atomic incremental indexing, Tree-sitter/Cartograph enrichment, and search."""

    def __init__(
        self,
        repo: WorkspaceRepository,
        cartograph: CartographAdapter | None = None,
        treesitter: TreeSitterProvider | None = None,
    ) -> None:
        self.repo = repo
        self.cartograph = cartograph or CartographAdapter()
        self.treesitter = treesitter or TreeSitterProvider()

    def _parser_signature(self, *, use_treesitter: bool) -> str:
        if not use_treesitter:
            return "py-ast:1|ts:off|tscn:1|jsts-lex:1|sql:1"
        cap = self.treesitter.probe_capabilities()
        if cap.status != ToolAvailability.AVAILABLE:
            return "py-ast:1|ts:unavail|tscn:1|jsts-lex:1|sql:1"
        langs = ",".join(
            f"{k}={cap.grammar_versions.get(k, '?')}" for k in sorted(cap.supported_languages)
        )
        return f"py-ast:1|ts:{cap.tree_sitter_version}:{langs}|tscn:1|sql:1"

    def index_project(
        self,
        project: ProjectRecord,
        *,
        use_cartograph: bool = True,
        use_treesitter: bool = True,
        force: bool = False,
        before_commit_hook: Any = None,
    ) -> IndexStats:
        t0 = time.perf_counter()
        root = Path(project.root_path)
        if not root.is_dir():
            raise FileNotFoundError(f"Project root does not exist: {root}")

        discovery = discover_repository_files(root)
        existing_hashes = self.repo.get_file_hashes(project.project_id)
        discovered_map = {f.rel_path: f for f in discovery.files}
        allowed_paths = set(discovered_map)
        config = discovered_map.get("tsconfig.json")
        tsconfig_aliases = _load_tsconfig_aliases(config.content) if config else {}

        parser_sig = self._parser_signature(use_treesitter=use_treesitter)
        config_fp = _compute_config_fingerprint(discovery.files)
        prev_cache = self.repo.get_cache_meta(project.project_id)
        cache_invalidated = (
            force
            or prev_cache.get("parser_signature") != parser_sig
            or prev_cache.get("config_fingerprint") != config_fp
        )

        ts_cap = self.treesitter.probe_capabilities() if use_treesitter else None
        ts_active = bool(ts_cap and ts_cap.status == ToolAvailability.AVAILABLE)

        deleted_paths = [old_rel for old_rel in existing_hashes if old_rel not in discovered_map]
        mutations: list[FileBundleMutation] = []
        local_diagnostics: list[DiagnosticRecord] = []
        files_added = 0
        files_updated = 0
        files_unchanged = 0
        tree_sitter_used = False
        now = utc_now_iso()

        try:
            for f in discovery.files:
                prev_sha = existing_hashes.get(f.rel_path)
                if not cache_invalidated and prev_sha == f.sha256:
                    files_unchanged += 1
                    continue

                if prev_sha is None:
                    files_added += 1
                else:
                    files_updated += 1

                used_ts_here = (
                    use_treesitter
                    and ts_active
                    and self.treesitter.supports_language(f.language)
                )
                if used_ts_here:
                    tree_sitter_used = True
                tier = indexer_tier_for_language(f.language, tree_sitter_active=used_ts_here)
                symbols: list[SymbolRecord] = []
                local_edges: list[EdgeRecord] = []

                if f.language == "python":
                    symbols, local_edges, py_err = extract_python_facts(
                        project.project_id, f.rel_path, f.content
                    )
                    if py_err:
                        local_diagnostics.append(
                            DiagnosticRecord(
                                project_id=project.project_id,
                                provider="local-parsers",
                                rel_path=f.rel_path,
                                severity="warning",
                                kind="SyntaxError",
                                message=py_err,
                                line=1,
                            )
                        )
                elif f.language == "godot-scene":
                    symbols, local_edges, tscn_diags = extract_tscn_facts(
                        project.project_id, root, f.rel_path, f.content
                    )
                    for d in tscn_diags:
                        local_diagnostics.append(d.model_copy(update={"provider": "local-parsers"}))
                elif f.language == "gdscript":
                    if used_ts_here:
                        symbols, local_edges, gd_diags = self.treesitter.extract_gdscript(
                            project.project_id, root, f.rel_path, f.content
                        )
                        for d in gd_diags:
                            local_diagnostics.append(
                                d.model_copy(update={"provider": "local-parsers"})
                            )
                    else:
                        symbols, local_edges = extract_gdscript_fallback(
                            project.project_id, root, f.rel_path, f.content
                        )
                elif f.language in {"typescript", "tsx", "javascript", "jsx"}:
                    if used_ts_here:
                        symbols, local_edges, js_diags = self.treesitter.extract_jsts(
                            project.project_id, f.rel_path, f.language, f.content
                        )
                        for d in js_diags:
                            local_diagnostics.append(
                                d.model_copy(update={"provider": "local-parsers"})
                            )
                    else:
                        symbols, local_edges = extract_jsts_facts(
                            project.project_id, f.rel_path, f.content
                        )
                elif used_ts_here:
                    symbols, local_edges, diagnostics = self.treesitter.extract_declarations(
                        project.project_id, f.rel_path, f.language, f.content
                    )
                    local_diagnostics.extend(
                        d.model_copy(update={"provider": "local-parsers"}) for d in diagnostics
                    )
                elif f.language == "sql":
                    symbols, local_edges = extract_sql_facts(
                        project.project_id, f.rel_path, f.content
                    )

                # Resolve unambiguous intra-repo import targets to `target_file`
                resolved_edges: list[EdgeRecord] = []
                for edge in local_edges:
                    if (
                        edge.target_file is None
                        and edge.kind in {"import", "re-export"}
                    ):
                        resolved_target = _resolve_import_target_file(
                            f.rel_path, edge.target_symbol, allowed_paths, tsconfig_aliases
                        )
                        if resolved_target is not None:
                            edge = edge.model_copy(update={"target_file": resolved_target})
                    resolved_edges.append(edge)

                file_rec = FileRecord(
                    project_id=project.project_id,
                    rel_path=f.rel_path,
                    sha256=f.sha256,
                    size_bytes=f.size_bytes,
                    mtime_ns=f.mtime_ns,
                    language=f.language,
                    indexer_tier=tier,
                    line_count=f.line_count,
                    indexed_at=now,
                )
                mutations.append(
                    FileBundleMutation(
                        file_rec=file_rec,
                        content=f.content,
                        symbols=symbols,
                        local_edges=resolved_edges,
                    )
                )

            current_hashes = {f.rel_path: f.sha256 for f in discovery.files}
            state_fingerprint = compute_state_fingerprint(current_hashes)
            has_cartograph_langs = any(f.language in _CARTOGRAPH_LANGUAGES for f in discovery.files)

            cap: CartographCapability = (
                self.cartograph.probe_capabilities()
                if use_cartograph
                else CartographCapability(
                    status=ToolAvailability.UNAVAILABLE,
                    reason="disabled via --no-cartograph",
                )
            )

            cartograph_used = False
            cartograph_refused = 0
            cg_commit_sig = cap.commit or "none"
            repo_changed = (
                cache_invalidated
                or (state_fingerprint != project.state_fingerprint)
                or (prev_cache.get("cartograph_commit") != cg_commit_sig)
                or bool(mutations)
                or bool(deleted_paths)
            )

            replace_cartograph: tuple[list[EdgeRecord], list[DiagnosticRecord]] | None = None
            if use_cartograph and cap.status == ToolAvailability.AVAILABLE and has_cartograph_langs:
                if repo_changed:
                    analysis = self.cartograph.analyze_repository(
                        project.project_id, root, allowed_files=allowed_paths
                    )
                    if analysis.ok:
                        cartograph_used = True
                        cartograph_refused = int(analysis.summary.get("refused", 0))
                        diags = list(analysis.diagnostics)
                        if analysis.denied_filtered_count > 0:
                            diags.append(
                                DiagnosticRecord(
                                    project_id=project.project_id,
                                    provider="cartograph",
                                    rel_path=".",
                                    severity="info",
                                    kind="DeniedPathsFiltered",
                                    message=(
                                        f"Filtered {analysis.denied_filtered_count} Cartograph "
                                        "records referencing ignored or secret paths."
                                    ),
                                )
                            )
                        replace_cartograph = (analysis.edges, diags)
                    else:
                        diag = DiagnosticRecord(
                            project_id=project.project_id,
                            provider="cartograph",
                            rel_path=".",
                            severity="warning",
                            kind="CartographFallback",
                            message=(
                                analysis.fallback_reason or "Cartograph returned non-fatal failure"
                            ),
                        )
                        replace_cartograph = ([], [diag])
                else:
                    cartograph_used = True
            else:
                if repo_changed or not use_cartograph:
                    reason = cap.reason or (
                        "no TypeScript/TSX/Python files in repository"
                        if not has_cartograph_langs
                        else "Cartograph unavailable"
                    )
                    diag = DiagnosticRecord(
                        project_id=project.project_id,
                        provider="cartograph",
                        rel_path=".",
                        severity="info",
                        kind="ProviderFallback",
                        message=f"Using built-in Agent_Orch indexers ({reason})",
                    )
                    replace_cartograph = ([], [diag])

            git_state = detect_git_state(root)
            repo_id, wt_id = compute_repo_and_worktree_identity(root, git_state)
            stack = detect_tech_stack(root)
            next_generation = project.index_generation + (
                1
                if (mutations or deleted_paths or repo_changed or project.index_generation == 0)
                else 0
            )
            updated_project = project.model_copy(
                update={
                    "repo_identity": repo_id,
                    "worktree_id": wt_id,
                    "stack": stack or project.stack,
                    "git_branch": git_state.branch,
                    "git_head": git_state.head_commit,
                    "git_dirty": git_state.dirty,
                    "state_fingerprint": state_fingerprint,
                    "index_generation": next_generation,
                    "last_index_status": "complete",
                    "last_index_error": None,
                    "last_indexed_at": now,
                    "updated_at": now,
                }
            )
            cache_meta = {
                "parser_signature": parser_sig,
                "config_fingerprint": config_fp,
                "cartograph_commit": cg_commit_sig,
            }

            self.repo.commit_index_generation(
                project=updated_project,
                deleted_paths=deleted_paths,
                mutations=mutations,
                replace_local_diagnostics=local_diagnostics,
                replace_cartograph=replace_cartograph,
                cache_meta=cache_meta,
                before_commit_hook=before_commit_hook,
            )
        except Exception as exc:
            self.repo.record_index_failure(project.project_id, str(exc))
            raise

        stats = self.repo.get_project_stats(project.project_id)
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        return IndexStats(
            project_id=project.project_id,
            worktree_id=wt_id,
            index_generation=next_generation,
            files_scanned=len(discovery.files),
            files_added=files_added,
            files_updated=files_updated,
            files_unchanged=files_unchanged,
            files_removed=len(deleted_paths),
            files_skipped_secret=discovery.skipped_secret,
            files_skipped_ignored=discovery.skipped_ignored,
            files_skipped_binary=discovery.skipped_binary + discovery.skipped_large,
            symbols_indexed=int(stats["total_symbols"]),
            edges_indexed=int(stats["total_edges"]),
            cartograph_used=cartograph_used,
            cartograph_status=cap.status,
            cartograph_refused_count=cartograph_refused,
            tree_sitter_used=tree_sitter_used or ts_active,
            state_fingerprint=state_fingerprint,
            duration_ms=elapsed_ms,
        )

    def search(
        self,
        project: ProjectRecord,
        query: str,
        *,
        kind: str = "all",
        limit: int = 20,
    ) -> list[SearchHit]:
        """Run combined symbol + per-project FTS5 full-text search isolated to `project`."""
        hits: list[SearchHit] = []
        if kind in {"all", "symbol"}:
            hits.extend(self.repo.search_symbols(project.project_id, query, limit=limit))
        if kind in {"all", "text"}:
            hits.extend(self.repo.search_fts(project.project_id, query, limit=limit))

        deduped: list[SearchHit] = []
        seen: set[tuple[str, str, int, str | None]] = set()
        for h in sorted(hits, key=lambda x: (-x.score, x.rel_path, x.line_start)):
            key = (h.hit_type, h.rel_path, h.line_start, h.symbol_name)
            if key in seen or is_secret_path(h.rel_path)[0]:
                continue
            seen.add(key)
            safe_snippet, _ = redact_secrets(h.snippet)
            deduped.append(h.model_copy(update={"snippet": safe_snippet}))
            if len(deduped) >= limit:
                break
        return deduped

    def inspect_file(
        self,
        project: ProjectRecord,
        rel_path: str,
        *,
        start_line: int = 1,
        end_line: int = 200,
    ) -> dict[str, Any]:
        """Safely inspect line-numbered file content and symbols inside `project`."""
        root = Path(project.root_path)
        clean_rel = rel_path.replace("\\", "/")
        source = next(
            (f for f in discover_repository_files(root).files if f.rel_path == clean_rel), None
        )
        if source is None:
            raise SecurityBoundaryError("File is outside the visible repository inventory")
        all_lines = source.content.splitlines()
        s = max(1, start_line)
        e = min(len(all_lines), max(s, end_line))
        slice_lines = [f"{idx}: {all_lines[idx - 1]}" for idx in range(s, e + 1)]
        safe_content, redactions = redact_secrets("\n".join(slice_lines))
        symbols = self.repo.list_symbols(project.project_id, rel_path=clean_rel, limit=200)
        return {
            "project_id": project.project_id,
            "worktree_id": project.worktree_id,
            "rel_path": clean_rel,
            "total_lines": len(all_lines),
            "start_line": s,
            "end_line": e,
            "redactions": redactions,
            "symbols": [sym.model_dump() for sym in symbols],
            "content": safe_content,
        }

    def map_project(self, project: ProjectRecord) -> dict[str, Any]:
        """Return compact architecture summary combining stored index and diagnostics."""
        stats = self.repo.get_project_stats(project.project_id)
        symbols = self.repo.list_symbols(project.project_id, limit=50)
        edges = self.repo.list_edges(project.project_id, limit=50)
        diagnostics = self.repo.list_diagnostics(project.project_id, limit=30)
        return {
            "project": {
                "project_id": project.project_id,
                "worktree_id": project.worktree_id,
                "slug": project.slug,
                "name": project.name,
                "stack": project.stack,
                "index_generation": project.index_generation,
                "last_index_status": project.last_index_status,
                "state_fingerprint": project.state_fingerprint,
                "last_indexed_at": project.last_indexed_at,
            },
            "stats": stats,
            "sample_symbols": [s.model_dump() for s in symbols[:25]],
            "edges": [e.model_dump() for e in edges[:30]],
            "diagnostics": [d.model_dump() for d in diagnostics],
        }

    def _allowed_files_for_project(self, project: ProjectRecord) -> set[str]:
        return {f.rel_path for f in self.repo.list_files(project.project_id)}

    def trace_symbol(
        self,
        project: ProjectRecord,
        symbol: str,
        *,
        max_depth: int = 10,
        use_cartograph: bool = True,
    ) -> dict[str, Any]:
        """Trace outward dependencies using Cartograph when available, with local graph fallback."""
        root = Path(project.root_path)
        allowed = self._allowed_files_for_project(project)
        if use_cartograph:
            cap = self.cartograph.probe_capabilities()
            if cap.status == ToolAvailability.AVAILABLE:
                res = self.cartograph.trace_symbol(
                    root, symbol, max_depth=max_depth, allowed_files=allowed
                )
                if res.get("ok"):
                    return {
                        "provider": "cartograph",
                        "project_id": project.project_id,
                        "calibrated": False,
                        "symbol": symbol,
                        "result": res["data"].get("result", {}),
                        "edges": res["data"].get("edges", []),
                    }

        all_edges = self.repo.list_edges(project.project_id, limit=2000)
        adjacency: dict[str, list[EdgeRecord]] = {}
        for edge in all_edges:
            adjacency.setdefault(edge.source_symbol, []).append(edge)

        matching_starts = [
            key
            for key in adjacency
            if (
                key == symbol
                or key.endswith(f".{symbol}")
                or key.endswith(f"::{symbol}")
                or symbol.lower() in key.lower()
            )
        ]
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque((s, 0) for s in matching_starts)
        walked_edges: list[dict[str, Any]] = []
        while queue:
            curr, depth = queue.popleft()
            if curr in visited or depth >= max_depth:
                continue
            visited.add(curr)
            for edge in adjacency.get(curr, []):
                walked_edges.append(edge.model_dump())
                if edge.target_symbol not in visited:
                    queue.append((edge.target_symbol, depth + 1))

        return {
            "provider": "agent-orch-local-graph",
            "project_id": project.project_id,
            "calibrated": False,
            "symbol": symbol,
            "matched_roots": matching_starts,
            "steps": walked_edges,
        }

    def impact_symbol(
        self,
        project: ProjectRecord,
        symbol: str,
        *,
        use_cartograph: bool = True,
    ) -> dict[str, Any]:
        """Trace inward dependents (blast radius) via Cartograph or local reverse graph fallback."""
        root = Path(project.root_path)
        allowed = self._allowed_files_for_project(project)
        if use_cartograph:
            cap = self.cartograph.probe_capabilities()
            if cap.status == ToolAvailability.AVAILABLE:
                res = self.cartograph.blast_symbol(root, symbol, allowed_files=allowed)
                if res.get("ok"):
                    return {
                        "provider": "cartograph",
                        "project_id": project.project_id,
                        "calibrated": False,
                        "symbol": symbol,
                        "result": res["data"].get("result", {}),
                    }

        all_edges = self.repo.list_edges(project.project_id, limit=2000)
        reverse_adj: dict[str, list[EdgeRecord]] = {}
        for edge in all_edges:
            reverse_adj.setdefault(edge.target_symbol, []).append(edge)

        targets = [
            key
            for key in reverse_adj
            if key == symbol or key.endswith(f".{symbol}") or symbol.lower() in key.lower()
        ]
        visited: set[str] = set()
        queue: deque[tuple[str, int]] = deque((t, 0) for t in targets)
        dependents: list[dict[str, Any]] = []
        while queue:
            curr, depth = queue.popleft()
            if curr in visited:
                continue
            visited.add(curr)
            for edge in reverse_adj.get(curr, []):
                dependents.append(
                    {
                        "depth": depth + 1,
                        "dependent": edge.source_symbol,
                        "file": edge.source_file,
                        "kind": edge.kind,
                        "confidence_kind": edge.confidence_kind.value,
                        "provenance": edge.provenance,
                        "evidence": edge.evidence,
                    }
                )
                if edge.source_symbol not in visited:
                    queue.append((edge.source_symbol, depth + 1))

        return {
            "provider": "agent-orch-local-graph",
            "project_id": project.project_id,
            "calibrated": False,
            "symbol": symbol,
            "dependents": dependents,
        }
