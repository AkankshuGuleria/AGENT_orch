"""Bounded, read-only Godot `.tscn` scene reader for unambiguous script attachments."""

from __future__ import annotations

import os
import re
from pathlib import Path

from agent_orch.models import ConfidenceKind, DiagnosticRecord, EdgeRecord, SymbolRecord
from agent_orch.security.filters import SecurityBoundaryError, ensure_within_root, is_secret_path

PROVENANCE = "tscn-scene-reader"

_RE_EXT_RESOURCE = re.compile(r"^\[ext_resource\s+(.+?)\]\s*$")
_RE_NODE = re.compile(r"^\[node\s+(.+?)\]\s*$")
_RE_ATTR = re.compile(r'(\w+)\s*=\s*"([^"]*)"|(\w+)\s*=\s*([0-9]+)')
_RE_SCRIPT_REF = re.compile(r"""^\s*script\s*=\s*ExtResource\(\s*["']?([^"')\s]+)["']?\s*\)""")


def find_godot_root(project_root: Path, scene_rel_path: str) -> Path:
    """Locate the nearest directory with `project.godot` inside `project_root`."""
    resolved_root = Path(os.path.realpath(project_root))
    curr = (resolved_root / scene_rel_path).parent
    while True:
        if (curr / "project.godot").is_file():
            return curr
        if curr == resolved_root or resolved_root not in curr.parents:
            break
        curr = curr.parent
    return resolved_root


def resolve_res_path(
    project_root: Path, godot_root: Path, res_uri: str
) -> tuple[str | None, str | None]:
    """Resolve a `res://` literal safely inside `project_root`. Returns `(rel_path, error)`."""
    if not res_uri.startswith("res://"):
        return None, "not-a-res-uri"
    rel_inside_godot = res_uri[len("res://") :].lstrip("/")
    if not rel_inside_godot or ".." in Path(rel_inside_godot).parts:
        return None, "unsafe-res-path"

    resolved_root = Path(os.path.realpath(project_root))
    candidate = godot_root / rel_inside_godot
    try:
        safe_abs = ensure_within_root(resolved_root, candidate)
    except SecurityBoundaryError:
        return None, "escapes-project-root"

    rel_to_project = safe_abs.relative_to(resolved_root).as_posix()
    secret, reason = is_secret_path(rel_to_project)
    if secret:
        return None, f"secret-path:{reason}"
    if not safe_abs.is_file():
        return None, "target-missing"
    return rel_to_project, None


def _parse_attrs(attr_str: str) -> dict[str, str]:
    attrs: dict[str, str] = {}
    for m in _RE_ATTR.finditer(attr_str):
        if m.group(1):
            attrs[m.group(1)] = m.group(2)
        elif m.group(3):
            attrs[m.group(3)] = m.group(4)
    return attrs


def extract_tscn_facts(
    project_id: str,
    project_root: Path,
    rel_path: str,
    content: str,
) -> tuple[list[SymbolRecord], list[EdgeRecord], list[DiagnosticRecord]]:
    """Read `.tscn` ext_resource & node blocks strictly read-only without launching Godot."""
    godot_root = find_godot_root(project_root, rel_path)
    ext_scripts: dict[str, list[str]] = {}
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    diagnostics: list[DiagnosticRecord] = []

    current_node_name: str | None = None
    current_node_type: str = "Node"
    current_node_line: int = 1

    for idx, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue

        if m := _RE_EXT_RESOURCE.match(stripped):
            current_node_name = None
            attrs = _parse_attrs(m.group(1))
            res_type = attrs.get("type", "")
            res_id = attrs.get("id", "")
            res_path = attrs.get("path", "")
            if res_type == "Script" and res_id and res_path:
                ext_scripts.setdefault(res_id, []).append(res_path)
            continue

        if m := _RE_NODE.match(stripped):
            attrs = _parse_attrs(m.group(1))
            current_node_name = attrs.get("name", f"node_{idx}")
            current_node_type = attrs.get("type", "SceneInstance")
            current_node_line = idx
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=current_node_name,
                    qualified_name=f"{rel_path}::{current_node_name}",
                    kind="scene-node",
                    line_start=idx,
                    line_end=idx,
                    signature=f"[node name={current_node_name} type={current_node_type}]",
                    confidence_kind=ConfidenceKind.VERIFIED,
                    provenance=PROVENANCE,
                )
            )
            continue

        if stripped.startswith("["):
            current_node_name = None
            continue

        if current_node_name and (sm := _RE_SCRIPT_REF.match(stripped)):
            ext_id = sm.group(1)
            candidates = ext_scripts.get(ext_id, [])
            if len(candidates) != 1:
                diagnostics.append(
                    DiagnosticRecord(
                        project_id=project_id,
                        provider=PROVENANCE,
                        rel_path=rel_path,
                        severity="warning",
                        kind="AmbiguousOrMissingExtResource",
                        message=(
                            f"ExtResource({ext_id!r}) on node {current_node_name} "
                            f"matched {len(candidates)} Script declarations"
                        ),
                        line=idx,
                    )
                )
                continue

            res_uri = candidates[0]
            target_rel, err = resolve_res_path(project_root, godot_root, res_uri)
            if target_rel is not None:
                edges.append(
                    EdgeRecord(
                        project_id=project_id,
                        source_symbol=f"{rel_path}::{current_node_name}",
                        source_file=rel_path,
                        target_symbol=target_rel,
                        target_file=target_rel,
                        kind="attaches-script",
                        confidence_kind=ConfidenceKind.VERIFIED,
                        confidence_score=1.0,
                        provenance=PROVENANCE,
                        evidence=(
                            f"node {current_node_name} ({rel_path}:{current_node_line}) "
                            f"attaches ExtResource({ext_id}) -> {res_uri} ({target_rel})"
                        ),
                        line=idx,
                        calibrated=False,
                    )
                )
            else:
                edges.append(
                    EdgeRecord(
                        project_id=project_id,
                        source_symbol=f"{rel_path}::{current_node_name}",
                        source_file=rel_path,
                        target_symbol=res_uri,
                        target_file=None,
                        kind="attaches-script",
                        confidence_kind=ConfidenceKind.UNKNOWN,
                        confidence_score=None,
                        provenance=PROVENANCE,
                        evidence=(
                            f"unresolved script ExtResource({ext_id}) -> {res_uri} "
                            f"({err}) at {rel_path}:{idx}"
                        ),
                        line=idx,
                        calibrated=False,
                    )
                )

    return symbols, edges, diagnostics
