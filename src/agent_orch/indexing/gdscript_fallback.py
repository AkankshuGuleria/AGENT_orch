"""Lightweight regex fallback extractor for GDScript when Tree-sitter is unavailable."""

from __future__ import annotations

import re
from pathlib import Path

from agent_orch.indexing.godot_scene import find_godot_root, resolve_res_path
from agent_orch.models import ConfidenceKind, EdgeRecord, SymbolRecord

PROVENANCE = "gdscript-fallback"

_RE_CLASS_NAME = re.compile(r"^\s*class_name\s+([A-Za-z_]\w*)")
_RE_EXTENDS = re.compile(r"^\s*extends\s+([A-Za-z0-9_.\"/]+)")
_RE_SIGNAL = re.compile(r"^\s*signal\s+([A-Za-z_]\w*)(?:\s*\(([^)]*)\))?")
_RE_FUNC = re.compile(r"^\s*(?:static\s+)?func\s+([A-Za-z_]\w*)\s*\(([^)]*)")
_RE_CONST = re.compile(r"^\s*const\s+([A-Za-z_]\w*)")
_RE_RES = re.compile(r"""["'](res://[^"']+)["']""")


def extract_gdscript_fallback(
    project_id: str,
    project_root: Path,
    rel_path: str,
    content: str,
) -> tuple[list[SymbolRecord], list[EdgeRecord]]:
    """Extract basic GDScript declarations and `res://` hints without Tree-sitter."""
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    godot_root = find_godot_root(project_root, rel_path)
    mod_name = rel_path.rsplit(".", 1)[0].replace("/", ".")
    class_label = mod_name

    for idx, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if m := _RE_CLASS_NAME.match(line):
            class_label = m.group(1)
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=class_label,
                    qualified_name=f"{mod_name}.{class_label}",
                    kind="class",
                    line_start=idx,
                    line_end=idx,
                    signature=stripped,
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance=PROVENANCE,
                )
            )
        elif m := _RE_EXTENDS.match(line):
            base = m.group(1).strip('"')
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=class_label,
                    source_file=rel_path,
                    target_symbol=base,
                    target_file=None,
                    kind="inherits",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"extends {base} at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )
        elif m := _RE_SIGNAL.match(line):
            sig_name = m.group(1)
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=sig_name,
                    qualified_name=f"{class_label}.{sig_name}",
                    kind="signal",
                    line_start=idx,
                    line_end=idx,
                    signature=stripped[:160],
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance=PROVENANCE,
                )
            )
        elif m := _RE_FUNC.match(line):
            fn_name = m.group(1)
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=fn_name,
                    qualified_name=f"{class_label}.{fn_name}",
                    kind="function",
                    line_start=idx,
                    line_end=idx,
                    signature=stripped[:160],
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance=PROVENANCE,
                )
            )
        elif m := _RE_CONST.match(line):
            const_name = m.group(1)
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=const_name,
                    qualified_name=f"{class_label}.{const_name}",
                    kind="constant",
                    line_start=idx,
                    line_end=idx,
                    signature=stripped[:160],
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance=PROVENANCE,
                )
            )

        for rm in _RE_RES.finditer(line):
            res_uri = rm.group(1)
            target_rel, _ = resolve_res_path(project_root, godot_root, res_uri)
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=class_label,
                    source_file=rel_path,
                    target_symbol=target_rel or res_uri,
                    target_file=target_rel,
                    kind="resource-ref",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"literal resource {res_uri} at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )

    return symbols, edges
