"""Deterministic structural SQL DDL extractor."""

from __future__ import annotations

import re

from agent_orch.models import ConfidenceKind, EdgeRecord, SymbolRecord

PROVENANCE = "sql-ddl"

_RE_CREATE = re.compile(
    r"(?i)^\s*CREATE\s+(?:OR\s+REPLACE\s+)?(TABLE|VIEW|INDEX|FUNCTION|PROCEDURE)\s+(?:IF\s+NOT\s+EXISTS\s+)?([A-Za-z_][\w$.\"]*)"
)
_RE_FK = re.compile(r"(?i)\bREFERENCES\s+([A-Za-z_][\w$.\"]*)")


def extract_sql_facts(
    project_id: str,
    rel_path: str,
    content: str,
) -> tuple[list[SymbolRecord], list[EdgeRecord]]:
    """Extract tables, views, functions, and foreign-key references from SQL DDL."""
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    current_object: str | None = None

    for idx, line in enumerate(content.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("--"):
            continue
        if m := _RE_CREATE.match(line):
            kind = m.group(1).lower()
            raw_name = m.group(2).strip('"')
            current_object = raw_name
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=raw_name,
                    qualified_name=f"{kind}:{raw_name}",
                    kind=kind,
                    line_start=idx,
                    line_end=idx,
                    signature=stripped[:160],
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    provenance=PROVENANCE,
                )
            )
        if current_object and (fk := _RE_FK.search(line)):
            ref_target = fk.group(1).strip('"')
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=current_object,
                    source_file=rel_path,
                    target_symbol=ref_target,
                    target_file=None,
                    kind="references",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=(
                        f"FOREIGN KEY REFERENCES {ref_target} in {current_object} "
                        f"at {rel_path}:{idx}"
                    ),
                    line=idx,
                    calibrated=False,
                )
            )

    return symbols, edges
