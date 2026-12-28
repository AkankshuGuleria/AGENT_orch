"""Deterministic structural extractor for JavaScript, JSX, TypeScript, and TSX."""

from __future__ import annotations

import re

from agent_orch.models import ConfidenceKind, EdgeRecord, SymbolRecord

PROVENANCE = "jsts-structural"

_RE_FUNCTION = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][\w$]*)\s*\(([^)]*)\)"
)
_RE_ARROW_CONST = re.compile(
    r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][\w$]*)\s*(?::[^=]+)?=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"
)
_RE_CLASS = re.compile(
    r"^\s*(?:export\s+(?:default\s+)?)?(?:abstract\s+)?class\s+([A-Za-z_$][\w$]*)(?:\s+extends\s+([A-Za-z_$][\w$.]*))?"
)
_RE_INTERFACE = re.compile(r"^\s*(?:export\s+)?interface\s+([A-Za-z_$][\w$]*)")
_RE_TYPE_ALIAS = re.compile(r"^\s*(?:export\s+)?type\s+([A-Za-z_$][\w$]*)\s*=")
_RE_IMPORT = re.compile(r"""^\s*import\s+.*?\s+from\s+['"]([^'"]+)['"]""")
_RE_REQUIRE = re.compile(r"""\brequire\(\s*['"]([^'"]+)['"]\s*\)""")
_RE_EXPRESS_ROUTE = re.compile(
    r"""\b(?:app|router)\.(get|post|put|delete|patch)\(\s*['"`]([^'"`]+)['"`]\s*,\s*([A-Za-z_$][\w$.]*)?"""
)
_RE_FETCH_CALL = re.compile(r"""\bfetch\(\s*['"`]([^'"`]+)['"`]""")


def extract_jsts_facts(
    project_id: str,
    rel_path: str,
    content: str,
) -> tuple[list[SymbolRecord], list[EdgeRecord]]:
    """Extract structural symbols, imports, and Express/fetch hints from JS/TS source."""
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []
    seen_symbols: set[tuple[str, str, int]] = set()
    lines = content.splitlines()
    module_key = rel_path.rsplit(".", 1)[0].replace("/", ".")

    def add_symbol(name: str, kind: str, line_no: int, sig: str) -> None:
        key = (kind, name, line_no)
        if key in seen_symbols:
            return
        seen_symbols.add(key)
        symbols.append(
            SymbolRecord(
                project_id=project_id,
                rel_path=rel_path,
                name=name,
                qualified_name=f"{module_key}.{name}",
                kind=kind,
                line_start=line_no,
                line_end=line_no,
                signature=sig.strip()[:160],
                confidence_kind=ConfidenceKind.HEURISTIC,
                provenance=PROVENANCE,
            )
        )

    for idx, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("//") or stripped.startswith("/*"):
            continue

        if m := _RE_FUNCTION.match(line):
            add_symbol(m.group(1), "function", idx, f"function {m.group(1)}({m.group(2)})")
        elif m := _RE_ARROW_CONST.match(line):
            add_symbol(m.group(1), "function", idx, stripped.split("{", 1)[0])
        elif m := _RE_CLASS.match(line):
            cls_name = m.group(1)
            add_symbol(cls_name, "class", idx, stripped.split("{", 1)[0])
            if m.group(2):
                edges.append(
                    EdgeRecord(
                        project_id=project_id,
                        source_symbol=f"{module_key}.{cls_name}",
                        source_file=rel_path,
                        target_symbol=m.group(2),
                        target_file=None,
                        kind="inherits",
                        confidence_kind=ConfidenceKind.HEURISTIC,
                        confidence_score=None,
                        provenance=PROVENANCE,
                        evidence=f"class {cls_name} extends {m.group(2)} at {rel_path}:{idx}",
                        line=idx,
                        calibrated=False,
                    )
                )
        elif m := _RE_INTERFACE.match(line):
            add_symbol(m.group(1), "interface", idx, f"interface {m.group(1)}")
        elif m := _RE_TYPE_ALIAS.match(line):
            add_symbol(m.group(1), "type", idx, f"type {m.group(1)}")

        if m := _RE_IMPORT.match(line):
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=module_key,
                    source_file=rel_path,
                    target_symbol=m.group(1),
                    target_file=None,
                    kind="import",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"import from '{m.group(1)}' at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )
        elif m := _RE_REQUIRE.search(line):
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=module_key,
                    source_file=rel_path,
                    target_symbol=m.group(1),
                    target_file=None,
                    kind="import",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"require('{m.group(1)}') at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )

        if m := _RE_EXPRESS_ROUTE.search(line):
            verb = m.group(1).upper()
            route_path = m.group(2)
            handler = m.group(3) or "<inline>"
            route_name = f"{verb} {route_path}"
            add_symbol(route_name, "route", idx, f"{verb} {route_path} -> {handler}")
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=route_name,
                    source_file=rel_path,
                    target_symbol=handler,
                    target_file=rel_path,
                    kind="serves",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"route registration {route_name} -> {handler} at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )

        if m := _RE_FETCH_CALL.search(line):
            target_url = m.group(1)
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=module_key,
                    source_file=rel_path,
                    target_symbol=target_url,
                    target_file=None,
                    kind="http-observation",
                    confidence_kind=ConfidenceKind.HEURISTIC,
                    confidence_score=None,
                    provenance=PROVENANCE,
                    evidence=f"fetch('{target_url}') observation at {rel_path}:{idx}",
                    line=idx,
                    calibrated=False,
                )
            )

    return symbols, edges
