"""Deterministic Python AST structural symbol and dependency extractor."""

from __future__ import annotations

import ast
from pathlib import Path

from agent_orch.models import ConfidenceKind, EdgeRecord, SymbolRecord

PROVENANCE = "python-ast"


def _module_name_from_rel_path(rel_path: str) -> str:
    no_ext = rel_path[:-3] if rel_path.endswith(".py") else rel_path
    parts = [p for p in Path(no_ext).parts if p != "__init__"]
    return ".".join(parts) or Path(rel_path).stem


def _format_fn_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args = [a.arg for a in node.args.posonlyargs] + [a.arg for a in node.args.args]
    if node.args.vararg:
        args.append(f"*{node.args.vararg.arg}")
    args.extend(a.arg for a in node.args.kwonlyargs)
    if node.args.kwarg:
        args.append(f"**{node.args.kwarg.arg}")
    ret = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({', '.join(args)}){ret}"


def _extract_route_decorator(dec: ast.expr) -> tuple[str, str] | None:
    if not isinstance(dec, ast.Call):
        return None
    func = dec.func
    if not isinstance(func, ast.Attribute):
        return None
    method_name = func.attr.lower()
    if method_name not in {"get", "post", "put", "delete", "patch", "route", "api_route"}:
        return None
    if dec.args and isinstance(dec.args[0], ast.Constant) and isinstance(dec.args[0].value, str):
        return method_name.upper(), dec.args[0].value
    for kw in dec.keywords:
        if (
            kw.arg in {"path", "rule"}
            and isinstance(kw.value, ast.Constant)
            and isinstance(kw.value.value, str)
        ):
            return method_name.upper(), kw.value.value
    return None


def extract_python_facts(
    project_id: str,
    rel_path: str,
    content: str,
) -> tuple[list[SymbolRecord], list[EdgeRecord], str | None]:
    """Parse Python source with `ast.parse` and return symbols, local edges, and optional error."""
    try:
        tree = ast.parse(content, filename=rel_path)
    except SyntaxError as exc:
        return [], [], f"Python SyntaxError at line {exc.lineno or 1}: {exc.msg}"

    module_name = _module_name_from_rel_path(rel_path)
    symbols: list[SymbolRecord] = []
    edges: list[EdgeRecord] = []

    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            end_line = node.end_lineno or node.lineno
            bases = [ast.unparse(b) for b in node.bases]
            sig = f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=node.name,
                    qualified_name=f"{module_name}.{node.name}",
                    kind="class",
                    line_start=node.lineno,
                    line_end=end_line,
                    signature=sig,
                    confidence_kind=ConfidenceKind.VERIFIED,
                    provenance=PROVENANCE,
                )
            )
            for base_name in bases:
                edges.append(
                    EdgeRecord(
                        project_id=project_id,
                        source_symbol=f"{module_name}.{node.name}",
                        source_file=rel_path,
                        target_symbol=base_name,
                        target_file=None,
                        kind="inherits",
                        confidence_kind=ConfidenceKind.VERIFIED,
                        confidence_score=1.0,
                        provenance=PROVENANCE,
                        evidence=(
                            f"class {node.name} inherits {base_name} "
                            f"at {rel_path}:{node.lineno}"
                        ),
                        line=node.lineno,
                        calibrated=False,
                    )
                )
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    c_end = child.end_lineno or child.lineno
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=child.name,
                            qualified_name=f"{module_name}.{node.name}.{child.name}",
                            kind="method",
                            line_start=child.lineno,
                            line_end=c_end,
                            signature=_format_fn_signature(child),
                            confidence_kind=ConfidenceKind.VERIFIED,
                            provenance=PROVENANCE,
                        )
                    )

        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            end_line = node.end_lineno or node.lineno
            fn_qname = f"{module_name}.{node.name}"
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=node.name,
                    qualified_name=fn_qname,
                    kind="function",
                    line_start=node.lineno,
                    line_end=end_line,
                    signature=_format_fn_signature(node),
                    confidence_kind=ConfidenceKind.VERIFIED,
                    provenance=PROVENANCE,
                )
            )
            for dec in node.decorator_list:
                route_info = _extract_route_decorator(dec)
                if route_info is not None:
                    verb, path_lit = route_info
                    route_name = f"{verb} {path_lit}"
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=route_name,
                            qualified_name=f"route:{route_name}",
                            kind="route",
                            line_start=dec.lineno,
                            line_end=dec.end_lineno or dec.lineno,
                            signature=f"@{verb.lower()}('{path_lit}') -> {node.name}",
                            confidence_kind=ConfidenceKind.HEURISTIC,
                            provenance=PROVENANCE,
                        )
                    )
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=route_name,
                            source_file=rel_path,
                            target_symbol=fn_qname,
                            target_file=rel_path,
                            kind="serves",
                            confidence_kind=ConfidenceKind.HEURISTIC,
                            confidence_score=None,
                            provenance=PROVENANCE,
                            evidence=(
                            f"route decorator for {route_name} targets {node.name} "
                            f"at {rel_path}:{dec.lineno}"
                        ),
                            line=dec.lineno,
                            calibrated=False,
                        )
                    )

        elif isinstance(node, ast.Import):
            for alias in node.names:
                edges.append(
                    EdgeRecord(
                        project_id=project_id,
                        source_symbol=module_name,
                        source_file=rel_path,
                        target_symbol=alias.name,
                        target_file=None,
                        kind="import",
                        confidence_kind=ConfidenceKind.VERIFIED,
                        confidence_score=1.0,
                        provenance=PROVENANCE,
                        evidence=f"import {alias.name} at {rel_path}:{node.lineno}",
                        line=node.lineno,
                        calibrated=False,
                    )
                )

        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            prefix = "." * node.level
            target = f"{prefix}{mod}" if (prefix or mod) else "."
            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=module_name,
                    source_file=rel_path,
                    target_symbol=target,
                    target_file=None,
                    kind="import",
                    confidence_kind=ConfidenceKind.VERIFIED,
                    confidence_score=1.0,
                    provenance=PROVENANCE,
                    evidence=f"from {target} import ... at {rel_path}:{node.lineno}",
                    line=node.lineno,
                    calibrated=False,
                )
            )

        elif isinstance(node, ast.Assign):
            for target_expr in node.targets:
                if isinstance(target_expr, ast.Name) and target_expr.id.isupper():
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=target_expr.id,
                            qualified_name=f"{module_name}.{target_expr.id}",
                            kind="constant",
                            line_start=node.lineno,
                            line_end=node.end_lineno or node.lineno,
                            signature=target_expr.id,
                            confidence_kind=ConfidenceKind.VERIFIED,
                            provenance=PROVENANCE,
                        )
                    )

    return symbols, edges, None
