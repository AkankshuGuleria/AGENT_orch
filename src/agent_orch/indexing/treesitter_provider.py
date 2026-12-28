"""Optional offline Tree-sitter provider for offline language grammars."""

from __future__ import annotations

import importlib
import importlib.metadata
import re
from pathlib import Path
from typing import Any

from agent_orch.indexing.godot_scene import find_godot_root, resolve_res_path
from agent_orch.models import (
    ConfidenceKind,
    DiagnosticRecord,
    EdgeRecord,
    SymbolRecord,
    ToolAvailability,
    TreeSitterCapability,
)

REMAINING_M19_LANGUAGES = ["go", "rust", "java", "c", "cpp", "csharp", "sql"]
_RE_RES_LITERAL = re.compile(r"res://[^\s\"']+")
_RE_EXPRESS_METHODS = frozenset({"get", "post", "put", "delete", "patch"})


def _node_text(node: Any, src: bytes) -> str:
    return src[node.start_byte : node.end_byte].decode("utf-8", errors="replace")


def _compact_sig(text: str, max_len: int = 160) -> str:
    collapsed = " ".join(text.split())
    return collapsed[:max_len]


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


class TreeSitterProvider:
    """Offline Tree-sitter AST extractor with explicit capability checks and zero downloads."""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._parsers: dict[str, Any] = {}
        self._capability: TreeSitterCapability | None = None

    def probe_capabilities(self) -> TreeSitterCapability:
        if self._capability is not None:
            return self._capability

        if not self.enabled:
            self._capability = TreeSitterCapability(
                status=ToolAvailability.UNAVAILABLE,
                reason="disabled by caller or --no-treesitter",
                remaining_m19_languages=list(REMAINING_M19_LANGUAGES),
            )
            return self._capability

        try:
            ts = importlib.import_module("tree_sitter")
        except ImportError as exc:
            self._capability = TreeSitterCapability(
                status=ToolAvailability.UNAVAILABLE,
                reason=f"tree-sitter core not installed ({exc})",
                remaining_m19_languages=list(REMAINING_M19_LANGUAGES),
            )
            return self._capability

        supported: list[str] = []
        grammar_versions: dict[str, str] = {}
        ts_ver = _pkg_version("tree-sitter") or "unknown"

        # JS via standalone tree-sitter-javascript
        try:
            ts_js = importlib.import_module("tree_sitter_javascript")
            js_lang = ts.Language(ts_js.language())
            self._parsers["javascript"] = ts.Parser(js_lang)
            self._parsers["jsx"] = ts.Parser(js_lang)
            js_ver = _pkg_version("tree-sitter-javascript") or "installed"
            supported.extend(["javascript", "jsx"])
            grammar_versions["javascript"] = js_ver
            grammar_versions["jsx"] = js_ver
        except Exception:
            pass

        # TS / TSX via standalone tree-sitter-typescript
        try:
            ts_ts = importlib.import_module("tree_sitter_typescript")
            ts_lang = ts.Language(ts_ts.language_typescript())
            tsx_lang = ts.Language(ts_ts.language_tsx())
            self._parsers["typescript"] = ts.Parser(ts_lang)
            self._parsers["tsx"] = ts.Parser(tsx_lang)
            ts_pkg_ver = _pkg_version("tree-sitter-typescript") or "installed"
            supported.extend(["typescript", "tsx"])
            grammar_versions["typescript"] = ts_pkg_ver
            grammar_versions["tsx"] = ts_pkg_ver
        except Exception:
            pass

        # GDScript via bundled tree-sitter-language-pack (<1.0 offline wheel only, never download)
        try:
            tlp = importlib.import_module("tree_sitter_language_pack")
            if not hasattr(tlp, "DownloadManager"):
                tlp_ver = _pkg_version("tree-sitter-language-pack") or "installed"
                for language in ["gdscript", *REMAINING_M19_LANGUAGES]:
                    try:
                        parser = tlp.get_parser(language)
                        parser.parse(b"")
                    except Exception:
                        continue
                    self._parsers[language] = parser
                    supported.append(language)
                    grammar_versions[language] = tlp_ver
        except Exception:
            pass

        if not supported:
            self._capability = TreeSitterCapability(
                status=ToolAvailability.UNAVAILABLE,
                tree_sitter_version=ts_ver,
                reason="no supported offline Tree-sitter grammars found",
                remaining_m19_languages=list(REMAINING_M19_LANGUAGES),
            )
            return self._capability

        self._capability = TreeSitterCapability(
            status=ToolAvailability.AVAILABLE,
            tree_sitter_version=ts_ver,
            supported_languages=supported,
            grammar_versions=grammar_versions,
            remaining_m19_languages=[k for k in REMAINING_M19_LANGUAGES if k not in supported],
        )
        return self._capability

    def supports_language(self, language: str) -> bool:
        cap = self.probe_capabilities()
        return cap.status == ToolAvailability.AVAILABLE and language in self._parsers

    def extract_declarations(
        self, project_id: str, rel_path: str, language: str, content: str
    ) -> tuple[list[SymbolRecord], list[EdgeRecord], list[DiagnosticRecord]]:
        """Read declarations without inferring call targets or resolving types."""
        src = content.encode("utf-8")
        root = self._parsers[language].parse(src).root_node
        symbols: list[SymbolRecord] = []
        diagnostics: list[DiagnosticRecord] = []
        edges: list[EdgeRecord] = []
        provider = f"tree-sitter-{language}"
        stack = [(root, "", "")]
        while stack:
            node, scope, table = stack.pop()
            if node.is_error or node.is_missing:
                diagnostics.append(
                    DiagnosticRecord(
                        project_id=project_id,
                        rel_path=rel_path,
                        provider=provider,
                        severity="warning",
                        kind="TreeSitterSyntaxError",
                        message=f"Incomplete {language} syntax",
                        line=node.start_point[0] + 1,
                    )
                )
                continue
            kind = _DECLARATIONS.get(node.type)
            if kind:
                name_node = _declaration_name(node, language)
                if name_node and not name_node.has_error and not name_node.is_missing:
                    name = _node_text(name_node, src)
                    scope = f"{scope}.{name}" if scope else name
                    if language == "sql":
                        scope = f"{kind}:{name}"
                        table = name
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=name,
                            qualified_name=scope,
                            kind=kind,
                            line_start=node.start_point[0] + 1,
                            line_end=node.end_point[0] + 1,
                            provenance=provider,
                            confidence_kind=ConfidenceKind.VERIFIED,
                            signature=_compact_sig(
                                src[node.start_byte : name_node.end_byte].decode()
                            ),
                        )
                    )
            if table and node.type == "keyword_references":
                target = node.next_named_sibling
                if target and target.type == "object_reference" and not target.has_error:
                    line = node.start_point[0] + 1
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=table,
                            source_file=rel_path,
                            target_symbol=_node_text(target, src),
                            target_file=None,
                            kind="references",
                            confidence_kind=ConfidenceKind.HEURISTIC,
                            provenance=provider,
                            evidence=f"REFERENCES clause at {rel_path}:{line}",
                            line=line,
                        )
                    )
            stack.extend(
                (child, scope, table)
                for child in reversed(node.children)
                if child.is_named or child.is_missing
            )
        return symbols, edges, diagnostics

    def extract_gdscript(
        self,
        project_id: str,
        project_root: Path,
        rel_path: str,
        content: str,
    ) -> tuple[list[SymbolRecord], list[EdgeRecord], list[DiagnosticRecord]]:
        """Extract GDScript classes, functions, signals, errors, and literal `res://` refs."""
        parser = self._parsers["gdscript"]
        src = content.encode("utf-8", errors="replace")
        tree = parser.parse(src)
        root = tree.root_node

        provenance = "tree-sitter-gdscript"
        godot_root = find_godot_root(project_root, rel_path)
        mod_name = rel_path.rsplit(".", 1)[0].replace("/", ".")
        class_label = mod_name

        symbols: list[SymbolRecord] = []
        edges: list[EdgeRecord] = []
        diagnostics: list[DiagnosticRecord] = []

        # First pass for class_name so functions qualify cleanly
        for child in root.children:
            if child.type == "class_name_statement":
                name_node = child.child_by_field_name("name") or next(
                    (c for c in child.children if c.type in {"name", "identifier"}), None
                )
                if name_node is not None:
                    class_label = _node_text(name_node, src)
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=class_label,
                            qualified_name=f"{mod_name}.{class_label}",
                            kind="class",
                            line_start=child.start_point[0] + 1,
                            line_end=child.end_point[0] + 1,
                            signature=f"class_name {class_label}",
                            confidence_kind=ConfidenceKind.VERIFIED,
                            provenance=provenance,
                        )
                    )

        seen_fn: dict[str, int] = {}

        def _visit_gd(node: Any, is_error_ctx: bool = False) -> None:
            nonlocal edges
            err_here = is_error_ctx or node.type == "ERROR" or node.has_error
            if node.type == "extends_statement":
                type_node = next((c for c in node.children if c.is_named), None)
                if type_node is not None:
                    target = _node_text(type_node, src).strip("\"'")
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=class_label,
                            source_file=rel_path,
                            target_symbol=target,
                            target_file=None,
                            kind="inherits",
                            confidence_kind=ConfidenceKind.VERIFIED,
                            confidence_score=1.0,
                            provenance=provenance,
                            evidence=(f"extends {target} at {rel_path}:{node.start_point[0] + 1}"),
                            line=node.start_point[0] + 1,
                            calibrated=False,
                        )
                    )
            elif node.type == "signal_statement":
                name_node = next(
                    (c for c in node.children if c.type in {"name", "identifier"}), None
                )
                if name_node is not None:
                    sname = _node_text(name_node, src)
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=sname,
                            qualified_name=f"{class_label}.{sname}",
                            kind="signal",
                            line_start=node.start_point[0] + 1,
                            line_end=node.end_point[0] + 1,
                            signature=_compact_sig(_node_text(node, src)),
                            confidence_kind=ConfidenceKind.VERIFIED,
                            provenance=provenance,
                        )
                    )
            elif node.type in {"const_statement", "variable_statement"}:
                name_node = next(
                    (c for c in node.children if c.type in {"name", "identifier"}), None
                )
                if name_node is not None:
                    vname = _node_text(name_node, src)
                    kind = "constant" if node.type == "const_statement" else "variable"
                    first_line = _node_text(node, src).splitlines()[0]
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=vname,
                            qualified_name=f"{class_label}.{vname}",
                            kind=kind,
                            line_start=node.start_point[0] + 1,
                            line_end=node.end_point[0] + 1,
                            signature=_compact_sig(first_line),
                            confidence_kind=ConfidenceKind.VERIFIED,
                            provenance=provenance,
                        )
                    )
            elif node.type == "function_definition":
                name_node = next(
                    (c for c in node.children if c.type in {"name", "identifier"}), None
                )
                if name_node is not None:
                    fn_name = _node_text(name_node, src)
                    count = seen_fn.get(fn_name, 0) + 1
                    seen_fn[fn_name] = count
                    qname = (
                        f"{class_label}.{fn_name}"
                        if count == 1
                        else f"{class_label}.{fn_name}#{node.start_point[0] + 1}"
                    )
                    header_raw = _node_text(node, src).split(":", 1)[0]
                    conf = ConfidenceKind.HEURISTIC if node.has_error else ConfidenceKind.VERIFIED
                    symbols.append(
                        SymbolRecord(
                            project_id=project_id,
                            rel_path=rel_path,
                            name=fn_name,
                            qualified_name=qname,
                            kind="function",
                            line_start=node.start_point[0] + 1,
                            line_end=node.end_point[0] + 1,
                            signature=_compact_sig(header_raw),
                            confidence_kind=conf,
                            provenance=provenance,
                        )
                    )
            elif node.type == "ERROR":
                txt = _node_text(node, src)
                diagnostics.append(
                    DiagnosticRecord(
                        project_id=project_id,
                        provider=provenance,
                        rel_path=rel_path,
                        severity="warning",
                        kind="TreeSitterSyntaxError",
                        message=(
                            f"Incomplete or invalid GDScript syntax near "
                            f"line {node.start_point[0] + 1}"
                        ),
                        line=node.start_point[0] + 1,
                    )
                )
                if "func " in txt:
                    name_node = next(
                        (c for c in node.children if c.type in {"name", "identifier"}), None
                    )
                    if name_node is not None:
                        fn_name = _node_text(name_node, src)
                        symbols.append(
                            SymbolRecord(
                                project_id=project_id,
                                rel_path=rel_path,
                                name=fn_name,
                                qualified_name=f"{class_label}.{fn_name}#{node.start_point[0] + 1}",
                                kind="function",
                                line_start=node.start_point[0] + 1,
                                line_end=node.end_point[0] + 1,
                                signature=_compact_sig(txt),
                                confidence_kind=ConfidenceKind.HEURISTIC,
                                provenance=provenance,
                            )
                        )
            elif node.type == "string":
                raw_str = _node_text(node, src).strip("\"'")
                if raw_str.startswith("res://"):
                    target_rel, _err = resolve_res_path(project_root, godot_root, raw_str)
                    conf = (
                        ConfidenceKind.VERIFIED
                        if (target_rel is not None and not err_here)
                        else ConfidenceKind.HEURISTIC
                    )
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=class_label,
                            source_file=rel_path,
                            target_symbol=target_rel or raw_str,
                            target_file=target_rel,
                            kind="resource-ref",
                            confidence_kind=conf,
                            confidence_score=0.95 if target_rel else None,
                            provenance=provenance,
                            evidence=(
                                f"literal resource {raw_str} at "
                                f"{rel_path}:{node.start_point[0] + 1}"
                            ),
                            line=node.start_point[0] + 1,
                            calibrated=False,
                        )
                    )

            for ch in node.children:
                if ch.is_named or ch.type == "ERROR":
                    _visit_gd(ch, err_here)

        for ch in root.children:
            _visit_gd(ch, False)

        return symbols, edges, diagnostics

    def extract_jsts(
        self,
        project_id: str,
        rel_path: str,
        language: str,
        content: str,
    ) -> tuple[list[SymbolRecord], list[EdgeRecord], list[DiagnosticRecord]]:
        """Extract JS/JSX/TS/TSX multiline functions, types, imports, aliases, and errors."""
        parser = self._parsers[language]
        src = content.encode("utf-8", errors="replace")
        tree = parser.parse(src)
        root = tree.root_node

        provenance = f"tree-sitter-{language}"
        module_key = rel_path.rsplit(".", 1)[0].replace("/", ".")
        symbols: list[SymbolRecord] = []
        edges: list[EdgeRecord] = []
        diagnostics: list[DiagnosticRecord] = []
        seen_names: dict[tuple[str, str], int] = {}

        def _add_symbol(
            name: str,
            kind: str,
            node: Any,
            sig: str,
            conf: ConfidenceKind,
            parent: str | None = None,
        ) -> None:
            key = (kind, f"{parent or module_key}.{name}")
            count = seen_names.get(key, 0) + 1
            seen_names[key] = count
            base_q = f"{parent}.{name}" if parent else f"{module_key}.{name}"
            qname = base_q if count == 1 else f"{base_q}#{node.start_point[0] + 1}"
            symbols.append(
                SymbolRecord(
                    project_id=project_id,
                    rel_path=rel_path,
                    name=name,
                    qualified_name=qname,
                    kind=kind,
                    line_start=node.start_point[0] + 1,
                    line_end=node.end_point[0] + 1,
                    signature=_compact_sig(sig),
                    confidence_kind=conf,
                    provenance=provenance,
                )
            )

        def _walk_decl(node: Any, parent_class: str | None = None, exported: bool = False) -> None:
            ntype = node.type
            if ntype == "ERROR":
                diagnostics.append(
                    DiagnosticRecord(
                        project_id=project_id,
                        provider=provenance,
                        rel_path=rel_path,
                        severity="warning",
                        kind="TreeSitterSyntaxError",
                        message=f"Incomplete JS/TS syntax near line {node.start_point[0] + 1}",
                        line=node.start_point[0] + 1,
                    )
                )
                for ch in node.children:
                    if ch.is_named:
                        _walk_decl(ch, parent_class, exported)
                return

            if ntype == "import_statement":
                mod_str = next((c for c in node.children if c.type == "string"), None)
                target = _node_text(mod_str, src).strip("\"'") if mod_str else ""
                if target:
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=module_key,
                            source_file=rel_path,
                            target_symbol=target,
                            target_file=None,
                            kind="import",
                            confidence_kind=ConfidenceKind.VERIFIED,
                            confidence_score=0.95,
                            provenance=provenance,
                            evidence=(
                                f"import from '{target}' at {rel_path}:{node.start_point[0] + 1}"
                            ),
                            line=node.start_point[0] + 1,
                            calibrated=False,
                        )
                    )
                # Record aliased imports (`import { placeOrder as submitOrder }`)
                for spec in _iter_descendants(node, {"import_specifier"}):
                    ids = [c for c in spec.children if c.type == "identifier"]
                    if len(ids) == 2:
                        orig = _node_text(ids[0], src)
                        alias = _node_text(ids[1], src)
                        _add_symbol(
                            alias,
                            "import-alias",
                            spec,
                            f"import {orig} as {alias} from '{target}'",
                            ConfidenceKind.VERIFIED,
                        )
                return

            if ntype == "export_statement":
                src_str = next((c for c in node.children if c.type == "string"), None)
                reexp_target = _node_text(src_str, src).strip("\"'") if src_str else None
                if reexp_target:
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=module_key,
                            source_file=rel_path,
                            target_symbol=reexp_target,
                            target_file=None,
                            kind="re-export",
                            confidence_kind=ConfidenceKind.VERIFIED,
                            confidence_score=0.95,
                            provenance=provenance,
                            evidence=(
                                f"re-export from '{reexp_target}' at "
                                f"{rel_path}:{node.start_point[0] + 1}"
                            ),
                            line=node.start_point[0] + 1,
                            calibrated=False,
                        )
                    )
                for spec in _iter_descendants(node, {"export_specifier"}):
                    ids = [c for c in spec.children if c.type == "identifier"]
                    if ids:
                        alias = _node_text(ids[-1], src)
                        _add_symbol(
                            alias,
                            "export-alias",
                            spec,
                            _node_text(node, src),
                            ConfidenceKind.VERIFIED,
                        )
                for ns in _iter_descendants(node, {"namespace_export"}):
                    ident = next((c for c in ns.children if c.type == "identifier"), None)
                    if ident is not None:
                        _add_symbol(
                            _node_text(ident, src),
                            "export-alias",
                            ns,
                            _node_text(node, src),
                            ConfidenceKind.VERIFIED,
                        )
                for ch in node.children:
                    excl = {"export_clause", "namespace_export", "string"}
                    if ch.is_named and ch.type not in excl:
                        _walk_decl(ch, parent_class, exported=True)
                return

            if ntype in {"function_declaration", "generator_function_declaration"}:
                ident = next((c for c in node.children if c.type == "identifier"), None)
                if ident is not None:
                    fname = _node_text(ident, src)
                    sig_head = _node_text(node, src).split("{", 1)[0]
                    conf = ConfidenceKind.HEURISTIC if node.has_error else ConfidenceKind.VERIFIED
                    _add_symbol(fname, "function", node, sig_head, conf)
                for ch in node.children:
                    if ch.type == "statement_block":
                        _scan_calls(ch)
                return

            if ntype in {"lexical_declaration", "variable_declaration"}:
                for decl in node.children:
                    if decl.type != "variable_declarator":
                        continue
                    ident = next((c for c in decl.children if c.type == "identifier"), None)
                    if ident is None:
                        continue
                    vname = _node_text(ident, src)
                    fn_child = next(
                        (
                            c
                            for c in decl.children
                            if c.type in {"arrow_function", "function_expression", "function"}
                        ),
                        None,
                    )
                    if fn_child is not None:
                        sig_head = _node_text(decl, src).split("{", 1)[0]
                        conf = (
                            ConfidenceKind.HEURISTIC if decl.has_error else ConfidenceKind.VERIFIED
                        )
                        _add_symbol(vname, "function", decl, sig_head, conf)
                        _scan_calls(fn_child)
                    else:
                        _scan_calls(decl)
                return

            if ntype in {"class_declaration", "abstract_class_declaration"}:
                ident = next(
                    (c for c in node.children if c.type in {"type_identifier", "identifier"}),
                    None,
                )
                cname = _node_text(ident, src) if ident is not None else "AnonymousClass"
                sig_head = _node_text(node, src).split("{", 1)[0]
                conf = ConfidenceKind.HEURISTIC if node.has_error else ConfidenceKind.VERIFIED
                _add_symbol(cname, "class", node, sig_head, conf)
                for heritage in _iter_descendants(node, {"extends_clause"}):
                    base = next((c for c in heritage.children if c.is_named), None)
                    if base is not None:
                        bname = _node_text(base, src)
                        edges.append(
                            EdgeRecord(
                                project_id=project_id,
                                source_symbol=f"{module_key}.{cname}",
                                source_file=rel_path,
                                target_symbol=bname,
                                target_file=None,
                                kind="inherits",
                                confidence_kind=ConfidenceKind.VERIFIED,
                                confidence_score=0.95,
                                provenance=provenance,
                                evidence=(
                                    f"class {cname} extends {bname} at "
                                    f"{rel_path}:{node.start_point[0] + 1}"
                                ),
                                line=node.start_point[0] + 1,
                                calibrated=False,
                            )
                        )
                body = next((c for c in node.children if c.type == "class_body"), None)
                if body is not None:
                    for ch in body.children:
                        if ch.type == "method_definition":
                            m_ident = next(
                                (
                                    c
                                    for c in ch.children
                                    if c.type in {"property_identifier", "identifier"}
                                ),
                                None,
                            )
                            if m_ident is not None:
                                mname = _node_text(m_ident, src)
                                msig = _node_text(ch, src).split("{", 1)[0]
                                mconf = (
                                    ConfidenceKind.HEURISTIC
                                    if ch.has_error
                                    else ConfidenceKind.VERIFIED
                                )
                                _add_symbol(mname, "method", ch, msig, mconf, parent=cname)
                            _scan_calls(ch)
                return

            if ntype == "interface_declaration":
                ident = next((c for c in node.children if c.type == "type_identifier"), None)
                if ident is not None:
                    _add_symbol(
                        _node_text(ident, src),
                        "interface",
                        node,
                        _node_text(node, src).split("{", 1)[0],
                        ConfidenceKind.VERIFIED,
                    )
                return

            if ntype == "type_alias_declaration":
                ident = next((c for c in node.children if c.type == "type_identifier"), None)
                if ident is not None:
                    _add_symbol(
                        _node_text(ident, src),
                        "type",
                        node,
                        _node_text(node, src),
                        ConfidenceKind.VERIFIED,
                    )
                return

            _scan_calls(node)

        def _scan_calls(node: Any) -> None:
            for call in _iter_descendants(node, {"call_expression"}):
                fn_node = call.child_by_field_name("function") or (
                    call.children[0] if call.children else None
                )
                args_node = call.child_by_field_name("arguments") or next(
                    (c for c in call.children if c.type == "arguments"), None
                )
                if fn_node is None or args_node is None:
                    continue
                fn_txt = _node_text(fn_node, src)
                str_args = [
                    c for c in args_node.children if c.type in {"string", "template_string"}
                ]
                if fn_txt == "require" and str_args:
                    mod = _node_text(str_args[0], src).strip("\"'`")
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=module_key,
                            source_file=rel_path,
                            target_symbol=mod,
                            target_file=None,
                            kind="import",
                            confidence_kind=ConfidenceKind.VERIFIED,
                            confidence_score=0.9,
                            provenance=provenance,
                            evidence=f"require('{mod}') at {rel_path}:{call.start_point[0] + 1}",
                            line=call.start_point[0] + 1,
                            calibrated=False,
                        )
                    )
                elif fn_txt == "fetch" and str_args:
                    url = _node_text(str_args[0], src).strip("\"'`")
                    edges.append(
                        EdgeRecord(
                            project_id=project_id,
                            source_symbol=module_key,
                            source_file=rel_path,
                            target_symbol=url,
                            target_file=None,
                            kind="http-observation",
                            confidence_kind=ConfidenceKind.HEURISTIC,
                            confidence_score=None,
                            provenance=provenance,
                            evidence=(
                                f"fetch('{url}') syntax observation at "
                                f"{rel_path}:{call.start_point[0] + 1}"
                            ),
                            line=call.start_point[0] + 1,
                            calibrated=False,
                        )
                    )
                elif "." in fn_txt and str_args:
                    obj, meth = fn_txt.rsplit(".", 1)
                    if obj in {"app", "router"} and meth.lower() in _RE_EXPRESS_METHODS:
                        route_path = _node_text(str_args[0], src).strip("\"'`")
                        route_name = f"{meth.upper()} {route_path}"
                        _add_symbol(
                            route_name,
                            "route",
                            call,
                            f"{route_name} ({rel_path}:{call.start_point[0] + 1})",
                            ConfidenceKind.HEURISTIC,
                        )
                        edges.append(
                            EdgeRecord(
                                project_id=project_id,
                                source_symbol=route_name,
                                source_file=rel_path,
                                target_symbol=module_key,
                                target_file=rel_path,
                                kind="serves",
                                confidence_kind=ConfidenceKind.HEURISTIC,
                                confidence_score=None,
                                provenance=provenance,
                                evidence=(
                                    f"route registration {route_name} at "
                                    f"{rel_path}:{call.start_point[0] + 1}"
                                ),
                                line=call.start_point[0] + 1,
                                calibrated=False,
                            )
                        )

        for ch in root.children:
            _walk_decl(ch)

        if root.has_error:
            err_lines: set[int] = {d.line for d in diagnostics if d.line is not None}
            stack = list(reversed(root.children))
            while stack:
                node = stack.pop()
                if node.type == "ERROR" or node.is_missing:
                    ln = int(node.start_point[0] + 1)
                    if ln not in err_lines:
                        err_lines.add(ln)
                        diagnostics.append(
                            DiagnosticRecord(
                                project_id=project_id,
                                provider=provenance,
                                rel_path=rel_path,
                                severity="warning",
                                kind="TreeSitterSyntaxError",
                                message=f"Incomplete JS/TS syntax near line {ln}",
                                line=ln,
                            )
                        )
                elif node.has_error:
                    stack.extend(reversed(node.children))
            if not any(d.kind == "TreeSitterSyntaxError" for d in diagnostics):
                diagnostics.append(
                    DiagnosticRecord(
                        project_id=project_id,
                        provider=provenance,
                        rel_path=rel_path,
                        severity="warning",
                        kind="TreeSitterSyntaxError",
                        message="Incomplete JS/TS syntax detected by Tree-sitter",
                        line=1,
                    )
                )

        return symbols, edges, diagnostics


def _iter_descendants(node: Any, types: set[str]) -> list[Any]:
    out: list[Any] = []
    stack = list(reversed(node.children))
    while stack:
        curr = stack.pop()
        if curr.type in types:
            out.append(curr)
        stack.extend(reversed(curr.children))
    return out


_DECLARATIONS = {
    "function_definition": "function",
    "function_declaration": "function",
    "function_item": "function",
    "method_declaration": "method",
    "constructor_declaration": "constructor",
    "type_spec": "type",
    "type_alias": "type",
    "class_declaration": "class",
    "class_specifier": "class",
    "interface_declaration": "interface",
    "struct_item": "struct",
    "struct_specifier": "struct",
    "struct_declaration": "struct",
    "enum_item": "enum",
    "enum_declaration": "enum",
    "enum_specifier": "enum",
    "trait_item": "trait",
    "record_declaration": "record",
    "type_item": "type",
    "create_table": "table",
    "create_view": "view",
    "create_function": "function",
}


def _declaration_name(node: Any, language: str) -> Any:
    if language == "sql":
        return next((n for n in node.named_children if n.type == "object_reference"), None)
    if language in {"c", "cpp"} and node.type == "function_definition":
        cursor = node.child_by_field_name("declarator")
        while cursor and cursor.type in {
            "function_declarator",
            "pointer_declarator",
            "reference_declarator",
            "parenthesized_declarator",
        }:
            cursor = cursor.child_by_field_name("declarator") or cursor.named_child(0)
        return cursor
    return node.child_by_field_name("name")
