"""Versioned, replaceable adapter for Rexy-5097/cartograph CLI."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from agent_orch.models import (
    CartographCapability,
    ConfidenceKind,
    DiagnosticRecord,
    EdgeRecord,
    ToolAvailability,
)
from agent_orch.security.filters import (
    SecurityBoundaryError,
    ensure_within_root,
    is_secret_path,
    sanitize_external_text,
)

SUPPORTED_CARTOGRAPH_SCHEMAS = frozenset({"1.2", "1.3", "1.4", "1.5"})
CARTOGRAPH_SUPPORTED_LANGUAGES = ["typescript", "tsx", "python"]
CARTOGRAPH_SUPPORTED_COMMANDS = [
    "summary",
    "trace",
    "blast",
    "diff",
    "parse",
    "normalize",
    "match",
    "version",
]

_VERIFIED_PROVENANCES = frozenset(
    {
        "lsp-symbol-resolution",
        "openapi-spec",
        "static-import-resolution",
    }
)


def _validate_provider_file(
    repo_root: Path,
    raw_file: str | None,
    allowed_files: set[str] | None,
) -> tuple[bool, str | None]:
    """Validate an external provider's file reference stays inside allowed project files."""
    if raw_file is None or raw_file == "":
        return True, None
    rel = raw_file.replace("\\", "/").lstrip("/")
    if rel == ".":
        return True, "."
    secret, _ = is_secret_path(rel)
    if secret:
        return False, None
    try:
        resolved = ensure_within_root(repo_root, repo_root / rel)
        rel_clean = resolved.relative_to(Path(os.path.realpath(repo_root))).as_posix()
    except (SecurityBoundaryError, ValueError):
        return False, None
    if allowed_files is not None and rel_clean not in allowed_files:
        return False, None
    return True, rel_clean


def _sanitize_json_payload(
    obj: Any,
    repo_root: Path,
    allowed_files: set[str] | None,
) -> Any:
    """Recursively sanitize external Cartograph JSON responses before display or caching."""
    if isinstance(obj, str):
        return sanitize_external_text(obj)
    if isinstance(obj, list):
        return [_sanitize_json_payload(item, repo_root, allowed_files) for item in obj]
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            if k in {"file", "source_file", "target_file"} and isinstance(v, str):
                ok, safe_rel = _validate_provider_file(repo_root, v, allowed_files)
                cleaned[k] = safe_rel if ok else "<redacted-denied-path>"
            else:
                cleaned[k] = _sanitize_json_payload(v, repo_root, allowed_files)
        return cleaned
    return obj


@dataclass
class CartographAnalysisResult:
    """Normalized outcome of running Cartograph against a repository."""

    available: bool
    ok: bool
    exit_code: int | None
    schema_version: str | None = None
    summary: dict[str, Any] = field(default_factory=dict)
    languages: dict[str, int] = field(default_factory=dict)
    skipped_directories: list[str] = field(default_factory=list)
    edges: list[EdgeRecord] = field(default_factory=list)
    diagnostics: list[DiagnosticRecord] = field(default_factory=list)
    denied_filtered_count: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    raw_payload: dict[str, Any] = field(default_factory=dict)
    fallback_reason: str | None = None


class CartographAdapter:
    """Versioned subprocess adapter isolating Cartograph behind a replaceable contract."""

    def __init__(self, executable: str | None = None, timeout_seconds: int = 120) -> None:
        self._configured_executable = executable
        self.timeout_seconds = timeout_seconds

    def resolve_executable(self) -> str | None:
        """Locate the Cartograph CLI binary without guessing or executing untrusted repo code."""
        if self._configured_executable:
            cand = Path(self._configured_executable)
            return str(cand) if cand.is_file() else shutil.which(self._configured_executable)
        env_bin = os.environ.get("CARTOGRAPH_BIN")
        if env_bin:
            cand = Path(env_bin)
            return str(cand) if cand.is_file() else shutil.which(env_bin)
        return shutil.which("cartograph")

    def probe_capabilities(self) -> CartographCapability:
        """Check whether Cartograph is installed and inspect its version/spec contract."""
        exe = self.resolve_executable()
        if not exe:
            return CartographCapability(
                status=ToolAvailability.UNAVAILABLE,
                reason="cartograph binary not found in PATH or CARTOGRAPH_BIN",
            )
        try:
            proc = subprocess.run(
                [exe, "version", "--json"],
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return CartographCapability(
                status=ToolAvailability.ERROR,
                executable_path=exe,
                reason=sanitize_external_text(f"failed to invoke cartograph version: {exc}"),
            )

        if proc.returncode != 0:
            return CartographCapability(
                status=ToolAvailability.ERROR,
                executable_path=exe,
                reason=f"cartograph version --json exited with code {proc.returncode}",
            )

        try:
            data = json.loads(proc.stdout)
        except json.JSONDecodeError as exc:
            return CartographCapability(
                status=ToolAvailability.ERROR,
                executable_path=exe,
                reason=f"invalid JSON from cartograph version: {exc}",
            )

        return CartographCapability(
            status=ToolAvailability.AVAILABLE,
            executable_path=exe,
            version=sanitize_external_text(str(data["version"])) if data.get("version") else None,
            spec_version=(
                sanitize_external_text(str(data["spec_version"]))
                if data.get("spec_version")
                else None
            ),
            milestone=(
                sanitize_external_text(str(data["milestone"])) if data.get("milestone") else None
            ),
            commit=sanitize_external_text(str(data["commit"])) if data.get("commit") else None,
            target=sanitize_external_text(str(data["target"])) if data.get("target") else None,
            supported_languages=list(CARTOGRAPH_SUPPORTED_LANGUAGES),
            supported_commands=list(CARTOGRAPH_SUPPORTED_COMMANDS),
        )

    def _run_json(self, args: list[str]) -> tuple[int | None, dict[str, Any] | None, str | None]:
        exe = self.resolve_executable()
        if not exe:
            return None, None, "cartograph binary unavailable"
        try:
            proc = subprocess.run(
                [exe, *args],
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, None, f"cartograph timed out after {self.timeout_seconds}s"
        except (OSError, subprocess.SubprocessError) as exc:
            return None, None, sanitize_external_text(f"cartograph execution failed: {exc}")

        stdout = proc.stdout.strip()
        if not stdout:
            err = sanitize_external_text(
                proc.stderr.strip() or f"exit code {proc.returncode} with empty stdout"
            )
            return proc.returncode, None, err

        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            return proc.returncode, None, f"malformed JSON from cartograph: {exc}"

        if not isinstance(payload, dict):
            return proc.returncode, None, "expected JSON object from cartograph"
        return proc.returncode, payload, None

    def analyze_repository(
        self,
        project_id: str,
        repo_path: Path,
        *,
        allowed_files: set[str] | None = None,
    ) -> CartographAnalysisResult:
        """Run `cartograph --json <repo_path>` and normalize sanitized nodes/edges/diagnostics."""
        rc, payload, err = self._run_json(["--json", str(repo_path)])
        if payload is None:
            return CartographAnalysisResult(
                available=rc is not None,
                ok=False,
                exit_code=rc,
                fallback_reason=err,
            )

        schema_ver = payload.get("schema_version")
        if schema_ver not in SUPPORTED_CARTOGRAPH_SCHEMAS:
            return CartographAnalysisResult(
                available=True,
                ok=False,
                exit_code=rc,
                schema_version=str(schema_ver) if schema_ver is not None else None,
                errors=list(payload.get("errors", [])),
                fallback_reason=f"unsupported Cartograph schema version: {schema_ver}",
            )

        errors = list(payload.get("errors", []))
        if rc not in (0, 7) or (errors and "nodes" not in payload):
            msg = errors[0].get("message") if errors else f"cartograph exited {rc}"
            return CartographAnalysisResult(
                available=True,
                ok=False,
                exit_code=rc,
                schema_version=schema_ver,
                errors=errors,
                fallback_reason=sanitize_external_text(str(msg)),
            )

        nodes_by_id: dict[int, dict[str, Any]] = {}
        for node in payload.get("nodes", []):
            if isinstance(node, dict) and "id" in node:
                nodes_by_id[int(node["id"])] = node

        denied_filtered = 0
        edges: list[EdgeRecord] = []
        for raw_edge in payload.get("edges", []):
            if not isinstance(raw_edge, dict):
                continue
            src_node = nodes_by_id.get(int(raw_edge.get("source", -1)), {})
            tgt_node = nodes_by_id.get(int(raw_edge.get("target", -1)), {})
            ok_src, clean_src = _validate_provider_file(
                repo_path, src_node.get("file"), allowed_files
            )
            ok_tgt, clean_tgt = _validate_provider_file(
                repo_path, tgt_node.get("file"), allowed_files
            )
            ok_obs, _ = _validate_provider_file(repo_path, raw_edge.get("file"), allowed_files)
            if not (ok_src and ok_tgt and ok_obs):
                denied_filtered += 1
                continue

            src_name = sanitize_external_text(
                str(src_node.get("name", f"node:{raw_edge.get('source')}"))
            )
            tgt_name = sanitize_external_text(
                str(tgt_node.get("name", f"node:{raw_edge.get('target')}"))
            )
            raw_prov = sanitize_external_text(str(raw_edge.get("provenance", "unknown")))
            conf = float(raw_edge.get("confidence", 0.0))
            if raw_prov in _VERIFIED_PROVENANCES or (raw_prov == "route-matcher" and conf >= 0.90):
                conf_kind = ConfidenceKind.VERIFIED
            else:
                conf_kind = ConfidenceKind.HEURISTIC

            edges.append(
                EdgeRecord(
                    project_id=project_id,
                    source_symbol=src_name,
                    source_file=clean_src,
                    target_symbol=tgt_name,
                    target_file=clean_tgt,
                    kind=sanitize_external_text(str(raw_edge.get("kind", "unknown"))),
                    confidence_kind=conf_kind,
                    confidence_score=conf,
                    provenance=f"cartograph:{raw_prov}",
                    evidence=sanitize_external_text(str(raw_edge.get("evidence", ""))),
                    line=raw_edge.get("line"),
                    calibrated=False,
                )
            )

        diagnostics: list[DiagnosticRecord] = []
        for diag in payload.get("diagnostics", []):
            if not isinstance(diag, dict):
                continue
            ok_diag, clean_diag_file = _validate_provider_file(
                repo_path, diag.get("file"), allowed_files
            )
            if not ok_diag:
                denied_filtered += 1
                continue
            sev_raw = str(diag.get("severity", "warning"))
            severity = "error" if sev_raw == "error" else "warning"
            diagnostics.append(
                DiagnosticRecord(
                    project_id=project_id,
                    provider="cartograph",
                    rel_path=clean_diag_file or "",
                    severity=severity,  # type: ignore[arg-type]
                    kind=sanitize_external_text(str(diag.get("kind", "Diagnostic"))),
                    message=sanitize_external_text(str(diag.get("message", ""))),
                    line=diag.get("line"),
                )
            )

        repo_meta = payload.get("repository", {})
        return CartographAnalysisResult(
            available=True,
            ok=True,
            exit_code=rc,
            schema_version=schema_ver,
            summary=dict(payload.get("summary", {})),
            languages=dict(payload.get("languages", {})),
            skipped_directories=list(repo_meta.get("skipped_directories", [])),
            edges=edges,
            diagnostics=diagnostics,
            denied_filtered_count=denied_filtered,
            errors=errors,
            raw_payload=_sanitize_json_payload(payload, repo_path, allowed_files),
        )

    def trace_symbol(
        self,
        repo_path: Path,
        symbol: str,
        max_depth: int = 10,
        exclude_tests: bool = False,
        allowed_files: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run `cartograph trace <symbol> --path <repo> --json` with output sanitization."""
        args = ["trace", "--json", "--path", str(repo_path), "--max-depth", str(max_depth)]
        if exclude_tests:
            args.append("--exclude-tests")
        args.append(symbol)
        rc, payload, err = self._run_json(args)
        if payload is None:
            return {"available": rc is not None, "ok": False, "error": err, "exit_code": rc}
        safe = _sanitize_json_payload(payload, repo_path, allowed_files)
        return {"available": True, "ok": rc == 0, "exit_code": rc, "data": safe}

    def blast_symbol(
        self,
        repo_path: Path,
        symbol: str,
        exclude_tests: bool = False,
        allowed_files: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run `cartograph blast <symbol> --path <repo> --json` with output sanitization."""
        args = ["blast", "--json", "--path", str(repo_path)]
        if exclude_tests:
            args.append("--exclude-tests")
        args.append(symbol)
        rc, payload, err = self._run_json(args)
        if payload is None:
            return {"available": rc is not None, "ok": False, "error": err, "exit_code": rc}
        safe = _sanitize_json_payload(payload, repo_path, allowed_files)
        return {"available": True, "ok": rc == 0, "exit_code": rc, "data": safe}

    def match_observations(
        self,
        repo_path: Path,
        exclude_tests: bool = False,
        allowed_files: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run `cartograph match <repo> --json` to expose matched and refused HTTP/ORM links."""
        args = ["match", "--json"]
        if exclude_tests:
            args.append("--exclude-tests")
        args.append(str(repo_path))
        rc, payload, err = self._run_json(args)
        if payload is None:
            return {"available": rc is not None, "ok": False, "error": err, "exit_code": rc}
        safe = _sanitize_json_payload(payload, repo_path, allowed_files)
        return {"available": True, "ok": rc == 0, "exit_code": rc, "data": safe}

    def diff_trees(
        self,
        before: Path,
        after: Path,
        allowed_files: set[str] | None = None,
    ) -> dict[str, Any]:
        """Run `cartograph diff <before> <after> --json`."""
        rc, payload, err = self._run_json(["diff", "--json", str(before), str(after)])
        if payload is None:
            return {"available": rc is not None, "ok": False, "error": err, "exit_code": rc}
        safe = _sanitize_json_payload(payload, after, allowed_files)
        return {"available": True, "ok": rc == 0, "exit_code": rc, "data": safe}
