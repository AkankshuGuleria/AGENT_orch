"""Read-only MCP tools bound to one checkout at launch."""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from agent_orch.indexing.discovery import discover_repository_files
from agent_orch.memory import MemoryStore
from agent_orch.models import ContextPackage, DrillDownKind, ProjectRecord, utc_now_iso
from agent_orch.security.filters import UNTRUSTED_DATA_NOTICE, sanitize_external_text
from agent_orch.tasks.journal import TaskJournalService

_ABSOLUTE = re.compile(r"(?i)(?:[a-z]:[\\/]|(?<![\w.])/(?:[^/\s]+/)+|\\\\)[^\s]*")


def _clean(value: object) -> object:
    if isinstance(value, str):
        return _ABSOLUTE.sub("[local path]", sanitize_external_text(value))
    if isinstance(value, list):
        return [_clean(v) for v in value]
    if isinstance(value, dict):
        return {key: _clean(v) for key, v in value.items()}
    return value


def serve(project: ProjectRecord, journal: TaskJournalService) -> None:
    server = FastMCP("Agent Orch")
    readonly = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    repo = journal.repo

    def read(operation: Callable[[ProjectRecord], object]) -> dict[str, Any]:
        try:
            current = repo.get_project(project.project_id)
            if (
                current is None
                or project.worktree_id != current.worktree_id
                or current.root_path != project.root_path
                or str(Path(current.root_path).resolve(strict=True)) != project.root_path
            ):
                raise ValueError
            return {"notice": UNTRUSTED_DATA_NOTICE, "data": _clean(operation(current))}
        except Exception:
            raise ValueError("Read refused. Check the selected project, index and input.") from None

    @server.tool(annotations=readonly)
    def search(query: str) -> dict[str, Any]:
        """Find symbols and text locations in the selected up-to-date index."""

        def operation(p: ProjectRecord) -> object:
            files = discover_repository_files(Path(p.root_path)).files
            if (
                not query.strip()
                or len(query) > 400
                or not files
                or ({f.rel_path: f.sha256 for f in files} != repo.get_file_hashes(p.project_id))
            ):
                raise ValueError
            return [
                hit.model_dump(exclude={"snippet"})
                for hit in journal.compiler.pipeline.search(p, query, limit=12)
            ]

        return read(operation)

    @server.tool(annotations=readonly)
    def context(objective: str) -> dict[str, Any]:
        """Retrieve ranked declarations and evidence locations without creating a snapshot."""

        def operation(p: ProjectRecord) -> object:
            if not p.state_fingerprint or not objective.strip() or len(objective) > 600:
                raise ValueError
            package, _ = journal.compiler.compile(
                p,
                objective,
                token_budget=4096,
                auto_index=False,
                save_snapshot=False,
                use_cartograph=False,
                tokenizer_spec="estimate",
            )
            return {
                "symbols": [
                    s.model_dump(exclude={"signature", "project_id"})
                    for s in package.relevant_symbols
                ],
                "evidence": [e.model_dump(exclude={"content"}) for e in package.excerpts],
                "fingerprint": package.state_fingerprint,
            }

        return read(operation)

    @server.tool(annotations=readonly)
    def memory() -> dict[str, Any]:
        """List current, non-conflicting claims for this checkout."""
        return read(
            lambda p: [
                item.model_dump(exclude={"project_id", "worktree_id"})
                for item in MemoryStore(repo.db).recall(p)[:50]
            ]
        )

    @server.tool(annotations=readonly)
    def verification(task_id: str) -> dict[str, Any]:
        """Read the latest verification result and its freshness for a local task."""

        def operation(p: ProjectRecord) -> object:
            if not re.fullmatch(r"[0-9a-f-]{36}", task_id):
                raise ValueError
            package, _ = journal.resume_task(
                p, task_id, token_budget=65536, tokenizer_spec="estimate"
            )
            latest = package.last_verification
            return (
                latest.model_dump(
                    include={
                        "result",
                        "origin",
                        "currency_status",
                        "is_current",
                        "is_machine_verified",
                        "recorded_at",
                        "tested_fingerprint",
                    }
                )
                if latest
                else None
            )

        return read(operation)

    @server.tool(annotations=readonly)
    def drill_down(kind: str, target: str, budget: int = 1024) -> dict[str, Any]:
        """Run a read-only progressive drill-down (symbol|neighbors|outline|query)."""

        def operation(p: ProjectRecord) -> object:
            if (
                kind not in {"symbol", "neighbors", "outline", "query"}
                or not target.strip()
                or len(target) > 400
                or budget < 256
                or budget > 8192
                or not p.state_fingerprint
            ):
                raise ValueError
            anchor_pkg = ContextPackage(
                package_id="mcp-drilldown-anchor",
                project_id=p.project_id,
                project_slug=p.slug,
                project_name=p.name,
                worktree_id=p.worktree_id,
                index_generation=p.index_generation,
                task=target,
                token_budget=budget,
                reserve_output_tokens=0,
                effective_budget=budget,
                estimated_tokens=0,
                state_fingerprint=p.state_fingerprint,
                generated_at=utc_now_iso(),
                untrusted_data_notice=UNTRUSTED_DATA_NOTICE,
                objective=target,
                project_state={},
            )
            res = journal.compiler.drill_down(
                anchor_pkg,
                p,
                kind=cast(DrillDownKind, kind),
                target=target,
                token_budget=budget,
                tokenizer_spec="estimate",
            )
            return res.model_dump(exclude={"package_id", "project_id", "worktree_id"})

        return read(operation)

    server.run(transport="stdio")
