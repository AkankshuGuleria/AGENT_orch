"""Typer CLI entrypoint for Agent_Orch."""

from __future__ import annotations

import json
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Annotated, Any, cast

import typer
from rich.console import Console
from rich.table import Table

from agent_orch import __version__
from agent_orch.adapters.cartograph import CartographAdapter
from agent_orch.adapters.models import CodingTier
from agent_orch.adapters.providers import build_default_adapters
from agent_orch.adapters.router import ModelRouter, RoutingPolicy
from agent_orch.context.compiler import (
    BudgetTooSmallError,
    ContextCompiler,
    CountTarget,
    RankingMode,
    StaleReferenceError,
)
from agent_orch.context.tokenizer import resolve_token_counter
from agent_orch.context.vector_index import probe_vector_capability
from agent_orch.indexing.discovery import compute_state_fingerprint, discover_repository_files
from agent_orch.indexing.pipeline import IndexingPipeline
from agent_orch.indexing.treesitter_provider import TreeSitterProvider
from agent_orch.memory import Layer, MemoryStore, Procedure
from agent_orch.models import (
    DrillDownKind,
    OwnershipConflictError,
    StaleVersionError,
    TaskConflictError,
    TaskEventKind,
    TaskNotes,
    TaskRole,
    TaskStatus,
    ToolAvailability,
    VerificationResultStatus,
)
from agent_orch.orchestration.scheduler import TaskOrchestrator
from agent_orch.reasoning.workflow import ReasoningWorkflowEngine, WorkflowError
from agent_orch.registry.service import ProjectRegistry
from agent_orch.registry.worktrees import compare_worktrees, create_worktree
from agent_orch.security.filters import (
    UNTRUSTED_DATA_NOTICE,
    ProjectMismatchError,
    SecurityBoundaryError,
    sanitize_external_text,
)
from agent_orch.storage.backup import audit, copy_workspace
from agent_orch.storage.db import Database, resolve_workspace_home
from agent_orch.storage.repository import WorkspaceRepository
from agent_orch.tasks.handoff import Audience, Handoff, build_handoff, verify_handoff
from agent_orch.tasks.journal import TaskJournalService
from agent_orch.tasks.verification import Check

app = typer.Typer(
    name="agent-orch",
    no_args_is_help=True,
    help="Local-first Agent Operating System for software engineering.",
)
project_app = typer.Typer(no_args_is_help=True, help="Manage isolated registered projects.")
task_app = typer.Typer(
    no_args_is_help=True,
    help="Manage persistent project/worktree task journals and safe resume.",
)
app.add_typer(project_app, name="project")
app.add_typer(task_app, name="task")

console = Console()


class RuntimeServices:
    """Wired local workspace services for a CLI invocation."""

    def __init__(self, home: Path | None = None) -> None:
        self.home = resolve_workspace_home(home)
        self.db = Database(self.home / "workspace.db")
        self.repo = WorkspaceRepository(self.db)
        self.registry = ProjectRegistry(self.repo)
        self.cartograph = CartographAdapter()
        self.treesitter = TreeSitterProvider()
        self.pipeline = IndexingPipeline(self.repo, self.cartograph, self.treesitter)
        self.compiler = ContextCompiler(self.repo, self.pipeline)
        self.tasks = TaskJournalService(self.repo, self.compiler)
        self.reasoning = ReasoningWorkflowEngine(self.db, self.repo)
        self.orchestrator = TaskOrchestrator(self.tasks, self.cartograph)


def _emit_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2))


def _services(ctx: typer.Context) -> RuntimeServices:
    home = ctx.obj.get("home") if isinstance(ctx.obj, dict) else None
    return RuntimeServices(home=home)


def _effective_project_arg(ctx: typer.Context, subcommand_project: str | None) -> str | None:
    if subcommand_project is not None:
        return subcommand_project
    if isinstance(ctx.obj, dict):
        val = ctx.obj.get("project")
        return str(val) if val is not None else None
    return None


@app.callback()
def root_options(
    ctx: typer.Context,
    home: Annotated[
        Path | None,
        typer.Option(
            "--home",
            help="Override Agent_Orch state dir (defaults to AGENT_ORCH_HOME or ~/.agent_orch).",
        ),
    ] = None,
    project: Annotated[
        str | None,
        typer.Option(
            "--project",
            help="Per-command project slug, ID, or root override without mutating active project.",
        ),
    ] = None,
) -> None:
    ctx.ensure_object(dict)
    ctx.obj["home"] = home
    ctx.obj["project"] = project


@app.command("init")
def cmd_init(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Initialize the local Agent_Orch workspace database."""
    svc = _services(ctx)
    payload = {
        "status": "initialized",
        "workspace_home": str(svc.home),
        "database_path": str(svc.db.db_path),
        "schema_version": svc.db.schema_version(),
        "fts5_ready": svc.db.check_fts5(),
        "version": __version__,
    }
    if as_json:
        _emit_json(payload)
    else:
        console.print(f"Initialized Agent_Orch workspace at [bold]{svc.home}[/bold]")


@project_app.command("add")
def cmd_project_add(
    ctx: typer.Context,
    path: Annotated[Path, typer.Argument(help="Path to the repository to register.")],
    name: Annotated[str | None, typer.Option("--name", help="Optional custom slug/name.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Register a repository into the central isolated workspace."""
    svc = _services(ctx)
    try:
        proj = svc.registry.add_project(path, name=name)
    except FileNotFoundError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        _emit_json(proj.model_dump())
    else:
        console.print(
            f"Registered project [bold]{proj.slug}[/bold] ({proj.project_id}) -> {proj.root_path}"
        )


@project_app.command("list")
def cmd_project_list(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """List all registered projects and mark the active project."""
    svc = _services(ctx)
    projects, active_id = svc.registry.list_projects()
    if as_json:
        _emit_json(
            {
                "active_project_id": active_id,
                "projects": [p.model_dump() for p in projects],
            }
        )
        return

    if not projects:
        console.print("No projects registered. Run `agent-orch project add <path>`.")
        return

    table = Table(title="Registered Projects")
    table.add_column("Active")
    table.add_column("Slug")
    table.add_column("Worktree")
    table.add_column("Stack")
    table.add_column("Branch")
    table.add_column("Root Path")
    for p in projects:
        marker = "*" if p.project_id == active_id else ""
        table.add_row(
            marker,
            p.slug,
            p.worktree_id[:12] or "-",
            ", ".join(p.stack) or "-",
            p.git_branch or "-",
            p.root_path,
        )
    console.print(table)


@project_app.command("use")
def cmd_project_use(
    ctx: typer.Context,
    identifier: Annotated[str, typer.Argument(help="Project slug, project_id, or root path.")],
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Switch the active project."""
    svc = _services(ctx)
    try:
        proj = svc.registry.use_project(identifier)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    if as_json:
        _emit_json(proj.model_dump())
    else:
        console.print(f"Active project switched to [bold]{proj.slug}[/bold] ({proj.root_path})")


@project_app.command("inspect")
def cmd_project_inspect(
    ctx: typer.Context,
    identifier: Annotated[str | None, typer.Argument(help="Optional project slug or ID.")] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Inspect stack, Git state, index totals, and recent context snapshots."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, identifier)
    try:
        info = svc.registry.inspect_project(target)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    if as_json:
        _emit_json(info)
    else:
        proj = info["project"]
        stats = info["index_stats"]
        console.print(
            f"[bold]{proj['name']}[/bold] (slug: {proj['slug']}, id: {proj['project_id']}, "
            f"worktree: {proj.get('worktree_id', '')})"
        )
        console.print(f"Root: {proj['root_path']}")
        console.print(f"Stack: {', '.join(proj['stack']) or 'none'}")
        console.print(
            f"Files: {stats['total_files']} | Symbols: {stats['total_symbols']} | "
            f"Edges: {stats['total_edges']} | Gen: {proj.get('index_generation', 0)} "
            f"({proj.get('last_index_status', 'never')})"
        )
        console.print(f"Fingerprint: {proj['state_fingerprint'] or '<unindexed>'}")


@app.command("index")
def cmd_index(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    no_cartograph: Annotated[
        bool, typer.Option("--no-cartograph", help="Skip Cartograph adapter.")
    ] = False,
    no_treesitter: Annotated[
        bool, typer.Option("--no-treesitter", help="Skip Tree-sitter provider.")
    ] = False,
    force: Annotated[bool, typer.Option("--force", help="Force re-parse of all files.")] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Run atomic incremental discovery, parsing, and Cartograph indexing."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        stats = svc.pipeline.index_project(
            proj,
            use_cartograph=not no_cartograph,
            use_treesitter=not no_treesitter,
            force=force,
        )
    except (KeyError, FileNotFoundError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        _emit_json(stats.model_dump())
    else:
        cg_state = "used" if stats.cartograph_used else stats.cartograph_status.value
        console.print(
            f"Indexed [bold]{proj.slug}[/bold] (gen={stats.index_generation}): "
            f"scanned={stats.files_scanned} (+{stats.files_added} ~{stats.files_updated} "
            f"={stats.files_unchanged} -{stats.files_removed}), "
            f"symbols={stats.symbols_indexed}, edges={stats.edges_indexed}, "
            f"cartograph={cg_state}, treesitter={stats.tree_sitter_used} in {stats.duration_ms}ms"
        )


@app.command("map")
def cmd_map(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show architectural map, languages, edges, and diagnostics for a project."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    data = svc.pipeline.map_project(proj)
    if as_json:
        _emit_json(data)
    else:
        stats = data["stats"]
        console.print(f"[bold]Architecture Map: {proj.slug}[/bold]")
        console.print(f"Languages: {stats['languages']}")
        console.print(f"Indexer Tiers: {stats['indexer_tiers']}")
        console.print(f"Symbols: {stats['total_symbols']} | Edges: {stats['total_edges']}")
        for edge in data["edges"][:15]:
            console.print(
                f"  {edge['source_symbol']} --[{edge['kind']}]--> {edge['target_symbol']} "
                f"({edge['confidence_kind']}, {edge['provenance']})"
            )


@app.command("trace")
def cmd_trace(
    ctx: typer.Context,
    symbol: Annotated[str, typer.Argument(help="Symbol to trace outward.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    max_depth: Annotated[int, typer.Option("--max-depth", help="Maximum traversal hops.")] = 10,
    no_cartograph: Annotated[
        bool, typer.Option("--no-cartograph", help="Use local graph only.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Trace a symbol's relationships across the stack."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    result = svc.pipeline.trace_symbol(
        proj, symbol, max_depth=max_depth, use_cartograph=not no_cartograph
    )
    if as_json:
        _emit_json(result)
    else:
        console.print(f"[bold]Trace ({result['provider']}): {symbol}[/bold]")
        console.print(json.dumps(result, indent=2))


@app.command("impact")
def cmd_impact(
    ctx: typer.Context,
    symbol: Annotated[str, typer.Argument(help="Target symbol for blast radius analysis.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    no_cartograph: Annotated[
        bool, typer.Option("--no-cartograph", help="Use local graph only.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Compute reverse dependents (blast radius) of a symbol."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    result = svc.pipeline.impact_symbol(proj, symbol, use_cartograph=not no_cartograph)
    if as_json:
        _emit_json(result)
    else:
        console.print(f"[bold]Impact ({result['provider']}): {symbol}[/bold]")
        console.print(json.dumps(result, indent=2))


@app.command("search")
def cmd_search(
    ctx: typer.Context,
    query: Annotated[str, typer.Argument(help="Symbol or full-text search query.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    kind: Annotated[str, typer.Option("--kind", help="Filter: all | symbol | text.")] = "all",
    limit: Annotated[int, typer.Option("--limit", help="Maximum hits to return.")] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Search symbols and indexed repository text safely within a single project."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    hits = svc.pipeline.search(proj, query, kind=kind, limit=limit)
    if as_json:
        _emit_json(
            {
                "query": query,
                "project": proj.slug,
                "project_id": proj.project_id,
                "worktree_id": proj.worktree_id,
                "hits": [h.model_dump() for h in hits],
            }
        )
    else:
        if not hits:
            console.print(f"No hits for '{query}' in project '{proj.slug}'.")
            return
        for h in hits:
            sym = f" {h.symbol_name}" if h.symbol_name else ""
            console.print(
                f"[{h.hit_type}] {h.rel_path}:{h.line_start}{sym} "
                f"({h.confidence_kind.value}, {h.provenance}, score={h.score:.2f})"
            )
            console.print(f"    {h.snippet}")


@app.command("inspect")
def cmd_inspect_file(
    ctx: typer.Context,
    rel_path: Annotated[str, typer.Argument(help="Repository-relative file path to read.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    start: Annotated[int, typer.Option("--start", help="1-based start line.")] = 1,
    end: Annotated[int, typer.Option("--end", help="1-based end line.")] = 200,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Read bounded, secret-redacted file lines inside a project root."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        payload = svc.pipeline.inspect_file(proj, rel_path, start_line=start, end_line=end)
    except (KeyError, FileNotFoundError, SecurityBoundaryError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        _emit_json(payload)
    else:
        header = (
            f"[bold]{payload['rel_path']}[/bold] "
            f"(lines {payload['start_line']}-{payload['end_line']} of {payload['total_lines']})"
        )
        console.print(header)
        console.print(payload["content"])


@app.command("context")
def cmd_context(
    ctx: typer.Context,
    task: Annotated[str, typer.Argument(help="Engineering task description.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    budget: Annotated[
        int, typer.Option("--budget", help="Target token budget (e.g. 2048, 4096, 8192).")
    ] = 8192,
    reserve_output: Annotated[
        int, typer.Option("--reserve-output", help="Reserved response allowance tokens.")
    ] = 0,
    tokenizer: Annotated[
        str, typer.Option("--tokenizer", help="auto | chars_div_4 | hf-local | <path>.")
    ] = "auto",
    rank_mode: Annotated[
        str,
        typer.Option(
            "--rank-mode",
            help=(
                "lexical_only | m1_baseline | enhanced_no_pagerank | "
                "enhanced_pagerank | enhanced_vector."
            ),
        ),
    ] = "enhanced_no_pagerank",
    explain: Annotated[
        bool, typer.Option("--explain", help="Include ranking explanations in package.")
    ] = False,
    prior_decision: Annotated[
        str | None, typer.Option("--prior-decision", help="User-supplied prior decision note.")
    ] = None,
    failed_attempt: Annotated[
        str | None, typer.Option("--failed-attempt", help="User-supplied failed attempt note.")
    ] = None,
    acceptance_check: Annotated[
        str | None, typer.Option("--acceptance-check", help="User-supplied acceptance check note.")
    ] = None,
    fmt: Annotated[
        str, typer.Option("--format", help="Output format: auto | markdown | json.")
    ] = "auto",
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional path to write compiled output.")
    ] = None,
    no_index: Annotated[
        bool, typer.Option("--no-index", help="Skip automatic incremental index refresh.")
    ] = False,
    no_cartograph: Annotated[
        bool, typer.Option("--no-cartograph", help="Skip Cartograph during refresh.")
    ] = False,
    no_treesitter: Annotated[
        bool, typer.Option("--no-treesitter", help="Skip Tree-sitter during refresh.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Force JSON output format.")] = False,
) -> None:
    """Compile a compact, 3-level evidence-backed context package for a task."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    fmt_low = fmt.lower()
    is_json_out = (
        as_json
        or fmt_low == "json"
        or (fmt_low == "auto" and out is not None and out.suffix.lower() == ".json")
    )
    if is_json_out:
        output_fmt = "json"
        counted_target: CountTarget = "serialized_json"
    else:
        output_fmt = "markdown"
        counted_target = "serialized_markdown"

    notes: TaskNotes | None = None
    if prior_decision or failed_attempt or acceptance_check:
        notes = TaskNotes(
            prior_decision=prior_decision,
            failed_attempt=failed_attempt,
            next_acceptance_check=acceptance_check,
        )

    try:
        proj = svc.registry.resolve_project(target)
        pkg, markdown = svc.compiler.compile(
            proj,
            task,
            token_budget=budget,
            reserve_output_tokens=reserve_output,
            ranking_mode=cast(RankingMode, rank_mode),
            tokenizer_spec=tokenizer,
            counted_target=counted_target,
            explain=explain,
            task_notes=notes,
            auto_index=not no_index,
            use_cartograph=not no_cartograph,
            use_treesitter=not no_treesitter,
        )
    except BudgetTooSmallError as exc:
        err_payload = {
            "error": "budget-too-small",
            "message": str(exc),
            "effective_budget": exc.effective_budget,
            "required_tokens": exc.required_tokens,
            "tokenizer_id": exc.tokenizer_id,
            "token_count_exact": exc.token_count_exact,
        }
        if output_fmt == "json":
            typer.echo(json.dumps(err_payload, indent=2))
        else:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    except (KeyError, ValueError, FileNotFoundError, RuntimeError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    rendered = pkg.model_dump_json() if output_fmt == "json" else markdown
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)


@app.command("context-verify")
def cmd_context_verify(
    ctx: typer.Context,
    snapshot_or_file: Annotated[
        str, typer.Argument(help="Context snapshot ID or exported JSON file path.")
    ],
    project: Annotated[
        str | None, typer.Option("--project", help="Optional project slug or ID.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Verify whether a context package matches the project and live repository state."""
    svc = _services(ctx)
    explicit_project = _effective_project_arg(ctx, project)
    try:
        pkg = svc.compiler.load_package(snapshot_or_file)
        proj = svc.registry.resolve_project(explicit_project or pkg.project_id)
        validity = svc.compiler.verify_package(pkg, proj)
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc
    except ValueError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        _emit_json(validity.model_dump())
    else:
        console.print(validity.message)
        if validity.intersecting_files:
            console.print(f"Intersecting cited/dep files: {', '.join(validity.intersecting_files)}")
        if validity.unrelated_changes:
            console.print(f"Unrelated/new changes: {', '.join(validity.unrelated_changes)}")
        if validity.removed_files:
            console.print(f"Removed: {', '.join(validity.removed_files)}")

    if not validity.project_match:
        raise typer.Exit(code=6)
    if validity.is_stale:
        raise typer.Exit(code=7)


@app.command("context-expand")
def cmd_context_expand(
    ctx: typer.Context,
    brief_or_snapshot: Annotated[
        str, typer.Argument(help="Exported brief JSON file path or snapshot ID.")
    ],
    ref: Annotated[str, typer.Option("--ref", help="Stable evidence ID (e.g. ev:...).")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    budget: Annotated[int, typer.Option("--budget", help="Token budget for expansion.")] = 1024,
    tokenizer: Annotated[
        str, typer.Option("--tokenizer", help="auto | chars_div_4 | hf-local | <path>.")
    ] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Safely expand an evidence reference through verified local project state."""
    svc = _services(ctx)
    explicit_project = _effective_project_arg(ctx, project)
    try:
        pkg = svc.compiler.load_package(brief_or_snapshot)
        proj = svc.registry.resolve_project(explicit_project or pkg.project_id)
        expanded = svc.compiler.expand_reference(
            pkg, proj, ref, token_budget=budget, tokenizer_spec=tokenizer
        )
    except (ProjectMismatchError, SecurityBoundaryError) as exc:
        if as_json:
            _emit_json({"error": "security-or-project-mismatch", "message": str(exc)})
        else:
            typer.secho(f"Refused: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=6) from exc
    except StaleReferenceError as exc:
        if as_json:
            _emit_json({"error": "stale-reference", "message": str(exc)})
        else:
            typer.secho(f"Stale: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=7) from exc
    except (KeyError, ValueError, FileNotFoundError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    if as_json:
        _emit_json(expanded.model_dump())
    else:
        tok_mode = "exact" if expanded.token_count_exact else "estimate"
        console.print(
            f"[bold]{expanded.evidence_id}[/bold] {expanded.rel_path}:"
            f"{expanded.line_start}-{expanded.line_end} "
            f"({expanded.tokens_used}/{expanded.token_budget} tokens, "
            f"{expanded.tokenizer_id}, {tok_mode})"
        )
        console.print(expanded.content)


@app.command("context-drill")
def cmd_context_drill(
    ctx: typer.Context,
    brief_or_snapshot: Annotated[
        str, typer.Argument(help="Exported brief JSON file path or snapshot ID.")
    ],
    kind: Annotated[
        str, typer.Option("--kind", help="symbol | neighbors | outline | query.")
    ],
    target: Annotated[
        str, typer.Option("--target", help="Symbol name, relative path, or follow-up query.")
    ],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    budget: Annotated[int, typer.Option("--budget", help="Token budget for drill-down.")] = 1024,
    tokenizer: Annotated[
        str, typer.Option("--tokenizer", help="auto | chars_div_4 | hf-local | <path>.")
    ] = "auto",
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Progressive M2.4 drill-down query anchored to a verified context package."""
    svc = _services(ctx)
    explicit_project = _effective_project_arg(ctx, project)
    if kind not in {"symbol", "neighbors", "outline", "query"}:
        typer.secho(f"Invalid --kind '{kind}'", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3)
    try:
        pkg = svc.compiler.load_package(brief_or_snapshot)
        proj = svc.registry.resolve_project(explicit_project or pkg.project_id)
        drill = svc.compiler.drill_down(
            pkg,
            proj,
            kind=cast(DrillDownKind, kind),
            target=target,
            token_budget=budget,
            tokenizer_spec=tokenizer,
        )
    except BudgetTooSmallError as exc:
        if as_json:
            _emit_json({"error": "budget-too-small", "message": str(exc)})
        else:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc
    except (ProjectMismatchError, SecurityBoundaryError) as exc:
        if as_json:
            _emit_json({"error": "security-or-project-mismatch", "message": str(exc)})
        else:
            typer.secho(f"Refused: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=6) from exc
    except StaleReferenceError as exc:
        if as_json:
            _emit_json({"error": "stale-reference", "message": str(exc)})
        else:
            typer.secho(f"Stale: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=7) from exc
    except KeyError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc
    except (ValueError, FileNotFoundError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=3) from exc

    if as_json:
        _emit_json(drill.model_dump())
    else:
        tok_mode = "exact" if drill.token_count_exact else "estimate"
        console.print(
            f"[bold]drill:{drill.kind}[/bold] '{drill.target}' "
            f"({drill.tokens_used}/{drill.token_budget} tokens, {drill.tokenizer_id}, {tok_mode})"
        )
        for ex in drill.excerpts:
            console.print(f"[{ex.evidence_id}] {ex.rel_path}:{ex.line_start}-{ex.line_end}")
            console.print(ex.content)
        for note in drill.notes:
            console.print(f"Note: {note}")


@app.command("status")
def cmd_status(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show workspace health, active project, and index staleness."""
    svc = _services(ctx)
    projects, active_id = svc.registry.list_projects()
    target = _effective_project_arg(ctx, project)
    try:
        active = svc.registry.resolve_project(target)
    except KeyError:
        active = None

    stale = None
    live_fp = None
    if active is not None and Path(active.root_path).is_dir():
        disc = discover_repository_files(Path(active.root_path))
        live_fp = compute_state_fingerprint({f.rel_path: f.sha256 for f in disc.files})
        stale = bool(active.state_fingerprint and live_fp != active.state_fingerprint)

    payload = {
        "version": __version__,
        "workspace_home": str(svc.home),
        "schema_version": svc.db.schema_version(),
        "projects_count": len(projects),
        "active_project_id": active_id,
        "resolved_project_id": active.project_id if active else None,
        "active_project": active.model_dump() if active else None,
        "live_fingerprint": live_fp,
        "index_stale": stale,
    }
    if as_json:
        _emit_json(payload)
    else:
        console.print(f"Workspace: {svc.home} (projects: {len(projects)})")
        if active:
            console.print(
                f"Target: {active.slug} (id={active.project_id}, "
                f"gen={active.index_generation}, status={active.last_index_status})"
            )
            console.print(f"Index stale: {stale}")
        else:
            console.print("Active: none")


@app.command("doctor")
def cmd_doctor(
    ctx: typer.Context,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Check Python, SQLite FTS5, Git, Cartograph, Tree-sitter, and local tokenizer status."""
    svc = _services(ctx)
    cartograph_cap = svc.cartograph.probe_capabilities()
    ts_cap = svc.treesitter.probe_capabilities()
    vec_cap = probe_vector_capability()
    tok = resolve_token_counter("auto")
    git_bin = shutil.which("git")
    payload = {
        "agent_orch_version": __version__,
        "python_version": sys.version.split()[0],
        "sqlite_version": sqlite3.sqlite_version,
        "fts5_available": svc.db.check_fts5(),
        "git_available": git_bin is not None,
        "git_path": git_bin,
        "cartograph": cartograph_cap.model_dump(),
        "tree_sitter": ts_cap.model_dump(),
        "local_vector": vec_cap.model_dump(),
        "local_tokenizer": {
            "tokenizer_id": tok.tokenizer_id,
            "exact": tok.is_exact,
        },
        "workspace_home": str(svc.home),
    }
    if as_json:
        _emit_json(payload)
    else:
        console.print(f"Agent_Orch: {__version__}")
        console.print(
            f"Python: {payload['python_version']} | "
            f"SQLite: {payload['sqlite_version']} (FTS5={payload['fts5_available']})"
        )
        console.print(f"Git: {git_bin or 'unavailable'}")
        if cartograph_cap.status == ToolAvailability.AVAILABLE:
            console.print(
                f"Cartograph: {cartograph_cap.version} "
                f"(spec={cartograph_cap.spec_version}, milestone={cartograph_cap.milestone}, "
                f"commit={cartograph_cap.commit})"
            )
        else:
            console.print(f"Cartograph: unavailable ({cartograph_cap.reason})")
        if ts_cap.status == ToolAvailability.AVAILABLE:
            console.print(
                f"Tree-sitter: {ts_cap.tree_sitter_version} "
                f"(supported={ts_cap.supported_languages}; "
                f"remaining M1.9={ts_cap.remaining_m19_languages})"
            )
        else:
            console.print(f"Tree-sitter: unavailable ({ts_cap.reason})")
        if vec_cap.status == ToolAvailability.AVAILABLE:
            console.print(
                f"Local vector: {vec_cap.backend} (dims={vec_cap.dimensions})"
            )
        else:
            console.print(f"Local vector: unavailable ({vec_cap.reason})")
        console.print(f"Tokenizer: {tok.tokenizer_id} (exact={tok.is_exact})")


# ------------------------------------------------------------------
# Task Journal & Safe Resume CLI Commands (Milestone 2A)
# ------------------------------------------------------------------
def _exit_task_error(exc: Exception, *, as_json: bool) -> None:
    if isinstance(exc, BudgetTooSmallError):
        payload: dict[str, Any] = {
            "error": "budget-too-small",
            "message": str(exc),
            "effective_budget": exc.effective_budget,
            "required_tokens": exc.required_tokens,
            "tokenizer_id": exc.tokenizer_id,
            "token_count_exact": exc.token_count_exact,
        }
        if as_json:
            typer.echo(json.dumps(payload, indent=2))
        else:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=2) from exc

    if isinstance(exc, ProjectMismatchError):
        if as_json:
            _emit_json({"error": "project-or-worktree-mismatch", "message": str(exc)})
        else:
            typer.secho(f"Refused: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=6) from exc

    if isinstance(exc, (StaleVersionError, OwnershipConflictError, TaskConflictError)):
        if as_json:
            _emit_json(
                {
                    "error": "task-conflict",
                    "kind": type(exc).__name__,
                    "message": str(exc),
                }
            )
        else:
            typer.secho(f"Conflict: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=4) from exc

    if isinstance(exc, KeyError):
        if as_json:
            _emit_json({"error": "not-found", "message": str(exc)})
        else:
            typer.secho(f"Not found: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=5) from exc

    if as_json:
        _emit_json({"error": "validation-or-security", "message": str(exc)})
    else:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
    raise typer.Exit(code=3) from exc


@task_app.command("ready")
def task_ready(ctx: typer.Context, role: TaskRole | None = None) -> None:
    """List unclaimed open tasks with completed prerequisites, oldest first."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        _emit_json({"tasks": [t.model_dump() for t in svc.repo.ready_tasks(project, role)]})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@task_app.command("create")
def cmd_task_create(
    ctx: typer.Context,
    objective: Annotated[str, typer.Argument(help="Concise engineering objective.")],
    after: Annotated[list[str] | None, typer.Option("--after")] = None,
    role: TaskRole | None = None,
    accept: Annotated[
        list[str] | None,
        typer.Option("--accept", help="Acceptance criterion (repeat for multiple)."),
    ] = None,
    next_action: Annotated[
        str, typer.Option("--next", help="Initial concrete next action.")
    ] = "Inspect relevant evidence and run baseline checks.",
    actor: Annotated[str, typer.Option("--actor", help="Creator actor label.")] = "developer",
    snapshot: Annotated[
        str | None, typer.Option("--snapshot", help="Optional linked ContextPackage snapshot ID.")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Create a project- and worktree-scoped task with initial version v1."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        task, ev = svc.tasks.create_task(
            proj,
            after=after,
            role=role,
            objective=objective,
            acceptance_criteria=list(accept or []),
            next_action=next_action,
            actor=actor,
            linked_snapshot_id=snapshot,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": task.model_dump(), "event": ev.model_dump()})
    else:
        console.print(
            f"Created task [bold]{task.task_id}[/bold] (v{task.version}, "
            f"project={proj.slug}, worktree={task.worktree_id})"
        )
        console.print(f"Next: {task.next_action}")


@task_app.command("list")
def cmd_task_list(
    ctx: typer.Context,
    status: Annotated[
        str | None,
        typer.Option(
            "--status", help="Filter: open | in_progress | blocked | completed | cancelled"
        ),
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """List tasks strictly scoped to the selected project and worktree."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        st = TaskStatus(status) if status else None
        items = svc.tasks.list_tasks(proj, status=st)
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json(
            {
                "project": proj.slug,
                "project_id": proj.project_id,
                "worktree_id": proj.worktree_id,
                "tasks": [t.model_dump() for t in items],
            }
        )
        return

    if not items:
        console.print(f"No tasks recorded for project '{proj.slug}'.")
        return

    table = Table(title=f"Tasks — {proj.slug} ({proj.worktree_id})")
    table.add_column("ID")
    table.add_column("Ver")
    table.add_column("Status")
    table.add_column("Owner")
    table.add_column("Objective")
    for t in items:
        table.add_row(
            t.task_id[:12], f"v{t.version}", t.status.value, t.owner or "-", t.objective[:60]
        )
    console.print(table)


@task_app.command("show")
def cmd_task_show(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task UUID or unambiguous >=6-char prefix.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Show task metadata, ordered events, and verification records read-only."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t = svc.tasks.get_task(proj, task_id)
        events = svc.tasks.list_history(proj, t.task_id)
        vers = svc.repo.list_verifications(
            t.task_id, project_id=proj.project_id, worktree_id=t.worktree_id
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json(
            {
                "task": t.model_dump(),
                "events": [e.model_dump() for e in events],
                "verifications": [v.model_dump() for v in vers],
            }
        )
    else:
        console.print(
            f"[bold]{t.task_id}[/bold] | status={t.status.value} | v{t.version} | "
            f"owner={t.owner or 'unclaimed'}"
        )
        console.print(f"Objective: {t.objective}")
        console.print(f"Next: {t.next_action}")
        console.print(f"Events: {len(events)} | Verifications: {len(vers)}")


@task_app.command("claim")
def cmd_task_claim(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    actor: Annotated[str, typer.Option("--actor", help="Claiming actor label.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    lease_seconds: Annotated[int | None, typer.Option(min=1, max=86400)] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Atomically claim ownership of an unclaimed task if version matches."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t, ev = svc.tasks.claim_task(
            proj,
            task_id,
            actor=actor,
            expected_version=expected_version,
            lease_seconds=lease_seconds,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Claimed `{t.task_id}` for `{t.owner}` -> v{t.version} ({t.status.value})")


@task_app.command("heartbeat")
def heartbeat(
    ctx: typer.Context,
    task_id: str,
    actor: Annotated[str, typer.Option()],
    expected_version: Annotated[int, typer.Option(min=1)],
    lease_seconds: Annotated[int, typer.Option(min=1, max=86400)],
) -> None:
    """Renew the current owner's lease and return the new version."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        task, event = svc.tasks.heartbeat(
            project,
            task_id,
            actor=actor,
            expected_version=expected_version,
            lease_seconds=lease_seconds,
        )
        _emit_json({"task": task.model_dump(), "event": event.model_dump()})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@task_app.command("release")
def cmd_task_release(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    actor: Annotated[str, typer.Option("--actor", help="Releasing actor matching owner.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    reason: Annotated[str | None, typer.Option("--reason", help="Optional release note.")] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Release active ownership so another session/agent can claim the task cleanly."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t, ev = svc.tasks.release_task(
            proj, task_id, actor=actor, expected_version=expected_version, reason=reason
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Released `{t.task_id}` -> v{t.version} ({t.status.value}, unclaimed)")


@task_app.command("recover")
def cmd_task_recover(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    actor: Annotated[str, typer.Option("--actor", help="Recovering actor label.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    reason: Annotated[str, typer.Option("--reason", help="Audited reason for claim recovery.")],
    claim: Annotated[
        bool, typer.Option("--claim", help="Immediately reclaim ownership after recovery.")
    ] = False,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Explicitly recover an abandoned claim, incrementing version to fence prior writers."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t, ev = svc.tasks.recover_claim(
            proj,
            task_id,
            actor=actor,
            expected_version=expected_version,
            reason=reason,
            claim=claim,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(
            f"Recovered `{t.task_id}` -> v{t.version} "
            f"(status={t.status.value}, owner={t.owner or 'unclaimed'})"
        )


@task_app.command("note")
def cmd_task_note(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    kind: Annotated[
        str,
        typer.Option("--kind", help="decision | failed-attempt | blocker | note | correction"),
    ],
    text: Annotated[str, typer.Option("--text", help="Concise journal entry.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    actor: Annotated[str, typer.Option("--actor", help="Author actor label.")] = "developer",
    reason: Annotated[str | None, typer.Option("--reason", help="Concise rationale.")] = None,
    supersedes: Annotated[
        str | None, typer.Option("--supersedes", help="Prior event_id corrected or resolved.")
    ] = None,
    snapshot: Annotated[
        str | None, typer.Option("--snapshot", help="Optional ContextPackage snapshot ID.")
    ] = None,
    ref: Annotated[
        list[str] | None, typer.Option("--ref", help="Optional evidence reference IDs.")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Append a structured decision, failed attempt, blocker, note, or correction event."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        ev_kind = TaskEventKind(kind)
        t, ev = svc.tasks.add_note(
            proj,
            task_id,
            kind=ev_kind,
            text=text,
            actor=actor,
            expected_version=expected_version,
            rationale=reason,
            supersedes_event_id=supersedes,
            snapshot_id=snapshot,
            evidence_refs=list(ref or []) or None,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(
            f"Recorded {ev.event_kind.value} (`{ev.event_id[:8]}`) on `{t.task_id}` -> v{t.version}"
        )


@task_app.command("update")
def cmd_task_update(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    actor: Annotated[str, typer.Option("--actor", help="Actor label.")] = "developer",
    status: Annotated[
        str | None, typer.Option("--status", help="open | blocked | completed | cancelled")
    ] = None,
    next_action: Annotated[
        str | None, typer.Option("--next", help="Updated next concrete action.")
    ] = None,
    accept: Annotated[
        list[str] | None, typer.Option("--accept", help="Replace acceptance criteria.")
    ] = None,
    snapshot: Annotated[
        str | None, typer.Option("--snapshot", help="Link a ContextPackage snapshot ID.")
    ] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Update task status, next action, acceptance criteria, or linked snapshot atomically."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        st = TaskStatus(status) if status is not None else None
        t, ev = svc.tasks.update_task(
            proj,
            task_id,
            actor=actor,
            expected_version=expected_version,
            status=st,
            next_action=next_action,
            acceptance_criteria=list(accept) if accept is not None else None,
            snapshot_id=snapshot,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Updated `{t.task_id}` -> v{t.version} ({t.status.value})")


@task_app.command("evidence")
def cmd_task_evidence(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    actor: Annotated[str, typer.Option("--actor", help="Actor label.")] = "developer",
    snapshot: Annotated[
        str | None, typer.Option("--snapshot", help="ContextPackage snapshot ID.")
    ] = None,
    file: Annotated[
        list[str] | None, typer.Option("--file", help="Repo-relative path to attach (repeat).")
    ] = None,
    ref: Annotated[
        list[str] | None, typer.Option("--ref", help="Evidence reference ID (repeat).")
    ] = None,
    note: Annotated[str | None, typer.Option("--note", help="Concise note.")] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Attach validated repository file references or snapshot links to a task."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t, ev = svc.tasks.attach_evidence(
            proj,
            task_id,
            actor=actor,
            expected_version=expected_version,
            snapshot_id=snapshot,
            rel_paths=list(file or []) or None,
            evidence_refs=list(ref or []) or None,
            note=note,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Attached evidence to `{t.task_id}` -> v{t.version}")


@task_app.command("verify-record")
def cmd_task_verify_record(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    command: Annotated[str, typer.Option("--command", help="Verification command string.")],
    result: Annotated[
        str, typer.Option("--result", help="passed | failed | skipped | inconclusive")
    ],
    actor: Annotated[str, typer.Option("--actor", help="Reporting actor label.")],
    expected_version: Annotated[
        int, typer.Option("--expected-version", help="Expected monotonic task version.")
    ],
    origin: Annotated[
        str,
        typer.Option("--origin", help="Only 'reported' is accepted for manual CLI records."),
    ] = "reported",
    file: Annotated[
        list[str] | None, typer.Option("--file", help="Repo-relative tested file path.")
    ] = None,
    ref: Annotated[list[str] | None, typer.Option("--ref", help="Related evidence IDs.")] = None,
    note: Annotated[str | None, typer.Option("--note", help="Concise verification note.")] = None,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Record revision-bound test evidence (manual CLI claims stay strictly 'reported')."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        if result not in {"passed", "failed", "skipped", "inconclusive"}:
            raise ValueError("result must be one of: passed, failed, skipped, inconclusive")
        if origin != "reported":
            raise ValueError(
                "Manual CLI verification records cannot use origin='observed'; manual claims stay "
                "'reported' and are never promoted to machine-verified."
            )
        t, ver, ev = svc.tasks.record_verification(
            proj,
            task_id,
            command=command,
            result=cast(VerificationResultStatus, result),
            actor=actor,
            expected_version=expected_version,
            origin="reported",
            tested_paths=list(file or []) or None,
            evidence_ids=list(ref or []) or None,
            note=note,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json(
            {
                "task": t.model_dump(),
                "verification": ver.model_dump(),
                "event": ev.model_dump(),
            }
        )
    else:
        console.print(
            f"Recorded [bold]{ver.origin}[/bold] verification `{ver.result}` "
            f"(HEAD={ver.git_head or 'n/a'}, dirty={ver.git_dirty}, "
            f"fp={ver.tested_fingerprint[:12]}) -> v{t.version}"
        )


@task_app.command("history")
def cmd_task_history(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or prefix.")],
    limit: Annotated[int, typer.Option("--limit", help="Maximum events to show.")] = 100,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """View ordered append-only task journal events read-only."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    try:
        proj = svc.registry.resolve_project(target)
        t = svc.tasks.get_task(proj, task_id)
        events = svc.tasks.list_history(proj, t.task_id, limit=limit)
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return

    if as_json:
        _emit_json(
            {
                "task_id": t.task_id,
                "version": t.version,
                "events": [e.model_dump() for e in events],
            }
        )
    else:
        for e in events:
            sup = f" [supersedes {e.supersedes_event_id[:8]}]" if e.supersedes_event_id else ""
            console.print(
                f"#{e.seq} v{e.task_version} [{e.event_kind.value}] {e.actor} "
                f"({e.event_id[:8]}){sup}: {e.summary}"
            )


@task_app.command("resume")
def cmd_task_resume(
    ctx: typer.Context,
    task_id: Annotated[str, typer.Argument(help="Task ID or unambiguous prefix.")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    budget: Annotated[
        int, typer.Option("--budget", help="Token budget for resume package.")
    ] = 2048,
    reserve_output: Annotated[
        int, typer.Option("--reserve-output", help="Reserved response allowance tokens.")
    ] = 0,
    tokenizer: Annotated[
        str, typer.Option("--tokenizer", help="auto | chars_div_4 | hf-local | <path>.")
    ] = "auto",
    fmt: Annotated[
        str, typer.Option("--format", help="Output format: auto | markdown | json.")
    ] = "auto",
    out: Annotated[
        Path | None, typer.Option("--out", help="Optional path to write resume output.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Force JSON output format.")] = False,
) -> None:
    """Safely build a read-only, revision-checked resume brief for a persisted task."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    fmt_low = fmt.lower()
    is_json_out = (
        as_json
        or fmt_low == "json"
        or (fmt_low == "auto" and out is not None and out.suffix.lower() == ".json")
    )
    counted_target: CountTarget = "serialized_json" if is_json_out else "serialized_markdown"
    try:
        proj = svc.registry.resolve_project(target)
        pkg, markdown = svc.tasks.resume_task(
            proj,
            task_id,
            token_budget=budget,
            reserve_output_tokens=reserve_output,
            tokenizer_spec=tokenizer,
            counted_target=counted_target,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=is_json_out)
        return

    rendered = pkg.model_dump_json() if is_json_out else markdown
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(rendered, encoding="utf-8")
    typer.echo(rendered)


memory_app = typer.Typer(no_args_is_help=True, help="Private evidence-backed project memory.")
app.add_typer(memory_app, name="memory")


@memory_app.command("add")
def memory_add(
    ctx: typer.Context,
    layer: Layer,
    topic: str,
    statement: str,
    file: Annotated[str, typer.Option("--file")],
    line: Annotated[int, typer.Option("--line", min=1)],
    ttl: Annotated[int | None, typer.Option("--ttl", min=1)] = None,
) -> None:
    """Record one claim per topic, citing a repository-relative file and line."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        item = MemoryStore(svc.db).remember(
            project, layer, topic, statement, file, line, ttl_seconds=ttl
        )
        _emit_json({"notice": UNTRUSTED_DATA_NOTICE, "memory": item.model_dump()})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@memory_app.command("list")
def memory_list(ctx: typer.Context, history: bool = False) -> None:
    """Show current claims. Include stale and conflicting claims with --history."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        items = MemoryStore(svc.db).recall(project, history=history)
        _emit_json({"notice": UNTRUSTED_DATA_NOTICE, "memories": [m.model_dump() for m in items]})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@memory_app.command("share")
def memory_share(
    ctx: typer.Context,
    memory_id: str,
    destination: Annotated[str, typer.Option("--to")],
    approve: Annotated[Procedure, typer.Option("--approve")],
    file: Annotated[str, typer.Option("--file")],
    line: Annotated[int, typer.Option("--line", min=1)],
) -> None:
    """Copy only an approved catalog procedure, citing a destination file."""
    svc = _services(ctx)
    try:
        source = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        target = svc.registry.resolve_project(destination)
        item = MemoryStore(svc.db).share(source, target, memory_id, approve, file, line)
        _emit_json({"notice": UNTRUSTED_DATA_NOTICE, "memory": item.model_dump()})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@app.command("handoff")
def cmd_handoff(
    ctx: typer.Context,
    task_id: str,
    out: Annotated[Path, typer.Option("--out")],
    to: Annotated[Audience, typer.Option("--to")] = Audience.LOCAL,
) -> None:
    """Write a new JSON bundle outside the checkout and print a target-specific prompt."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        if out.resolve().is_relative_to(Path(project.root_path).resolve()):
            raise ValueError("Save the handoff outside the indexed project")
        bundle = build_handoff(svc.tasks, project, task_id, to)
        with out.open("x", encoding="utf-8") as stream:
            stream.write(bundle.model_dump_json())
        typer.echo(bundle.render())
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@app.command("resume")
def cmd_resume(ctx: typer.Context, verify: Annotated[Path, typer.Option("--verify")]) -> None:
    """Validate a handoff against the local journal and checkout before rendering."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        try:
            bundle = Handoff.model_validate_json(verify.read_bytes())
        except ValueError:
            raise ValueError("Invalid handoff document") from None
        typer.echo(verify_handoff(svc.tasks, project, bundle).render())
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@task_app.command("check")
def task_check(
    ctx: typer.Context,
    task_id: str,
    check: Check,
    file: Annotated[str, typer.Option("--file")],
    version: Annotated[int, typer.Option("--version", min=1)],
    actor: str = "developer",
) -> None:
    """Observe syntax without executing repository code. Non-passing checks exit 1."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        task, record, _ = svc.tasks.record_verification(
            project,
            task_id,
            command=check.value,
            result="unknown",
            actor=actor,
            expected_version=version,
            origin="observed",
            observer_tool=check.value,
            tested_paths=[file],
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=True)
        return
    _emit_json({"version": task.version, "verification": record.model_dump()})
    if record.result != "passed":
        raise typer.Exit(code=1)


@task_app.command("heartbeat")
def task_heartbeat(
    ctx: typer.Context,
    task_id: str,
    actor: Annotated[str, typer.Option("--actor", help="Current owner actor.")],
    expected_version: Annotated[int, typer.Option("--expected-version", min=1)],
    lease_seconds: Annotated[int, typer.Option("--lease-seconds", min=1, max=86400)] = 300,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Renew an active task lease heartbeat atomically."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        t, ev = svc.tasks.heartbeat(
            proj,
            task_id,
            actor=actor,
            expected_version=expected_version,
            lease_seconds=lease_seconds,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Heartbeat renewed for `{t.task_id}` -> v{t.version}")


@task_app.command("deadlocks")
def task_deadlocks(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Detect dependency cycles and tasks blocked on cancelled prerequisites."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        report = svc.orchestrator.detect_deadlocks(proj)
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json(report.model_dump())
    else:
        console.print(f"Deadlocked tasks: {len(report.deadlocked_task_ids)}")


@task_app.command("dispatch")
def task_dispatch(
    ctx: typer.Context,
    actor: Annotated[str, typer.Option("--actor", help="Claiming worker actor.")],
    role: Annotated[TaskRole | None, typer.Option("--role")] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=20)] = 1,
    lease_seconds: Annotated[int, typer.Option("--lease-seconds", min=1, max=86400)] = 300,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Plan without claiming.")] = False,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Dispatch ready non-conflicting tasks while surfacing deadlocks and duplicates."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        plan = svc.orchestrator.dispatch_ready(
            proj,
            actor=actor,
            role=role,
            limit=limit,
            lease_seconds=lease_seconds,
            dry_run=dry_run,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json(plan.model_dump())
    else:
        console.print(f"Dispatched {len(plan.dispatched)} task(s); ready={len(plan.ready_tasks)}")


@task_app.command("cancel")
def task_cancel(
    ctx: typer.Context,
    task_id: str,
    actor: Annotated[str, typer.Option("--actor")],
    expected_version: Annotated[int, typer.Option("--expected-version", min=1)],
    reason: Annotated[str, typer.Option("--reason")],
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug, ID, or root.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Cancel a task cleanly while keeping downstream dependencies auditable."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        t, ev = svc.orchestrator.cancel_task(
            proj, task_id, actor=actor, expected_version=expected_version, reason=reason
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json({"task": t.model_dump(), "event": ev.model_dump()})
    else:
        console.print(f"Cancelled `{t.task_id}` -> v{t.version}")


@app.command("local-ask")
def local_ask(
    prompt: str,
    server: Annotated[Path, typer.Option("--server", exists=True, dir_okay=False)],
    model: Annotated[Path, typer.Option("--model", exists=True, dir_okay=False)],
    tokenizer_dir: Annotated[Path, typer.Option("--tokenizer-dir", exists=True, file_okay=False)],
    window: int = 2048,
    output: int = 256,
) -> None:
    """Ask an offline Qwen ChatML model using a trusted llama-server executable."""
    try:
        from agent_orch.adapters.llama_cpp import ask_local

        result = ask_local(
            sanitize_external_text(prompt),
            server=server,
            model=model,
            tokenizer_dir=tokenizer_dir,
            window=window,
            output=output,
        )
    except ImportError as exc:
        _emit_json({"error": "unavailable", "message": "Install the local-model extra."})
        raise typer.Exit(3) from exc
    except Exception as exc:
        _emit_json({"error": "local-inference", "message": sanitize_external_text(str(exc))})
        raise typer.Exit(3) from exc
    ok = result.status == "ok" and not result.hit_output_limit
    _emit_json(
        {
            "status": "output-limit" if result.hit_output_limit else result.status,
            "model": result.model_id,
            "prompt_tokens": result.prompt_tokens_local,
            "completion_tokens": result.completion_tokens_runner,
            "untrusted_model_output": sanitize_external_text(result.raw_text) if ok else None,
        }
    )
    if not ok:
        raise typer.Exit(1)


@app.command("backup")
def backup(ctx: typer.Context, out: Annotated[Path, typer.Option("--out")]) -> None:
    """Save all projects and private workspace state to a new local .db file."""
    try:
        svc = _services(ctx)
        count = copy_workspace(svc.db.db_path, out)
        _emit_json({"verified_tasks": count})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@app.command("restore")
def restore(ctx: typer.Context, source: Path) -> None:
    """Restore a trusted backup to an unused workspace. Existing databases are refused."""
    try:
        home = resolve_workspace_home(ctx.obj.get("home"))
        home.mkdir(parents=True, exist_ok=True)
        count = copy_workspace(source, home / "workspace.db")
        _emit_json({"verified_tasks": count})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@app.command("audit")
def audit_workspace(ctx: typer.Context) -> None:
    """Check database integrity and task event order."""
    try:
        with _services(ctx).db.transaction() as conn:
            conn.execute("BEGIN")
            _emit_json({"verified_tasks": audit(conn)})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@app.command("serve")
def serve(ctx: typer.Context, mcp: bool = False) -> None:
    """Serve read-only MCP tools on stdio for the explicit global --project."""
    target = _effective_project_arg(ctx, None)
    if not mcp or not target:
        raise typer.BadParameter("Specify --project PROJECT before serve --mcp")
    try:
        from agent_orch.adapters.mcp_stdio import serve as serve_stdio
    except ImportError as exc:
        raise typer.BadParameter("Install the mcp extra") from exc
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(target)
    except KeyError as exc:
        raise typer.BadParameter("Unknown project") from exc
    serve_stdio(project, svc.tasks)


@app.command("dashboard")
def dashboard(
    ctx: typer.Context, port: Annotated[int, typer.Option(min=1024, max=65535)] = 8765
) -> None:
    """Start a loopback dashboard for all projects in this workspace."""
    import secrets
    import socket

    try:
        import uvicorn

        from agent_orch.dashboard import create_dashboard
    except ImportError as exc:
        raise typer.BadParameter("Install the dashboard extra") from exc
    token = secrets.token_urlsafe(32)
    api = create_dashboard(_services(ctx).tasks, token)
    config = uvicorn.Config(api, access_log=False, proxy_headers=False)
    # Bind before showing credentials so a busy port cannot send users to another service.
    with socket.socket() as listener:
        try:
            listener.bind(("127.0.0.1", port))
        except OSError as exc:
            raise typer.BadParameter("Port unavailable. Select another --port.") from exc
        typer.echo(f"Open http://127.0.0.1:{port}/ and enter the session token below.")
        typer.echo(token)
        uvicorn.Server(config).run(sockets=[listener])


worktree_app = typer.Typer(no_args_is_help=True, help="Create and compare isolated Git checkouts.")
app.add_typer(worktree_app, name="worktree")


@worktree_app.command("create")
def worktree_create(
    ctx: typer.Context, destination: Path, branch: Annotated[str, typer.Option()]
) -> None:
    """Create a new branch and checkout from committed HEAD in a trusted repository."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        result = create_worktree(svc.registry, project, destination, branch)
        _emit_json({"project": result.slug, "branch": result.git_branch, "head": result.git_head})
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@worktree_app.command("compare")
def worktree_compare(ctx: typer.Context, candidate: str) -> None:
    """Report changed path overlap with another registered checkout. Never merge."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        result = compare_worktrees(project, svc.registry.resolve_project(candidate))
        _emit_json(result.model_dump())
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


@worktree_app.command("gate")
def worktree_gate(
    ctx: typer.Context,
    candidate: str,
    task_id: Annotated[
        str | None, typer.Option("--task", help="Optional candidate task ID for observed check.")
    ] = None,
    no_cartograph: Annotated[
        bool, typer.Option("--no-cartograph", help="Skip Cartograph tree diff.")
    ] = False,
) -> None:
    """Run non-destructive pre-integration verification and user-work safety gates."""
    svc = _services(ctx)
    try:
        project = svc.registry.resolve_project(_effective_project_arg(ctx, None))
        cand_proj = svc.registry.resolve_project(candidate)
        gate = svc.orchestrator.gate_worktree_integration(
            project,
            cand_proj,
            candidate_task_id=task_id,
            use_cartograph=not no_cartograph,
        )
        _emit_json(gate.model_dump())
        if not gate.approved_for_integration:
            raise typer.Exit(code=4)
    except typer.Exit:
        raise
    except Exception as exc:
        _exit_task_error(exc, as_json=True)


agent_app = typer.Typer(
    no_args_is_help=True,
    help="Inspect available model/coding-agent adapters and run local-first routing.",
)
workflow_app = typer.Typer(
    no_args_is_help=True,
    help="Manage persistent external reasoning workflows (UNDERSTAND -> LEARN).",
)
app.add_typer(agent_app, name="agent")
app.add_typer(workflow_app, name="workflow")


@agent_app.command("list")
def agent_list(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Optional project slug or ID.")
    ] = None,
    allow_remote: Annotated[
        bool, typer.Option("--allow-remote", help="Include opted-in remote adapters in probing.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """List local, CLI coding-agent, manual handoff, and opt-in remote adapters."""
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    repo_root: Path | None = None
    if target:
        repo_root = Path(svc.registry.resolve_project(target).root_path)
    adapters = build_default_adapters(repo_root=repo_root, allow_remote=allow_remote)
    probes = [a.probe() for a in adapters]
    if as_json:
        _emit_json({"adapters": [p.model_dump() for p in probes]})
        return
    table = Table(title="Agent_Orch Model & Coding-Agent Adapters")
    table.add_column("ID")
    table.add_column("Kind")
    table.add_column("Privacy")
    table.add_column("Tier")
    table.add_column("Status")
    table.add_column("Details")
    for p in probes:
        c = p.capabilities
        detail = p.endpoint_or_command or p.reason or ""
        table.add_row(c.adapter_id, c.adapter_kind, c.privacy_tier, c.coding_tier, p.status, detail)
    console.print(table)


@agent_app.command("route")
def agent_route(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Optional project slug or ID.")
    ] = None,
    allow_remote: Annotated[
        bool, typer.Option("--allow-remote", help="Explicitly opt into remote APIs.")
    ] = False,
    min_context: Annotated[int, typer.Option("--min-context", min=512)] = 2048,
    tier: Annotated[str, typer.Option("--tier", help="small | medium | strong.")] = "small",
    tools: Annotated[bool, typer.Option("--tools", help="Require native tool support.")] = False,
    structured: Annotated[
        bool, typer.Option("--structured", help="Require structured JSON output.")
    ] = False,
    prefer: Annotated[
        str | None, typer.Option("--prefer", help="Preferred adapter ID if eligible.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Select an appropriate adapter honoring privacy, cost, and capability constraints."""
    if tier not in {"small", "medium", "strong"}:
        raise typer.BadParameter("Choose --tier small, medium, or strong")
    svc = _services(ctx)
    target = _effective_project_arg(ctx, project)
    repo_root = Path(svc.registry.resolve_project(target).root_path) if target else None
    policy = RoutingPolicy(
        local_only=not allow_remote,
        allow_remote=allow_remote,
        min_context_window=min_context,
        require_tools=tools,
        require_structured_output=structured,
        min_coding_tier=cast(CodingTier, tier),
        max_cost_per_1k_usd=0.0 if not allow_remote else None,
        preferred_adapter_id=prefer,
    )
    router = ModelRouter(build_default_adapters(repo_root=repo_root, allow_remote=allow_remote))
    decision = router.select(policy)
    if as_json:
        _emit_json(decision.model_dump())
    else:
        console.print(decision.rationale)
        for aid, reason in sorted(decision.rejected_reasons.items()):
            console.print(f"- rejected `{aid}`: {reason}")


@workflow_app.command("start")
def workflow_start(
    ctx: typer.Context,
    objective: str,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    task_id: Annotated[
        str | None, typer.Option("--task", help="Optional existing task ID to associate.")
    ] = None,
    high_impact: Annotated[
        bool,
        typer.Option("--high-impact", help="Require explicit human approval before IMPLEMENT."),
    ] = False,
    max_retries: Annotated[int, typer.Option("--max-retries", min=0, max=10)] = 2,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Start a persistent external reasoning workflow in UNDERSTAND phase."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        run = svc.reasoning.start(
            proj,
            objective,
            task_id=task_id,
            high_impact=high_impact,
            max_retries=max_retries,
        )
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json(run.model_dump())
    else:
        console.print(f"Workflow {run.run_id} started in phase={run.phase.value} ({run.status})")


@workflow_app.command("list")
def workflow_list(
    ctx: typer.Context,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    limit: Annotated[int, typer.Option("--limit", min=1, max=100)] = 20,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """List persisted reasoning runs scoped to the active project checkout."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        runs = svc.reasoning.list_runs(proj, limit=limit)
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json({"runs": [r.model_dump() for r in runs]})
    else:
        for r in runs:
            console.print(f"{r.run_id} [{r.phase.value}/{r.status}] {r.objective}")


@workflow_app.command("status")
def workflow_status(
    ctx: typer.Context,
    run_id: str,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Inspect current state, hypotheses, failures, and phase history for a run."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        run = svc.reasoning.get_run(proj, run_id)
    except Exception as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json(run.model_dump())
    else:
        console.print(
            f"Run {run.run_id}: phase={run.phase.value} status={run.status} "
            f"retries={run.retry_count}/{run.max_retries} adapter={run.current_adapter_id}"
        )


@workflow_app.command("approve")
def workflow_approve(
    ctx: typer.Context,
    run_id: str,
    actor: Annotated[str, typer.Option("--actor", help="Approver identifier.")],
    reason: Annotated[
        str, typer.Option("--reason", help="Explicit approval or rejection rationale.")
    ],
    reject: Annotated[
        bool, typer.Option("--reject", help="Deny approval instead of granting.")
    ] = False,
    project: Annotated[
        str | None, typer.Option("--project", help="Target project slug or ID.")
    ] = None,
    as_json: Annotated[bool, typer.Option("--json", help="Emit machine-readable JSON.")] = False,
) -> None:
    """Record explicit human approval or rejection for a high-impact reasoning run."""
    svc = _services(ctx)
    try:
        proj = svc.registry.resolve_project(_effective_project_arg(ctx, project))
        run = svc.reasoning.approve(
            proj, run_id, approved=not reject, actor=actor, reason=reason
        )
    except (WorkflowError, ValueError, KeyError, ProjectMismatchError) as exc:
        _exit_task_error(exc, as_json=as_json)
        return
    if as_json:
        _emit_json(run.model_dump())
    else:
        console.print(f"Run {run.run_id} approval recorded: status={run.status}")


def main() -> None:
    """Entrypoint for the `agent-orch` console script."""
    app()


if __name__ == "__main__":
    main()
