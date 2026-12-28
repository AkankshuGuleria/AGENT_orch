"""Authenticated local dashboard. Never expose repository paths as file routes."""

import secrets
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from agent_orch.memory import MemoryStore
from agent_orch.models import ProjectRecord, StrictModel
from agent_orch.security.filters import is_secret_path
from agent_orch.tasks.journal import TaskJournalService


class NewTask(StrictModel):
    objective: str = Field(min_length=1, max_length=600)
    next_action: str = Field(min_length=1, max_length=600)


def create_dashboard(journal: TaskJournalService, token: str) -> FastAPI:
    if len(token) < 32:
        raise ValueError("Session token is too short")
    server = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    server.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    repo = journal.repo
    assets = Path(__file__).with_name("static")
    server.mount("/assets", StaticFiles(directory=assets), name="assets")

    @server.get("/")
    def index() -> FileResponse:
        return FileResponse(
            assets / "index.html",
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; object-src 'none'; frame-ancestors 'none'; "
                    "base-uri 'none'"
                ),
                "Referrer-Policy": "no-referrer",
                "Cache-Control": "no-store",
            },
        )

    def authorize(request: Request) -> None:
        header = request.headers.get("authorization", "").encode()
        if not secrets.compare_digest(header, ("Bearer " + token).encode()):
            raise HTTPException(401, "Invalid session token")
        if request.headers.get("origin", str(request.base_url).rstrip("/")) != str(
            request.base_url
        ).rstrip("/"):
            raise HTTPException(403, "Invalid origin")

    def selected(project_id: str) -> ProjectRecord:
        project = repo.get_project(project_id)
        if project is None or project.project_id != project_id:
            raise HTTPException(404, "Unknown project")
        return project

    auth = [Depends(authorize)]

    @server.get("/api/projects", dependencies=auth)
    def projects() -> list[dict[str, str]]:
        return [{"id": p.project_id, "name": p.name} for p in repo.list_projects()]

    @server.get("/api/projects/{project_id}", dependencies=auth)
    def overview(project_id: str) -> dict[str, Any]:
        p = selected(project_id)
        tasks = repo.list_tasks(project_id=p.project_id, worktree_id=p.worktree_id, limit=-1)
        with repo.db.transaction() as conn:
            links = conn.execute(
                """
                SELECT d.* FROM task_dependencies d JOIN tasks t ON t.task_id=d.task_id
                WHERE t.project_id=? AND t.worktree_id=?
            """,
                (p.project_id, p.worktree_id),
            ).fetchall()
        try:
            claims = MemoryStore(repo.db).recall(p, history=True)
        except (OSError, ValueError):
            raise HTTPException(409, "Checkout unavailable") from None
        edges = [
            e
            for e in repo.list_edges(p.project_id, limit=500)
            if e.source_file
            and not is_secret_path(e.source_file)[0]
            and not is_secret_path(e.target_file or "")[0]
        ]
        return {
            "tasks": tasks,
            "links": [dict(row) for row in links],
            "memory": claims,
            "stats": repo.get_project_stats(p.project_id),
            "branch": p.git_branch,
            "edges": edges,
            "snapshots": repo.list_context_snapshots(p.project_id, limit=50),
        }

    @server.post("/api/projects/{project_id}/tasks", dependencies=auth)
    def create_task(project_id: str, body: NewTask) -> dict[str, str]:
        try:
            record, _ = journal.create_task(
                selected(project_id),
                objective=body.objective,
                next_action=body.next_action,
                acceptance_criteria=[],
                actor="dashboard",
            )
        except ValueError:
            raise HTTPException(422, "Use a concise objective and next action") from None
        return {"id": record.task_id}

    @server.get("/api/projects/{project_id}/tasks/{task_id}", dependencies=auth)
    def task_detail(project_id: str, task_id: str) -> dict[str, Any]:
        try:
            package, _ = journal.resume_task(
                selected(project_id), task_id, token_budget=65536, tokenizer_spec="estimate"
            )
        except (ValueError, KeyError, RuntimeError, OSError):
            raise HTTPException(409, "Task unavailable") from None
        return package.model_dump(
            include={
                "active_decisions",
                "failed_attempts",
                "active_blockers",
                "stale_warnings",
                "verification_history",
                "recent_events",
                "code_and_test_refs",
            }
        )

    @server.get("/api/projects/{project_id}/contexts/{snapshot_id}", dependencies=auth)
    def context_detail(project_id: str, snapshot_id: str) -> dict[str, Any]:
        p = selected(project_id)
        snap = repo.get_context_snapshot(snapshot_id)
        if snap is None or snap.project_id != p.project_id or snap.worktree_id != p.worktree_id:
            raise HTTPException(404, "Unknown snapshot")
        validity = journal.compiler.verify_package(snap, p)
        return {
            "valid": validity.is_valid,
            "evidence": [
                e.model_dump(exclude={"content"})
                for e in snap.excerpts
                if not is_secret_path(e.rel_path)[0]
            ],
        }

    return server
