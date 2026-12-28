import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from typer.testing import CliRunner

from agent_orch.cli.app import RuntimeServices, app
from agent_orch.memory import Layer, MemoryStore


def test_mcp_is_scoped_and_read_only(tmp_path: Path, workspace_home: Path) -> None:
    svc = RuntimeServices(workspace_home)
    root = tmp_path / "project"
    root.mkdir()
    source = root / "service.py"
    source.write_text("def lookup(): pass")
    project = svc.registry.add_project(root)
    svc.pipeline.index_project(project, use_cartograph=False)
    MemoryStore(svc.db).remember(
        project, Layer.PROJECT, "entry", "Look in /home/user/private", "service.py", 1
    )
    other = tmp_path / "other"
    other.mkdir()
    foreign = svc.registry.add_project(other)
    task, _ = svc.tasks.create_task(
        foreign, objective="Private", next_action="Read", acceptance_criteria=[]
    )
    assert CliRunner().invoke(app, ["--home", str(workspace_home), "serve", "--mcp"]).exit_code == 2

    async def exercise() -> None:
        params = StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "agent_orch",
                "--home",
                str(workspace_home),
                "--project",
                project.slug,
                "serve",
                "--mcp",
            ],
        )
        async with (
            stdio_client(params) as (reader, writer),
            ClientSession(reader, writer) as client,
        ):
            await client.initialize()
            tools = (await client.list_tools()).tools
            assert {t.name for t in tools} == {
                "search",
                "context",
                "memory",
                "verification",
                "drill_down",
            }
            assert all(t.annotations and t.annotations.readOnlyHint for t in tools)
            hits = await client.call_tool("search", {"query": "lookup"})
            assert not hits.isError and "service.py" in str(hits.structuredContent), hits
            context = await client.call_tool("context", {"objective": "Fix lookup"})
            assert not context.isError and "service.py" in str(context.structuredContent), context
            drill = await client.call_tool(
                "drill_down", {"kind": "symbol", "target": "lookup", "budget": 1024}
            )
            assert not drill.isError and "service.py" in str(drill.structuredContent), drill
            memory = await client.call_tool("memory", {})
            assert "[local path]" in str(memory.structuredContent)
            assert "private" not in str(memory.structuredContent)
            assert (await client.call_tool("verification", {"task_id": task.task_id})).isError
            source.unlink()
            assert (await client.call_tool("search", {"query": "lookup"})).isError
            assert (
                await client.call_tool(
                    "drill_down", {"kind": "symbol", "target": "lookup", "budget": 1024}
                )
            ).isError

    asyncio.run(asyncio.wait_for(exercise(), timeout=45))
    assert not svc.repo.list_context_snapshots(project.project_id)
