from pathlib import Path

from fastapi.testclient import TestClient

from agent_orch.cli.app import RuntimeServices
from agent_orch.dashboard import create_dashboard


def test_dashboard_auth_scope_and_task_creation(workspace_home: Path, tmp_path: Path) -> None:
    svc = RuntimeServices(workspace_home)
    a, b = tmp_path / "one", tmp_path / "two"
    a.mkdir()
    b.mkdir()
    first, second = [svc.registry.add_project(root) for root in (a, b)]
    token = "x" * 40
    client = TestClient(create_dashboard(svc.tasks, token), base_url="http://127.0.0.1")
    assert client.get("/").status_code == 200
    assert client.get("/assets/app.js").status_code == 200
    assert client.get("/api/projects").status_code == 401
    client.headers["Authorization"] = "Bearer " + token
    assert client.get("/api/projects", headers={"Host": "example.org"}).status_code == 400
    assert client.get("/api/projects", headers={"Origin": "https://example.org"}).status_code == 403
    assert len(client.get("/api/projects").json()) == 2
    url = f"/api/projects/{first.project_id}"
    payload = {"objective": "Review", "next_action": "Inspect changes"}
    task = client.post(url + "/tasks", json=payload).json()["id"]
    assert client.get(url).json()["tasks"][0]["task_id"] == task
    assert client.get(url + "/tasks/" + task).status_code == 200
    assert client.get(f"/api/projects/{second.project_id}/tasks/{task}").status_code == 409
