"""Independent multi-process Godot repair handoff & verification currency proof (M2A)."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

from benchmarks.fixtures import build_godot_repair_fixture


def _db_counts(db_path: Path) -> tuple[int, int, int, int]:
    conn = sqlite3.connect(str(db_path))
    try:
        tasks_cnt = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        events_cnt = conn.execute("SELECT COUNT(*) FROM task_events").fetchone()[0]
        vers_cnt = conn.execute("SELECT COUNT(*) FROM verification_records").fetchone()[0]
        snaps_cnt = conn.execute("SELECT COUNT(*) FROM context_snapshots").fetchone()[0]
        return int(tasks_cnt), int(events_cnt), int(vers_cnt), int(snaps_cnt)
    finally:
        conn.close()


def test_m2a_multiprocess_task_journal_resume_and_verification_staleness(
    tmp_path: Path,
) -> None:
    """Process A records task/decision/failure/test; fresh Process B resumes safely across edits."""
    home = tmp_path / "ao_m2a_home"
    repo = build_godot_repair_fixture(tmp_path / "repos")
    py = sys.executable

    # --- PROCESS A: Initialize project, brief, task, decision, failure, test, exit ---
    proc_a_script = """
import json
import subprocess
import sys
from pathlib import Path

py, home, repo, out_dir = sys.argv[1:5]
base = [py, "-m", "agent_orch", "--home", home]
p_base = [*base, "--project", "godot"]

subprocess.run([*base, "init"], check=True, capture_output=True)
subprocess.run([*base, "project", "add", repo, "--name", "godot"], check=True, capture_output=True)
subprocess.run([*p_base, "index", "--no-cartograph"], check=True, capture_output=True)

brief_path = Path(out_dir) / "brief_a.json"
subprocess.run(
    [
        *p_base,
        "context",
        "Guard repair patch apply against intervening working-tree edits",
        "--budget",
        "2048",
        "--no-cartograph",
        "--out",
        str(brief_path),
    ],
    check=True,
    capture_output=True,
)
snap_id = json.loads(brief_path.read_text(encoding="utf-8"))["package_id"]

c_out = subprocess.run(
    [
        *p_base,
        "task",
        "create",
        "Guard repair apply against intervening edits",
        "--accept",
        "Reject a changed scene without writing it",
        "--next",
        "Inspect the preview fingerprint and apply hash check",
        "--snapshot",
        snap_id,
        "--actor",
        "agent-a",
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
created = json.loads(c_out.stdout)["task"]
tid = created["task_id"]
ver = created["version"]

clm = subprocess.run(
    [*p_base, "task", "claim", tid, "--actor", "agent-a", "--expected-version", str(ver), "--json"],
    check=True,
    capture_output=True,
    text=True,
)
ver = json.loads(clm.stdout)["task"]["version"]

dec = subprocess.run(
    [
        *p_base,
        "task",
        "note",
        tid,
        "--kind",
        "decision",
        "--text",
        "Compare scene content SHA-256 live on disk inside apply_reviewed_patch",
        "--reason",
        "Catch uncommitted scene or script modifications reliably",
        "--actor",
        "agent-a",
        "--expected-version",
        str(ver),
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
ver = json.loads(dec.stdout)["task"]["version"]

fail = subprocess.run(
    [
        *p_base,
        "task",
        "note",
        tid,
        "--kind",
        "failed-attempt",
        "--text",
        "Comparing HEAD alone missed an uncommitted working-tree edit",
        "--actor",
        "agent-a",
        "--expected-version",
        str(ver),
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
ver = json.loads(fail.stdout)["task"]["version"]

vrec = subprocess.run(
    [
        *p_base,
        "task",
        "verify-record",
        tid,
        "--command",
        "godot --headless -s tests/test_repair_preview.gd",
        "--result",
        "passed",
        "--file",
        "scripts/repair_preview.gd",
        "--file",
        "tests/test_repair_preview.gd",
        "--actor",
        "agent-a",
        "--expected-version",
        str(ver),
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
ver = json.loads(vrec.stdout)["task"]["version"]

rel = subprocess.run(
    [
        *p_base,
        "task",
        "release",
        tid,
        "--actor",
        "agent-a",
        "--expected-version",
        str(ver),
        "--json",
    ],
    check=True,
    capture_output=True,
    text=True,
)
final_ver = json.loads(rel.stdout)["task"]["version"]
print(json.dumps({"task_id": tid, "version": final_ver, "snapshot_id": snap_id}))
"""
    pa = subprocess.run(
        [py, "-c", proc_a_script, py, str(home), str(repo), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pa.returncode == 0, pa.stderr + "\n" + pa.stdout
    handoff_meta = json.loads(pa.stdout.strip().splitlines()[-1])
    task_id = handoff_meta["task_id"]
    snap_id = handoff_meta["snapshot_id"]
    v_after_a = handoff_meta["version"]

    db_file = home / "workspace.db"
    counts_before_resume = _db_counts(db_file)

    # --- PROCESS B: Independent process with ONLY task_id + --project godot + home ---
    proc_b_script = """
import json
import subprocess
import sys

py, home, tid, snap_id = sys.argv[1:5]
p_base = [py, "-m", "agent_orch", "--home", home, "--project", "godot"]

res_md = subprocess.run(
    [*p_base, "task", "resume", tid, "--budget", "2048", "--format", "markdown"],
    check=True,
    capture_output=True,
    text=True,
)
res_json = subprocess.run(
    [*p_base, "task", "resume", tid, "--budget", "2048", "--format", "json"],
    check=True,
    capture_output=True,
    text=True,
)
pkg = json.loads(res_json.stdout)
assert pkg["task"]["task_id"] == tid
assert pkg["task"]["owner"] is None
assert pkg["task"]["status"] == "open"
assert pkg["estimated_tokens"] <= pkg["effective_budget"]
assert pkg["snapshot_currency"]["status"] == "valid"
assert pkg["last_verification"]["result"] == "passed"
assert pkg["last_verification"]["origin"] == "reported"
assert pkg["last_verification"]["is_machine_verified"] is False
assert pkg["last_verification"]["is_current"] is True
assert any("HEAD alone missed" in f["summary"] for f in pkg["failed_attempts"])

# Verify expandable evidence reference works read-only from resumed snapshot
exp_ref = next(
    (r["evidence_id"] for r in pkg["code_and_test_refs"] if r["evidence_id"]),
    None,
)
assert exp_ref is not None
exp = subprocess.run(
    [*p_base, "context-expand", snap_id, "--ref", exp_ref, "--budget", "512", "--json"],
    check=True,
    capture_output=True,
    text=True,
)
assert json.loads(exp.stdout)["tokens_used"] <= 512
print("RESUME_OK")
"""
    pb = subprocess.run(
        [py, "-c", proc_b_script, py, str(home), task_id, snap_id],
        capture_output=True,
        text=True,
        check=False,
    )
    assert pb.returncode == 0, pb.stderr + "\n" + pb.stdout
    assert "RESUME_OK" in pb.stdout

    # Resume MUST NOT change DB rows, state, or ownership!
    assert _db_counts(db_file) == counts_before_resume

    # --- STEP 3: Uncommitted edit to referenced script (identical Git HEAD!) ---
    base_cli = [py, "-m", "agent_orch", "--home", str(home), "--project", "godot"]
    preview_file = repo / "scripts" / "repair_preview.gd"
    orig_preview = preview_file.read_text(encoding="utf-8")
    preview_file.write_text(
        orig_preview + "\n# uncommitted edit bypassing HEAD\n", encoding="utf-8"
    )

    res_stale = subprocess.run(
        [*base_cli, "task", "resume", task_id, "--budget", "4096", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    stale_pkg = json.loads(res_stale.stdout)
    assert stale_pkg["last_verification"]["result"] == "passed"
    assert stale_pkg["last_verification"]["is_current"] is False
    assert stale_pkg["last_verification"]["currency_status"] == "stale-uncommitted-drift"
    assert "scripts/repair_preview.gd" in stale_pkg["last_verification"]["stale_files"]
    assert stale_pkg["index_is_stale"] is True
    assert any("STALE" in w for w in stale_pkg["stale_warnings"])

    res_stale_md = subprocess.run(
        [*base_cli, "task", "resume", task_id, "--budget", "2048", "--format", "markdown"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "CRITICAL WARNINGS" in res_stale_md.stdout
    assert "stale-uncommitted-drift" in res_stale_md.stdout
    assert "PROJECT_RULES.md" in res_stale_md.stdout

    # Historical verification record preserved cleanly on `task show`
    show_res = subprocess.run(
        [*base_cli, "task", "show", task_id, "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert len(json.loads(show_res.stdout)["verifications"]) == 1

    # --- STEP 4: Restore preview_file, re-index, fresh brief, then modify unrelated file ---
    preview_file.write_text(orig_preview, encoding="utf-8")
    subprocess.run([*base_cli, "index", "--no-cartograph"], check=True, capture_output=True)
    brief2 = tmp_path / "brief2.json"
    subprocess.run(
        [
            *base_cli,
            "context",
            "Guard repair apply against intervening edits",
            "--budget",
            "2048",
            "--no-cartograph",
            "--out",
            str(brief2),
        ],
        check=True,
        capture_output=True,
    )
    snap2 = json.loads(brief2.read_text(encoding="utf-8"))["package_id"]
    subprocess.run(
        [
            *base_cli,
            "task",
            "update",
            task_id,
            "--snapshot",
            snap2,
            "--actor",
            "agent-b",
            "--expected-version",
            str(v_after_a),
            "--json",
        ],
        check=True,
        capture_output=True,
    )

    (repo / "scripts" / "audio_panel.gd").write_text(
        "class_name AudioPanel\nfunc set_master_volume_db(v: float) -> float:\n\treturn v\n",
        encoding="utf-8",
    )
    res_unrel = subprocess.run(
        [*base_cli, "task", "resume", task_id, "--budget", "4096", "--json"],
        check=True,
        capture_output=True,
        text=True,
    )
    unrel_pkg = json.loads(res_unrel.stdout)
    assert unrel_pkg["snapshot_currency"]["status"] == "stale-unrelated"
    assert "scripts/audio_panel.gd" in unrel_pkg["snapshot_currency"]["unrelated_changes"]
    assert any("rerank" in w.lower() for w in unrel_pkg["stale_warnings"])

    # Agent B can claim at new version and continue cleanly
    v_curr = unrel_pkg["task"]["version"]
    clm_b = subprocess.run(
        [
            *base_cli,
            "task",
            "claim",
            task_id,
            "--actor",
            "agent-b",
            "--expected-version",
            str(v_curr),
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    b_task = json.loads(clm_b.stdout)["task"]
    assert b_task["owner"] == "agent-b"
    assert b_task["version"] == v_curr + 1
