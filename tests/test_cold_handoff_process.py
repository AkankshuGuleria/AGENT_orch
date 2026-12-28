"""Independent fresh-process handoff proof on the offline Godot repair fixture (Section 6)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from benchmarks.fixtures import build_godot_repair_fixture


def test_fresh_process_godot_handoff_and_staleness_lifecycle(tmp_path: Path) -> None:
    """Prove cold handoff, read-only inspection, intersecting edit rejection, & unrelated rerank."""
    home = tmp_path / "agent_orch_home"
    repo = build_godot_repair_fixture(tmp_path / "repos")
    brief_path = tmp_path / "handoff_brief.json"
    py = sys.executable

    # --- PROCESS 1: Agent A finishes preview implementation and exports a 2048-token brief ---
    proc1_script = """
import subprocess
import sys

py, home, repo, brief = sys.argv[1:5]
base = [py, "-m", "agent_orch", "--home", home]
subprocess.run([*base, "init"], check=True, capture_output=True)
subprocess.run(
    [*base, "project", "add", repo, "--name", "godot-repair"], check=True, capture_output=True
)
subprocess.run(
    [*base, "--project", "godot-repair", "index", "--no-cartograph"],
    check=True,
    capture_output=True,
)
subprocess.run(
    [
        *base,
        "--project",
        "godot-repair",
        "context",
        "Apply only reviewed repair preview change while preserving intervening edits",
        "--budget",
        "2048",
        "--explain",
        "--no-cartograph",
        "--prior-decision",
        "Keep preview read-only inside RepairPreviewController; never mutate scenes in preview.",
        "--failed-attempt",
        "Direct scene write without comparing scene SHA overwritten user edits.",
        "--acceptance-check",
        "Run Godot test_repair_preview.gd verifying intervening-edit preservation.",
        "--out",
        brief,
    ],
    check=True,
    capture_output=True,
    text=True,
)
"""
    p1 = subprocess.run(
        [py, "-c", proc1_script, py, str(home), str(repo), str(brief_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p1.returncode == 0, p1.stderr + "\n" + p1.stdout
    assert brief_path.is_file()

    # --- PROCESS 2: Independent fresh process given ONLY brief_path + read-only CLI tools ---
    proc2_script = """
import json
import subprocess
import sys
from pathlib import Path

py, home, brief = sys.argv[1:4]
base = [py, "-m", "agent_orch", "--home", home, "--project", "godot-repair"]

pkg = json.loads(Path(brief).read_text(encoding="utf-8"))
assert pkg["effective_budget"] <= 2048
assert pkg["estimated_tokens"] <= pkg["effective_budget"]

# Distinguish supplied task notes from verified repository evidence
notes = pkg["task_notes"]
assert notes is not None
assert notes["source"] == "user-supplied-notes"
assert "read-only" in notes["prior_decision"].lower()
assert "sha" in notes["failed_attempt"].lower()

# Verify brief is fresh via read-only CLI (exit 0)
ver = subprocess.run(
    [*base, "context-verify", brief, "--json"], capture_output=True, text=True, check=True
)
assert json.loads(ver.stdout)["is_valid"] is True

# Locate preview script, scene attachment/apply path, and relevant test
ranked_paths = [rf["rel_path"] for rf in pkg["ranked_files"]]
excerpt_paths = [ex["rel_path"] for ex in pkg["excerpts"]]
seen_paths = (
    set(ranked_paths)
    | set(excerpt_paths)
    | {er["rel_path"] for er in pkg["expandable_refs"]}
)

# Search / trace read-only using brief + read-only CLI tools
search_preview = subprocess.run(
    [*base, "search", "build_preview_plan", "--json"],
    capture_output=True,
    text=True,
    check=True,
)
hits_data = json.loads(search_preview.stdout)["hits"]
assert hits_data
preview_path = hits_data[0]["rel_path"]
assert preview_path == "scripts/repair_preview.gd"

trace = subprocess.run(
    [*base, "trace", "RepairPreviewController", "--no-cartograph", "--json"],
    capture_output=True,
    text=True,
    check=True,
)
trace_data = json.loads(trace.stdout)
assert "matched_roots" in trace_data

# Expand reference or inspect read-only
ref_id = (
    pkg["expandable_refs"][0]["evidence_id"]
    if pkg["expandable_refs"]
    else pkg["excerpts"][0]["evidence_id"]
)
exp = subprocess.run(
    [*base, "context-expand", brief, "--ref", ref_id, "--budget", "768", "--json"],
    capture_output=True,
    text=True,
    check=True,
)
exp_data = json.loads(exp.stdout)
assert exp_data["tokens_used"] <= 768

test_search = subprocess.run(
    [*base, "search", "test_repair_preview", "--json"],
    capture_output=True,
    text=True,
    check=True,
)
report = {
    "preview_path": preview_path,
    "seen_paths": sorted(seen_paths),
    "relevant_tests": [p for p in ranked_paths if "test_" in p]
    + [s["rel_path"] for s in json.loads(test_search.stdout)["hits"]],
    "stale_edit_risk": [
        c
        for c in pkg["constraints"]
        if "sha" in c.lower() or "intervening" in c.lower()
    ],
    "next_action": pkg["next_actions"][0],
    "expanded_ref": ref_id,
    "expanded_rel_path": exp_data["rel_path"],
}
print(json.dumps(report))
"""
    p2 = subprocess.run(
        [py, "-c", proc2_script, py, str(home), str(brief_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p2.returncode == 0, p2.stderr + "\n" + p2.stdout
    findings = json.loads(p2.stdout)
    assert findings["preview_path"] == "scripts/repair_preview.gd"
    assert "tests/test_repair_preview.gd" in findings["relevant_tests"]
    assert findings["stale_edit_risk"]
    assert findings["next_action"]

    # --- STEP 3: Mutate a referenced file -> prove old package & expand are rejected (exit 7) ---
    base_cli = [py, "-m", "agent_orch", "--home", str(home), "--project", "godot-repair"]
    preview_file = repo / "scripts" / "repair_preview.gd"
    orig_preview = preview_file.read_text(encoding="utf-8")
    preview_file.write_text(
        orig_preview + "\n# intervening user edit on referenced file\n", encoding="utf-8"
    )

    ver_dirty = subprocess.run(
        [*base_cli, "context-verify", str(brief_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_dirty.returncode == 7
    dirty_data = json.loads(ver_dirty.stdout)
    assert dirty_data["is_stale"] is True
    assert dirty_data["intersects_cited_evidence"] is True
    assert "scripts/repair_preview.gd" in dirty_data["intersecting_files"]

    # Expand against modified file fails with exit 7 (find ref specifically for repair_preview.gd)
    pkg_obj = json.loads(brief_path.read_text(encoding="utf-8"))
    preview_ref = next(
        (
            r["evidence_id"]
            for r in [*pkg_obj["excerpts"], *pkg_obj["expandable_refs"]]
            if r["rel_path"] == "scripts/repair_preview.gd"
        ),
        None,
    )
    assert preview_ref is not None
    exp_dirty = subprocess.run(
        [*base_cli, "context-expand", str(brief_path), "--ref", preview_ref, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert exp_dirty.returncode == 7
    assert json.loads(exp_dirty.stdout)["error"] == "stale-reference"

    # Restore preview file, re-index, and recompile clean baseline brief
    preview_file.write_text(orig_preview, encoding="utf-8")
    subprocess.run([*base_cli, "index", "--no-cartograph"], check=True, capture_output=True)
    brief2_path = tmp_path / "brief2.json"
    subprocess.run(
        [
            *base_cli,
            "context",
            "Apply only reviewed repair preview change while preserving intervening edits",
            "--budget",
            "2048",
            "--no-cartograph",
            "--out",
            str(brief2_path),
        ],
        check=True,
        capture_output=True,
    )

    # --- STEP 4: Unrelated edit -> verify exit 7, unrelated flag & rerank_recommended=True ---
    (repo / "scripts" / "new_patch_audit.gd").write_text(
        "class_name NewPatchAudit\nfunc check_reviewed_repair_audit() -> bool:\n\treturn true\n",
        encoding="utf-8",
    )
    ver_unrel = subprocess.run(
        [*base_cli, "context-verify", str(brief2_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_unrel.returncode == 7
    unrel_data = json.loads(ver_unrel.stdout)
    assert unrel_data["is_stale"] is True
    assert unrel_data["intersects_cited_evidence"] is False
    assert "scripts/new_patch_audit.gd" in unrel_data["unrelated_changes"]
    assert unrel_data["rerank_recommended"] is True

    # Explicit refresh + rerank restores clean verification
    subprocess.run([*base_cli, "index", "--no-cartograph"], check=True, capture_output=True)
    brief3_path = tmp_path / "brief3.json"
    subprocess.run(
        [
            *base_cli,
            "context",
            "Apply only reviewed repair preview change while preserving intervening edits",
            "--budget",
            "2048",
            "--no-cartograph",
            "--out",
            str(brief3_path),
        ],
        check=True,
        capture_output=True,
    )
    ver_clean = subprocess.run(
        [*base_cli, "context-verify", str(brief3_path), "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ver_clean.returncode == 0
    assert json.loads(ver_clean.stdout)["is_valid"] is True
