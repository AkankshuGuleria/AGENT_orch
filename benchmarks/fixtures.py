"""Offline, deterministic multi-repo fixtures for Milestone 1B evaluation & handoff proof."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


def _git_init(repo: Path, msg: str = "baseline fixture") -> None:
    subprocess.run(["git", "init", str(repo)], capture_output=True, check=True)
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.email", "bench@agent-orch.local"],
        capture_output=True,
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(repo), "config", "user.name", "Agent Orch Bench"],
        capture_output=True,
        check=True,
    )
    subprocess.run(["git", "-C", str(repo), "add", "."], capture_output=True, check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-m", msg], capture_output=True, check=True)


def build_webapp_fullstack_fixture(base_dir: Path) -> Path:
    """Fixture 1: TS + TSX + FastAPI + SQLAlchemy + SQL + distractors."""
    repo = base_dir / "webapp-fullstack"
    for d in (
        "src/components",
        "src/client",
        "api/routes",
        "api/models",
        "db",
        "tests",
    ):
        (repo / d).mkdir(parents=True, exist_ok=True)

    (repo / ".gitignore").write_text(
        "node_modules/\n__pycache__/\nignored_secret.py\n", encoding="utf-8"
    )
    (repo / "ignored_secret.py").write_text("SECRET_BY_GITIGNORE = 'nope'\n", encoding="utf-8")
    (repo / ".env").write_text("API_SECRET=sk-live-secret99887766554433\n", encoding="utf-8")
    (repo / "tsconfig.json").write_text(
        json.dumps(
            {
                "compilerOptions": {
                    "baseUrl": ".",
                    "paths": {"@/*": ["src/*"]},
                }
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (repo / "pyproject.toml").write_text('[project]\nname = "webapp"\n', encoding="utf-8")
    (repo / "PROJECT_RULES.md").write_text(
        "# Webapp Rules\n\n"
        "- Never store negative order quantities or unvalidated currency totals.\n"
        "- Run `pytest -q` before accepting API or checkout changes.\n",
        encoding="utf-8",
    )

    (repo / "src" / "client" / "ordersApi.ts").write_text(
        'import type { OrderDraft } from "./types";\n\n'
        "export async function submitCheckoutOrder(\n"
        "  draft: OrderDraft,\n"
        "  currency = 'USD',\n"
        "): Promise<Response> {\n"
        "  return fetch('/api/v1/orders', {\n"
        "    method: 'POST',\n"
        "    body: JSON.stringify({ ...draft, currency }),\n"
        "  });\n"
        "}\n\n"
        "export async function cancelExistingOrder(orderId: string) {\n"
        "  return fetch('/api/v1/orders/cancel', { method: 'POST', body: orderId });\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "client" / "types.ts").write_text(
        "export interface OrderDraft {\n  sku: string;\n"
        "  quantity: number;\n  totalCents: number;\n}\n",
        encoding="utf-8",
    )
    (repo / "src" / "components" / "CheckoutButton.tsx").write_text(
        "import React from 'react';\n"
        "import { submitCheckoutOrder } from '@/client/ordersApi';\n\n"
        "export function CheckoutButton({ sku }: { sku: string }) {\n"
        "  const onCheckout = () => submitCheckoutOrder({ sku, quantity: 1, totalCents: 1500 });\n"
        "  return <button onClick={onCheckout}>Buy</button>;\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "components" / "RefundBanner.tsx").write_text(
        "import React from 'react';\n"
        "export function RefundBanner() {\n"
        "  return <div>Refunds processed within 5 business days.</div>;\n"
        "}\n",
        encoding="utf-8",
    )

    (repo / "api" / "models" / "ledger.py").write_text(
        "class Base:\n    pass\n\n"
        "class OrderLedger(Base):\n"
        '    __tablename__ = "order_ledger"\n\n'
        "    def __init__(self, sku: str, total_cents: int) -> None:\n"
        "        self.sku = sku\n"
        "        self.total_cents = total_cents\n\n"
        "class AuditEvent(Base):\n"
        '    __tablename__ = "audit_events"\n\n'
        "    def __init__(self, kind: str) -> None:\n"
        "        self.kind = kind\n",
        encoding="utf-8",
    )
    (repo / "api" / "routes" / "orders.py").write_text(
        "from fastapi import FastAPI\n"
        "from api.models.ledger import OrderLedger\n\n"
        "app = FastAPI()\n\n"
        '@app.post("/api/v1/orders")\n'
        "def persist_checkout_order(payload: dict):\n"
        "    if int(payload.get('totalCents', 0)) <= 0:\n"
        "        raise ValueError('totalCents must be positive')\n"
        "    return OrderLedger(\n"
        "        sku=str(payload['sku']),\n"
        "        total_cents=int(payload['totalCents']),\n"
        "    )\n\n"
        '@app.post("/api/v1/orders/cancel")\n'
        "def abort_order(payload: dict):\n"
        '    return {"cancelled": True}\n',
        encoding="utf-8",
    )
    (repo / "api" / "routes" / "billing.py").write_text(
        "from fastapi import FastAPI\n"
        "from api.models.ledger import AuditEvent\n\n"
        "app = FastAPI()\n\n"
        '@app.post("/api/v1/invoices")\n'
        "def issue_invoice(payload: dict):\n"
        "    return AuditEvent(kind='invoice_issued')\n",
        encoding="utf-8",
    )
    (repo / "db" / "schema.sql").write_text(
        "CREATE TABLE order_ledger (\n"
        "  id INTEGER PRIMARY KEY,\n"
        "  sku TEXT NOT NULL,\n"
        "  total_cents INTEGER NOT NULL\n"
        ");\n\n"
        "CREATE TABLE audit_events (\n"
        "  id INTEGER PRIMARY KEY,\n"
        "  kind TEXT NOT NULL,\n"
        "  order_id INTEGER REFERENCES order_ledger(id)\n"
        ");\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_orders_api.py").write_text(
        "from api.routes.orders import persist_checkout_order\n\n"
        "def test_persist_checkout_order_validates_positive_total() -> None:\n"
        "    try:\n"
        "        persist_checkout_order({'sku': 'k1', 'totalCents': 0})\n"
        "        assert False\n"
        "    except ValueError:\n"
        "        assert True\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_billing_api.py").write_text(
        "from api.routes.billing import issue_invoice\n\n"
        "def test_issue_invoice() -> None:\n"
        "    ev = issue_invoice({})\n"
        "    assert ev.kind == 'invoice_issued'\n",
        encoding="utf-8",
    )

    # Distractor modules in webapp
    for name in ("shipping", "notifications", "analytics", "discounts"):
        (repo / "api" / "routes" / f"{name}.py").write_text(
            f"def run_{name}_job(job_id: int) -> dict[str, int]:\n"
            f"    return {{'job_id': job_id}}\n",
            encoding="utf-8",
        )

    _git_init(repo)
    return repo


def build_godot_repair_fixture(base_dir: Path) -> Path:
    """Fixture 2: Godot GDScript + `.tscn` scenes + tests modeling repair-preview workflow."""
    repo = base_dir / "godot-repair"
    for d in ("scenes", "scripts", "tests"):
        (repo / d).mkdir(parents=True, exist_ok=True)

    (repo / "project.godot").write_text(
        '; Engine configuration file.\n[application]\nconfig/name="SceneRepairTool"\n',
        encoding="utf-8",
    )
    (repo / "PROJECT_RULES.md").write_text(
        "# Godot Repair Rules\n\n"
        "- Repair preview must never write scene files directly; "
        "only `apply_reviewed_patch` writes.\n"
        "- Preserve intervening edits by comparing scene SHA hashes before applying.\n"
        "- Run GDScript tests under `tests/` after modifying repair scripts.\n",
        encoding="utf-8",
    )
    (repo / "scenes" / "repair_dialog.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="Script" path="res://scripts/repair_preview.gd" id="1_prev"]\n\n'
        '[node name="RepairDialog" type="Control"]\n'
        'script = ExtResource("1_prev")\n\n'
        '[node name="PreviewDiffLabel" type="RichTextLabel" parent="."]\n',
        encoding="utf-8",
    )
    (repo / "scenes" / "main_editor.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="Script" path="res://scripts/scene_registry.gd" id="1_reg"]\n\n'
        '[node name="MainEditor" type="Node"]\n'
        'script = ExtResource("1_reg")\n',
        encoding="utf-8",
    )
    (repo / "scenes" / "audio_panel.tscn").write_text(
        '[gd_scene load_steps=2 format=3]\n\n'
        '[ext_resource type="Script" path="res://scripts/audio_panel.gd" id="1_aud"]\n\n'
        '[node name="AudioPanel" type="Panel"]\n'
        'script = ExtResource("1_aud")\n',
        encoding="utf-8",
    )
    (repo / "scripts" / "repair_preview.gd").write_text(
        "class_name RepairPreviewController\n"
        "extends Control\n\n"
        "signal preview_generated(patch_count: int)\n"
        'const DIALOG_SCENE_PATH := "res://scenes/repair_dialog.tscn"\n'
        'const APPLY_SCRIPT = preload("res://scripts/repair_apply.gd")\n\n'
        "func build_preview_plan(\n"
        "\tscene_path: String,\n"
        "\tcandidate_nodes: Array,\n"
        ") -> Dictionary:\n"
        '\tvar plan := {"scene": scene_path, "count": candidate_nodes.size(), "read_only": true}\n'
        "\temit_signal(\"preview_generated\", candidate_nodes.size())\n"
        "\treturn plan\n\n"
        "func detect_intervening_edit(expected_hash: String, live_hash: String) -> bool:\n"
        "\treturn expected_hash != live_hash\n",
        encoding="utf-8",
    )
    (repo / "scripts" / "repair_apply.gd").write_text(
        "class_name RepairPatchApplier\n"
        "extends RefCounted\n\n"
        "func apply_reviewed_patch(\n"
        "\tscene_path: String, expected_hash: String, live_hash: String\n"
        ") -> bool:\n"
        "\tif expected_hash != live_hash:\n"
        "\t\treturn false\n"
        "\treturn scene_path.begins_with(\"res://\")\n",
        encoding="utf-8",
    )
    (repo / "scripts" / "scene_registry.gd").write_text(
        "class_name SceneRegistry\n"
        "extends Node\n\n"
        "func list_editable_scenes() -> Array:\n"
        '\treturn ["res://scenes/main_editor.tscn", "res://scenes/repair_dialog.tscn"]\n',
        encoding="utf-8",
    )
    (repo / "scripts" / "audio_panel.gd").write_text(
        "class_name AudioPanel\n"
        "extends Panel\n\n"
        "func set_master_volume_db(db_value: float) -> float:\n"
        "\treturn clamp(db_value, -80.0, 6.0)\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_repair_preview.gd").write_text(
        "extends RefCounted\n\n"
        'const PreviewScript = preload("res://scripts/repair_preview.gd")\n'
        'const ApplyScript = preload("res://scripts/repair_apply.gd")\n\n'
        "func test_preview_aborts_when_intervening_edit_detected() -> void:\n"
        "\tvar ctrl = PreviewScript.new()\n"
        '\tassert(ctrl.detect_intervening_edit("abc", "def") == true)\n'
        "\tvar applier = ApplyScript.new()\n"
        '\tassert(applier.apply_reviewed_patch("res://scenes/repair_dialog.tscn", "abc", "def")'
        " == false)\n",
        encoding="utf-8",
    )

    _git_init(repo)
    return repo


def build_polyglot_distractors_fixture(base_dir: Path) -> Path:
    """Fixture 3: Repeated symbol names, JS/TS edge cases, broken syntax, and distractors."""
    repo = base_dir / "polyglot-distractors"
    for d in ("src/auth", "src/payments", "src/telemetry", "src/distractors", "tests"):
        (repo / d).mkdir(parents=True, exist_ok=True)

    (repo / ".env").write_text(
        "JWT_SIGNING_SECRET=sk-supersecret-jwt-value-12345\n", encoding="utf-8"
    )
    (repo / "package.json").write_text(
        json.dumps({"name": "polyglot-distractors", "scripts": {"test": "node --test"}}),
        encoding="utf-8",
    )
    (repo / "PROJECT_RULES.md").write_text(
        "# Polyglot Rules\n\n"
        "- Always verify duplicate `processEvent` implementations explicitly.\n"
        "- Run `npm test` after modifying payment or auth handlers.\n",
        encoding="utf-8",
    )

    # Repeated `processEvent` & `Order` across modules (ambiguous symbol tests)
    (repo / "src" / "auth" / "session.ts").write_text(
        "export interface SessionToken { userId: string; }\n"
        "export const verifySessionAlias = (token: string): boolean => token.length > 10;\n"
        "export function processEvent(evt: string) { return { domain: 'auth', evt }; }\n"
        "export class Order { id = 'auth-order'; }\n",
        encoding="utf-8",
    )
    (repo / "src" / "payments" / "gateway.js").write_text(
        "const { verifySessionAlias } = require('../auth/session');\n"
        "function processEvent(evt) { return { domain: 'payments', evt }; }\n"
        "class Order {\n"
        "  charge(amount) { return amount > 0; }\n"
        "  charge(amount, currency) { return amount > 0 && Boolean(currency); }\n"
        "}\n"
        "module.exports = { processEvent, Order };\n",
        encoding="utf-8",
    )
    (repo / "src" / "telemetry" / "ingest.ts").write_text(
        "export { processEvent as processTelemetryEvent } from '../auth/session';\n"
        "export function computeJitterMs(\n"
        "  samples: number[],\n"
        "  baselineMs: number,\n"
        "): number {\n"
        "  if (!samples.length) return 0;\n"
        "  return Math.abs(samples[0] - baselineMs);\n"
        "}\n",
        encoding="utf-8",
    )
    (repo / "src" / "telemetry" / "incomplete_draft.ts").write_text(
        "export function partialDraftHandler(packetId: string {\n  return packetId;\n",
        encoding="utf-8",
    )
    (repo / "tests" / "payments.test.js").write_text(
        "const { Order } = require('../src/payments/gateway');\n"
        "test('charge rejects zero amount', () => {\n"
        "  const o = new Order();\n"
        "  if (o.charge(0)) throw new Error('expected false');\n"
        "});\n",
        encoding="utf-8",
    )

    for idx in range(18):
        (repo / "src" / "distractors" / f"worker_{idx:02d}.py").write_text(
            f"def background_task_{idx}(item_id: int) -> int:\n"
            f'    """Generic worker {idx} handling queues and buffers."""\n'
            f"    return item_id * 2 + {idx}\n",
            encoding="utf-8",
        )

    _git_init(repo)
    return repo


def build_large_perf_fixture(base_dir: Path, file_count: int = 150) -> Path:
    """Generated 150-file mixed Python/TS/GDScript fixture for repeated performance timings."""
    repo = base_dir / f"perf-scale-{file_count}"
    (repo / "src" / "py_mods").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "ts_mods").mkdir(parents=True, exist_ok=True)
    (repo / "src" / "gd_mods").mkdir(parents=True, exist_ok=True)

    per_lang = file_count // 3
    for i in range(per_lang):
        imp = f"from src.py_mods.mod_{i - 1:03d} import fn_{i - 1:03d}\n" if i > 0 else ""
        (repo / "src" / "py_mods" / f"mod_{i:03d}.py").write_text(
            f"{imp}def fn_{i:03d}(x: int) -> int:\n"
            f"    return x + {i}\n",
            encoding="utf-8",
        )
        ts_imp = f"import {{ tsFn{i - 1:03d} }} from './mod_{i - 1:03d}';\n" if i > 0 else ""
        (repo / "src" / "ts_mods" / f"mod_{i:03d}.ts").write_text(
            f"{ts_imp}export function tsFn{i:03d}(n: number): number {{\n"
            f"  return n + {i};\n"
            f"}}\n",
            encoding="utf-8",
        )
        (repo / "src" / "gd_mods" / f"node_{i:03d}.gd").write_text(
            f"class_name NodeScript{i:03d}\n"
            f"extends Node\n"
            f"func step_{i:03d}(delta: float) -> float:\n"
            f"\treturn delta * {i + 1}\n",
            encoding="utf-8",
        )

    _git_init(repo)
    return repo
