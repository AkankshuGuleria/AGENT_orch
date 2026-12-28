"""Core typed domain models for Agent_Orch."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    """Return an RFC 3339 UTC timestamp string."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class ConfidenceKind(StrEnum):
    """Epistemic status of an extracted symbol or relationship."""

    VERIFIED = "verified"
    HEURISTIC = "heuristic"
    UNKNOWN = "unknown"


class IndexerTier(StrEnum):
    """Analysis tier that produced a file or symbol index entry."""

    CARTOGRAPH = "cartograph"
    TREE_SITTER = "tree-sitter"
    SCENE_READER = "scene-reader"
    STRUCTURAL_AST = "structural-ast"
    STRUCTURAL_LEX = "structural-lex"
    TEXT_FALLBACK = "text-fallback"


class ToolAvailability(StrEnum):
    """Probed status of an external capability or binary."""

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class StrictModel(BaseModel):
    """Base model forbidding unexpected fields."""

    model_config = ConfigDict(extra="forbid")


class GitState(StrictModel):
    """Observed Git repository state without modifying working tree."""

    is_git_repo: bool = False
    branch: str | None = None
    head_commit: str | None = None
    common_dir: str | None = None
    root_commit: str | None = None
    dirty: bool = False
    changed_files: list[str] = Field(default_factory=list)


class ProjectRecord(StrictModel):
    """Registered project checkout identity and isolated state metadata."""

    project_id: str
    slug: str
    name: str
    root_path: str
    repo_identity: str = ""
    worktree_id: str = ""
    stack: list[str] = Field(default_factory=list)
    git_branch: str | None = None
    git_head: str | None = None
    git_dirty: bool = False
    state_fingerprint: str = ""
    index_generation: int = 0
    last_index_status: str = "never"
    last_index_error: str | None = None
    last_indexed_at: str | None = None
    created_at: str
    updated_at: str


class FileRecord(StrictModel):
    """Indexed source or documentation file belonging to a single project."""

    project_id: str
    rel_path: str
    sha256: str
    size_bytes: int
    mtime_ns: int
    language: str
    indexer_tier: IndexerTier
    line_count: int
    indexed_at: str


class SymbolRecord(StrictModel):
    """Extracted code symbol with explicit provenance and confidence classification."""

    project_id: str
    rel_path: str
    name: str
    qualified_name: str
    kind: str
    line_start: int
    line_end: int
    signature: str = ""
    confidence_kind: ConfidenceKind
    provenance: str


class EdgeRecord(StrictModel):
    """Directed structural or architectural relationship with mandatory evidence."""

    project_id: str
    source_symbol: str
    source_file: str | None = None
    target_symbol: str
    target_file: str | None = None
    kind: str
    confidence_kind: ConfidenceKind
    confidence_score: float | None = None
    provenance: str
    evidence: str
    line: int | None = None
    calibrated: bool = False


class DiagnosticRecord(StrictModel):
    """Parser or analyzer diagnostic tied to a file or provider."""

    project_id: str
    provider: str
    rel_path: str
    severity: Literal["info", "warning", "error"]
    kind: str
    message: str
    line: int | None = None


class SearchHit(StrictModel):
    """Ranked search match returned by symbol or full-text queries."""

    hit_type: Literal["symbol", "text"]
    rel_path: str
    symbol_name: str | None = None
    qualified_name: str | None = None
    kind: str
    line_start: int
    line_end: int
    score: float
    snippet: str
    confidence_kind: ConfidenceKind
    provenance: str


class CartographCapability(StrictModel):
    """Probed capabilities and binary metadata for the Cartograph adapter."""

    status: ToolAvailability
    executable_path: str | None = None
    version: str | None = None
    spec_version: str | None = None
    milestone: str | None = None
    commit: str | None = None
    target: str | None = None
    supported_languages: list[str] = Field(default_factory=list)
    supported_commands: list[str] = Field(default_factory=list)
    reason: str | None = None


class TreeSitterCapability(StrictModel):
    """Probed capabilities of the optional local Tree-sitter provider."""

    status: ToolAvailability
    tree_sitter_version: str | None = None
    supported_languages: list[str] = Field(default_factory=list)
    grammar_versions: dict[str, str] = Field(default_factory=dict)
    remaining_m19_languages: list[str] = Field(
        default_factory=lambda: ["go", "rust", "java", "c", "cpp", "csharp", "sql"]
    )
    reason: str | None = None


class LocalVectorCapability(StrictModel):
    """Probed capabilities of optional offline local vector retrieval."""

    status: ToolAvailability
    backend: str = "none"
    dimensions: int = 0
    reason: str | None = None


class IndexStats(StrictModel):
    """Outcome summary from an incremental repository indexing pass."""

    project_id: str
    worktree_id: str = ""
    index_generation: int = 0
    files_scanned: int
    files_added: int
    files_updated: int
    files_unchanged: int
    files_removed: int
    files_skipped_secret: int
    files_skipped_ignored: int
    files_skipped_binary: int
    symbols_indexed: int
    edges_indexed: int
    cartograph_used: bool
    cartograph_status: ToolAvailability
    cartograph_refused_count: int = 0
    tree_sitter_used: bool = False
    state_fingerprint: str
    duration_ms: int


class TaskNotes(StrictModel):
    """User-supplied handoff notes explicitly distinguished from verified repository evidence."""

    source: Literal["user-supplied-notes"] = "user-supplied-notes"
    prior_decision: str | None = None
    failed_attempt: str | None = None
    next_acceptance_check: str | None = None
    extra_notes: list[str] = Field(default_factory=list)


class EvidenceRef(StrictModel):
    """Stable expandable reference bound to project, snapshot, and file content hash."""

    evidence_id: str
    rel_path: str
    line_start: int
    line_end: int
    kind: str
    symbol_name: str | None = None
    sha256: str
    reason: str
    confidence_kind: ConfidenceKind
    provenance: str
    estimated_tokens: int


class RankedFileEntry(StrictModel):
    """Level-2 inventory entry explaining why a file ranked and how to expand it."""

    evidence_id: str
    rel_path: str
    line_start: int = 1
    line_end: int = 1
    language: str
    score: float
    signatures: list[str] = Field(default_factory=list)
    dependency_reasons: list[str] = Field(default_factory=list)
    why_included: str = ""
    is_test: bool = False
    included_in_excerpts: bool = False


class ContextExcerpt(StrictModel):
    """Line-numbered, secret-redacted source snippet embedded in a context package."""

    evidence_id: str = ""
    rel_path: str
    line_start: int
    line_end: int
    reason: str
    confidence_kind: ConfidenceKind
    provenance: str
    sha256: str
    content: str


class OmittedItem(StrictModel):
    """Ranked item omitted because the token budget filled up."""

    evidence_id: str = ""
    rel_path: str
    line_start: int = 1
    line_end: int = 1
    symbol_name: str | None = None
    reason: str
    score: float
    estimated_tokens: int


class ContextPackage(StrictModel):
    """Portable, 3-level evidence-backed context package sized to a target token budget."""

    schema_version: str = "1.1"
    package_id: str
    project_id: str
    project_slug: str
    project_name: str
    worktree_id: str = ""
    index_generation: int = 0
    task: str
    token_budget: int
    reserve_output_tokens: int = 0
    effective_budget: int = 0
    estimated_tokens: int
    token_estimator: str = "chars_div_4"
    tokenizer_id: str = "chars_div_4"
    token_count_exact: bool = False
    counted_target: str = "serialized_markdown"
    ranking_mode: str = "enhanced_no_pagerank"
    state_fingerprint: str
    git_branch: str | None = None
    git_head: str | None = None
    git_dirty: bool = False
    generated_at: str
    untrusted_data_notice: str
    # Level 1: Compact brief
    objective: str
    project_state: dict[str, object]
    constraints: list[str] = Field(default_factory=list)
    verification_commands: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    next_actions: list[str] = Field(default_factory=list)
    task_notes: TaskNotes | None = None
    # Level 2: Structural inventory & graph links
    ranked_files: list[RankedFileEntry] = Field(default_factory=list)
    architecture_links: list[EdgeRecord] = Field(default_factory=list)
    relevant_symbols: list[SymbolRecord] = Field(default_factory=list)
    ranking_explanation: list[str] = Field(default_factory=list)
    # Level 3: Necessary excerpts & progressive expansion refs
    excerpts: list[ContextExcerpt] = Field(default_factory=list)
    expandable_refs: list[EvidenceRef] = Field(default_factory=list)
    omitted_items: list[OmittedItem] = Field(default_factory=list)
    progressive_retrieval_hints: list[str] = Field(default_factory=list)
    referenced_files: dict[str, str] = Field(default_factory=dict)


class ExpandResult(StrictModel):
    """Bounded progressive expansion response for a verified evidence reference."""

    package_id: str
    project_id: str
    worktree_id: str
    evidence_id: str
    rel_path: str
    line_start: int
    line_end: int
    sha256: str
    tokenizer_id: str
    token_count_exact: bool
    tokens_used: int
    token_budget: int
    truncated: bool = False
    content: str
    symbols: list[SymbolRecord] = Field(default_factory=list)


DrillDownKind = Literal["symbol", "neighbors", "outline", "query"]


class DrillDownResult(StrictModel):
    """Structured progressive drill-down result scoped to a verified project snapshot."""

    package_id: str
    project_id: str
    worktree_id: str
    kind: DrillDownKind
    target: str
    tokenizer_id: str
    token_count_exact: bool
    tokens_used: int
    token_budget: int
    truncated: bool = False
    symbols: list[SymbolRecord] = Field(default_factory=list)
    edges: list[EdgeRecord] = Field(default_factory=list)
    evidence_refs: list[EvidenceRef] = Field(default_factory=list)
    excerpts: list[ContextExcerpt] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)


class ContextValidity(StrictModel):
    """Staleness check result comparing a context package against live repo state."""

    package_id: str
    project_id: str
    worktree_id: str = ""
    project_match: bool = True
    is_valid: bool
    is_stale: bool
    recorded_fingerprint: str
    current_fingerprint: str
    intersects_cited_evidence: bool = False
    intersecting_files: list[str] = Field(default_factory=list)
    unrelated_changes: list[str] = Field(default_factory=list)
    changed_files: list[str] = Field(default_factory=list)
    removed_files: list[str] = Field(default_factory=list)
    added_files: list[str] = Field(default_factory=list)
    refresh_recommended: bool = False
    rerank_recommended: bool = False
    checked_at: str
    message: str


class TaskRole(StrEnum):
    ORCHESTRATOR = "orchestrator"
    ARCHITECT = "architect"
    RESEARCHER = "researcher"
    PLANNER = "planner"
    DEVELOPER = "developer"
    DEBUGGER = "debugger"
    REVIEWER = "reviewer"
    TEST = "test"
    DOCS = "docs"
    INTEGRATION = "integration"


class TaskStatus(StrEnum):
    """Lifecycle states of a project-and-worktree-scoped engineering task."""

    OPEN = "open"
    IN_PROGRESS = "in_progress"
    BLOCKED = "blocked"
    COMPLETED = "completed"
    CANCELLED = "cancelled"


class TaskEventKind(StrEnum):
    """Append-only ordered journal event kinds."""

    CREATED = "created"
    CLAIMED = "claimed"
    HEARTBEAT = "heartbeat"
    RELEASED = "released"
    CLAIM_RECOVERED = "claim-recovered"
    DECISION = "decision"
    FAILED_ATTEMPT = "failed-attempt"
    BLOCKER = "blocker"
    NOTE = "note"
    CORRECTION = "correction"
    NEXT_ACTION_CHANGED = "next-action-changed"
    ACCEPTANCE_CHANGED = "acceptance-changed"
    STATUS_CHANGED = "status-changed"
    EVIDENCE_LINKED = "evidence-linked"
    VERIFICATION_RECORDED = "verification-recorded"


VerificationOrigin = Literal["reported", "observed"]
VerificationResultStatus = Literal[
    "passed", "failed", "skipped", "inconclusive", "unavailable", "unknown"
]


class TaskConflictError(RuntimeError):
    """Raised on conflicting task claims, stale optimistic versions, or invalid transitions."""


class StaleVersionError(TaskConflictError):
    """Raised when `--expected-version` does not match the current persisted task version."""


class OwnershipConflictError(TaskConflictError):
    """Raised when a mutation conflicts with an existing task owner or claimed state."""


class TaskRecord(StrictModel):
    """Persistent project- and worktree-scoped task with monotonic optimistic version."""

    task_id: str
    project_id: str
    worktree_id: str
    objective: str
    acceptance_criteria: list[str] = Field(default_factory=list)
    next_action: str
    status: TaskStatus = TaskStatus.OPEN
    role: TaskRole | None = None
    owner: str | None = None
    version: int = 1
    linked_snapshot_id: str | None = None
    linked_refs: list[str] = Field(default_factory=list)
    created_at: str
    updated_at: str
    claimed_at: str | None = None
    closed_at: str | None = None


class TaskEventRecord(StrictModel):
    """Ordered, immutable task journal event tied to exact task version and actor."""

    seq: int = 0
    event_id: str
    task_id: str
    project_id: str
    worktree_id: str
    task_version: int
    event_kind: TaskEventKind
    actor: str
    summary: str
    rationale: str | None = None
    supersedes_event_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    created_at: str


class VerificationRecord(StrictModel):
    """Revision-bound test or verification record separating reported vs observed evidence."""

    verification_id: str
    task_id: str
    project_id: str
    worktree_id: str
    command: str
    result: VerificationResultStatus
    origin: VerificationOrigin
    actor: str
    git_head: str | None = None
    git_dirty: bool = False
    tested_fingerprint: str
    tested_files: dict[str, str] = Field(default_factory=dict)
    evidence_ids: list[str] = Field(default_factory=list)
    note: str | None = None
    recorded_at: str


class VerificationCurrency(StrictModel):
    """Evaluated freshness of a historical verification record against current live repo state."""

    verification_id: str
    command: str
    result: VerificationResultStatus
    origin: VerificationOrigin
    actor: str
    currency_status: Literal[
        "current-observed",
        "current-reported",
        "stale-uncommitted-drift",
        "stale-unrelated",
        "stale-head-changed",
        "incomplete-revision",
        "worktree-mismatch",
    ]
    is_current: bool
    is_machine_verified: bool
    stale_files: list[str] = Field(default_factory=list)
    reason: str
    recorded_at: str
    tested_head: str | None = None
    tested_fingerprint: str = ""


class SnapshotCurrency(StrictModel):
    """Revalidation status of a linked context snapshot against current repository state."""

    snapshot_id: str | None = None
    status: Literal["valid", "stale-intersecting", "stale-unrelated", "missing", "none"]
    is_valid: bool
    intersecting_files: list[str] = Field(default_factory=list)
    unrelated_changes: list[str] = Field(default_factory=list)
    message: str


class TaskResumeReference(StrictModel):
    """Code or test reference surfaced inside a read-only resume package."""

    evidence_id: str | None = None
    rel_path: str
    reason: str
    freshness: Literal["current", "modified", "missing", "unindexed"]
    is_test: bool = False
    expand_command: str | None = None


class ResumePackage(StrictModel):
    """Portable, read-only session restoration package bound to project, worktree & live repo."""

    schema_version: str = "1.0"
    task: TaskRecord
    project_id: str
    project_slug: str
    project_name: str
    worktree_id: str
    live_git_head: str | None = None
    live_git_dirty: bool = False
    live_fingerprint: str
    index_is_stale: bool
    token_budget: int
    reserve_output_tokens: int = 0
    effective_budget: int
    estimated_tokens: int
    tokenizer_id: str
    token_count_exact: bool
    target_model_fit_verified: bool = False
    tokenizer_attribution: str
    counted_target: str
    untrusted_data_notice: str
    constraints: list[str] = Field(default_factory=list)
    stale_warnings: list[str] = Field(default_factory=list)
    last_verification: VerificationCurrency | None = None
    verification_history: list[VerificationCurrency] = Field(default_factory=list)
    snapshot_currency: SnapshotCurrency
    active_decisions: list[TaskEventRecord] = Field(default_factory=list)
    failed_attempts: list[TaskEventRecord] = Field(default_factory=list)
    active_blockers: list[TaskEventRecord] = Field(default_factory=list)
    recent_events: list[TaskEventRecord] = Field(default_factory=list)
    code_and_test_refs: list[TaskResumeReference] = Field(default_factory=list)
    missing_evidence: list[str] = Field(default_factory=list)
    next_checks: list[str] = Field(default_factory=list)
    generated_at: str
