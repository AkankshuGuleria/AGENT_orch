"""Bounded, deterministic Personalized PageRank over repository dependency edges."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from agent_orch.models import ConfidenceKind, EdgeRecord

_EDGE_BASE_WEIGHT: dict[str, float] = {
    "attaches-script": 1.0,
    "http-call": 1.0,
    "orm-access": 0.95,
    "queries": 0.95,
    "serves": 0.90,
    "call": 0.80,
    "inherits": 0.75,
    "re-export": 0.75,
    "import": 0.55,
    "resource-ref": 0.55,
    "references": 0.50,
    "http-observation": 0.40,
}

_CONF_DISCOUNT: dict[ConfidenceKind, float] = {
    ConfidenceKind.VERIFIED: 1.0,
    ConfidenceKind.HEURISTIC: 0.70,
    ConfidenceKind.UNKNOWN: 0.30,
}


@dataclass(frozen=True)
class PageRankResult:
    """Deterministic PageRank scores and compact explanations."""

    scores: dict[str, float] = field(default_factory=dict)
    iterations: int = 0
    converged: bool = True
    node_count: int = 0
    edge_count: int = 0
    top_reasons: dict[str, str] = field(default_factory=dict)
    fallback_reason: str | None = None


def compute_personalized_pagerank(
    seed_scores: dict[str, float],
    edges: list[EdgeRecord],
    allowed_files: set[str],
    *,
    alpha: float = 0.85,
    max_iterations: int = 20,
    max_nodes: int = 400,
    max_hub_degree: int = 20,
    tol: float = 1e-6,
) -> PageRankResult:
    """Compute bounded Personalized PageRank over file-level structural dependency edges."""
    clean_seeds = {k: v for k, v in seed_scores.items() if k in allowed_files and v > 0.0}
    if not clean_seeds:
        return PageRankResult(fallback_reason="empty-seeds")

    # Deduplicate parallel (src, dst, kind) file edges and apply confidence/type weighting
    dedup_edges: dict[tuple[str, str, str], tuple[float, str]] = {}
    for edge in edges:
        src = edge.source_file
        tgt = edge.target_file
        if not src or not tgt or src == tgt:
            continue
        if src not in allowed_files or tgt not in allowed_files:
            continue
        base = _EDGE_BASE_WEIGHT.get(edge.kind, 0.40)
        disc = _CONF_DISCOUNT.get(edge.confidence_kind, 0.50)
        if edge.confidence_score is not None:
            disc *= max(0.35, min(1.0, float(edge.confidence_score)))
        w = base * disc
        key = (src, tgt, edge.kind)
        prev = dedup_edges.get(key)
        if prev is None or w > prev[0]:
            dedup_edges[key] = (w, edge.kind)

    if not dedup_edges:
        return PageRankResult(fallback_reason="disconnected-graph")

    # Build bounded candidate subgraph (up to `max_nodes`) via 2-hop expansion from seeds
    raw_neighbors: dict[str, set[str]] = {}
    for src, tgt, _ in dedup_edges:
        raw_neighbors.setdefault(src, set()).add(tgt)
        raw_neighbors.setdefault(tgt, set()).add(src)

    candidate_nodes: list[str] = sorted(clean_seeds, key=lambda n: (-clean_seeds[n], n))
    seen_nodes = set(candidate_nodes)
    frontier = list(candidate_nodes)
    for _hop in range(2):
        next_frontier: list[str] = []
        for u in frontier:
            for v in sorted(raw_neighbors.get(u, ())):
                if v not in seen_nodes:
                    seen_nodes.add(v)
                    candidate_nodes.append(v)
                    next_frontier.append(v)
                    if len(candidate_nodes) >= max_nodes:
                        break
            if len(candidate_nodes) >= max_nodes:
                break
        frontier = next_frontier
        if len(candidate_nodes) >= max_nodes:
            break

    nodes = sorted(candidate_nodes[:max_nodes])
    node_set = set(nodes)
    idx_of = {n: i for i, n in enumerate(nodes)}
    n_count = len(nodes)

    # Compute degree for hub damping and construct weighted adjacency (forward 1.0, reverse 0.45)
    degree: dict[str, int] = {n: 0 for n in nodes}
    active_edges: list[tuple[str, str, float, str]] = []
    for (src, tgt, kind), (w, _) in sorted(dedup_edges.items()):
        if src in node_set and tgt in node_set:
            degree[src] += 1
            degree[tgt] += 1
            active_edges.append((src, tgt, w, kind))

    if not active_edges:
        return PageRankResult(fallback_reason="disconnected-subgraph")

    outgoing: list[list[tuple[int, float, str]]] = [[] for _ in range(n_count)]
    out_sum = [0.0] * n_count

    for src, tgt, w, kind in active_edges:
        hub_src = (
            1.0 / math.sqrt(max(1, degree[src] - max_hub_degree + 1))
            if degree[src] > max_hub_degree
            else 1.0
        )
        hub_tgt = (
            1.0 / math.sqrt(max(1, degree[tgt] - max_hub_degree + 1))
            if degree[tgt] > max_hub_degree
            else 1.0
        )
        fwd_w = w * hub_tgt
        rev_w = w * 0.45 * hub_src
        u_i, v_i = idx_of[src], idx_of[tgt]
        outgoing[u_i].append((v_i, fwd_w, f"{kind} from {src}"))
        out_sum[u_i] += fwd_w
        outgoing[v_i].append((u_i, rev_w, f"reverse-{kind} to {tgt}"))
        out_sum[v_i] += rev_w

    # Normalize personalization vector over `nodes`
    personalization = [clean_seeds.get(n, 0.0) for n in nodes]
    p_total = sum(personalization)
    if p_total <= 0.0:
        return PageRankResult(fallback_reason="empty-personalization")
    personalization = [p / p_total for p in personalization]

    rank = list(personalization)
    converged = False
    iters = 0

    for step in range(1, max_iterations + 1):
        iters = step
        next_rank = [(1.0 - alpha) * p for p in personalization]
        dangling_mass = 0.0
        for u_i in range(n_count):
            denom = out_sum[u_i]
            if denom <= 0.0:
                dangling_mass += rank[u_i]
                continue
            share = alpha * rank[u_i] / denom
            for v_i, w, _desc in outgoing[u_i]:
                next_rank[v_i] += share * w

        if dangling_mass > 0.0:
            for i in range(n_count):
                next_rank[i] += alpha * dangling_mass * personalization[i]

        diff = sum(abs(next_rank[i] - rank[i]) for i in range(n_count))
        rank = next_rank
        if diff <= tol:
            converged = True
            break

    # Track strongest incoming edge explanation per node
    best_in: dict[int, tuple[float, str]] = {}
    for u_i in range(n_count):
        denom = out_sum[u_i]
        if denom <= 0.0:
            continue
        for v_i, w, desc in outgoing[u_i]:
            contrib = rank[u_i] * (w / denom)
            prev = best_in.get(v_i)
            if prev is None or contrib > prev[0]:
                best_in[v_i] = (contrib, desc)

    max_rank = max(rank) if rank else 1.0
    scores: dict[str, float] = {}
    top_reasons: dict[str, str] = {}
    for i, node in enumerate(nodes):
        norm = rank[i] / max_rank if max_rank > 0.0 else 0.0
        if norm > 0.0:
            scores[node] = round(norm, 6)
            if i in best_in:
                top_reasons[node] = f"graph-walk via {best_in[i][1]}"

    return PageRankResult(
        scores=scores,
        iterations=iters,
        converged=converged,
        node_count=n_count,
        edge_count=len(active_edges),
        top_reasons=top_reasons,
    )
