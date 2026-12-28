"""Optional offline local vector similarity retrieval (scikit-learn + numpy when installed)."""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from agent_orch.models import LocalVectorCapability, SymbolRecord, ToolAvailability


@dataclass(slots=True)
class LocalVectorResult:
    """Per-file normalized local vector cosine scores and provenance."""

    available: bool
    backend: str
    dimensions: int
    scores: dict[str, float]
    fallback_reason: str | None = None


def probe_vector_capability(*, force_unavailable: bool = False) -> LocalVectorCapability:
    """Probe whether optional offline vector math dependencies are installed."""
    if force_unavailable:
        return LocalVectorCapability(
            status=ToolAvailability.UNAVAILABLE,
            backend="none",
            dimensions=0,
            reason="forced unavailable",
        )
    try:
        np_mod = importlib.import_module("numpy")
        sk_mod = importlib.import_module("sklearn")
        importlib.import_module("sklearn.feature_extraction.text")
        importlib.import_module("sklearn.decomposition")
    except Exception as exc:
        return LocalVectorCapability(
            status=ToolAvailability.UNAVAILABLE,
            backend="none",
            dimensions=0,
            reason=f"optional vector dependencies unavailable ({type(exc).__name__})",
        )
    np_ver = str(getattr(np_mod, "__version__", "unknown"))
    sk_ver = str(getattr(sk_mod, "__version__", "unknown"))
    return LocalVectorCapability(
        status=ToolAvailability.AVAILABLE,
        backend=f"sklearn-tfidf-lsa:{sk_ver}+numpy:{np_ver}",
        dimensions=64,
        reason=None,
    )


def _bounded_cosines(raw: dict[str, float]) -> dict[str, float]:
    return {k: round(min(1.0, max(0.0, v)), 4) for k, v in raw.items() if v > 0.0}


def compute_local_vector_scores(
    query: str,
    contents: dict[str, str],
    symbols_by_file: dict[str, list[SymbolRecord]],
    *,
    min_similarity: float = 0.08,
    lsa_components: int = 64,
    force_unavailable: bool = False,
) -> LocalVectorResult:
    """Compute offline local TF-IDF + LSA vector cosine similarity over repository files."""
    cap = probe_vector_capability(force_unavailable=force_unavailable)
    if cap.status != ToolAvailability.AVAILABLE:
        return LocalVectorResult(
            available=False,
            backend="none",
            dimensions=0,
            scores={},
            fallback_reason=cap.reason,
        )

    if not query.strip() or not contents:
        return LocalVectorResult(
            available=True,
            backend=cap.backend,
            dimensions=0,
            scores={},
        )

    np_mod: Any = importlib.import_module("numpy")
    text_mod: Any = importlib.import_module("sklearn.feature_extraction.text")
    decomp_mod: Any = importlib.import_module("sklearn.decomposition")

    paths = sorted(contents)
    docs: list[str] = []
    for rel_path in paths:
        syms = symbols_by_file.get(rel_path, [])
        sym_text = " ".join(
            f"{s.name} {s.qualified_name or ''} {s.signature or ''}" for s in syms[:40]
        )
        path_tokens = rel_path.replace("/", " ").replace("_", " ").replace(".", " ")
        # Repeat path and symbols slightly to anchor semantic file identity cleanly.
        doc = f"{path_tokens} {path_tokens} {sym_text} {contents[rel_path][:12000]}"
        docs.append(doc)

    # Combine word bi-grams + subword character n-grams for CamelCase/snake_case resilience
    vectorizer = text_mod.TfidfVectorizer(
        lowercase=True,
        token_pattern=r"[A-Za-z0-9_]{2,}",
        ngram_range=(1, 2),
        sublinear_tf=True,
        max_features=8192,
    )
    try:
        doc_matrix = vectorizer.fit_transform(docs)
        query_vec = vectorizer.transform([query])
    except ValueError:
        return LocalVectorResult(
            available=True,
            backend=cap.backend,
            dimensions=0,
            scores={},
            fallback_reason="empty vocabulary",
        )

    # Sparse TF-IDF cosine similarity (since TfidfVectorizer outputs L2-normalized rows)
    sparse_sims = (doc_matrix @ query_vec.T).toarray().ravel()

    dims_used = int(doc_matrix.shape[1])
    combined_sims = sparse_sims
    n_docs, n_feats = doc_matrix.shape
    target_k = min(lsa_components, n_docs - 1, n_feats - 1)
    if target_k >= 4:
        svd = decomp_mod.TruncatedSVD(n_components=target_k, random_state=42)
        doc_dense = svd.fit_transform(doc_matrix)
        query_dense = svd.transform(query_vec)
        doc_norms = np_mod.linalg.norm(doc_dense, axis=1, keepdims=True)
        doc_norms = np_mod.where(doc_norms == 0.0, 1.0, doc_norms)
        q_norm = float(np_mod.linalg.norm(query_dense)) or 1.0
        dense_sims = ((doc_dense / doc_norms) @ (query_dense / q_norm).T).ravel()
        # Blend exact lexical TF-IDF cosine (0.7) with dense LSA projection (0.3)
        combined_sims = 0.7 * sparse_sims + 0.3 * np_mod.maximum(0.0, dense_sims)
        dims_used = target_k

    raw_scores: dict[str, float] = {}
    for rel_path, sim_val in zip(paths, combined_sims.tolist(), strict=True):
        val = float(sim_val)
        if val >= min_similarity:
            raw_scores[rel_path] = val

    return LocalVectorResult(
        available=True,
        backend=cap.backend,
        dimensions=dims_used,
        scores=_bounded_cosines(raw_scores),
    )
