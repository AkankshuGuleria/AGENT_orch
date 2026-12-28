"""Pluggable token counting supporting offline real tokenizers and clearly labeled estimates."""

from __future__ import annotations

import importlib
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Protocol, cast


class TokenCounter(Protocol):
    """Protocol for pluggable token counters."""

    tokenizer_id: str
    is_exact: bool

    def count(self, text: str) -> int:
        """Count tokens in `text`."""
        ...


class CharsDiv4Estimator:
    """Deterministic fallback estimator (~4 chars/token). Never labeled exact."""

    tokenizer_id = "chars_div_4"
    is_exact = False

    def count(self, text: str) -> int:
        if not text:
            return 0
        return max(1, math.ceil(len(text) / 4))


class _Encoded(Protocol):
    @property
    def ids(self) -> list[int]: ...


class _Tokenizer(Protocol):
    def encode(self, text: str) -> _Encoded: ...


@lru_cache(maxsize=2)
def _load_tokenizer(path: Path, fingerprint: bytes) -> _Tokenizer:
    """Reuse the parsed vocabulary only when the exact tokenizer bytes match."""
    tok_mod = importlib.import_module("tokenizers")
    backend = tok_mod.Tokenizer.from_str(fingerprint.decode("utf-8"))
    backend.no_truncation()
    backend.no_padding()
    return cast(_Tokenizer, backend)


class HuggingFaceLocalTokenizer:
    """Offline HuggingFace `tokenizers` BPE counter backed by a local `tokenizer.json`."""

    def __init__(self, tokenizer_path: Path, model_label: str | None = None) -> None:
        self._tokenizer = _load_tokenizer(tokenizer_path, tokenizer_path.read_bytes())
        label = model_label or tokenizer_path.parent.name or tokenizer_path.stem
        self.tokenizer_id = f"hf-local:{label}"
        self.is_exact = True

    def count(self, text: str) -> int:
        if not text:
            return 0
        encoded = self._tokenizer.encode(text)
        return len(encoded.ids)


def _discover_local_hf_tokenizer(wanted: str | None = None) -> tuple[Path, str] | None:
    env_path = os.environ.get("AGENT_ORCH_TOKENIZER_PATH")
    if env_path:
        p = Path(env_path).expanduser().resolve()
        if p.is_file() and (not wanted or wanted.casefold() == p.stem.casefold()):
            return p, p.stem

    hf_hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hf_hub.is_dir():
        return None
    for cand in sorted(hf_hub.rglob("tokenizer.json")):
        if cand.is_file():
            # e.g. models--Systran--faster-whisper-tiny.en/snapshots/.../tokenizer.json
            model_dir = next(
                (part for part in cand.parts if part.startswith("models--")),
                cand.parent.name,
            )
            label = model_dir.replace("models--", "").replace("--", "/")
            if not wanted or label.casefold() == wanted.casefold():
                return cand, label
    return None


def resolve_token_counter(spec: str = "auto") -> TokenCounter:
    """Resolve a requested token counter strictly offline without network downloads."""
    clean = (spec or "auto").strip()
    low = clean.lower()

    if low in {"chars_div_4", "estimate", "approx"}:
        return CharsDiv4Estimator()

    if low in {"auto", "hf-local"} or low.startswith("hf-local:"):
        try:
            importlib.import_module("tokenizers")
        except ImportError as exc:
            if low != "auto":
                raise RuntimeError("`tokenizers` package is not installed") from exc
            return CharsDiv4Estimator()

        wanted_label = clean.split(":", 1)[1].strip() if ":" in clean else None
        found = _discover_local_hf_tokenizer(wanted_label)
        if found is not None:
            path, label = found
            if wanted_label is None or label.lower() == wanted_label.lower():
                return HuggingFaceLocalTokenizer(path, model_label=label)
        if low != "auto":
            raise FileNotFoundError(
                f"No offline HuggingFace tokenizer found for '{clean}' in "
                "AGENT_ORCH_TOKENIZER_PATH or ~/.cache/huggingface/hub"
            )
        return CharsDiv4Estimator()

    explicit = Path(clean).expanduser()
    if explicit.is_file():
        return HuggingFaceLocalTokenizer(explicit)
    if clean.lower().endswith(".json") or "/" in clean or "\\" in clean:
        raise FileNotFoundError(f"Offline tokenizer file not found: {clean}")

    raise ValueError(
        f"Unknown or unavailable offline tokenizer '{spec}'. "
        "Use 'auto', 'chars_div_4', 'hf-local', or a path to a local tokenizer.json."
    )
