"""Explicit offline-cache setup & digest verification for local llama.cpp + Qwen2.5-Coder.

This script is intentionally isolated from normal CLI execution and pytest tests.
It downloads official, pinned artifacts into a project-specific ignored directory
(default: `<repo>/.local_llm`) and verifies SHA-256 identities before saving
`manifest.json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx

DEFAULT_CACHE_DIR = Path(__file__).resolve().parent.parent / ".local_llm"

QWEN_GGUF_REPO = "Qwen/Qwen2.5-Coder-1.5B-Instruct-GGUF"
QWEN_GGUF_FILENAME = "qwen2.5-coder-1.5b-instruct-q4_k_m.gguf"
QWEN_GGUF_SHA256 = "cc324af070c2ecbfd324a30884d2f951a7ff756aba85cb811a6ec436933bb046"

QWEN_TOKENIZER_REPO = "Qwen/Qwen2.5-Coder-1.5B-Instruct"
QWEN_TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")

LLAMA_RELEASES_LIST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=25"
LLAMA_TAG_API_TMPL = "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{tag}"


def sha256_file(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of `path`."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def _download_stream(url: str, dest: Path, expected_sha256: str | None = None) -> tuple[int, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    h = hashlib.sha256()
    total = 0
    next_log_mb = 64
    timeout = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
    print(
        f"[setup_local_llm] Downloading {dest.name} from {url} ...",
        file=sys.stderr,
        flush=True,
    )
    with httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with tmp_path.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                fh.write(chunk)
                h.update(chunk)
                total += len(chunk)
                mb = total // (1024 * 1024)
                if mb >= next_log_mb:
                    print(
                        f"[setup_local_llm]   {dest.name}: {mb} MiB ...",
                        file=sys.stderr,
                        flush=True,
                    )
                    next_log_mb += 64
    digest = h.hexdigest().lower()
    if expected_sha256 and digest != expected_sha256.lower():
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {url}: expected {expected_sha256.lower()}, got {digest}"
        )
    tmp_path.replace(dest)
    return total, digest


def _fetch_hf_tree_sha256(repo_id: str, filename: str) -> dict[str, Any]:
    """Query Hugging Face paths-info API for official file commit/LFS identity."""
    api_url = f"https://huggingface.co/api/models/{repo_id}/paths-info/main"
    resp = httpx.post(api_url, json={"paths": [filename]}, timeout=30.0)
    resp.raise_for_status()
    items = resp.json()
    if not isinstance(items, list) or not items:
        raise RuntimeError(f"HF paths-info returned no metadata for {repo_id}/{filename}")
    entry = items[0]
    if not isinstance(entry, dict):
        raise RuntimeError(f"Malformed HF metadata for {repo_id}/{filename}")
    return entry


def _select_llama_release_asset(
    release_tag: str | None, backend: str
) -> tuple[str, str, str, str | None]:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "agent-orch-m2b0-setup"}
    url = LLAMA_TAG_API_TMPL.format(tag=release_tag) if release_tag else LLAMA_RELEASES_LIST_API
    resp = httpx.get(url, headers=headers, follow_redirects=True, timeout=30.0)
    resp.raise_for_status()
    raw = resp.json()
    releases: list[dict[str, Any]] = [raw] if release_tag else list(raw)
    preferred_suffixes = (
        ("bin-win-vulkan-x64.zip", "bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip")
        if backend in {"auto", "vulkan"}
        else ("bin-win-cpu-x64.zip", "bin-win-avx2-x64.zip")
    )
    for rel in releases:
        tag = str(rel.get("tag_name") or "")
        assets = rel.get("assets", [])
        for suffix in preferred_suffixes:
            for asset in assets:
                name = str(asset.get("name", ""))
                if name.endswith(suffix):
                    dl_url = str(asset["browser_download_url"])
                    raw_digest = asset.get("digest")
                    sha: str | None = None
                    if isinstance(raw_digest, str) and raw_digest.startswith("sha256:"):
                        sha = raw_digest.split(":", 1)[1].lower()
                    return tag, name, dl_url, sha
    raise RuntimeError(
        f"No matching Windows x64 llama.cpp release asset found across recent releases "
        f"(tag={release_tag or 'auto'}, backend={backend})."
    )


def verify_manifest(cache_dir: Path) -> dict[str, Any]:
    """Verify an already-installed offline cache strictly via SHA-256 checks."""
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing local LLM manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError(f"Malformed manifest JSON object: {manifest_path}")

    gguf_path = Path(manifest["gguf_path"])
    if not gguf_path.is_file():
        raise FileNotFoundError(f"Missing GGUF file: {gguf_path}")
    actual_gguf = sha256_file(gguf_path)
    if actual_gguf != QWEN_GGUF_SHA256:
        raise RuntimeError(f"GGUF SHA-256 mismatch: expected {QWEN_GGUF_SHA256}, got {actual_gguf}")

    tok_json = Path(manifest["tokenizer_json_path"])
    tok_cfg = Path(manifest["tokenizer_config_path"])
    for label, path_obj, key in (
        ("tokenizer.json", tok_json, "tokenizer_json_sha256"),
        ("tokenizer_config.json", tok_cfg, "tokenizer_config_sha256"),
    ):
        if not path_obj.is_file():
            raise FileNotFoundError(f"Missing {label}: {path_obj}")
        actual = sha256_file(path_obj)
        expected = str(manifest[key]).lower()
        if actual != expected:
            raise RuntimeError(f"{label} SHA-256 mismatch: expected {expected}, got {actual}")

    server_exe = Path(manifest["llama_server_path"])
    if not server_exe.is_file():
        raise FileNotFoundError(f"Missing llama-server executable: {server_exe}")
    actual_srv = sha256_file(server_exe)
    expected_srv = str(manifest["llama_server_sha256"]).lower()
    if actual_srv != expected_srv:
        raise RuntimeError(
            f"llama-server.exe SHA-256 mismatch: expected {expected_srv}, got {actual_srv}"
        )

    return manifest


def setup_local_llm(
    *,
    cache_dir: Path = DEFAULT_CACHE_DIR,
    backend: str = "auto",
    llama_tag: str | None = None,
) -> dict[str, Any]:
    """Download, verify, extract, and record manifest for Qwen2.5-Coder-1.5B-Instruct Q4_K_M."""
    cache_dir = cache_dir.resolve()
    model_dir = cache_dir / "models" / "Qwen2.5-Coder-1.5B-Instruct"
    runner_dir = cache_dir / "llama_cpp"
    archive_dir = cache_dir / "archives"
    model_dir.mkdir(parents=True, exist_ok=True)
    runner_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify official HF GGUF metadata & download with exact pinned SHA-256
    gguf_meta = _fetch_hf_tree_sha256(QWEN_GGUF_REPO, QWEN_GGUF_FILENAME)
    lfs_sha = str((gguf_meta.get("lfs") or {}).get("sha256") or "").lower()
    if lfs_sha and lfs_sha != QWEN_GGUF_SHA256:
        raise RuntimeError(
            f"Upstream HF LFS SHA-256 ({lfs_sha}) differs from pinned {QWEN_GGUF_SHA256}."
        )
    gguf_dest = model_dir / QWEN_GGUF_FILENAME
    if gguf_dest.is_file() and sha256_file(gguf_dest) == QWEN_GGUF_SHA256:
        gguf_bytes = gguf_dest.stat().st_size
        gguf_sha = QWEN_GGUF_SHA256
    else:
        gguf_url = f"https://huggingface.co/{QWEN_GGUF_REPO}/resolve/main/{QWEN_GGUF_FILENAME}"
        gguf_bytes, gguf_sha = _download_stream(
            gguf_url, gguf_dest, expected_sha256=QWEN_GGUF_SHA256
        )

    # 2. Download matching Qwen tokenizer.json & tokenizer_config.json + record identities
    tok_info: dict[str, Any] = {}
    for fname in QWEN_TOKENIZER_FILES:
        meta = _fetch_hf_tree_sha256(QWEN_TOKENIZER_REPO, fname)
        lfs = (meta.get("lfs") or {}).get("sha256")
        dest = model_dir / fname
        if not dest.is_file():
            dl_url = f"https://huggingface.co/{QWEN_TOKENIZER_REPO}/resolve/main/{fname}"
            size_b, digest = _download_stream(
                dl_url, dest, expected_sha256=str(lfs).lower() if lfs else None
            )
        else:
            size_b = dest.stat().st_size
            digest = sha256_file(dest)
            if lfs and digest != str(lfs).lower():
                dl_url = f"https://huggingface.co/{QWEN_TOKENIZER_REPO}/resolve/main/{fname}"
                size_b, digest = _download_stream(dl_url, dest, expected_sha256=str(lfs).lower())
        # Validate JSON structure
        json.loads(dest.read_text(encoding="utf-8"))
        tok_info[fname] = {
            "path": str(dest),
            "bytes": size_b,
            "sha256": digest,
            "oid": meta.get("oid"),
        }

    # 3. Download official ggml-org/llama.cpp Windows binary zip & verify release asset SHA-256
    tag, asset_name, asset_url, asset_sha = _select_llama_release_asset(llama_tag, backend)
    zip_dest = archive_dir / asset_name
    if zip_dest.is_file() and (not asset_sha or sha256_file(zip_dest) == asset_sha):
        actual_zip_sha = sha256_file(zip_dest)
    else:
        _, actual_zip_sha = _download_stream(asset_url, zip_dest, expected_sha256=asset_sha)

    extract_dir = runner_dir / tag
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_dest, "r") as zf:
        zf.extractall(extract_dir)

    candidates = list(extract_dir.rglob("llama-server.exe"))
    if not candidates:
        raise RuntimeError(f"llama-server.exe not found inside extracted archive {zip_dest}")
    server_exe = candidates[0]
    ver_proc = subprocess.run(
        [str(server_exe), "--version"],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    ver_text = (ver_proc.stdout + "\n" + ver_proc.stderr).strip()
    if ver_proc.returncode != 0:
        raise RuntimeError(f"llama-server --version failed ({ver_proc.returncode}): {ver_text}")

    manifest: dict[str, Any] = {
        "model_id": "Qwen2.5-Coder-1.5B-Instruct-Q4_K_M",
        "gguf_repo": QWEN_GGUF_REPO,
        "gguf_filename": QWEN_GGUF_FILENAME,
        "gguf_path": str(gguf_dest),
        "gguf_bytes": gguf_bytes,
        "gguf_sha256": gguf_sha,
        "tokenizer_repo": QWEN_TOKENIZER_REPO,
        "tokenizer_json_path": tok_info["tokenizer.json"]["path"],
        "tokenizer_json_sha256": tok_info["tokenizer.json"]["sha256"],
        "tokenizer_json_oid": tok_info["tokenizer.json"]["oid"],
        "tokenizer_config_path": tok_info["tokenizer_config.json"]["path"],
        "tokenizer_config_sha256": tok_info["tokenizer_config.json"]["sha256"],
        "tokenizer_config_oid": tok_info["tokenizer_config.json"]["oid"],
        "llama_release_tag": tag,
        "llama_asset_name": asset_name,
        "llama_asset_url": asset_url,
        "llama_asset_sha256": actual_zip_sha,
        "llama_asset_upstream_digest_verified": bool(asset_sha),
        "llama_server_path": str(server_exe),
        "llama_server_sha256": sha256_file(server_exe),
        "llama_version_output": ver_text,
        "installed_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    manifest_path = cache_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Setup or verify local llama.cpp + Qwen model.")
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE_DIR)
    parser.add_argument("--backend", choices=("auto", "vulkan", "cpu"), default="auto")
    parser.add_argument("--llama-tag", default=None, help="Optional pinned llama.cpp release tag")
    parser.add_argument("--verify-only", action="store_true", help="Verify offline without network")
    args = parser.parse_args(argv)

    try:
        if args.verify_only:
            data = verify_manifest(args.cache_dir)
        else:
            data = setup_local_llm(
                cache_dir=args.cache_dir, backend=args.backend, llama_tag=args.llama_tag
            )
    except Exception as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, indent=2), file=sys.stderr)
        return 1

    print(json.dumps({"status": "ok", "manifest": data}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
