"""Cross-environment path resolution and atomic Google Drive synchronization.

Supports three execution environments seamlessly:
1. Local Windows Desktop (with Google Drive mounted at G:\\我的云端硬盘\\WaferDefectDetection_Drive)
2. Google Colab Runtime (Drive at /content/drive/MyDrive/WaferDefectDetection_Drive + fast SSD cache at /content/wafer_cache)
3. Explicit override via environment variables:
   - WAFER_DRIVE_DIR: path to persistent storage root (data, synthetic, results)
   - WAFER_CACHE_DIR: optional fast SSD cache directory on Colab
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_CANDIDATE_DRIVES = (
    Path("/content/drive/MyDrive/WaferDefectDetection_Drive"),
    Path("G:/我的云端硬盘/WaferDefectDetection_Drive"),
    Path("G:/My Drive/WaferDefectDetection_Drive"),
)


def _safe_exists(path: Path) -> bool:
    """Return True if path exists and is accessible, False if missing or raising OSError."""
    try:
        return path.exists()
    except OSError:
        return False


def _probe_dir_accessible(path: Path) -> bool:
    """Verify a directory exists and can be listed/accessed without OS permission errors."""
    try:
        if not path.exists() or not path.is_dir():
            return False
        next(path.iterdir(), None)
        return True
    except OSError:
        return False


def is_colab() -> bool:
    return _safe_exists(Path("/content")) and (
        "COLAB_GPU" in os.environ
        or "COLAB_RELEASE_TAG" in os.environ
        or _safe_exists(Path("/content/drive"))
    )


def get_drive_root(create: bool = False) -> Path:
    """Return persistent storage root (explicit WAFER_DRIVE_DIR > accessible default Drive > repo root).

    Explicitly configured `WAFER_DRIVE_DIR` failures raise an informative error with path and cause.
    Inaccessible default Drive candidates (e.g., sandboxed G: drive raising PermissionError) fall back cleanly.
    """
    env_dir = os.environ.get("WAFER_DRIVE_DIR")
    if env_dir:
        p = Path(env_dir)
        try:
            if create:
                p.mkdir(parents=True, exist_ok=True)
            if p.exists():
                next(p.iterdir(), None)
        except OSError as exc:
            raise PermissionError(
                f"Explicitly configured WAFER_DRIVE_DIR '{p}' is not accessible: {exc}"
            ) from exc
        return p

    for candidate in DEFAULT_CANDIDATE_DRIVES:
        try:
            cand_exists = candidate.exists()
            parent_exists = False if cand_exists else candidate.parent.exists()
            if cand_exists or parent_exists:
                if create and not cand_exists:
                    candidate.mkdir(parents=True, exist_ok=True)
                    cand_exists = candidate.exists()
                if cand_exists:
                    next(candidate.iterdir(), None)
                    return candidate
        except OSError:
            continue

    return REPO_ROOT


def get_cache_root() -> Path | None:
    """Return Colab local SSD cache directory if configured or running on Colab."""
    env_cache = os.environ.get("WAFER_CACHE_DIR")
    if env_cache:
        p = Path(env_cache)
        try:
            p.mkdir(parents=True, exist_ok=True)
            next(p.iterdir(), None)
        except OSError as exc:
            raise PermissionError(
                f"Explicitly configured WAFER_CACHE_DIR '{p}' is not accessible: {exc}"
            ) from exc
        return p
    if is_colab():
        p = Path("/content/wafer_cache")
        try:
            p.mkdir(parents=True, exist_ok=True)
            return p
        except OSError:
            return None
    return None


def resolve_data_path(rel_path: str | Path) -> Path:
    """Resolve a data/synthetic/results path, preferring SSD cache > Drive > repo."""
    rel = Path(rel_path)
    if rel.is_absolute():
        try:
            rel.exists()
        except OSError as exc:
            raise PermissionError(
                f"Explicitly specified path '{rel}' is not accessible: {exc}"
            ) from exc
        return rel

    explicit_cache = bool(os.environ.get("WAFER_CACHE_DIR"))
    cache_root = get_cache_root()
    if cache_root is not None:
        cached = cache_root / rel
        try:
            if cached.exists():
                return cached
        except OSError as exc:
            if explicit_cache:
                raise PermissionError(
                    f"Cannot access '{cached}' under explicit WAFER_CACHE_DIR '{cache_root}': {exc}"
                ) from exc

    explicit_drive = bool(os.environ.get("WAFER_DRIVE_DIR"))
    drive_root = get_drive_root(create=False)
    drive_candidate = drive_root / rel
    drive_accessible = True
    try:
        if drive_candidate.exists():
            return drive_candidate
    except OSError as exc:
        if explicit_drive:
            raise PermissionError(
                f"Cannot access '{drive_candidate}' under explicit WAFER_DRIVE_DIR '{drive_root}': {exc}"
            ) from exc
        drive_accessible = False

    repo_candidate = REPO_ROOT / rel
    if repo_candidate.exists():
        return repo_candidate

    # Default target location for new large artifacts goes to accessible Drive if available, else repo
    return drive_candidate if drive_accessible else repo_candidate


def resolve_registry_path(explicit_path: str | Path | None = None) -> Path:
    """Resolve `results/frozen_registry.json` cleanly across explicit path, Drive, and repo."""
    if explicit_path is not None:
        p = Path(explicit_path)
        if not p.is_absolute():
            p = REPO_ROOT / p
        try:
            p.exists()
        except OSError as exc:
            raise PermissionError(
                f"Explicitly specified registry path '{p}' is not accessible: {exc}"
            ) from exc
        return p

    env_dir = os.environ.get("WAFER_DRIVE_DIR")
    if env_dir:
        env_reg = get_drive_root(create=False) / "results" / "frozen_registry.json"
        try:
            if env_reg.exists():
                return env_reg
        except OSError as exc:
            raise PermissionError(
                f"Cannot access '{env_reg}' under explicit WAFER_DRIVE_DIR: {exc}"
            ) from exc

    drive_reg = resolve_data_path("results/frozen_registry.json")
    repo_reg = REPO_ROOT / "results" / "frozen_registry.json"
    if _safe_exists(drive_reg) and drive_reg.resolve() != repo_reg.resolve():
        try:
            doc = json.loads(drive_reg.read_text(encoding="utf-8"))
            status = str(doc.get("status", "")).strip().lower()
            if doc.get("models") or status in ("locked_for_test", "locked", "frozen"):
                return drive_reg
        except Exception:
            pass
    return repo_reg


def stage_to_colab_cache(rel_paths: list[str | Path]) -> dict[str, Path]:
    """Copy large dataset/synthetic files from Google Drive to /content SSD cache."""
    cache_root = get_cache_root()
    drive_root = get_drive_root(create=False)
    staged: dict[str, Path] = {}

    for rel in rel_paths:
        rel_p = Path(rel)
        drive_src = drive_root / rel_p
        src = drive_src if _safe_exists(drive_src) else (REPO_ROOT / rel_p)
        if not _safe_exists(src):
            continue
        if cache_root is None or src.resolve().is_relative_to(cache_root.resolve()):
            staged[str(rel_p)] = src
            continue
        dst = cache_root / rel_p
        dst.parent.mkdir(parents=True, exist_ok=True)
        if (
            not dst.exists()
            or dst.stat().st_size != src.stat().st_size
            or dst.stat().st_mtime < src.stat().st_mtime
        ):
            shutil.copy2(src, dst)
        staged[str(rel_p)] = dst
    return staged


def atomic_write_text(dst: Path, text: str, encoding: str = "utf-8") -> None:
    """Atomically write text content to `dst` via a temporary sibling file."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".tmp_{dst.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(text, encoding=encoding)
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_copy(src: Path, dst: Path) -> None:
    """Atomically copy `src` to `dst` via a temporary sibling file (prevents partial Drive writes)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(dst.parent), prefix=f".tmp_{dst.name}_")
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        shutil.copy2(src, tmp_path)
        if tmp_path.stat().st_size != src.stat().st_size:
            raise IOError(f"Size mismatch during atomic copy to {dst}")
        os.replace(tmp_path, dst)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
