"""Opt-in safe update manager (checks GitHub only when user explicitly consents; supports apply-on-idle)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from studio.core.config import StudioConfig, load_config

_UPDATE_STATE_REL = "configs/update_state.json"


def _state_path(repo_root: Path) -> Path:
    return repo_root / _UPDATE_STATE_REL


def _run_git(repo_root: Path, args: list[str], timeout: int = 30) -> tuple[int, str, str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def load_update_state(repo_root: Path | None = None) -> dict[str, Any]:
    cfg = load_config(repo_root=repo_root)
    p = _state_path(cfg.repo_root)
    default_state: dict[str, Any] = {
        "auto_update_on_idle": False,
        "pending_apply_on_idle": False,
        "last_checked_utc": None,
        "local_commit": None,
        "remote_commit": None,
        "update_available": False,
        "behind_count": 0,
    }
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                default_state.update(loaded)
        except Exception:
            pass
    rc, head_sha, _ = _run_git(cfg.repo_root, ["rev-parse", "--short", "HEAD"])
    if rc == 0 and head_sha:
        default_state["local_commit"] = head_sha
    return default_state


def save_update_state(state: dict[str, Any], repo_root: Path | None = None) -> dict[str, Any]:
    cfg = load_config(repo_root=repo_root)
    p = _state_path(cfg.repo_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def check_for_updates(
    repo_root: Path | None = None,
    allow_network: bool = False,
    auto_update_on_idle: bool | None = None,
) -> dict[str, Any]:
    """Check for updates. Strictly stays offline unless allow_network=True (explicit user action)."""
    cfg = load_config(repo_root=repo_root)
    state = load_update_state(repo_root=cfg.repo_root)
    if auto_update_on_idle is not None:
        state["auto_update_on_idle"] = bool(auto_update_on_idle)

    if not allow_network:
        save_update_state(state, repo_root=cfg.repo_root)
        return {
            "ok": True,
            "offline": True,
            "message": "Chế độ ngoại tuyến: không tự ý kết nối mạng. Bấm 'Kiểm tra cập nhật (Cần mạng)' để kiểm tra.",
            **state,
        }

    rc, _, err = _run_git(cfg.repo_root, ["fetch", "origin", "main"], timeout=30)
    if rc != 0:
        return {
            "ok": False,
            "offline": False,
            "error": f"Không thể kết nối GitHub để kiểm tra cập nhật: {err}",
            **state,
        }

    _, local_sha, _ = _run_git(cfg.repo_root, ["rev-parse", "--short", "HEAD"])
    _, remote_sha, _ = _run_git(cfg.repo_root, ["rev-parse", "--short", "origin/main"])
    _, behind_str, _ = _run_git(cfg.repo_root, ["rev-list", "--count", "HEAD..origin/main"])
    behind = int(behind_str) if behind_str.isdigit() else 0

    state.update(
        {
            "last_checked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "local_commit": local_sha,
            "remote_commit": remote_sha,
            "behind_count": behind,
            "update_available": behind > 0,
            "pending_apply_on_idle": bool(behind > 0 and state.get("auto_update_on_idle")),
        }
    )
    save_update_state(state, repo_root=cfg.repo_root)
    return {"ok": True, "offline": False, **state}


def apply_update_safely(repo_root: Path | None = None, user_approved: bool = False) -> dict[str, Any]:
    """Apply fast-forward update from origin/main only with explicit user approval."""
    cfg = load_config(repo_root=repo_root)
    if not user_approved:
        return {
            "ok": False,
            "error": "Cần có sự cho phép của người dùng trước khi áp dụng bản cập nhật.",
        }
    rc, out, err = _run_git(cfg.repo_root, ["pull", "--ff-only", "origin", "main"], timeout=60)
    if rc != 0:
        return {"ok": False, "error": f"Không thể cập nhật tự động (giữ nguyên bản hiện tại an toàn): {err}"}
    state = load_update_state(repo_root=cfg.repo_root)
    state["update_available"] = False
    state["behind_count"] = 0
    state["pending_apply_on_idle"] = False
    save_update_state(state, repo_root=cfg.repo_root)
    return {"ok": True, "output": out, **state}
