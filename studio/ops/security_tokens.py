"""Local-only Technician PIN security (never committed to GitHub) and unified internal Token coordinator."""

from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from studio.core.config import load_config

_PIN_FILE_REL = "configs/admin_pin.local.json"
_TOKEN_FILE_REL = "configs/local_tokens.json"
_DEFAULT_PIN = "1234"


def _hash_pin(pin: str, salt: str) -> str:
    return hashlib.sha256(f"{salt}:{pin}".encode("utf-8")).hexdigest()


def _pin_path(repo_root: Path | None = None) -> Path:
    return load_config(repo_root=repo_root).repo_root / _PIN_FILE_REL


def _token_path(repo_root: Path | None = None) -> Path:
    return load_config(repo_root=repo_root).repo_root / _TOKEN_FILE_REL


def verify_pin(pin: str, repo_root: Path | None = None) -> dict[str, Any]:
    p = _pin_path(repo_root)
    cleaned = str(pin or "").strip()
    if not p.is_file():
        return {"ok": cleaned == _DEFAULT_PIN, "using_default": True}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        salt = str(data.get("salt", ""))
        expected = str(data.get("pin_sha256", ""))
        return {"ok": _hash_pin(cleaned, salt) == expected, "using_default": False}
    except Exception:
        return {"ok": False, "using_default": False}


def change_and_save_pin(current_pin: str, new_pin: str, repo_root: Path | None = None) -> dict[str, Any]:
    """Verify current PIN, update to new_pin, and save hashed PIN to local-only gitignored file."""
    chk = verify_pin(current_pin, repo_root=repo_root)
    if not chk["ok"]:
        return {"ok": False, "error": "Mã PIN hiện tại không đúng."}
    new_clean = str(new_pin or "").strip()
    if len(new_clean) < 4:
        return {"ok": False, "error": "Mã PIN mới phải có ít nhất 4 ký tự."}
    salt = secrets.token_hex(16)
    p = _pin_path(repo_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "1.0",
        "salt": salt,
        "pin_sha256": _hash_pin(new_clean, salt),
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "Local-only PIN file (ignored by .gitignore, never pushed to GitHub).",
    }
    p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "saved_path": str(p)}


def get_token_wallet(repo_root: Path | None = None) -> dict[str, Any]:
    """Load unified internal token wallet (1 Token = 1 standardized studio unit)."""
    p = _token_path(repo_root)
    if p.is_file():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {"ok": True, **data}
        except Exception:
            pass
    default_wallet = {
        "unit": "LMS-TOKEN",
        "balance": 1000,
        "total_issued": 1000,
        "last_code": "LMS-INIT-0000-1000",
        "history": [],
    }
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(default_wallet, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, **default_wallet}


def mint_and_topup_tokens(amount: int = 1000, repo_root: Path | None = None) -> dict[str, Any]:
    """One-click mint a unified internal token voucher code and credit the local wallet."""
    amt = max(1, min(int(amount), 1_000_000))
    wallet = get_token_wallet(repo_root=repo_root)
    code = f"LMS-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}-{secrets.token_hex(2).upper()}"
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    new_balance = int(wallet.get("balance", 0)) + amt
    total_issued = int(wallet.get("total_issued", 0)) + amt
    history = list(wallet.get("history", []))[-19:]
    history.append({"code": code, "amount": amt, "unit": "LMS-TOKEN", "issued_at_utc": now_utc})

    updated = {
        "unit": "LMS-TOKEN",
        "balance": new_balance,
        "total_issued": total_issued,
        "last_code": code,
        "history": history,
    }
    p = _token_path(repo_root)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return {"ok": True, "minted_code": code, "added_amount": amt, **updated}
