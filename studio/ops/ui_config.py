"""Schema-validated declarative UI configuration with atomic save and auto-rollback."""

from __future__ import annotations

import copy
import json
import math
import os
import threading
from pathlib import Path
from typing import Any

from studio.core.config import find_repo_root


class UIConfigValidationError(ValueError):
    """Raised when UI layout JSON fails parsing or schema validation."""

    def __init__(self, errors: list[str], *, rolled_back: bool = False) -> None:
        self.errors = list(errors)
        self.rolled_back = bool(rolled_back)
        super().__init__("; ".join(self.errors) if self.errors else "Invalid UI layout configuration.")


_DEFAULT_UI_JSON = """{
  "schema_version": "1.0",
  "app_title": "Xưởng Đa Phương Thức Nhẹ (~100 MB)",
  "language": "vi",
  "theme": "light",
  "compact_mode": false,
  "show_advanced_params": false,
  "default_tab": "studio",
  "defaults": {
    "image_count": 1,
    "video_preset": "vertical_9_16",
    "video_frames": 8,
    "video_fps": 12,
    "video_draft": true,
    "music_bpm": 120.0,
    "music_duration_sec": 4.0,
    "music_preset": "audio_master"
  },
  "tabs": [
    {"id": "studio", "order": 1, "visible": true, "label_key": "tab.studio"},
    {"id": "frames", "order": 2, "visible": true, "label_key": "tab.frames"},
    {"id": "sources", "order": 3, "visible": true, "label_key": "tab.sources"},
    {"id": "weights", "order": 4, "visible": true, "label_key": "tab.weights"},
    {"id": "ops", "order": 5, "visible": true, "label_key": "tab.ops"},
    {"id": "docs", "order": 6, "visible": true, "label_key": "tab.docs"}
  ]
}"""


def default_ui_layout() -> dict[str, Any]:
    """Return a deep copy of the built-in safe default UI layout."""
    return json.loads(_DEFAULT_UI_JSON)


def get_ui_paths(repo_root: Path | None = None) -> tuple[Path, Path, Path]:
    """Return (config_path, last_good_path, schema_path) under studio/ui/."""
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    ui_dir = root / "studio" / "ui"
    cfg_dir = ui_dir / "config"
    return (
        cfg_dir / "ui_layout.json",
        cfg_dir / "ui_layout.last_good.json",
        ui_dir / "ui_layout.schema.json",
    )


def load_ui_schema(repo_root: Path | None = None) -> dict[str, Any]:
    _, _, schema_path = get_ui_paths(repo_root)
    if not schema_path.is_file():
        raise FileNotFoundError(f"Missing UI layout schema: {schema_path}")
    return json.loads(schema_path.read_text(encoding="utf-8"))


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _check_type(value: Any, expected_type: str, path_label: str) -> str | None:
    if expected_type == "object":
        if not isinstance(value, dict):
            return f"{path_label} must be an object."
    elif expected_type == "array":
        if not isinstance(value, list):
            return f"{path_label} must be an array."
    elif expected_type == "string":
        if not isinstance(value, str):
            return f"{path_label} must be a string."
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            return f"{path_label} must be a boolean."
    elif expected_type == "integer":
        if isinstance(value, bool) or not isinstance(value, int):
            return f"{path_label} must be an integer."
    elif expected_type == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            return f"{path_label} must be a finite number."
    return None


def _validate_node(value: Any, schema_node: dict[str, Any], path_label: str, errors: list[str]) -> None:
    expected_type = schema_node.get("type")
    if isinstance(expected_type, str):
        err = _check_type(value, expected_type, path_label)
        if err is not None:
            errors.append(err)
            return

    if "const" in schema_node and value != schema_node["const"]:
        errors.append(f"{path_label} must equal {schema_node['const']!r}.")

    if "enum" in schema_node and value not in schema_node["enum"]:
        errors.append(f"{path_label} must be one of {schema_node['enum']!r}.")

    if isinstance(value, str):
        min_len = schema_node.get("minLength")
        max_len = schema_node.get("maxLength")
        if isinstance(min_len, int) and len(value.strip()) < min_len:
            errors.append(f"{path_label} must have length >= {min_len}.")
        if isinstance(max_len, int) and len(value) > max_len:
            errors.append(f"{path_label} must have length <= {max_len}.")

    if not isinstance(value, bool) and isinstance(value, (int, float)):
        min_v = schema_node.get("minimum")
        max_v = schema_node.get("maximum")
        if isinstance(min_v, (int, float)) and float(value) < float(min_v):
            errors.append(f"{path_label} must be >= {min_v}.")
        if isinstance(max_v, (int, float)) and float(value) > float(max_v):
            errors.append(f"{path_label} must be <= {max_v}.")

    if isinstance(value, dict):
        props = schema_node.get("properties", {})
        for req_key in schema_node.get("required", []):
            if req_key not in value:
                errors.append(f"{path_label} missing required property '{req_key}'.")
        if schema_node.get("additionalProperties") is False:
            extras = sorted(k for k in value.keys() if k not in props)
            if extras:
                errors.append(f"{path_label} contains disallowed properties: {extras}.")
        for k, sub_schema in props.items():
            if k in value and isinstance(sub_schema, dict):
                _validate_node(value[k], sub_schema, f"{path_label}.{k}", errors)

    if isinstance(value, list):
        min_items = schema_node.get("minItems")
        if isinstance(min_items, int) and len(value) < min_items:
            errors.append(f"{path_label} must contain at least {min_items} items.")
        item_schema = schema_node.get("items")
        if isinstance(item_schema, dict):
            for idx, elem in enumerate(value):
                _validate_node(elem, item_schema, f"{path_label}[{idx}]", errors)


def validate_ui_layout(
    raw: Any,
    schema: dict[str, Any] | None = None,
    *,
    repo_root: Path | None = None,
) -> list[str]:
    """Validate a UI layout payload against ui_layout.schema.json and semantic tab rules."""
    active_schema = schema if schema is not None else load_ui_schema(repo_root)
    errors: list[str] = []
    _validate_node(raw, active_schema, "$", errors)
    if errors or not isinstance(raw, dict):
        return errors

    tabs = raw.get("tabs", [])
    seen_ids: set[str] = set()
    visible_ids: set[str] = set()
    for idx, tab in enumerate(tabs):
        tid = str(tab.get("id", ""))
        if tid in seen_ids:
            errors.append(f"$.tabs[{idx}].id duplicate tab id '{tid}'.")
        seen_ids.add(tid)
        if tab.get("visible") is True:
            visible_ids.add(tid)

    if not visible_ids:
        errors.append("$.tabs must have at least one visible tab.")
    default_tab = str(raw.get("default_tab", ""))
    if default_tab not in visible_ids:
        errors.append(f"$.default_tab '{default_tab}' must reference a visible tab.")
    return errors


def _restore_last_good_or_default(
    config_path: Path,
    last_good_path: Path,
    schema: dict[str, Any],
) -> dict[str, Any]:
    """Ensure config_path on disk holds a valid layout from last_good or default."""
    candidate: dict[str, Any] | None = None
    if last_good_path.is_file():
        try:
            loaded = json.loads(last_good_path.read_text(encoding="utf-8"))
            if not validate_ui_layout(loaded, schema):
                candidate = loaded
        except (OSError, json.JSONDecodeError):
            candidate = None

    if candidate is None:
        candidate = default_ui_layout()
        _atomic_write_json(last_good_path, candidate)

    _atomic_write_json(config_path, candidate)
    return candidate


def load_ui_config(repo_root: Path | None = None, *, auto_recover: bool = True) -> dict[str, Any]:
    """Load ui_layout.json, automatically rolling back to last-known-good if corrupt."""
    config_path, last_good_path, schema_path = get_ui_paths(repo_root)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    if config_path.is_file():
        try:
            raw = json.loads(config_path.read_text(encoding="utf-8"))
            errs = validate_ui_layout(raw, schema)
            if not errs:
                if not last_good_path.is_file():
                    _atomic_write_json(last_good_path, raw)
                return raw
            if not auto_recover:
                raise UIConfigValidationError(errs, rolled_back=False)
        except (OSError, json.JSONDecodeError) as exc:
            if not auto_recover:
                raise UIConfigValidationError([f"Corrupt ui_layout.json: {exc}"], rolled_back=False) from exc
    elif not auto_recover:
        raise UIConfigValidationError([f"Missing UI config: {config_path}"], rolled_back=False)

    return _restore_last_good_or_default(config_path, last_good_path, schema)


def save_ui_config(raw_payload: Any, repo_root: Path | None = None) -> dict[str, Any]:
    """Validate incoming UI config; commit atomically to last_good + ui_layout, or rollback on error."""
    config_path, last_good_path, schema_path = get_ui_paths(repo_root)
    schema = json.loads(schema_path.read_text(encoding="utf-8"))

    # Snapshot any existing valid config as last_good before checking candidate
    if config_path.is_file():
        try:
            existing = json.loads(config_path.read_text(encoding="utf-8"))
            if not validate_ui_layout(existing, schema):
                _atomic_write_json(last_good_path, existing)
        except (OSError, json.JSONDecodeError):
            pass

    if isinstance(raw_payload, (bytes, bytearray)):
        try:
            raw_payload = raw_payload.decode("utf-8")
        except UnicodeDecodeError as exc:
            _restore_last_good_or_default(config_path, last_good_path, schema)
            raise UIConfigValidationError([f"Invalid UTF-8 payload: {exc}"], rolled_back=True) from exc

    if isinstance(raw_payload, str):
        try:
            payload = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            _restore_last_good_or_default(config_path, last_good_path, schema)
            raise UIConfigValidationError([f"Invalid JSON syntax: {exc}"], rolled_back=True) from exc
    else:
        payload = raw_payload

    errors = validate_ui_layout(payload, schema)
    if errors:
        _restore_last_good_or_default(config_path, last_good_path, schema)
        raise UIConfigValidationError(errors, rolled_back=True)

    _atomic_write_json(last_good_path, payload)
    _atomic_write_json(config_path, payload)
    return {
        "ok": True,
        "config": payload,
        "config_path": str(config_path),
        "last_good_path": str(last_good_path),
    }


def reset_ui_config(repo_root: Path | None = None) -> dict[str, Any]:
    """Reset ui_layout.json and ui_layout.last_good.json to built-in defaults."""
    return save_ui_config(default_ui_layout(), repo_root=repo_root)
