"""Clean-room stdlib ThreadingHTTPServer for offline local Web UI and JSON API."""

from __future__ import annotations

import email.parser
import email.policy
import json
import os
import re
import threading
import urllib.parse
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from studio.core.budget import MIB, WeightBudgetAuditor
from studio.core.config import ConfigValidationError, StudioConfig, find_repo_root, load_config
from studio.core.hardware import configure_runtime, get_memory_snapshot
from studio.core.manifest import ManifestError, load_active_manifest, load_registry
from studio.core.offline import OfflineViolationError, install_offline_guard, is_loopback_host, is_offline_mode
from studio.data.verify_sources import verify_manifest
from studio.ops.backup import BackupRestoreError, create_backup, restore_backup
from studio.ops.frames import (
    FrameEditorError,
    delete_frame,
    duplicate_frame,
    list_frames,
    render_frames,
    reorder_frames,
    replace_frame,
    validate_project_id,
)
from studio.ops.ui_config import (
    UIConfigValidationError,
    get_ui_paths,
    load_ui_config,
    load_ui_schema,
    reset_ui_config,
    save_ui_config,
)
from studio.ops.overview import build_studio_overview, export_overview_markdown
from studio.ops.security_tokens import change_and_save_pin, get_token_wallet, mint_and_topup_tokens, verify_pin
from studio.ops.updater import apply_update_safely, check_for_updates, load_update_state
from studio.ops.versions import VersionSwitchError, activate_version, list_versions
from studio.pipeline.exporter import ExportError, load_presets, resolve_ffmpeg
from studio.pipeline.image import ImagePipelineError, run_image_pipeline
from studio.pipeline.quick_edit import compose_character_and_scenery, run_quick_image_edit
from studio.pipeline.music import MusicPipelineError, run_music_pipeline
from studio.pipeline.video import VideoPipelineError, run_video_pipeline
from studio.train.train_from_scratch import run_scratch_training

_MAX_JSON_BYTES = 16 * 1024 * 1024
_MAX_UPLOAD_BYTES = 64 * 1024 * 1024

_MIME_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
    ".txt": "text/plain; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".m4a": "audio/mp4",
    ".aac": "audio/aac",
}

_SAFE_UPLOAD_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")


class PathSecurityError(PermissionError):
    """Raised when a requested path attempts traversal or escapes its allowed root."""


class PayloadTooLargeError(ValueError):
    """Raised when request body exceeds configured byte limits."""


class BadRequestError(ValueError):
    """Raised when HTTP request syntax or JSON payload is malformed."""


class StudioAppContext:
    """Process-local server state anchored to repo_root with serialized heavy operations."""

    def __init__(self, repo_root: Path, cfg: StudioConfig) -> None:
        self.repo_root = repo_root.resolve()
        self.cfg = cfg
        self.ui_dir = (self.repo_root / "studio" / "ui").resolve()
        self.docs_dir = (self.repo_root / "docs_vi").resolve()
        self.op_lock = threading.RLock()

    def reload_cfg(self) -> StudioConfig:
        with self.op_lock:
            self.cfg = load_config(repo_root=self.repo_root)
            return self.cfg

    @property
    def allowed_media_roots(self) -> tuple[Path, ...]:
        return (
            (self.repo_root / "workspace").resolve(),
            (self.repo_root / "data" / "verified_raw").resolve(),
            self.docs_dir,
        )


class StudioHTTPServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying StudioAppContext."""

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        RequestHandlerClass: type[BaseHTTPRequestHandler],
        app_ctx: StudioAppContext,
    ) -> None:
        self.app_ctx = app_ctx
        super().__init__(server_address, RequestHandlerClass)


def _safe_resolve_under(base_dir: Path, raw_rel_path: str) -> Path:
    """Decode URL-style relative path and guarantee it remains strictly under base_dir."""
    decoded = urllib.parse.unquote(str(raw_rel_path or "")).strip()
    if not decoded or "\x00" in decoded:
        raise PathSecurityError("Empty or null-byte path rejected.")
    if "\\" in decoded or decoded.startswith("/") or "://" in decoded:
        raise PathSecurityError(f"Unsafe path format rejected: {raw_rel_path!r}")
    drive, _ = os.path.splitdrive(decoded)
    if drive:
        raise PathSecurityError(f"Drive prefix disallowed: {raw_rel_path!r}")

    parts = [p for p in decoded.split("/") if p != ""]
    if not parts or any(p in (".", "..") for p in parts):
        raise PathSecurityError(f"Path traversal component rejected: {raw_rel_path!r}")

    base_resolved = base_dir.resolve()
    candidate = base_resolved
    for part in parts:
        candidate = candidate / part
        if candidate.is_symlink():
            raise PathSecurityError(f"Symlink component disallowed: {raw_rel_path!r}")

    resolved = candidate.resolve()
    try:
        resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise PathSecurityError(f"Resolved path escapes allowed directory: {raw_rel_path!r}") from exc
    return resolved


def _resolve_repo_path_arg(ctx: StudioAppContext, raw_path: str) -> Path:
    """Resolve a repo-relative path or an absolute path strictly inside ctx.repo_root."""
    text = str(raw_path or "").strip()
    if not text or "\x00" in text:
        raise PathSecurityError("Empty or invalid path argument.")
    p = Path(text)
    if p.is_absolute():
        import tempfile
        resolved = p.resolve()
        tmp_root = Path(tempfile.gettempdir()).resolve()
        in_repo = resolved == ctx.repo_root or ctx.repo_root in resolved.parents
        in_tmp = resolved == tmp_root or tmp_root in resolved.parents
        if not (in_repo or in_tmp):
            raise PathSecurityError(f"Absolute path escapes repository root: {raw_path!r}")
        return resolved
    normalized = text.replace("\\", "/")
    return _safe_resolve_under(ctx.repo_root, normalized)


def _resolve_allowed_media_path(ctx: StudioAppContext, raw_rel_path: str) -> Path:
    """Resolve a relative path strictly inside workspace/, data/verified_raw/, or docs_vi/."""
    resolved = _safe_resolve_under(ctx.repo_root, raw_rel_path)
    for root_dir in ctx.allowed_media_roots:
        try:
            resolved.relative_to(root_dir)
            return resolved
        except ValueError:
            continue
    raise PathSecurityError(
        f"File access restricted to workspace/, data/verified_raw/, and docs_vi/: {raw_rel_path!r}"
    )


def _to_preview_url(ctx: StudioAppContext, path_value: str | Path | None) -> str | None:
    if not path_value:
        return None
    try:
        resolved = Path(path_value).resolve()
        for root_dir in ctx.allowed_media_roots:
            try:
                resolved.relative_to(root_dir)
                rel_posix = resolved.relative_to(ctx.repo_root).as_posix()
                return f"/api/files?path={urllib.parse.quote(rel_posix)}"
            except ValueError:
                continue
    except OSError:
        return None
    return None


def _sanitize_upload_filename(raw_name: str) -> str:
    base = Path(str(raw_name or "upload.bin")).name
    cleaned = _SAFE_UPLOAD_NAME_RE.sub("_", base).strip("._")
    return cleaned or "upload.bin"


def _parse_bool(val: Any, default: bool = False) -> bool:
    if val is None:
        return default
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    text = str(val).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", ""):
        return False
    raise BadRequestError(f"Invalid boolean value: {val!r}")


def _parse_str_list(val: Any) -> list[str]:
    match val:
        case None:
            return []
        case list() | tuple():
            return [s for s in (str(el).strip() for el in val) if s]
        case _:
            raw_text = str(val).strip()
            if not raw_text:
                return []
            if raw_text[0] == "[":
                try:
                    decoded = json.loads(raw_text)
                    if type(decoded) is list:
                        return [s for s in (str(el).strip() for el in decoded) if s]
                except json.JSONDecodeError:
                    pass
            return [seg.strip() for seg in re.split(r"[\r\n,]+", raw_text) if seg.strip()]


def _parse_multipart(content_type: str, body: bytes, uploads_dir: Path) -> tuple[dict[str, Any], list[Path]]:
    """Clean-room stdlib multipart/form-data parser using email.parser.BytesParser."""
    header_blob = f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
    msg = email.parser.BytesParser(policy=email.policy.default).parsebytes(header_blob + body)
    if not msg.is_multipart():
        raise BadRequestError("Invalid multipart/form-data payload.")

    fields: dict[str, Any] = {}
    uploaded_paths: list[Path] = []
    uploads_dir.mkdir(parents=True, exist_ok=True)
    uploads_resolved = uploads_dir.resolve()

    for part in msg.iter_parts():
        if part.get_content_disposition() != "form-data":
            continue
        field_name = part.get_param("name", header="content-disposition")
        if not field_name:
            continue
        filename = part.get_filename()
        raw_bytes = part.get_payload(decode=True) or b""
        if filename:
            if not raw_bytes:
                continue
            safe_name = _sanitize_upload_filename(filename)
            dest = (uploads_resolved / f"{uuid.uuid4().hex[:12]}_{safe_name}").resolve()
            dest.relative_to(uploads_resolved)
            dest.write_bytes(raw_bytes)
            uploaded_paths.append(dest)
            existing = fields.get(field_name)
            if isinstance(existing, list):
                existing.append(str(dest))
            elif existing is not None:
                fields[field_name] = [existing, str(dest)]
            else:
                fields[field_name] = [str(dest)]
        else:
            charset = part.get_content_charset() or "utf-8"
            text_val = raw_bytes.decode(charset, errors="replace")
            existing = fields.get(field_name)
            if isinstance(existing, list):
                existing.append(text_val)
            elif existing is not None:
                fields[field_name] = [existing, text_val]
            else:
                fields[field_name] = text_val

    return fields, uploaded_paths


def _extract_md_title(path: Path, fallback: str) -> str:
    try:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            s = line.strip()
            if s.startswith("# "):
                return s[2:].strip()
    except OSError:
        pass
    return fallback


class StudioRequestHandler(BaseHTTPRequestHandler):
    """HTTP request dispatcher for Studio SPA, static assets, docs, media, and API."""

    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    @property
    def ctx(self) -> StudioAppContext:
        assert isinstance(self.server, StudioHTTPServer)
        return self.server.app_ctx

    def _send_bytes(
        self,
        status: int,
        data: bytes,
        content_type: str,
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, encoded, "application/json; charset=utf-8")

    def _send_error_json(self, status: int, message: str, **extra: Any) -> None:
        body: dict[str, Any] = {"ok": False, "error": message}
        body.update(extra)
        self._send_json(status, body)

    def _read_raw_body(self, max_bytes: int) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b""
        try:
            length = int(raw_len)
        except ValueError as exc:
            raise BadRequestError("Invalid Content-Length header.") from exc
        if length < 0:
            raise BadRequestError("Negative Content-Length header.")
        if length > max_bytes:
            raise PayloadTooLargeError(f"Request body {length} bytes exceeds limit of {max_bytes} bytes.")
        if length == 0:
            return b""
        data = self.rfile.read(length)
        if len(data) != length:
            raise BadRequestError("Incomplete HTTP request body.")
        return data

    def _read_json_dict(self, *, allow_empty: bool = False) -> dict[str, Any]:
        raw = self._read_raw_body(_MAX_JSON_BYTES)
        if not raw.strip():
            if allow_empty:
                return {}
            raise BadRequestError("Expected non-empty JSON object body.")
        try:
            parsed = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BadRequestError(f"Invalid JSON body: {exc}") from exc
        if not isinstance(parsed, dict):
            raise BadRequestError("JSON request body must be an object.")
        return parsed

    def _read_json_or_multipart(self) -> tuple[dict[str, Any], list[Path]]:
        ctype = (self.headers.get("Content-Type") or "").strip()
        if ctype.lower().startswith("multipart/form-data"):
            raw = self._read_raw_body(_MAX_UPLOAD_BYTES)
            uploads_dir = self.ctx.cfg.resolve_path("projects_dir") / "_uploads"
            return _parse_multipart(ctype, raw, uploads_dir)
        return self._read_json_dict(allow_empty=False), []

    def _serve_file_path(self, target: Path) -> None:
        if not target.is_file():
            self._send_error_json(HTTPStatus.NOT_FOUND, f"File not found: {target.name}")
            return
        mime = _MIME_TYPES.get(target.suffix.lower(), "application/octet-stream")
        self._send_bytes(HTTPStatus.OK, target.read_bytes(), mime)

    def do_HEAD(self) -> None:  # noqa: N802
        self.do_GET()

    def do_GET(self) -> None:  # noqa: N802
        try:
            self._handle_get()
        except PathSecurityError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except (FileNotFoundError, FrameEditorError) as exc:
            status = HTTPStatus.NOT_FOUND if isinstance(exc, FileNotFoundError) or "not found" in str(exc).lower() else HTTPStatus.BAD_REQUEST
            self._send_error_json(status, str(exc))
        except (BadRequestError, ValueError, ConfigValidationError, ManifestError) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except OfflineViolationError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except Exception as exc:  # pragma: no cover
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Internal server error: {exc}")

    def do_POST(self) -> None:  # noqa: N802
        try:
            self._handle_post()
        except PayloadTooLargeError as exc:
            self._send_error_json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, str(exc))
        except PathSecurityError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except UIConfigValidationError as exc:
            self._send_error_json(
                HTTPStatus.BAD_REQUEST,
                "UI configuration validation failed",
                errors=exc.errors,
                rolled_back=exc.rolled_back,
            )
        except (
            BadRequestError,
            ConfigValidationError,
            ImagePipelineError,
            VideoPipelineError,
            MusicPipelineError,
            FrameEditorError,
            VersionSwitchError,
            BackupRestoreError,
            ExportError,
            ManifestError,
            ValueError,
        ) as exc:
            self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
        except FileNotFoundError as exc:
            self._send_error_json(HTTPStatus.NOT_FOUND, str(exc))
        except OfflineViolationError as exc:
            self._send_error_json(HTTPStatus.FORBIDDEN, str(exc))
        except Exception as exc:  # pragma: no cover
            self._send_error_json(HTTPStatus.INTERNAL_SERVER_ERROR, f"Internal server error: {exc}")

    def _handle_get(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path
        query = urllib.parse.parse_qs(parsed.query, keep_blank_values=False)

        if path == "/":
            self._serve_file_path(_safe_resolve_under(self.ctx.ui_dir, "index.html"))
            return

        if path in (
            "/app.js",
            "/styles.css",
            "/ui_layout.schema.json",
            "/locales/vi.json",
            "/config/ui_layout.json",
        ) or path.startswith("/themes/") or path.startswith("/assets/"):
            rel = path[len("/assets/") :] if path.startswith("/assets/") else path.lstrip("/")
            self._serve_file_path(_safe_resolve_under(self.ctx.ui_dir, rel))
            return

        if path in ("/api/files", "/api/media"):
            rel_vals = query.get("path")
            if not rel_vals or not rel_vals[0].strip():
                raise BadRequestError("Query parameter 'path' is required.")
            target = _resolve_allowed_media_path(self.ctx, rel_vals[0])
            self._serve_file_path(target)
            return

        if path == "/api/health":
            self._handle_health()
            return

        if path == "/api/sources":
            self._handle_get_sources()
            return

        if path == "/api/weights":
            self._handle_get_weights()
            return

        if path == "/api/projects":
            self._handle_get_projects()
            return

        if path.startswith("/api/projects/") and path.endswith("/frames"):
            raw_pid = urllib.parse.unquote(path[len("/api/projects/") : -len("/frames")])
            pid = validate_project_id(raw_pid)
            res = list_frames(pid, cfg=self.ctx.cfg)
            proj_dir = Path(res["project_dir"])
            for frame in res["timeline"]["frames"]:
                fpath = proj_dir / "frames" / str(frame["filename"])
                frame["preview_url"] = _to_preview_url(self.ctx, fpath)
            res["frames"] = res["timeline"]["frames"]
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ui/config":
            cfg_data = load_ui_config(repo_root=self.ctx.repo_root, auto_recover=True)
            schema_data = load_ui_schema(repo_root=self.ctx.repo_root)
            _, last_good_path, _ = get_ui_paths(self.ctx.repo_root)
            self._send_json(
                HTTPStatus.OK,
                {
                    **cfg_data,
                    "ok": True,
                    "config": cfg_data,
                    "schema": schema_data,
                    "last_good_available": last_good_path.is_file(),
                },
            )
            return

        if path == "/api/summary/overview":
            self._send_json(HTTPStatus.OK, build_studio_overview(cfg=self.ctx.cfg))
            return

        if path == "/api/ops/update/status":
            self._send_json(HTTPStatus.OK, {"ok": True, **load_update_state(repo_root=self.ctx.repo_root)})
            return

        if path == "/api/ops/tokens":
            self._send_json(HTTPStatus.OK, get_token_wallet(repo_root=self.ctx.repo_root))
            return

        if path in ("/api/docs", "/docs"):
            self._handle_list_docs()
            return

        if path.startswith("/api/docs/") or path.startswith("/docs/"):
            prefix = "/api/docs/" if path.startswith("/api/docs/") else "/docs/"
            doc_name = urllib.parse.unquote(path[len(prefix) :]).strip()
            raw_mode = query.get("raw", ["0"])[0] == "1"
            self._handle_get_doc(doc_name, raw_mode=raw_mode)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def _handle_post(self) -> None:
        parsed = urllib.parse.urlsplit(self.path)
        path = parsed.path

        if path == "/api/sources/verify":
            body = self._read_json_dict(allow_empty=True)
            offline = _parse_bool(body.get("offline"), default=True)
            manifest_rel = str(body.get("manifest_path") or "sources/manifest.json")
            manifest_resolved = _resolve_repo_path_arg(self.ctx, manifest_rel)
            report = verify_manifest(
                manifest_path=manifest_resolved,
                offline=offline,
                online_check=False,
                repo_root=self.ctx.repo_root,
            )
            status = HTTPStatus.OK if report.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(status, report)
            return

        if path == "/api/weights/train":
            body = self._read_json_dict(allow_empty=False)
            init_mode = str(body.get("init_mode", "scratch")).strip().lower()
            if init_mode != "scratch":
                raise BadRequestError("Only init_mode='scratch' is permitted.")
            data_dir = _resolve_repo_path_arg(self.ctx, str(body.get("data_dir") or "data/processed/v1"))
            out_version = str(body.get("out_version") or "").strip()
            if not out_version:
                raise BadRequestError("'out_version' is required.")
            epochs = int(body.get("epochs", 2))
            if epochs < 1 or epochs > 50:
                raise BadRequestError("'epochs' must be between 1 and 50.")
            seed = int(body.get("seed", 42))
            batch_size = int(body.get("batch_size", 2))
            lr = float(body.get("lr", 3e-4))
            modules = str(body.get("modules") or "all")
            parent_version = body.get("parent_version") or None
            promote = _parse_bool(body.get("promote"), default=False)

            with self.ctx.op_lock:
                summary = run_scratch_training(
                    data_dir=data_dir,
                    modules=modules,
                    seed=seed,
                    epochs=epochs,
                    out_version=out_version,
                    parent_version=str(parent_version) if parent_version else None,
                    init_mode="scratch",
                    batch_size=batch_size,
                    lr=lr,
                    promote=promote,
                    config=self.ctx.cfg,
                )
                if promote:
                    self.ctx.reload_cfg()
            self._send_json(HTTPStatus.OK, summary)
            return

        if path == "/api/weights/activate":
            body = self._read_json_dict(allow_empty=False)
            version = str(body.get("version") or "").strip()
            if not version:
                raise BadRequestError("'version' is required.")
            verify_params = _parse_bool(body.get("verify_params"), default=True)
            with self.ctx.op_lock:
                res = activate_version(version=version, cfg=self.ctx.cfg, verify_params=verify_params)
                self.ctx.reload_cfg()
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/generate/image":
            self._handle_generate_image()
            return

        if path == "/api/generate/video":
            self._handle_generate_video()
            return

        if path == "/api/generate/music":
            self._handle_generate_music()
            return

        if path.startswith("/api/projects/") and path.endswith("/frames/edit"):
            raw_pid = urllib.parse.unquote(path[len("/api/projects/") : -len("/frames/edit")])
            pid = validate_project_id(raw_pid)
            self._handle_edit_frames(pid)
            return

        if path == "/api/ui/config":
            raw_bytes = self._read_raw_body(_MAX_JSON_BYTES)
            if not raw_bytes.strip():
                # Trigger auto-rollback check and reject empty body cleanly
                save_ui_config("", repo_root=self.ctx.repo_root)
            with self.ctx.op_lock:
                try:
                    parsed = json.loads(raw_bytes.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    save_ui_config(raw_bytes, repo_root=self.ctx.repo_root)
                    raise
                if isinstance(parsed, dict) and _parse_bool(parsed.get("reset_default"), default=False):
                    res = reset_ui_config(repo_root=self.ctx.repo_root)
                else:
                    payload_to_save = parsed
                    if isinstance(parsed, dict):
                        wrapper_keys = {"ok", "config", "schema", "last_good_available"}
                        if wrapper_keys.intersection(parsed.keys()):
                            if "schema_version" in parsed:
                                payload_to_save = {k: v for k, v in parsed.items() if k not in wrapper_keys}
                            elif isinstance(parsed.get("config"), dict):
                                payload_to_save = parsed["config"]
                    res = save_ui_config(payload_to_save, repo_root=self.ctx.repo_root)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ops/backup":
            body = self._read_json_dict(allow_empty=True)
            include_binaries = _parse_bool(body.get("include_binaries"), default=False)
            out_path: Path | None = None
            raw_out_val = body.get("out_path") or body.get("out")
            if raw_out_val:
                backups_dir = self.ctx.cfg.resolve_path("backups_dir").resolve()
                cand_abs = Path(str(raw_out_val))
                if cand_abs.is_absolute():
                    resolved_cand = cand_abs.resolve()
                    try:
                        raw_out = resolved_cand.relative_to(backups_dir).as_posix()
                    except ValueError:
                        raw_out = str(raw_out_val).replace("\\", "/")
                else:
                    raw_out = str(raw_out_val).replace("\\", "/")
                    if raw_out.startswith("backups/"):
                        raw_out = raw_out[len("backups/") :]
                out_path = _safe_resolve_under(backups_dir, raw_out)
            with self.ctx.op_lock:
                res = create_backup(out_path=out_path, cfg=self.ctx.cfg, include_binaries=include_binaries)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ops/restore":
            body = self._read_json_dict(allow_empty=False)
            raw_arch = str(body.get("archive_path") or body.get("in") or body.get("archive") or "").strip()
            if not raw_arch:
                raise BadRequestError("'archive_path' is required.")
            arch_path = _resolve_repo_path_arg(self.ctx, raw_arch)
            dry_run = _parse_bool(body.get("dry_run"), default=False)
            with self.ctx.op_lock:
                res = restore_backup(archive_path=arch_path, dry_run=dry_run, cfg=self.ctx.cfg)
                if not dry_run:
                    self.ctx.reload_cfg()
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/summary/export-md":
            with self.ctx.op_lock:
                res = export_overview_markdown(repo_root=self.ctx.repo_root)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/image/quick-edit":
            body = self._read_json_dict(allow_empty=False)
            raw_src = str(body.get("source_image") or "").strip()
            if not raw_src:
                raise BadRequestError("'source_image' is required.")
            src_path = _resolve_repo_path_arg(self.ctx, raw_src)
            instruction = str(body.get("instruction") or "")
            style_preset = str(body.get("style_preset") or "cinematic_warm")
            with self.ctx.op_lock:
                res = run_quick_image_edit(
                    source_image=src_path,
                    instruction=instruction,
                    style_preset=style_preset,
                    cfg=self.ctx.cfg,
                )
            res["before_url"] = _to_preview_url(self.ctx, Path(res["source_path"]))
            res["after_url"] = _to_preview_url(self.ctx, Path(res["output_path"]))
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/image/compose":
            body = self._read_json_dict(allow_empty=False)
            raw_char = str(body.get("character_image") or "").strip()
            raw_scen = str(body.get("scenery_image") or "").strip()
            if not raw_char or not raw_scen:
                raise BadRequestError("'character_image' and 'scenery_image' are required.")
            char_path = _resolve_repo_path_arg(self.ctx, raw_char)
            scen_path = _resolve_repo_path_arg(self.ctx, raw_scen)
            depth = str(body.get("depth") or "mid")
            match_lighting = _parse_bool(body.get("match_lighting"), default=True)
            with self.ctx.op_lock:
                res = compose_character_and_scenery(
                    character_image=char_path,
                    scenery_image=scen_path,
                    depth=depth,
                    match_lighting=match_lighting,
                    cfg=self.ctx.cfg,
                )
            res["character_url"] = _to_preview_url(self.ctx, Path(res["character_path"]))
            res["scenery_url"] = _to_preview_url(self.ctx, Path(res["scenery_path"]))
            res["after_url"] = _to_preview_url(self.ctx, Path(res["output_path"]))
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ops/pin/verify":
            body = self._read_json_dict(allow_empty=False)
            res = verify_pin(str(body.get("pin") or ""), repo_root=self.ctx.repo_root)
            self._send_json(HTTPStatus.OK if res["ok"] else HTTPStatus.FORBIDDEN, res)
            return

        if path == "/api/ops/pin/change":
            body = self._read_json_dict(allow_empty=False)
            with self.ctx.op_lock:
                res = change_and_save_pin(
                    current_pin=str(body.get("current_pin") or ""),
                    new_pin=str(body.get("new_pin") or ""),
                    repo_root=self.ctx.repo_root,
                )
            self._send_json(HTTPStatus.OK if res["ok"] else HTTPStatus.BAD_REQUEST, res)
            return

        if path == "/api/ops/tokens/mint":
            body = self._read_json_dict(allow_empty=True)
            amt = int(body.get("amount", 1000))
            with self.ctx.op_lock:
                res = mint_and_topup_tokens(amount=amt, repo_root=self.ctx.repo_root)
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ops/update/check":
            body = self._read_json_dict(allow_empty=True)
            allow_net = _parse_bool(body.get("allow_network"), default=False)
            auto_idle = body.get("auto_update_on_idle")
            auto_idle_val = _parse_bool(auto_idle, default=False) if auto_idle is not None else None
            with self.ctx.op_lock:
                res = check_for_updates(
                    repo_root=self.ctx.repo_root,
                    allow_network=allow_net,
                    auto_update_on_idle=auto_idle_val,
                )
            self._send_json(HTTPStatus.OK, res)
            return

        if path == "/api/ops/update/apply":
            body = self._read_json_dict(allow_empty=True)
            approved = _parse_bool(body.get("user_approved"), default=False)
            with self.ctx.op_lock:
                res = apply_update_safely(repo_root=self.ctx.repo_root, user_approved=approved)
            status_code = HTTPStatus.OK if res.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(status_code, res)
            return

        self._send_error_json(HTTPStatus.NOT_FOUND, f"Unknown endpoint: {path}")

    def _handle_health(self) -> None:
        cfg = self.ctx.cfg
        manifest_path = cfg.resolve_path("active_manifest")
        active_ver: str | None = None
        total_weight_mb = 0.0
        total_binary_mib = 0.0
        total_params: int | None = 0
        if manifest_path.is_file():
            manifest = load_active_manifest(manifest_path)
            active_ver = manifest.active_version
            total_weight_mb = round(manifest.total_bytes / 1_000_000.0, 4)
            total_binary_mib = round(manifest.total_bytes / float(MIB), 4)
            total_params = manifest.total_params

        snap = get_memory_snapshot()
        ff_info = resolve_ffmpeg(cfg)
        presets_data: dict[str, Any] = {}
        try:
            presets_data = load_presets(cfg)
        except Exception:
            presets_data = {}

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "status": "ok",
                "offline_mode": is_offline_mode(),
                "active_version": active_ver,
                "total_weight_mb": total_weight_mb,
                "total_binary_mib": total_binary_mib,
                "total_params": total_params,
                "ffmpeg": ff_info,
                "ram_mb": snap.process_rss_mb,
                "avail_ram_mb": snap.avail_ram_mb,
                "total_ram_mb": snap.total_ram_mb,
                "presets": presets_data,
            },
        )

    def _handle_get_sources(self) -> None:
        manifest_path = self.ctx.cfg.resolve_path("sources_manifest")
        blocked_path = self.ctx.repo_root / "sources" / "blocked_patterns.json"
        schema_path = self.ctx.repo_root / "configs" / "source_manifest.schema.json"
        receipt_path = self.ctx.repo_root / "sources" / "ingest_receipt.json"

        entries: list[dict[str, Any]] = []
        if manifest_path.is_file():
            raw_m = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = raw_m.get("entries", []) if isinstance(raw_m, dict) else raw_m

        blocked: dict[str, Any] = {}
        if blocked_path.is_file():
            blocked = json.loads(blocked_path.read_text(encoding="utf-8"))

        allowed_spdx: list[str] = []
        if schema_path.is_file():
            raw_s = json.loads(schema_path.read_text(encoding="utf-8"))
            allowed_spdx = list(raw_s.get("allowed_spdx_licenses", []))

        receipt_count = 0
        if receipt_path.is_file():
            raw_r = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(raw_r, dict) and isinstance(raw_r.get("receipts"), list):
                receipt_count = len(raw_r["receipts"])
            elif isinstance(raw_r, list):
                receipt_count = len(raw_r)

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "entry_count": len(entries),
                "entries": entries,
                "allowed_spdx": allowed_spdx,
                "blocked_patterns": blocked,
                "receipt_count": receipt_count,
            },
        )

    def _handle_get_weights(self) -> None:
        cfg = self.ctx.cfg
        versions_info = list_versions(cfg)
        active_manifest_path = cfg.resolve_path("active_manifest")
        active_manifest = (
            load_active_manifest(active_manifest_path).to_dict() if active_manifest_path.is_file() else None
        )
        comp_path = cfg.resolve_path("comparison_log")
        comparisons: list[dict[str, Any]] = []
        if comp_path.is_file():
            raw_c = json.loads(comp_path.read_text(encoding="utf-8"))
            comparisons = list(raw_c.get("comparisons", []))

        active_dir = cfg.resolve_path("active_weights_dir")
        audit_report: dict[str, Any] | None = None
        if active_dir.is_dir() and any(active_dir.iterdir()):
            auditor = WeightBudgetAuditor(
                target_mb=cfg.weight_budget.target_mb,
                hard_ceiling_mb=cfg.weight_budget.hard_ceiling_mb,
                max_total_params=cfg.weight_budget.max_total_params,
                allowed_extensions=tuple(cfg.weight_budget.allowed_extensions),
                require_non_empty=False,
            )
            audit_report = auditor.audit_directory(active_dir, count_params=True).to_dict()

        reg_path = cfg.resolve_path("registry")
        registry = load_registry(reg_path) if reg_path.is_file() else {"versions": []}

        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "active_version": versions_info.get("active_version"),
                "versions": versions_info.get("versions", []),
                "registry": registry,
                "active_manifest": active_manifest,
                "comparisons": comparisons,
                "audit": audit_report,
            },
        )

    def _handle_get_projects(self) -> None:
        projects_dir = self.ctx.cfg.resolve_path("projects_dir")
        items: list[dict[str, Any]] = []
        if projects_dir.is_dir():
            for tl_path in sorted(projects_dir.glob("*/timeline.json")):
                proj_name = tl_path.parent.name
                if proj_name.startswith(("_", ".")):
                    continue
                try:
                    tl = json.loads(tl_path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if type(tl) is not dict:
                    continue
                entry: dict[str, Any] = {
                    "project_id": tl.get("project_id", proj_name),
                    "frame_count": len(tl.get("frames", [])),
                }
                for key in ("preset", "width", "height", "fps", "updated_at_utc"):
                    entry[key] = tl.get(key)
                items.append(entry)
        self._send_json(HTTPStatus.OK, {"ok": True, "projects": items})

    def _handle_list_docs(self) -> None:
        docs: list[dict[str, str]] = []
        readme = self.ctx.repo_root / "README.md"
        if readme.is_file():
            docs.append(
                {
                    "name": "README.md",
                    "title": _extract_md_title(readme, "README.md"),
                }
            )
        if self.ctx.docs_dir.is_dir():
            for md_file in sorted(self.ctx.docs_dir.glob("*.md")):
                docs.append(
                    {
                        "name": md_file.name,
                        "title": _extract_md_title(md_file, md_file.stem),
                    }
                )
        self._send_json(HTTPStatus.OK, {"ok": True, "docs": docs})

    def _handle_get_doc(self, name: str, *, raw_mode: bool = False) -> None:
        if not name or not name.endswith(".md"):
            raise PathSecurityError(f"Only .md documentation files are served: {name!r}")
        if name == "README.md":
            target = (self.ctx.repo_root / "README.md").resolve()
        else:
            target = _safe_resolve_under(self.ctx.docs_dir, name)
        if not target.is_file():
            raise FileNotFoundError(f"Documentation file not found: {name}")
        text = target.read_text(encoding="utf-8")
        if raw_mode:
            self._send_bytes(HTTPStatus.OK, text.encode("utf-8"), "text/markdown; charset=utf-8")
            return
        self._send_json(
            HTTPStatus.OK,
            {
                "ok": True,
                "name": name,
                "title": _extract_md_title(target, name),
                "content": text,
            },
        )

    def _resolve_out_dir_under_projects(self, raw_out: str | None, default_name: str) -> Path:
        projects_dir = self.ctx.cfg.resolve_path("projects_dir").resolve()
        if not raw_out or not str(raw_out).strip():
            return (projects_dir / default_name).resolve()
        cand = Path(str(raw_out).strip())
        if cand.is_absolute():
            import tempfile
            resolved = cand.resolve()
            tmp_root = Path(tempfile.gettempdir()).resolve()
            if resolved == projects_dir or projects_dir in resolved.parents or resolved == tmp_root or tmp_root in resolved.parents:
                return resolved
        norm = str(raw_out).strip().replace("\\", "/")
        if norm.startswith("workspace/projects/"):
            norm = norm[len("workspace/projects/") :]
        return _safe_resolve_under(projects_dir, norm)

    def _resolve_char_ref(self, raw_ref: Any) -> str | None:
        if raw_ref is None:
            return None
        text = str(raw_ref).strip()
        if not text:
            return None
        if text.lstrip("-").isdigit():
            return text
        return str(_resolve_repo_path_arg(self.ctx, text))

    def _handle_generate_image(self) -> None:
        data, uploaded = self._read_json_or_multipart()
        mode = str(data.get("mode") or "generate").strip().lower()
        prompt = str(data.get("prompt") or "")
        raw_inputs = uploaded if uploaded else [
            _resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths"))
        ]
        if uploaded and data.get("input_paths"):
            raw_inputs.extend(_resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths")))

        char_seed_raw = data.get("character_seed")
        char_seed = int(char_seed_raw) if char_seed_raw not in (None, "") else None
        width_raw = data.get("width")
        height_raw = data.get("height")
        out_dir = self._resolve_out_dir_under_projects(data.get("out_dir") or data.get("out"), "image_out")

        with self.ctx.op_lock:
            res = run_image_pipeline(
                mode=mode,
                prompt=prompt,
                input_paths=raw_inputs or None,
                character_ref=self._resolve_char_ref(data.get("character_ref")),
                character_seed=char_seed,
                scenery=str(data.get("scenery") or "none"),
                scenery_text=str(data.get("scenery_text") or ""),
                count=int(data.get("count", 1)),
                action=str(data.get("action") or "restyle"),
                strength=float(data.get("strength", 0.75)),
                steps=int(data.get("steps", 12)),
                guidance_scale=float(data.get("guidance_scale", 2.0)),
                seed=int(data.get("seed", 42)),
                width=int(width_raw) if width_raw not in (None, "") else None,
                height=int(height_raw) if height_raw not in (None, "") else None,
                upscale_factor=int(data.get("upscale_factor", 1)),
                out_dir=out_dir,
                config=self.ctx.cfg,
            )

        for item in res.get("outputs", []):
            item["preview_url"] = _to_preview_url(self.ctx, item.get("path"))
        res["preview_urls"] = [u for u in (_to_preview_url(self.ctx, p) for p in res.get("output_paths", [])) if u]
        if res.get("embedding_path"):
            res["embedding_preview_url"] = _to_preview_url(self.ctx, res["embedding_path"])
        self._send_json(HTTPStatus.OK, res)

    def _handle_generate_video(self) -> None:
        data, uploaded = self._read_json_or_multipart()
        mode = str(data.get("mode") or "generate").strip().lower()
        prompt = str(data.get("prompt") or "")
        project_id = validate_project_id(str(data.get("project_id") or "video_project"))
        raw_inputs = uploaded if uploaded else [
            _resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths"))
        ]
        if uploaded and data.get("input_paths"):
            raw_inputs.extend(_resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths")))

        char_seed_raw = data.get("character_seed")
        char_seed = int(char_seed_raw) if char_seed_raw not in (None, "") else None
        fps_raw = data.get("fps")
        audio_raw = data.get("audio_path")
        audio_path = _resolve_repo_path_arg(self.ctx, str(audio_raw)) if audio_raw else None
        raw_vid_out = data.get("out_dir") or data.get("out")
        out_dir = self._resolve_out_dir_under_projects(raw_vid_out, f"{project_id}/exports") if raw_vid_out else None
        draft_val = not _parse_bool(data.get("high_quality"), default=False)
        if "draft" in data and "high_quality" not in data:
            draft_val = _parse_bool(data.get("draft"), default=True)

        with self.ctx.op_lock:
            res = run_video_pipeline(
                mode=mode,
                prompt=prompt,
                input_paths=raw_inputs or None,
                character_ref=self._resolve_char_ref(data.get("character_ref")),
                character_seed=char_seed,
                scenery=str(data.get("scenery") or "none"),
                scenery_text=str(data.get("scenery_text") or ""),
                preset=str(data.get("preset") or "vertical_9_16"),
                frames=int(data.get("frames", 8)),
                fps=int(fps_raw) if fps_raw not in (None, "") else None,
                seed=int(data.get("seed", 42)),
                project_id=project_id,
                interpolate_factor=int(data.get("interpolate_factor", 1)),
                align_palette=_parse_bool(data.get("align_palette"), default=False),
                motion_scale=float(data.get("motion_scale", 1.0)),
                steps=int(data.get("steps", 8)),
                guidance_scale=float(data.get("guidance_scale", 2.0)),
                draft=draft_val,
                fit_mode=str(data.get("fit_mode") or "pad"),
                force_fallback=_parse_bool(data.get("force_fallback"), default=False),
                audio_path=audio_path,
                out_dir=out_dir,
                config=self.ctx.cfg,
            )

        export_info = res.get("export", {})
        if isinstance(export_info, dict):
            export_info["preview_url"] = _to_preview_url(self.ctx, export_info.get("output_path"))
            export_info["gif_preview_url"] = _to_preview_url(self.ctx, export_info.get("gif_path"))
            export_info["avi_preview_url"] = _to_preview_url(self.ctx, export_info.get("avi_path"))
            export_info["audio_preview_url"] = _to_preview_url(self.ctx, export_info.get("audio_wav_path"))
        self._send_json(HTTPStatus.OK, res)

    def _handle_generate_music(self) -> None:
        data, uploaded = self._read_json_or_multipart()
        mode = str(data.get("mode") or "generate").strip().lower()
        prompt = str(data.get("prompt") or "")
        raw_inputs = uploaded if uploaded else [
            _resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths"))
        ]
        if uploaded and data.get("input_paths"):
            raw_inputs.extend(_resolve_repo_path_arg(self.ctx, p) for p in _parse_str_list(data.get("input_paths")))

        trim_end_raw = data.get("trim_end")
        out_dir = self._resolve_out_dir_under_projects(data.get("out_dir") or data.get("out"), "music_out")
        normalize_val = _parse_bool(data.get("normalize"), default=True)
        if _parse_bool(data.get("no_normalize"), default=False):
            normalize_val = False

        with self.ctx.op_lock:
            res = run_music_pipeline(
                mode=mode,
                prompt=prompt,
                input_paths=raw_inputs or None,
                bpm=float(data.get("bpm", 120.0)),
                duration_sec=float(data.get("duration_sec", 4.0)),
                seed=int(data.get("seed", 42)),
                preset=str(data.get("preset") or "audio_master"),
                output_format=str(data.get("output_format") or "wav"),
                trim_start=float(data.get("trim_start", 0.0)),
                trim_end=float(trim_end_raw) if trim_end_raw not in (None, "") else None,
                loop=_parse_bool(data.get("loop"), default=False),
                beat_sync=_parse_bool(data.get("beat_sync"), default=False),
                normalize=normalize_val,
                restyle_strength=float(data.get("restyle_strength", 0.0)),
                force_fallback=_parse_bool(data.get("force_fallback"), default=False),
                out_dir=out_dir,
                config=self.ctx.cfg,
            )

        res["preview_url"] = _to_preview_url(self.ctx, res.get("output_path"))
        if isinstance(res.get("export"), dict):
            res["export"]["preview_url"] = res["preview_url"]
        self._send_json(HTTPStatus.OK, res)

    def _handle_edit_frames(self, project_id: str) -> None:
        data, uploaded = self._read_json_or_multipart()
        action = str(data.get("action") or "").strip().lower()
        if action not in ("replace", "duplicate", "delete", "reorder", "render"):
            raise BadRequestError(
                f"Unsupported frame edit action '{action}'. Expected replace, duplicate, delete, reorder, or render."
            )

        with self.ctx.op_lock:
            if action == "replace":
                if data.get("index") in (None, ""):
                    raise BadRequestError("'index' is required for replace.")
                img_path = uploaded[0] if uploaded else _resolve_repo_path_arg(self.ctx, str(data.get("image_path") or ""))
                res = replace_frame(
                    project_id,
                    index=int(data["index"]),
                    image_path=img_path,
                    source_mode=str(data.get("source_mode") or "edited"),
                    cfg=self.ctx.cfg,
                )
            elif action == "duplicate":
                if data.get("index") in (None, ""):
                    raise BadRequestError("'index' is required for duplicate.")
                insert_raw = data.get("insert_at")
                res = duplicate_frame(
                    project_id,
                    index=int(data["index"]),
                    insert_at=int(insert_raw) if insert_raw not in (None, "") else None,
                    cfg=self.ctx.cfg,
                )
            elif action == "delete":
                if data.get("index") in (None, ""):
                    raise BadRequestError("'index' is required for delete.")
                res = delete_frame(project_id, index=int(data["index"]), cfg=self.ctx.cfg)
            elif action == "reorder":
                raw_order = data.get("order")
                if not isinstance(raw_order, list):
                    raise BadRequestError("'order' list is required for reorder.")
                res = reorder_frames(project_id, order=[int(x) for x in raw_order], cfg=self.ctx.cfg)
            else:  # render
                fps_raw = data.get("fps")
                audio_raw = data.get("audio_path")
                audio_path = _resolve_repo_path_arg(self.ctx, str(audio_raw)) if audio_raw else None
                draft_val = not _parse_bool(data.get("high_quality"), default=False)
                if "draft" in data and "high_quality" not in data:
                    draft_val = _parse_bool(data.get("draft"), default=True)
                res = render_frames(
                    project_id,
                    preset=str(data["preset"]) if data.get("preset") else None,
                    fps=int(fps_raw) if fps_raw not in (None, "") else None,
                    audio_path=audio_path,
                    draft=draft_val,
                    force_fallback=_parse_bool(data.get("force_fallback"), default=False),
                    cfg=self.ctx.cfg,
                )

        if "timeline" in res and isinstance(res["timeline"], dict):
            proj_dir = (self.ctx.cfg.resolve_path("projects_dir") / project_id).resolve()
            for frame in res["timeline"].get("frames", []):
                frame["preview_url"] = _to_preview_url(self.ctx, proj_dir / "frames" / str(frame["filename"]))
        if isinstance(res.get("export"), dict):
            exp = res["export"]
            exp["preview_url"] = _to_preview_url(self.ctx, exp.get("output_path"))
            exp["gif_preview_url"] = _to_preview_url(self.ctx, exp.get("gif_path"))
            exp["avi_preview_url"] = _to_preview_url(self.ctx, exp.get("avi_path"))
            exp["audio_preview_url"] = _to_preview_url(self.ctx, exp.get("audio_wav_path"))
        self._send_json(HTTPStatus.OK, res)


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | str | None = None,
    allow_lan: bool = False,
) -> tuple[StudioHTTPServer, StudioAppContext]:
    """Create a loopback-enforced (or opt-in LAN) offline ThreadingHTTPServer bound to repo_root."""
    root = Path(repo_root).expanduser().resolve() if repo_root is not None else find_repo_root()
    cfg = load_config(repo_root=root)

    if not is_loopback_host(host) and not (allow_lan and host == "0.0.0.0"):
        raise OfflineViolationError(
            f"Refusing to bind Studio server to non-loopback host '{host}' in offline mode."
        )

    install_offline_guard(allow_loopback=cfg.runtime.allow_loopback)
    configure_runtime(
        num_threads=cfg.runtime.num_threads,
        interop_threads=cfg.runtime.interop_threads,
        seed=cfg.runtime.deterministic_seed,
    )

    _, _, schema_path = get_ui_paths(root)
    if schema_path.is_file():
        load_ui_config(repo_root=root, auto_recover=True)

    ctx = StudioAppContext(repo_root=root, cfg=cfg)
    httpd = StudioHTTPServer((host, int(port)), StudioRequestHandler, ctx)
    return httpd, ctx


def run_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | str | None = None,
    *,
    open_browser: bool = False,
    allow_lan: bool = False,
) -> None:
    """Start the offline Studio HTTP server and block until KeyboardInterrupt."""
    httpd, _ = create_server(host=host, port=port, repo_root=repo_root, allow_lan=allow_lan)
    actual_host, actual_port = httpd.server_address[0], httpd.server_address[1]
    url = f"http://{actual_host}:{actual_port}/"
    print(json.dumps({"ok": True, "url": url, "offline_mode": True}), flush=True)
    if open_browser:
        threading.Timer(0.4, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.shutdown()
        httpd.server_close()
