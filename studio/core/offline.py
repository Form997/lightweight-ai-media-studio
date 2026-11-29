"""Strict offline runtime guard and static external-URL scanner."""

from __future__ import annotations

import contextlib
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator


class OfflineViolationError(RuntimeError):
    """Raised when code attempts a non-loopback network operation in offline mode."""


@dataclass
class OfflineGuardStatus:
    active: bool
    allow_loopback: bool
    env_offline_mode: bool
    blocked_attempts: list[str] = field(default_factory=list)


_ORIGINALS: dict[str, Any] = {}
_PREV_ENV: dict[str, str | None] = {}
_OFFLINE_ENV_KEYS: tuple[str, ...] = ("OFFLINE_MODE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")
_GUARD_STATE = OfflineGuardStatus(
    active=False,
    allow_loopback=True,
    env_offline_mode=os.environ.get("OFFLINE_MODE") == "1",
)

_URL_REGEX = re.compile(r"""https?://[^\s"'`<>)\]]+""", re.IGNORECASE)
_PROTO_REL_REGEXES: tuple[re.Pattern[str], ...] = (
    re.compile(r"""(?:src|href|action|poster|data)\s*=\s*["']\s*(//[^/\s"'`<>]+[^\s"'`<>]*)""", re.IGNORECASE),
    re.compile(r"""url\(\s*["']?\s*(//[^/\s"'`<>)]+[^\s"'`<>)]*)""", re.IGNORECASE),
    re.compile(r"""(?:fetch|import\s*\(|from|new\s+URL)\s*\(?\s*["']\s*(//[^/\s"'`<>]+[^\s"'`<>]*)""", re.IGNORECASE),
)
_BENIGN_EXACT_PREFIXES = (
    "http://www.w3.org/2000/svg",
    "https://www.w3.org/2000/svg",
    "http://www.w3.org/1999/xlink",
    "http://www.w3.org/1998/Math/MathML",
)


def is_loopback_host(host: str | None) -> bool:
    """Return True if host resolves syntactically to a loopback interface."""
    if not host:
        return False
    cleaned = str(host).strip().lower()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    cleaned = cleaned.rstrip(".")
    if cleaned in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(cleaned)
        return ip.is_loopback
    except ValueError:
        return False


def is_offline_mode() -> bool:
    """Return True if offline guard is installed or OFFLINE_MODE=1."""
    return _GUARD_STATE.active or os.environ.get("OFFLINE_MODE") == "1"


def _extract_host_from_addr(address: Any) -> str | None:
    if isinstance(address, tuple) and len(address) >= 1:
        return str(address[0])
    if isinstance(address, str):
        return address
    return None


def _check_host_allowed(host: str | None, operation: str) -> None:
    if _GUARD_STATE.allow_loopback and is_loopback_host(host):
        return
    msg = f"Offline mode blocked {operation} to non-loopback target '{host}'"
    _GUARD_STATE.blocked_attempts.append(msg)
    raise OfflineViolationError(msg)


def install_offline_guard(allow_loopback: bool = True) -> OfflineGuardStatus:
    """Monkeypatch socket and urllib entrypoints to block external network I/O."""
    global _GUARD_STATE
    if not _GUARD_STATE.active:
        _PREV_ENV.clear()
        for key in _OFFLINE_ENV_KEYS:
            _PREV_ENV[key] = os.environ.get(key)

    os.environ["OFFLINE_MODE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    if not _ORIGINALS:
        _ORIGINALS["socket_connect"] = socket.socket.connect
        _ORIGINALS["socket_connect_ex"] = socket.socket.connect_ex
        _ORIGINALS["socket_sendto"] = socket.socket.sendto
        _ORIGINALS["create_connection"] = socket.create_connection
        _ORIGINALS["getaddrinfo"] = socket.getaddrinfo
        _ORIGINALS["gethostbyname"] = socket.gethostbyname
        _ORIGINALS["gethostbyname_ex"] = socket.gethostbyname_ex
        _ORIGINALS["urlopen"] = urllib.request.urlopen

    orig_connect = _ORIGINALS["socket_connect"]
    orig_connect_ex = _ORIGINALS["socket_connect_ex"]
    orig_sendto = _ORIGINALS["socket_sendto"]
    orig_create_connection = _ORIGINALS["create_connection"]
    orig_getaddrinfo = _ORIGINALS["getaddrinfo"]
    orig_gethostbyname = _ORIGINALS["gethostbyname"]
    orig_gethostbyname_ex = _ORIGINALS["gethostbyname_ex"]
    orig_urlopen = _ORIGINALS["urlopen"]

    def guarded_connect(self: socket.socket, address: Any) -> Any:
        if getattr(self, "family", None) != getattr(socket, "AF_UNIX", object()):
            _check_host_allowed(_extract_host_from_addr(address), "socket.connect")
        return orig_connect(self, address)

    def guarded_connect_ex(self: socket.socket, address: Any) -> int:
        if getattr(self, "family", None) != getattr(socket, "AF_UNIX", object()):
            _check_host_allowed(_extract_host_from_addr(address), "socket.connect_ex")
        return orig_connect_ex(self, address)

    def guarded_sendto(self: socket.socket, data: Any, *args: Any, **kwargs: Any) -> int:
        if getattr(self, "family", None) != getattr(socket, "AF_UNIX", object()):
            addr = kwargs.get("address")
            if addr is None:
                if len(args) == 1:
                    addr = args[0]
                elif len(args) >= 2:
                    addr = args[1]
            _check_host_allowed(_extract_host_from_addr(addr), "socket.sendto")
        return orig_sendto(self, data, *args, **kwargs)

    def guarded_create_connection(address: tuple[str, int], *args: Any, **kwargs: Any) -> socket.socket:
        _check_host_allowed(_extract_host_from_addr(address), "socket.create_connection")
        return orig_create_connection(address, *args, **kwargs)

    def guarded_getaddrinfo(host: Any, port: Any, *args: Any, **kwargs: Any) -> Any:
        host_str = host.decode("ascii", errors="ignore") if isinstance(host, bytes) else (str(host) if host is not None else None)
        if host_str is not None:
            _check_host_allowed(host_str, "socket.getaddrinfo")
        return orig_getaddrinfo(host, port, *args, **kwargs)

    def guarded_gethostbyname(hostname: Any) -> str:
        host_str = hostname.decode("ascii", errors="ignore") if isinstance(hostname, bytes) else (str(hostname) if hostname is not None else None)
        _check_host_allowed(host_str, "socket.gethostbyname")
        return orig_gethostbyname(hostname)

    def guarded_gethostbyname_ex(hostname: Any) -> tuple[str, list[str], list[str]]:
        host_str = hostname.decode("ascii", errors="ignore") if isinstance(hostname, bytes) else (str(hostname) if hostname is not None else None)
        _check_host_allowed(host_str, "socket.gethostbyname_ex")
        return orig_gethostbyname_ex(hostname)

    def guarded_urlopen(url: Any, *args: Any, **kwargs: Any) -> Any:
        raw_url = url.full_url if hasattr(url, "full_url") else str(url)
        parsed = urllib.parse.urlparse(raw_url)
        if parsed.scheme.lower() == "file":
            raise OfflineViolationError(f"Offline mode blocked file:// urlopen '{raw_url}'")
        _check_host_allowed(parsed.hostname, f"urllib.request.urlopen({raw_url})")
        return orig_urlopen(url, *args, **kwargs)

    socket.socket.connect = guarded_connect  # type: ignore[method-assign]
    socket.socket.connect_ex = guarded_connect_ex  # type: ignore[method-assign]
    socket.socket.sendto = guarded_sendto  # type: ignore[method-assign]
    socket.create_connection = guarded_create_connection  # type: ignore[assignment]
    socket.getaddrinfo = guarded_getaddrinfo  # type: ignore[assignment]
    socket.gethostbyname = guarded_gethostbyname  # type: ignore[assignment]
    socket.gethostbyname_ex = guarded_gethostbyname_ex  # type: ignore[assignment]
    urllib.request.urlopen = guarded_urlopen  # type: ignore[assignment]

    _GUARD_STATE = OfflineGuardStatus(
        active=True,
        allow_loopback=allow_loopback,
        env_offline_mode=True,
        blocked_attempts=[],
    )
    return _GUARD_STATE


def uninstall_offline_guard() -> None:
    """Restore original socket, urllib functions, and prior offline environment variables."""
    global _GUARD_STATE
    if _ORIGINALS:
        socket.socket.connect = _ORIGINALS["socket_connect"]  # type: ignore[method-assign]
        socket.socket.connect_ex = _ORIGINALS["socket_connect_ex"]  # type: ignore[method-assign]
        socket.socket.sendto = _ORIGINALS["socket_sendto"]  # type: ignore[method-assign]
        socket.create_connection = _ORIGINALS["create_connection"]  # type: ignore[assignment]
        socket.getaddrinfo = _ORIGINALS["getaddrinfo"]  # type: ignore[assignment]
        socket.gethostbyname = _ORIGINALS["gethostbyname"]  # type: ignore[assignment]
        socket.gethostbyname_ex = _ORIGINALS["gethostbyname_ex"]  # type: ignore[assignment]
        urllib.request.urlopen = _ORIGINALS["urlopen"]  # type: ignore[assignment]

    for key in _OFFLINE_ENV_KEYS:
        if key in _PREV_ENV:
            prev_val = _PREV_ENV[key]
            if prev_val is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev_val
    _PREV_ENV.clear()

    _GUARD_STATE = OfflineGuardStatus(
        active=False,
        allow_loopback=True,
        env_offline_mode=os.environ.get("OFFLINE_MODE") == "1",
        blocked_attempts=list(_GUARD_STATE.blocked_attempts),
    )


@contextlib.contextmanager
def offline_context(allow_loopback: bool = True) -> Iterator[OfflineGuardStatus]:
    """Temporarily activate offline guard and restore prior state on exit."""
    was_active = _GUARD_STATE.active
    prev_allow_loopback = _GUARD_STATE.allow_loopback
    status = install_offline_guard(allow_loopback=allow_loopback)
    try:
        yield status
    finally:
        if was_active:
            install_offline_guard(allow_loopback=prev_allow_loopback)
        else:
            uninstall_offline_guard()


def scan_for_external_urls(
    root_dir: Path,
    extensions: tuple[str, ...] = (".html", ".css", ".js"),
) -> list[dict[str, Any]]:
    """Scan static UI/runtime files for non-loopback http(s) URLs."""
    findings: list[dict[str, Any]] = []
    root = Path(root_dir)
    if not root.exists():
        return findings

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in extensions:
            continue
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for lineno, line in enumerate(text.splitlines(), start=1):
            for match in _URL_REGEX.finditer(line):
                url = match.group(0).rstrip(".,;:")
                if any(url.startswith(prefix) for prefix in _BENIGN_EXACT_PREFIXES):
                    continue
                parsed = urllib.parse.urlparse(url)
                if is_loopback_host(parsed.hostname):
                    continue
                findings.append(
                    {
                        "file": str(file_path),
                        "line": lineno,
                        "url": url,
                        "hostname": parsed.hostname or "",
                    }
                )
            for p_regex in _PROTO_REL_REGEXES:
                for p_match in p_regex.finditer(line):
                    proto_url = p_match.group(1).rstrip(".,;:")
                    parsed = urllib.parse.urlparse(f"https:{proto_url}")
                    if is_loopback_host(parsed.hostname):
                        continue
                    findings.append(
                        {
                            "file": str(file_path),
                            "line": lineno,
                            "url": proto_url,
                            "hostname": parsed.hostname or "",
                        }
                    )
    return findings


def _validate_presets_payload(raw: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["presets.json root must be a JSON object."]
    if not isinstance(raw.get("schema_version"), str) or not str(raw["schema_version"]).strip():
        errors.append("presets.json missing non-empty 'schema_version'.")

    video_presets = raw.get("video_presets")
    req_video = ("vertical_9_16", "ig_square_1_1", "ig_portrait_4_5", "youtube_16_9")
    if not isinstance(video_presets, dict):
        errors.append("presets.json missing 'video_presets' object.")
    else:
        for pname in req_video:
            p = video_presets.get(pname)
            if not isinstance(p, dict):
                errors.append(f"video_presets missing required preset '{pname}'.")
                continue
            for dim_key in ("width", "height", "draft_width", "draft_height"):
                val = p.get(dim_key)
                if not isinstance(val, int) or isinstance(val, bool) or val <= 0 or (val % 2 != 0):
                    errors.append(f"video_presets.{pname}.{dim_key} must be a positive even integer.")
            fps = p.get("fps")
            if not isinstance(fps, int) or isinstance(fps, bool) or fps <= 0:
                errors.append(f"video_presets.{pname}.fps must be a positive integer.")
            for num_key in ("loudness_lufs", "true_peak_dbtp"):
                nval = p.get(num_key)
                if isinstance(nval, bool) or not isinstance(nval, (int, float)):
                    errors.append(f"video_presets.{pname}.{num_key} must be numeric.")

    audio_presets = raw.get("audio_presets")
    if not isinstance(audio_presets, dict):
        errors.append("presets.json missing 'audio_presets' object.")
    else:
        am = audio_presets.get("audio_master")
        if not isinstance(am, dict):
            errors.append("audio_presets missing required preset 'audio_master'.")
        else:
            sr = am.get("sample_rate")
            ch = am.get("channels")
            if not isinstance(sr, int) or isinstance(sr, bool) or sr <= 0:
                errors.append("audio_presets.audio_master.sample_rate must be a positive integer.")
            if not isinstance(ch, int) or isinstance(ch, bool) or ch not in (1, 2):
                errors.append("audio_presets.audio_master.channels must be 1 or 2.")
            for num_key in ("loudness_lufs", "true_peak_dbtp"):
                nval = am.get(num_key)
                if isinstance(nval, bool) or not isinstance(nval, (int, float)):
                    errors.append(f"audio_presets.audio_master.{num_key} must be numeric.")
    return errors


def run_self_check(repo_root: Path | None = None) -> tuple[bool, dict[str, Any]]:
    """Run comprehensive offline integrity, thread cap, URL scan, presets, manifest, and FFmpeg checks."""
    from studio.core.budget import WeightBudgetAuditor
    from studio.core.config import find_repo_root, load_config
    from studio.core.manifest import ManifestError, load_active_manifest, validate_active_manifest
    from studio.core.hardware import configure_runtime

    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    cfg = load_config(repo_root=root)

    checks: dict[str, Any] = {
        "ok": True,
        "repo_root": str(root),
        "checks": {},
    }

    # 1. Offline guard blocks external socket & urllib while allowing 127.0.0.1 loopback
    blocked_external = False
    loopback_ok = False
    with offline_context(allow_loopback=True):
        try:
            urllib.request.urlopen("https://example.com/", timeout=1)
        except OfflineViolationError:
            blocked_external = True

        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            cli = socket.create_connection(("127.0.0.1", port), timeout=2)
            conn, _ = srv.accept()
            conn.close()
            cli.close()
            loopback_ok = True
        finally:
            srv.close()

    checks["checks"]["offline_guard"] = {
        "external_blocked": blocked_external,
        "loopback_allowed": loopback_ok,
    }
    if not (blocked_external and loopback_ok):
        checks["ok"] = False

    # 2. Thread cap + MemorySnapshot
    rt = configure_runtime(
        num_threads=cfg.runtime.num_threads,
        interop_threads=cfg.runtime.interop_threads,
        seed=cfg.runtime.deterministic_seed,
    )
    snap = rt["memory"]
    checks["checks"]["runtime"] = {
        "num_threads": rt["num_threads"],
        "interop_threads": rt["interop_threads"],
        "cuda_available": rt["cuda_available"],
        "total_ram_mb": snap.total_ram_mb,
        "avail_ram_mb": snap.avail_ram_mb,
        "process_rss_mb": snap.process_rss_mb,
    }
    if rt["num_threads"] != cfg.runtime.num_threads:
        checks["ok"] = False

    # 3. Scan studio/, studio/ui/, and runtime configs for external runtime URLs
    ui_hits = scan_for_external_urls(root / "studio" / "ui", extensions=(".html", ".css", ".js", ".json"))
    studio_hits = scan_for_external_urls(root / "studio", extensions=(".html", ".css", ".js"))
    cfg_hits: list[dict[str, Any]] = []
    for cfg_name in ("studio_config.json", "presets.json"):
        cfg_file = root / "configs" / cfg_name
        if cfg_file.is_file():
            # Check individual config file directly
            text = cfg_file.read_text(encoding="utf-8", errors="ignore")
            for lineno, line in enumerate(text.splitlines(), start=1):
                for match in _URL_REGEX.finditer(line):
                    url = match.group(0).rstrip(".,;:")
                    if any(url.startswith(prefix) for prefix in _BENIGN_EXACT_PREFIXES):
                        continue
                    parsed = urllib.parse.urlparse(url)
                    if is_loopback_host(parsed.hostname):
                        continue
                    cfg_hits.append(
                        {
                            "file": str(cfg_file),
                            "line": lineno,
                            "url": url,
                            "hostname": parsed.hostname or "",
                        }
                    )
    all_hits = ui_hits + [h for h in studio_hits if h not in ui_hits] + cfg_hits
    checks["checks"]["external_url_scan"] = {
        "violations": all_hits,
        "clean": len(all_hits) == 0,
    }
    if all_hits:
        checks["ok"] = False

    # 4. Config & FFmpeg / pure-Python fallback check
    preferred_ffmpeg = cfg.resolve_path(cfg.ffmpeg.preferred_bin)
    has_bin_ffmpeg = preferred_ffmpeg.is_file()
    has_imageio_ffmpeg = False
    try:
        import imageio_ffmpeg  # noqa: F401

        has_imageio_ffmpeg = True
    except ImportError:
        has_imageio_ffmpeg = False

    checks["checks"]["ffmpeg"] = {
        "bin_ffmpeg_exists": has_bin_ffmpeg,
        "bin_ffmpeg_path": str(preferred_ffmpeg),
        "imageio_ffmpeg_available": has_imageio_ffmpeg,
        "pure_python_fallback_enabled": cfg.ffmpeg.allow_pure_python_fallback,
    }
    if not (has_bin_ffmpeg or has_imageio_ffmpeg or cfg.ffmpeg.allow_pure_python_fallback):
        checks["ok"] = False

    # 5. Export presets schema validation
    presets_path = root / "configs" / "presets.json"
    preset_errors: list[str] = []
    if not presets_path.is_file():
        preset_errors.append(f"Missing presets file: {presets_path}")
    else:
        try:
            raw_presets = json.loads(presets_path.read_text(encoding="utf-8"))
            preset_errors.extend(_validate_presets_payload(raw_presets))
        except json.JSONDecodeError as exc:
            preset_errors.append(f"Corrupt presets JSON at {presets_path}: {exc}")
    checks["checks"]["presets"] = {
        "path": str(presets_path),
        "valid": len(preset_errors) == 0,
        "errors": preset_errors,
    }
    if preset_errors:
        checks["ok"] = False

    # 6. Active weight manifest checksum & budget validation (when present)
    manifest_path = cfg.resolve_path("active_manifest")
    if manifest_path.is_file():
        manifest_errors: list[str] = []
        active_ver: str | None = None
        try:
            manifest = load_active_manifest(manifest_path)
            active_ver = manifest.active_version
            auditor = WeightBudgetAuditor(
                target_mb=cfg.weight_budget.target_mb,
                hard_ceiling_mb=cfg.weight_budget.hard_ceiling_mb,
                max_total_params=cfg.weight_budget.max_total_params,
                allowed_extensions=tuple(cfg.weight_budget.allowed_extensions),
                require_non_empty=True,
            )
            m_ok, m_errs = validate_active_manifest(manifest, base_dir=root, auditor=auditor)
            if not m_ok:
                manifest_errors.extend(m_errs)
        except (ManifestError, OSError, ValueError) as exc:
            manifest_errors.append(str(exc))
        checks["checks"]["active_manifest"] = {
            "present": True,
            "active_version": active_ver,
            "valid": len(manifest_errors) == 0,
            "errors": manifest_errors,
        }
        if manifest_errors:
            checks["ok"] = False
    else:
        checks["checks"]["active_manifest"] = {
            "present": False,
            "valid": True,
            "errors": [],
        }

    # 7. Declarative UI config & schema validation (when studio/ui is present)
    ui_cfg_path = root / "studio" / "ui" / "config" / "ui_layout.json"
    ui_schema_path = root / "studio" / "ui" / "ui_layout.schema.json"
    if ui_cfg_path.exists() or ui_schema_path.exists():
        from studio.ops.ui_config import validate_ui_layout

        ui_errors: list[str] = []
        if not ui_schema_path.is_file():
            ui_errors.append(f"Missing UI schema file: {ui_schema_path}")
        if not ui_cfg_path.is_file():
            ui_errors.append(f"Missing UI config file: {ui_cfg_path}")
        if not ui_errors:
            try:
                raw_ui_cfg = json.loads(ui_cfg_path.read_text(encoding="utf-8"))
                raw_ui_schema = json.loads(ui_schema_path.read_text(encoding="utf-8"))
                ui_errors.extend(validate_ui_layout(raw_ui_cfg, raw_ui_schema))
            except (OSError, json.JSONDecodeError) as exc:
                ui_errors.append(f"Invalid UI config/schema JSON: {exc}")
        checks["checks"]["ui_config"] = {
            "present": True,
            "path": str(ui_cfg_path),
            "schema_path": str(ui_schema_path),
            "valid": len(ui_errors) == 0,
            "errors": ui_errors,
        }
        if ui_errors:
            checks["ok"] = False
    else:
        checks["checks"]["ui_config"] = {
            "present": False,
            "valid": True,
            "errors": [],
        }

    return bool(checks["ok"]), checks


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if "--self-check" in args:
        ok, report = run_self_check()
        print(json.dumps(report, indent=2))
        return 0 if ok else 2
    print("Usage: python -m studio.core.offline --self-check", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
