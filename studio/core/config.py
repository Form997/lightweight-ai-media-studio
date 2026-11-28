"""Configuration schema, validation, and atomic persistence for Studio."""

from __future__ import annotations

import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from studio.core.offline import is_loopback_host


class ConfigValidationError(ValueError):
    """Raised when studio_config.json fails structural or safety validation."""


@dataclass
class RuntimeConfig:
    offline_mode: bool = True
    allow_loopback: bool = True
    num_threads: int = 2
    interop_threads: int = 1
    deterministic_seed: int = 42
    lazy_unload_models: bool = True
    max_process_ram_mb: float = 1536.0
    min_free_ram_warn_mb: float = 128.0


@dataclass
class WeightBudgetConfig:
    target_mb: float = 100.0
    hard_ceiling_mb: float = 110.0
    max_total_params: int = 27_500_000
    allowed_extensions: list[str] = field(default_factory=lambda: [".safetensors", ".pt", ".pth"])
    fp16_cache_ceiling_mb: float = 55.0


@dataclass
class PathsConfig:
    weights_dir: str = "weights"
    active_weights_dir: str = "weights/active"
    versions_dir: str = "weights/versions"
    active_manifest: str = "weights/active_manifest.json"
    registry: str = "weights/registry.json"
    comparison_log: str = "weights/comparison_log.json"
    sources_manifest: str = "sources/manifest.json"
    data_raw: str = "data/verified_raw"
    data_processed: str = "data/processed"
    projects_dir: str = "workspace/projects"
    backups_dir: str = "backups"
    bin_dir: str = "bin"


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8765


@dataclass
class FFmpegConfig:
    preferred_bin: str = "bin/ffmpeg.exe"
    allow_imageio_ffmpeg: bool = True
    allow_pure_python_fallback: bool = True


@dataclass
class StudioConfig:
    schema_version: str = "1.0.0"
    project_name: str = "Lightweight Multimodal Studio"
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    weight_budget: WeightBudgetConfig = field(default_factory=WeightBudgetConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    server: ServerConfig = field(default_factory=ServerConfig)
    ffmpeg: FFmpegConfig = field(default_factory=FFmpegConfig)
    repo_root: Path | None = field(default=None, repr=False, compare=False)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_name": self.project_name,
            "runtime": asdict(self.runtime),
            "weight_budget": asdict(self.weight_budget),
            "paths": asdict(self.paths),
            "server": asdict(self.server),
            "ffmpeg": asdict(self.ffmpeg),
        }

    def resolve_path(self, key_or_rel: str) -> Path:
        root = self.repo_root or find_repo_root()
        paths_dict = asdict(self.paths)
        rel = paths_dict.get(key_or_rel, key_or_rel)
        candidate = Path(rel)
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (root / candidate).resolve()
        root_resolved = root.resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ConfigValidationError(f"Path '{rel}' escapes repo root '{root_resolved}'") from exc
        return resolved


def _walk_up_for_root(origin: Path) -> Path | None:
    cur = origin.resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in [cur, *cur.parents]:
        if (candidate / "configs" / "studio_config.json").is_file():
            return candidate
        if (candidate / "studio" / "__init__.py").is_file() and (candidate / "sources").is_dir():
            return candidate
    return None


def find_repo_root(start: Path | None = None) -> Path:
    """Locate the repository root via explicit start, STUDIO_ROOT, cwd, or package path."""
    if start is not None:
        found = _walk_up_for_root(Path(start))
        if found is not None:
            return found
        return Path(__file__).resolve().parents[2]

    env_root = os.environ.get("STUDIO_ROOT", "").strip()
    if env_root:
        env_path = Path(env_root).expanduser().resolve()
        if not env_path.is_dir():
            raise ConfigValidationError(f"STUDIO_ROOT does not point to an existing directory: {env_path}")
        return env_path

    cwd_found = _walk_up_for_root(Path.cwd())
    if cwd_found is not None:
        return cwd_found

    file_found = _walk_up_for_root(Path(__file__))
    if file_found is not None:
        return file_found

    return Path(__file__).resolve().parents[2]


def _is_safe_relative_path(value: Any, repo_root: Path | None = None) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    p = Path(value)
    if p.is_absolute():
        return False
    if ".." in p.parts:
        return False
    if repo_root is not None:
        try:
            (repo_root.resolve() / p).resolve().relative_to(repo_root.resolve())
        except ValueError:
            return False
    return True


def _is_finite_number(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(float(value))
    )


def validate_config(raw: dict[str, Any], repo_root: Path | None = None) -> list[str]:
    """Validate raw configuration dict and return a list of human-readable errors."""
    errors: list[str] = []
    if not isinstance(raw, dict):
        return ["Configuration root must be a JSON object."]

    for req_key in ("schema_version", "runtime", "weight_budget", "paths", "server", "ffmpeg"):
        if req_key not in raw:
            errors.append(f"Missing required section '{req_key}'.")

    runtime = raw.get("runtime")
    if isinstance(runtime, dict):
        num_threads = runtime.get("num_threads", 2)
        if not isinstance(num_threads, int) or isinstance(num_threads, bool) or num_threads < 1:
            errors.append("runtime.num_threads must be an integer >= 1.")
        interop_threads = runtime.get("interop_threads", 1)
        if not isinstance(interop_threads, int) or isinstance(interop_threads, bool) or interop_threads < 1:
            errors.append("runtime.interop_threads must be an integer >= 1.")
        deterministic_seed = runtime.get("deterministic_seed", 42)
        if not isinstance(deterministic_seed, int) or isinstance(deterministic_seed, bool):
            errors.append("runtime.deterministic_seed must be an integer.")
        max_ram = runtime.get("max_process_ram_mb", 1536.0)
        if not _is_finite_number(max_ram) or max_ram <= 0:
            errors.append("runtime.max_process_ram_mb must be a finite number > 0.")
        min_free = runtime.get("min_free_ram_warn_mb", 128.0)
        if not _is_finite_number(min_free) or min_free < 0:
            errors.append("runtime.min_free_ram_warn_mb must be a finite number >= 0.")
        offline_mode = runtime.get("offline_mode", True)
        if not isinstance(offline_mode, bool):
            errors.append("runtime.offline_mode must be a boolean.")
    elif "runtime" in raw:
        errors.append("runtime must be an object.")

    wb = raw.get("weight_budget")
    if isinstance(wb, dict):
        target_mb = wb.get("target_mb")
        hard_ceiling_mb = wb.get("hard_ceiling_mb")
        max_total_params = wb.get("max_total_params")
        if not _is_finite_number(hard_ceiling_mb) or hard_ceiling_mb <= 0:
            errors.append("weight_budget.hard_ceiling_mb must be a finite number > 0.")
        if not _is_finite_number(target_mb) or target_mb <= 0:
            errors.append("weight_budget.target_mb must be a finite number > 0.")
        if (
            _is_finite_number(target_mb)
            and _is_finite_number(hard_ceiling_mb)
            and target_mb > hard_ceiling_mb
        ):
            errors.append("weight_budget.target_mb cannot exceed hard_ceiling_mb.")
        if "fp16_cache_ceiling_mb" in wb:
            fp16_mb = wb.get("fp16_cache_ceiling_mb")
            if not _is_finite_number(fp16_mb) or fp16_mb <= 0:
                errors.append("weight_budget.fp16_cache_ceiling_mb must be a finite number > 0.")
        if (
            not isinstance(max_total_params, int)
            or isinstance(max_total_params, bool)
            or max_total_params <= 0
        ):
            errors.append("weight_budget.max_total_params must be an integer > 0.")
        exts = wb.get("allowed_extensions", [])
        if not isinstance(exts, list) or not exts or not all(isinstance(x, str) and x.startswith(".") for x in exts):
            errors.append("weight_budget.allowed_extensions must be a non-empty list of extensions starting with '.'.")
    elif "weight_budget" in raw:
        errors.append("weight_budget must be an object.")

    server = raw.get("server")
    if isinstance(server, dict):
        host = server.get("host", "127.0.0.1")
        port = server.get("port", 8765)
        if not isinstance(host, str) or not host.strip():
            errors.append("server.host must be a non-empty string.")
        elif isinstance(runtime, dict) and runtime.get("offline_mode", True) and not is_loopback_host(host):
            errors.append(f"server.host '{host}' must be a loopback address when runtime.offline_mode=true.")
        if not isinstance(port, int) or isinstance(port, bool) or not (1 <= port <= 65535):
            errors.append("server.port must be an integer in 1..65535.")
    elif "server" in raw:
        errors.append("server must be an object.")

    paths = raw.get("paths")
    if isinstance(paths, dict):
        for k, v in paths.items():
            if not _is_safe_relative_path(v, repo_root=repo_root):
                errors.append(f"paths.{k} ('{v}') must be a safe relative path without '..'.")
    elif "paths" in raw:
        errors.append("paths must be an object.")

    ffmpeg = raw.get("ffmpeg")
    if isinstance(ffmpeg, dict):
        pref = ffmpeg.get("preferred_bin", "bin/ffmpeg.exe")
        if not _is_safe_relative_path(pref, repo_root=repo_root):
            errors.append(f"ffmpeg.preferred_bin ('{pref}') must be a safe relative path without '..'.")
    elif "ffmpeg" in raw:
        errors.append("ffmpeg must be an object.")

    return errors


def _build_config(raw: dict[str, Any], repo_root: Path) -> StudioConfig:
    rt = raw["runtime"]
    wb = raw["weight_budget"]
    pt = raw["paths"]
    sv = raw["server"]
    ff = raw["ffmpeg"]
    return StudioConfig(
        schema_version=str(raw.get("schema_version", "1.0.0")),
        project_name=str(raw.get("project_name", "Lightweight Multimodal Studio")),
        runtime=RuntimeConfig(
            offline_mode=bool(rt.get("offline_mode", True)),
            allow_loopback=bool(rt.get("allow_loopback", True)),
            num_threads=int(rt.get("num_threads", 2)),
            interop_threads=int(rt.get("interop_threads", 1)),
            deterministic_seed=int(rt.get("deterministic_seed", 42)),
            lazy_unload_models=bool(rt.get("lazy_unload_models", True)),
            max_process_ram_mb=float(rt.get("max_process_ram_mb", 1536.0)),
            min_free_ram_warn_mb=float(rt.get("min_free_ram_warn_mb", 128.0)),
        ),
        weight_budget=WeightBudgetConfig(
            target_mb=float(wb.get("target_mb", 100.0)),
            hard_ceiling_mb=float(wb.get("hard_ceiling_mb", 110.0)),
            max_total_params=int(wb.get("max_total_params", 27_500_000)),
            allowed_extensions=list(wb.get("allowed_extensions", [".safetensors", ".pt", ".pth"])),
            fp16_cache_ceiling_mb=float(wb.get("fp16_cache_ceiling_mb", 55.0)),
        ),
        paths=PathsConfig(**{k: str(pt[k]) for k in PathsConfig.__dataclass_fields__ if k in pt}),
        server=ServerConfig(host=str(sv.get("host", "127.0.0.1")), port=int(sv.get("port", 8765))),
        ffmpeg=FFmpegConfig(
            preferred_bin=str(ff.get("preferred_bin", "bin/ffmpeg.exe")),
            allow_imageio_ffmpeg=bool(ff.get("allow_imageio_ffmpeg", True)),
            allow_pure_python_fallback=bool(ff.get("allow_pure_python_fallback", True)),
        ),
        repo_root=repo_root,
    )


def load_config(path: Path | str | None = None, repo_root: Path | None = None) -> StudioConfig:
    """Load and validate studio_config.json."""
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    cfg_path = Path(path) if path is not None else (root / "configs" / "studio_config.json")
    if not cfg_path.is_absolute():
        cfg_path = (root / cfg_path).resolve()
    if not cfg_path.is_file():
        raise ConfigValidationError(f"Configuration file not found: {cfg_path}")
    try:
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ConfigValidationError(f"Invalid JSON in {cfg_path}: {exc}") from exc

    errors = validate_config(raw, repo_root=root)
    if errors:
        raise ConfigValidationError("Config validation failed: " + "; ".join(errors))
    return _build_config(raw, repo_root=root)


def save_config(cfg: StudioConfig, path: Path | str) -> Path:
    """Validate and atomically write StudioConfig to JSON."""
    payload = cfg.to_dict()
    errors = validate_config(payload, repo_root=cfg.repo_root)
    if errors:
        raise ConfigValidationError("Cannot save invalid config: " + "; ".join(errors))

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, dest)
    return dest
