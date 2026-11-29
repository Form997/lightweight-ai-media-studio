"""Model weight disk and parameter budget auditor (~100 MiB target, <=110 MiB hard ceiling)."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MIB = 1024 * 1024


class WeightBudgetExceededError(RuntimeError):
    """Raised when total weight size or parameter count exceeds configured limits."""


@dataclass(frozen=True)
class WeightFileRecord:
    rel_path: str
    size_bytes: int
    size_mb: float
    param_count: int | None = None


@dataclass
class WeightBudgetReport:
    weights_dir: str
    total_bytes: int
    total_mb: float
    total_params: int | None
    target_mb: float
    hard_ceiling_mb: float
    max_total_params: int
    within_target: bool
    within_budget: bool
    files: list[WeightFileRecord] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights_dir": self.weights_dir,
            "total_bytes": self.total_bytes,
            "total_mb": self.total_mb,
            "total_params": self.total_params,
            "target_mb": self.target_mb,
            "hard_ceiling_mb": self.hard_ceiling_mb,
            "max_total_params": self.max_total_params,
            "within_target": self.within_target,
            "within_budget": self.within_budget,
            "files": [asdict(f) for f in self.files],
            "violations": list(self.violations),
        }


class WeightBudgetAuditor:
    """Enforces the ~100 MiB target / 110 MiB hard ceiling across weight files and modules."""

    def __init__(
        self,
        target_mb: float = 100.0,
        hard_ceiling_mb: float = 110.0,
        max_total_params: int = 27_500_000,
        allowed_extensions: tuple[str, ...] = (".safetensors", ".pt", ".pth"),
        require_non_empty: bool = False,
    ) -> None:
        if hard_ceiling_mb <= 0 or target_mb <= 0 or target_mb > hard_ceiling_mb:
            raise ValueError("Invalid budget bounds: require 0 < target_mb <= hard_ceiling_mb")
        if max_total_params <= 0:
            raise ValueError("max_total_params must be > 0")
        self.target_mb = float(target_mb)
        self.hard_ceiling_mb = float(hard_ceiling_mb)
        self.max_total_params = int(max_total_params)
        self.allowed_extensions = tuple(ext.lower() for ext in allowed_extensions)
        self.require_non_empty = bool(require_non_empty)

    @staticmethod
    def _count_params_from_file(path: Path) -> int | None:
        suffix = path.suffix.lower()
        if suffix == ".safetensors":
            try:
                file_size = path.stat().st_size
                if file_size < 8:
                    return None
                with path.open("rb") as fh:
                    header_len = struct.unpack("<Q", fh.read(8))[0]
                    if header_len == 0 or header_len > file_size - 8 or header_len > 100 * 1024 * 1024:
                        return None
                    header = json.loads(fh.read(header_len).decode("utf-8"))
                if not isinstance(header, dict):
                    return None
                total = 0
                found_tensor = False
                for key, meta in header.items():
                    if key == "__metadata__":
                        continue
                    if not (isinstance(meta, dict) and isinstance(meta.get("shape"), list)):
                        return None
                    shape = meta["shape"]
                    if any(isinstance(dim, bool) or not isinstance(dim, int) or dim < 0 for dim in shape):
                        return None
                    found_tensor = True
                    total += math.prod(shape)
                return total if found_tensor else None
            except (OSError, struct.error, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
                return None
        if suffix in (".pt", ".pth"):
            try:
                import torch

                obj = torch.load(path, map_location="cpu", weights_only=True)
                if isinstance(obj, dict):
                    if "state_dict" in obj and isinstance(obj["state_dict"], dict):
                        obj = obj["state_dict"]
                    total = 0
                    for val in obj.values():
                        if hasattr(val, "numel"):
                            total += int(val.numel())
                    return total
            except Exception:
                return None
        return None

    def audit_directory(
        self,
        weights_dir: Path | str,
        count_params: bool = False,
        require_non_empty: bool | None = None,
    ) -> WeightBudgetReport:
        root = Path(weights_dir)
        non_empty_req = self.require_non_empty if require_non_empty is None else require_non_empty
        violations: list[str] = []
        records: list[WeightFileRecord] = []
        total_bytes = 0
        counted_params: int | None = 0 if count_params else None
        known_params = 0
        has_uncountable = False
        uncountable_files: list[str] = []

        if not root.exists():
            if non_empty_req:
                violations.append(f"Weights directory does not exist: {root}")
        else:
            for item in sorted(root.rglob("*")):
                if not item.is_file():
                    continue
                if item.suffix.lower() not in self.allowed_extensions:
                    continue
                size_b = item.stat().st_size
                total_bytes += size_b
                rel_path = item.relative_to(root).as_posix()
                p_count = self._count_params_from_file(item) if count_params else None
                if count_params:
                    if p_count is None:
                        has_uncountable = True
                        uncountable_files.append(rel_path)
                    else:
                        known_params += p_count
                records.append(
                    WeightFileRecord(
                        rel_path=rel_path,
                        size_bytes=size_b,
                        size_mb=round(size_b / MIB, 4),
                        param_count=p_count,
                    )
                )
            if count_params:
                counted_params = None if (records and has_uncountable) else known_params
            if non_empty_req and not records:
                violations.append(f"No weight files found in {root}")

        target_bytes = int(self.target_mb * MIB)
        ceiling_bytes = int(self.hard_ceiling_mb * MIB)
        total_mb = round(total_bytes / MIB, 4)
        within_target = total_bytes <= target_bytes
        within_budget = total_bytes <= ceiling_bytes

        if total_bytes > ceiling_bytes:
            violations.append(
                f"Total weight size {total_bytes} bytes ({total_bytes / MIB:.6f} MiB) "
                f"exceeds hard ceiling {ceiling_bytes} bytes ({self.hard_ceiling_mb:.4f} MiB)"
            )
        if count_params and uncountable_files:
            within_budget = False
            for rel_path in uncountable_files:
                violations.append(f"Uncountable/corrupt weight file: {rel_path}")
        if count_params and known_params > self.max_total_params:
            within_budget = False
            violations.append(
                f"Total parameter count {known_params} exceeds ceiling {self.max_total_params}"
            )
        if violations:
            within_budget = False

        if counted_params is None:
            manifest_candidate = root.parent / "active_manifest.json"
            if manifest_candidate.is_file():
                try:
                    m_obj = json.loads(manifest_candidate.read_text(encoding="utf-8"))
                    if isinstance(m_obj.get("total_params"), int):
                        counted_params = int(m_obj["total_params"])
                except Exception:
                    pass

        return WeightBudgetReport(
            weights_dir=str(root),
            total_bytes=total_bytes,
            total_mb=total_mb,
            total_params=counted_params,
            target_mb=self.target_mb,
            hard_ceiling_mb=self.hard_ceiling_mb,
            max_total_params=self.max_total_params,
            within_target=within_target and len(violations) == 0,
            within_budget=within_budget,
            files=records,
            violations=violations,
        )

    def audit_models(self, models: dict[str, Any]) -> dict[str, Any]:
        """Count parameters and estimated FP32 MiB across in-memory PyTorch modules."""
        per_module: dict[str, dict[str, Any]] = {}
        total_params = 0
        total_bytes = 0
        for name, mod in models.items():
            params = sum(int(p.numel()) for p in mod.parameters())
            nbytes = sum(int(p.numel()) * int(p.element_size()) for p in mod.parameters())
            total_params += params
            total_bytes += nbytes
            per_module[name] = {
                "params": params,
                "fp32_mb": round(nbytes / MIB, 4),
            }

        target_bytes = int(self.target_mb * MIB)
        ceiling_bytes = int(self.hard_ceiling_mb * MIB)
        total_mb = round(total_bytes / MIB, 4)
        within_budget = (
            total_params <= self.max_total_params and total_bytes <= ceiling_bytes
        )
        return {
            "total_params": total_params,
            "total_bytes": total_bytes,
            "total_mb": total_mb,
            "max_total_params": self.max_total_params,
            "hard_ceiling_mb": self.hard_ceiling_mb,
            "within_target": total_bytes <= target_bytes and total_params <= self.max_total_params,
            "within_budget": within_budget,
            "modules": per_module,
        }

    def assert_within_budget(self, report: WeightBudgetReport) -> None:
        if not report.within_budget:
            detail = "; ".join(report.violations) if report.violations else "Weight budget exceeded"
            raise WeightBudgetExceededError(detail)
