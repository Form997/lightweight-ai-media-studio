"""Unified CLI entry point for Lightweight Multimodal Studio."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from studio.core.budget import WeightBudgetAuditor
from studio.core.config import find_repo_root, load_config
from studio.core.offline import run_self_check
from studio.data.check_code_originality import check_code_originality
from studio.data.prepare_data import prepare_dataset
from studio.data.verify_sources import verify_manifest


_COMMAND_SPECS: tuple[tuple[str, str, tuple[tuple[str, dict[str, object]], ...]], ...] = (
    (
        "verify-sources",
        "Verify legal source manifest & receipts",
        (
            ("--manifest", {"default": "sources/manifest.json"}),
            ("--offline", {"action": "store_true"}),
            ("--online-check", {"action": "store_true"}),
        ),
    ),
    (
        "check-originality",
        "Run AST/5-gram clean-room check",
        (
            ("--src", {"default": "studio/"}),
            ("--ref-dir", {"default": "sources/reference_signatures"}),
        ),
    ),
    (
        "prepare-data",
        "Deterministically prepare verified dataset",
        (
            ("--manifest", {"default": "sources/manifest.json"}),
            ("--out", {"default": "data/processed/v1"}),
            ("--seed", {"type": int, "default": 42}),
            ("--version", {"default": "v1"}),
        ),
    ),
    (
        "train-scratch",
        "Train modules from scratch on verified dataset and register weights",
        (
            ("--data", {"default": "data/processed/v1"}),
            ("--modules", {"default": "all"}),
            ("--seed", {"type": int, "default": 42}),
            ("--epochs", {"type": int, "default": 2}),
            ("--out-version", {"default": "v1"}),
            ("--parent-version", {"default": None}),
            ("--init-mode", {"default": "scratch"}),
            ("--batch-size", {"type": int, "default": 2}),
            ("--lr", {"type": float, "default": 3e-4}),
            ("--promote", {"action": "store_true"}),
        ),
    ),
    (
        "audit-weights",
        "Audit model weight directory against ~100 MiB budget",
        (
            ("--weights-dir", {"default": "weights/active"}),
            ("--count-params", {"action": "store_true"}),
            ("--require-non-empty", {"action": "store_true"}),
        ),
    ),
    (
        "verify-offline",
        "Verify offline mode, thread cap, URLs, and FFmpeg",
        (),
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="studio.cli",
        description="Lightweight Multimodal Studio CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd_name, cmd_help, cmd_args in _COMMAND_SPECS:
        sub_p = sub.add_parser(cmd_name, help=cmd_help)
        for flag, kwargs in cmd_args:
            sub_p.add_argument(flag, **kwargs)  # type: ignore[arg-type]
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    root = find_repo_root()

    if args.command == "verify-sources":
        report = verify_manifest(
            manifest_path=args.manifest,
            offline=bool(args.offline),
            online_check=bool(args.online_check),
            repo_root=root,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 2

    if args.command == "check-originality":
        report = check_code_originality(
            src_dir=args.src,
            ref_dir=args.ref_dir,
            repo_root=root,
        )
        print(json.dumps(report, indent=2))
        return 0 if report["ok"] else 2

    if args.command == "prepare-data":
        fp = prepare_dataset(
            manifest_path=args.manifest,
            out_dir=args.out,
            seed=int(args.seed),
            version=str(args.version),
            repo_root=root,
            offline=True,
        )
        print(json.dumps(fp, indent=2))
        return 0

    if args.command == "train-scratch":
        from studio.train.train_from_scratch import run_scratch_training

        cfg = load_config(repo_root=root)
        summary = run_scratch_training(
            data_dir=args.data,
            modules=args.modules,
            seed=int(args.seed),
            epochs=int(args.epochs),
            out_version=str(args.out_version),
            parent_version=args.parent_version,
            init_mode=str(args.init_mode),
            batch_size=int(args.batch_size),
            lr=float(args.lr),
            promote=bool(args.promote),
            config=cfg,
        )
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0 if summary.get("ok") else 2

    if args.command == "audit-weights":
        cfg = load_config(repo_root=root)
        auditor = WeightBudgetAuditor(
            target_mb=cfg.weight_budget.target_mb,
            hard_ceiling_mb=cfg.weight_budget.hard_ceiling_mb,
            max_total_params=cfg.weight_budget.max_total_params,
            allowed_extensions=tuple(cfg.weight_budget.allowed_extensions),
            require_non_empty=bool(args.require_non_empty),
        )
        wdir = Path(args.weights_dir)
        if not wdir.is_absolute():
            wdir = root / wdir
        report = auditor.audit_directory(wdir, count_params=bool(args.count_params))
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.within_budget else 2

    if args.command == "verify-offline":
        ok, report = run_self_check(repo_root=root)
        print(json.dumps(report, indent=2))
        return 0 if ok else 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
