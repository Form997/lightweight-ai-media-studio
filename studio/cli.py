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
        "Verify offline mode, thread cap, URLs, presets, active manifest, and FFmpeg",
        (),
    ),
    (
        "run-image",
        "Run dual-mode image pipeline (generate or input)",
        (
            ("--mode", {"choices": ("generate", "input"), "default": "generate"}),
            ("--prompt", {"default": ""}),
            ("--input-paths", {"nargs": "+", "default": None}),
            ("--character-ref", {"default": None}),
            ("--character-seed", {"type": int, "default": None}),
            ("--scenery", {"choices": ("none", "near", "mid", "far", "custom"), "default": "none"}),
            ("--scenery-text", {"default": ""}),
            ("--count", {"type": int, "default": 1}),
            ("--action", {"choices": ("restyle", "blend", "extract-char", "upscale"), "default": "restyle"}),
            ("--strength", {"type": float, "default": 0.75}),
            ("--steps", {"type": int, "default": 12}),
            ("--guidance-scale", {"type": float, "default": 2.0}),
            ("--seed", {"type": int, "default": 42}),
            ("--width", {"type": int, "default": None}),
            ("--height", {"type": int, "default": None}),
            ("--upscale-factor", {"type": int, "default": 1}),
            ("--out", {"default": "workspace/projects/image_out"}),
        ),
    ),
    (
        "run-video",
        "Run dual-mode video pipeline with locked character identity and scenery",
        (
            ("--mode", {"choices": ("generate", "input"), "default": "generate"}),
            ("--prompt", {"default": ""}),
            ("--input-paths", {"nargs": "+", "default": None}),
            ("--character-ref", {"default": None}),
            ("--character-seed", {"type": int, "default": None}),
            ("--scenery", {"choices": ("none", "near", "mid", "far", "custom"), "default": "none"}),
            ("--scenery-text", {"default": ""}),
            ("--preset", {"default": "vertical_9_16"}),
            ("--frames", {"type": int, "default": 8}),
            ("--fps", {"type": int, "default": None}),
            ("--seed", {"type": int, "default": 42}),
            ("--project", {"default": "video_project"}),
            ("--interpolate-factor", {"type": int, "choices": (1, 2, 4), "default": 1}),
            ("--align-palette", {"action": "store_true"}),
            ("--motion-scale", {"type": float, "default": 1.0}),
            ("--steps", {"type": int, "default": 8}),
            ("--high-quality", {"action": "store_true"}),
            ("--fit-mode", {"choices": ("pad", "crop"), "default": "pad"}),
            ("--force-fallback", {"action": "store_true"}),
            ("--audio", {"default": None}),
            ("--out", {"default": None}),
        ),
    ),
    (
        "run-music",
        "Run dual-mode music/audio pipeline",
        (
            ("--mode", {"choices": ("generate", "input"), "default": "generate"}),
            ("--prompt", {"default": ""}),
            ("--input-paths", {"nargs": "+", "default": None}),
            ("--bpm", {"type": float, "default": 120.0}),
            ("--duration-sec", {"type": float, "default": 4.0}),
            ("--seed", {"type": int, "default": 42}),
            ("--preset", {"default": "audio_master"}),
            ("--output-format", {"choices": ("wav", "aac", "m4a", "mp3"), "default": "wav"}),
            ("--trim-start", {"type": float, "default": 0.0}),
            ("--trim-end", {"type": float, "default": None}),
            ("--loop", {"action": "store_true"}),
            ("--beat-sync", {"action": "store_true"}),
            ("--no-normalize", {"action": "store_true"}),
            ("--restyle-strength", {"type": float, "default": 0.0}),
            ("--force-fallback", {"action": "store_true"}),
            ("--out", {"default": "workspace/projects/music_out"}),
        ),
    ),
    (
        "edit-frames",
        "Inspect, edit, or render project frame timeline",
        (
            ("--project", {"required": True}),
            ("--action", {"choices": ("list", "replace", "duplicate", "delete", "reorder", "render"), "required": True}),
            ("--index", {"type": int, "default": None}),
            ("--insert-at", {"type": int, "default": None}),
            ("--src", {"dest": "image", "default": None}),
            ("--image", {"default": None}),
            ("--order", {"nargs": "+", "default": None}),
            ("--out", {"default": None}),
            ("--preset", {"default": None}),
            ("--fps", {"type": int, "default": None}),
            ("--audio", {"default": None}),
            ("--high-quality", {"action": "store_true"}),
            ("--force-fallback", {"action": "store_true"}),
        ),
    ),
    (
        "activate-version",
        "Atomically switch active model weights to a registered version",
        (
            ("--version", {"required": True}),
            ("--no-verify-params", {"action": "store_true"}),
        ),
    ),
    (
        "backup",
        "Create a verified deterministic offline backup ZIP",
        (
            ("--out", {"default": None}),
            ("--include-binaries", {"action": "store_true"}),
        ),
    ),
    (
        "restore",
        "Verify and restore a backup ZIP (with --dry-run and auto-pre-restore snapshot)",
        (
            ("--archive", {"required": True}),
            ("--dry-run", {"action": "store_true"}),
        ),
    ),
    (
        "serve",
        "Start offline loopback Web UI and JSON API server",
        (
            ("--host", {"default": "127.0.0.1"}),
            ("--port", {"type": int, "default": 8765}),
            ("--no-open", {"action": "store_true"}),
            ("--lan", {"action": "store_true", "help": "Allow devices on the same Wi-Fi LAN (Android/iOS) to access the Web UI"}),
        ),
    ),
)


def _resolve_cli_path(raw_path: str | None, root: Path) -> Path | None:
    if raw_path is None:
        return None
    if not str(raw_path).strip():
        raise ValueError("CLI path argument must not be empty or whitespace-only.")
    p = Path(raw_path)
    return p if p.is_absolute() else (root / p)


def _parse_order_tokens(tokens: list[str] | None) -> list[int]:
    if not tokens:
        raise ValueError("--order is required for reorder action.")
    parsed: list[int] = []
    for tok in tokens:
        for part in str(tok).split(","):
            s = part.strip()
            if s:
                parsed.append(int(s))
    return parsed


def build_parser() -> argparse.ArgumentParser:
    root_parent = argparse.ArgumentParser(add_help=False)
    root_parent.add_argument(
        "--root",
        default=argparse.SUPPRESS,
        help="Optional workspace/repository root path",
    )

    parser = argparse.ArgumentParser(
        prog="studio.cli",
        description="Lightweight Multimodal Studio CLI",
    )
    parser.add_argument(
        "--root",
        default=None,
        help="Optional workspace/repository root path",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd_name, cmd_help, cmd_args in _COMMAND_SPECS:
        sub_p = sub.add_parser(cmd_name, help=cmd_help, parents=[root_parent])
        for flag, kwargs in cmd_args:
            sub_p.add_argument(flag, **kwargs)  # type: ignore[arg-type]
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    explicit_root = getattr(args, "root", None)
    root = Path(explicit_root).expanduser().resolve() if explicit_root else find_repo_root()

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
        wdir = _resolve_cli_path(args.weights_dir, root)
        assert wdir is not None
        report = auditor.audit_directory(wdir, count_params=bool(args.count_params))
        print(json.dumps(report.to_dict(), indent=2))
        return 0 if report.within_budget else 2

    if args.command == "verify-offline":
        ok, report = run_self_check(repo_root=root)
        print(json.dumps(report, indent=2))
        return 0 if ok else 2

    if args.command == "run-image":
        from studio.pipeline.image import run_image_pipeline

        cfg = load_config(repo_root=root)
        in_paths = [_resolve_cli_path(p, root) for p in args.input_paths] if args.input_paths else None
        char_ref = args.character_ref
        if char_ref is not None and not str(char_ref).lstrip("-").isdigit():
            cand = _resolve_cli_path(str(char_ref), root)
            if cand is not None and cand.exists():
                char_ref = str(cand)
        res = run_image_pipeline(
            mode=args.mode,
            prompt=args.prompt,
            input_paths=[p for p in in_paths if p is not None] if in_paths else None,
            character_ref=char_ref,
            character_seed=args.character_seed,
            scenery=args.scenery,
            scenery_text=args.scenery_text,
            count=int(args.count),
            action=args.action,
            strength=float(args.strength),
            steps=int(args.steps),
            guidance_scale=float(args.guidance_scale),
            seed=int(args.seed),
            width=args.width,
            height=args.height,
            upscale_factor=int(args.upscale_factor),
            out_dir=_resolve_cli_path(args.out, root),
            config=cfg,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "run-video":
        from studio.pipeline.video import run_video_pipeline

        cfg = load_config(repo_root=root)
        in_paths = [_resolve_cli_path(p, root) for p in args.input_paths] if args.input_paths else None
        char_ref = args.character_ref
        if char_ref is not None and not str(char_ref).lstrip("-").isdigit():
            cand = _resolve_cli_path(str(char_ref), root)
            if cand is not None and cand.exists():
                char_ref = str(cand)
        res = run_video_pipeline(
            mode=args.mode,
            prompt=args.prompt,
            input_paths=[p for p in in_paths if p is not None] if in_paths else None,
            character_ref=char_ref,
            character_seed=args.character_seed,
            scenery=args.scenery,
            scenery_text=args.scenery_text,
            preset=args.preset,
            frames=int(args.frames),
            fps=args.fps,
            seed=int(args.seed),
            project_id=args.project,
            interpolate_factor=int(args.interpolate_factor),
            align_palette=bool(args.align_palette),
            motion_scale=float(args.motion_scale),
            steps=int(args.steps),
            draft=not bool(args.high_quality),
            fit_mode=args.fit_mode,
            force_fallback=bool(args.force_fallback),
            audio_path=_resolve_cli_path(args.audio, root),
            out_dir=_resolve_cli_path(args.out, root),
            config=cfg,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "run-music":
        from studio.pipeline.music import run_music_pipeline

        cfg = load_config(repo_root=root)
        in_paths = [_resolve_cli_path(p, root) for p in args.input_paths] if args.input_paths else None
        res = run_music_pipeline(
            mode=args.mode,
            prompt=args.prompt,
            input_paths=[p for p in in_paths if p is not None] if in_paths else None,
            bpm=float(args.bpm),
            duration_sec=float(args.duration_sec),
            seed=int(args.seed),
            preset=args.preset,
            output_format=args.output_format,
            trim_start=float(args.trim_start),
            trim_end=args.trim_end,
            loop=bool(args.loop),
            beat_sync=bool(args.beat_sync),
            normalize=not bool(args.no_normalize),
            restyle_strength=float(args.restyle_strength),
            force_fallback=bool(args.force_fallback),
            out_dir=_resolve_cli_path(args.out, root),
            config=cfg,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "edit-frames":
        from studio.ops.frames import (
            delete_frame,
            duplicate_frame,
            list_frames,
            render_frames,
            reorder_frames,
            replace_frame,
        )

        cfg = load_config(repo_root=root)
        act = args.action
        if act == "list":
            res = list_frames(args.project, cfg=cfg)
        elif act == "replace":
            if args.index is None or not args.image:
                raise SystemExit("edit-frames --action replace requires --index and --image")
            img_p = _resolve_cli_path(args.image, root)
            assert img_p is not None
            res = replace_frame(args.project, index=int(args.index), image_path=img_p, cfg=cfg)
        elif act == "duplicate":
            if args.index is None:
                raise SystemExit("edit-frames --action duplicate requires --index")
            res = duplicate_frame(args.project, index=int(args.index), insert_at=args.insert_at, cfg=cfg)
        elif act == "delete":
            if args.index is None:
                raise SystemExit("edit-frames --action delete requires --index")
            res = delete_frame(args.project, index=int(args.index), cfg=cfg)
        elif act == "reorder":
            order_list = _parse_order_tokens(args.order)
            res = reorder_frames(args.project, order=order_list, cfg=cfg)
        elif act == "render":
            res = render_frames(
                args.project,
                out_path=_resolve_cli_path(args.out, root),
                preset=args.preset,
                fps=args.fps,
                audio_path=_resolve_cli_path(args.audio, root),
                draft=not bool(args.high_quality),
                force_fallback=bool(args.force_fallback),
                cfg=cfg,
            )
        else:
            return 1
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "activate-version":
        from studio.ops.versions import activate_version

        cfg = load_config(repo_root=root)
        res = activate_version(
            version=args.version,
            cfg=cfg,
            verify_params=not bool(args.no_verify_params),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "backup":
        from studio.ops.backup import create_backup

        cfg = load_config(repo_root=root)
        res = create_backup(
            out_path=_resolve_cli_path(args.out, root),
            cfg=cfg,
            include_binaries=bool(args.include_binaries),
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "restore":
        from studio.ops.backup import restore_backup

        cfg = load_config(repo_root=root)
        arch = _resolve_cli_path(args.archive, root)
        assert arch is not None
        res = restore_backup(
            archive_path=arch,
            dry_run=bool(args.dry_run),
            cfg=cfg,
        )
        print(json.dumps(res, indent=2))
        return 0 if res.get("ok") else 2

    if args.command == "serve":
        from studio.core.offline import OfflineViolationError, is_loopback_host
        from studio.server.app import run_server

        cfg = load_config(repo_root=root)
        allow_lan = bool(getattr(args, "lan", False))
        bind_host = "0.0.0.0" if allow_lan else str(args.host)
        if cfg.runtime.offline_mode and not is_loopback_host(bind_host) and not allow_lan:
            raise OfflineViolationError(
                f"Refusing non-loopback host '{bind_host}' while offline_mode=true."
            )
        run_server(
            host=bind_host,
            port=int(args.port),
            repo_root=root,
            open_browser=not bool(args.no_open),
            allow_lan=allow_lan,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
