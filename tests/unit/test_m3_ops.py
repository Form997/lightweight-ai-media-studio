"""Unit tests for M3 offline ops (frames, versions, backup/restore), root resolution, and CLI."""

from __future__ import annotations

import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest
import torch
from PIL import Image

from studio import cli
from studio.core.budget import MIB
from studio.core.config import ConfigValidationError, find_repo_root, load_config, save_config
from studio.core.manifest import sha256_file
from studio.core.offline import run_self_check
from studio.ops.backup import (
    BackupRestoreError,
    create_backup,
    restore_backup,
    verify_backup_archive,
)
from studio.ops.frames import (
    FrameEditorError,
    delete_frame,
    duplicate_frame,
    list_frames,
    render_frames,
    reorder_frames,
    replace_frame,
    save_project_timeline,
)
from studio.ops.versions import VersionSwitchError, activate_version, list_versions


def _setup_isolated_studio(tmp_path: Path, with_weights: bool = False) -> Path:
    real_root = find_repo_root()
    shutil.copytree(real_root / "configs", tmp_path / "configs")
    (tmp_path / "studio").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(real_root / "studio" / "__init__.py", tmp_path / "studio" / "__init__.py")
    (tmp_path / "sources").mkdir(parents=True, exist_ok=True)
    (tmp_path / "workspace" / "projects").mkdir(parents=True, exist_ok=True)
    (tmp_path / "backups").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts").mkdir(parents=True, exist_ok=True)
    (tmp_path / "data").mkdir(parents=True, exist_ok=True)
    (tmp_path / "README.md").write_text("# Temp Studio\n", encoding="utf-8")

    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")

    if with_weights:
        _create_dummy_versions(tmp_path)
    return tmp_path


def _write_tiny_pt(path: Path, seed_val: float) -> tuple[str, int, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    tensor = torch.full((4, 4), float(seed_val), dtype=torch.float32)
    torch.save({"weight": tensor}, path)
    return sha256_file(path), path.stat().st_size, 16


def _create_dummy_versions(root: Path) -> dict[str, dict[str, str]]:
    versions: dict[str, dict[str, str]] = {}
    reg_entries = []
    for ver, val in (("v1", 1.0), ("v2", 2.0)):
        vdir = root / "weights" / "versions" / ver
        sha, size_b, params = _write_tiny_pt(vdir / "cond_vocab.pt", val)
        sha_map = {"cond_vocab.pt": sha}
        versions[ver] = sha_map
        reg_entries.append(
            {
                "version": ver,
                "created_at_utc": "2026-11-28T00:00:00Z",
                "init_mode": "scratch",
                "seed": int(val),
                "dataset_sha256": "abc",
                "total_bytes": size_b,
                "total_mb": round(size_b / MIB, 4),
                "total_params": params,
                "weights_dir": f"weights/versions/{ver}",
                "sha256_map": sha_map,
                "parent_version": None,
                "metrics": {},
            }
        )
    (root / "weights").mkdir(parents=True, exist_ok=True)
    (root / "weights" / "registry.json").write_text(
        json.dumps({"schema_version": "1.0", "versions": reg_entries}, indent=2),
        encoding="utf-8",
    )
    cfg = load_config(repo_root=root)
    activate_version("v1", cfg=cfg)
    return versions


def _make_rgb_png(path: Path, color: tuple[int, int, int], size: tuple[int, int] = (64, 64)) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(path, format="PNG")
    return path


# --- Root resolution & offline self-check ---


def test_find_repo_root_precedence_and_self_check(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _setup_isolated_studio(tmp_path, with_weights=True)
    other = tmp_path / "other_cwd"
    other.mkdir()

    # 1. cwd walk-up resolves ws
    monkeypatch.delenv("STUDIO_ROOT", raising=False)
    monkeypatch.chdir(ws)
    assert find_repo_root() == ws.resolve()

    # 2. STUDIO_ROOT overrides cwd
    monkeypatch.chdir(other)
    monkeypatch.setenv("STUDIO_ROOT", str(ws))
    assert find_repo_root() == ws.resolve()

    # 3. Nonexistent STUDIO_ROOT fails loudly
    monkeypatch.setenv("STUDIO_ROOT", str(tmp_path / "missing_dir"))
    with pytest.raises(ConfigValidationError, match="STUDIO_ROOT"):
        find_repo_root()

    monkeypatch.setenv("STUDIO_ROOT", str(ws))
    ok, report = run_self_check()
    assert ok is True
    assert report["repo_root"] == str(ws.resolve())
    assert report["checks"]["presets"]["valid"] is True
    assert report["checks"]["active_manifest"]["valid"] is True


# --- Frame Editor (F11) ---


def test_frame_editor_cow_crud_reorder_render_and_guards(tmp_path: Path) -> None:
    ws = _setup_isolated_studio(tmp_path)
    cfg = load_config(repo_root=ws)
    proj_dir = ws / "workspace" / "projects" / "demo_proj"

    init_imgs = [
        Image.new("RGB", (128, 128), (200, 10, 10)),
        Image.new("RGB", (128, 128), (10, 200, 10)),
        Image.new("RGB", (128, 128), (10, 10, 200)),
    ]
    save_project_timeline(
        proj_dir,
        metadata={
            "project_id": "demo_proj",
            "preset": "ig_square_1_1",
            "width": 128,
            "height": 128,
            "fps": 6,
            "character_id_seed": 42,
            "scenery_mode": "far",
        },
        frame_images=init_imgs,
        source_mode="generate",
    )

    listed = list_frames("demo_proj", cfg=cfg)
    assert listed["integrity_verified"] is True
    assert listed["raw_frames_preserved"] is True
    assert len(listed["timeline"]["frames"]) == 3
    raw_f1_hash = sha256_file(proj_dir / "raw_frames" / "frame_0001.png")

    # Replace frame 2 with different size -> resized cleanly, raw_frames preserved
    rep_src = _make_rgb_png(tmp_path / "yellow.png", (240, 240, 0), size=(64, 96))
    rep_res = replace_frame("demo_proj", index=2, image_path=rep_src, cfg=cfg)
    assert rep_res["frame_count"] == 3
    assert rep_res["timeline"]["frames"][1]["source_mode"] == "edited"
    with Image.open(proj_dir / "frames" / "frame_0002.png") as im2:
        assert im2.size == (128, 128)
    assert sha256_file(proj_dir / "raw_frames" / "frame_0001.png") == raw_f1_hash

    # Corrupt replacement image rejects before mutating frames
    bad_img = tmp_path / "corrupt.png"
    bad_img.write_bytes(b"not a png")
    before_hash = sha256_file(proj_dir / "frames" / "frame_0001.png")
    with pytest.raises(FrameEditorError, match="Invalid replacement image"):
        replace_frame("demo_proj", index=1, image_path=bad_img, cfg=cfg)
    assert sha256_file(proj_dir / "frames" / "frame_0001.png") == before_hash

    # Duplicate frame 1 -> 4 frames
    dup_res = duplicate_frame("demo_proj", index=1, insert_at=2, cfg=cfg)
    assert dup_res["frame_count"] == 4

    # Reorder invalid permutation -> rejected
    with pytest.raises(FrameEditorError, match="permutation"):
        reorder_frames("demo_proj", order=[1, 2, 2, 4], cfg=cfg)

    # Reorder valid permutation
    reo_res = reorder_frames("demo_proj", order=[4, 3, 2, 1], cfg=cfg)
    assert [f["index"] for f in reo_res["timeline"]["frames"]] == [1, 2, 3, 4]

    # Delete frames down to 1, then refuse last delete
    delete_frame("demo_proj", index=4, cfg=cfg)
    delete_frame("demo_proj", index=3, cfg=cfg)
    delete_frame("demo_proj", index=2, cfg=cfg)
    with pytest.raises(FrameEditorError, match="last remaining frame"):
        delete_frame("demo_proj", index=1, cfg=cfg)

    # Render via pure-Python fallback
    rend = render_frames("demo_proj", force_fallback=True, cfg=cfg)
    assert rend["ok"] is True
    assert Path(rend["export"]["avi_path"]).is_file()
    assert Path(rend["export"]["gif_path"]).is_file()

    # Path traversal project_id rejected
    for bad_pid in ("", ".", "..", "../escape", "sub/dir"):
        with pytest.raises(FrameEditorError, match="Invalid project_id"):
            list_frames(bad_pid, cfg=cfg)


# --- Atomic Version Switching (F11) ---


def test_atomic_version_switch_and_failure_guards(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _setup_isolated_studio(tmp_path, with_weights=True)
    cfg = load_config(repo_root=ws)

    assert list_versions(cfg)["active_version"] == "v1"

    # Switch v1 -> v2
    res_v2 = activate_version("v2", cfg=cfg)
    assert res_v2["active_version"] == "v2"
    reg = json.loads((ws / "weights" / "registry.json").read_text(encoding="utf-8"))
    assert reg["active_version"] == "v2"
    assert [v["is_active"] for v in reg["versions"]] == [False, True]

    # Tampered v1 fails pre-switch without altering active v2
    v1_pt = ws / "weights" / "versions" / "v1" / "cond_vocab.pt"
    orig_v1_bytes = v1_pt.read_bytes()
    v1_pt.write_bytes(b"corrupted")
    with pytest.raises(VersionSwitchError, match="SHA-256 mismatch"):
        activate_version("v1", cfg=cfg)
    assert list_versions(cfg)["active_version"] == "v2"
    v1_pt.write_bytes(orig_v1_bytes)

    # Over-budget unregistered version fails before swap
    over_dir = ws / "weights" / "versions" / "v_over"
    over_dir.mkdir(parents=True, exist_ok=True)
    with (over_dir / "huge.pt").open("wb") as fh:
        fh.seek(111 * MIB)
        fh.write(b"\0")
    with pytest.raises(VersionSwitchError, match="budget"):
        activate_version("v_over", cfg=cfg, verify_params=False, require_registry=False)
    assert list_versions(cfg)["active_version"] == "v2"

    # Simulated post-switch validation failure rolls back cleanly to v2
    import studio.ops.versions as versions_mod

    monkeypatch.setattr(versions_mod, "validate_active_manifest", lambda *a, **kw: (False, ["boom"]))
    with pytest.raises(VersionSwitchError, match="Post-switch validation failed"):
        activate_version("v1", cfg=cfg)
    assert list_versions(cfg)["active_version"] == "v2"
    active_sha = sha256_file(ws / "weights" / "active" / "cond_vocab.pt")
    assert active_sha == sha256_file(ws / "weights" / "versions" / "v2" / "cond_vocab.pt")


# --- Backup & Restore (F11) ---


def test_backup_restore_dry_run_zipslip_and_rollback(tmp_path: Path) -> None:
    ws = _setup_isolated_studio(tmp_path, with_weights=True)
    cfg = load_config(repo_root=ws)

    # Create ignored artifacts that must NOT enter backup
    (ws / ".venv" / "Scripts").mkdir(parents=True, exist_ok=True)
    (ws / ".venv" / "Scripts" / "python.exe").write_bytes(b"exe")
    (ws / "studio" / "__pycache__").mkdir(parents=True, exist_ok=True)
    (ws / "studio" / "__pycache__" / "x.pyc").write_bytes(b"pyc")
    (ws / "backups" / "old.zip").write_bytes(b"old")

    archive_path = ws / "backups" / "snap_1.zip"
    b_res = create_backup(archive_path, cfg=cfg)
    assert b_res["ok"] is True
    assert archive_path.is_file()

    ver_res = verify_backup_archive(archive_path)
    assert ver_res["ok"] is True
    assert all(not f.startswith(("backups/", ".venv/", ".git/")) for f in ver_res["files"])
    assert all("__pycache__" not in f for f in ver_res["files"])

    # Corrupt README.md and delete a file, test --dry-run does ZERO mutations
    (ws / "README.md").write_text("CORRUPTED\n", encoding="utf-8")
    dry = restore_backup(archive_path, dry_run=True, cfg=cfg)
    assert dry["dry_run"] is True
    assert (ws / "README.md").read_text(encoding="utf-8") == "CORRUPTED\n"
    assert not list((ws / "backups").glob("auto_pre_restore_*"))

    # Live restore restores original file and creates auto_pre_restore_<ts>/
    restored = restore_backup(archive_path, dry_run=False, cfg=cfg)
    assert restored["ok"] is True
    assert restored["post_restore_offline_ok"] is True
    assert (ws / "README.md").read_text(encoding="utf-8") == "# Temp Studio\n"
    assert len(list((ws / "backups").glob("auto_pre_restore_*"))) == 1

    # ZipSlip rejection
    evil_zip = tmp_path / "evil_slip.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../evil.txt", "pwn")
    with pytest.raises(BackupRestoreError, match="Path traversal"):
        verify_backup_archive(evil_zip)

    win_zip = tmp_path / "evil_drive.zip"
    with zipfile.ZipFile(win_zip, "w") as zf:
        zf.writestr("C:/evil.txt", "pwn")
    with pytest.raises(BackupRestoreError, match="Drive prefix"):
        verify_backup_archive(win_zip)

    sym_zip = tmp_path / "evil_symlink.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("README.md")
        zi.external_attr = (0o120777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(BackupRestoreError, match="Symlink"):
        verify_backup_archive(sym_zip)

    # Tampered member checksum rejected
    tampered_zip = tmp_path / "tampered.zip"
    shutil.copyfile(archive_path, tampered_zip)
    with zipfile.ZipFile(tampered_zip, "a") as zf:
        zf.writestr("README.md", "TAMPERED")
    with pytest.raises(BackupRestoreError, match="Duplicate|mismatch"):
        restore_backup(tampered_zip, dry_run=False, cfg=cfg)


# --- CLI integration with --root (before & after subcommand) ---


def test_cli_m3_ops_and_root_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    ws = _setup_isolated_studio(tmp_path, with_weights=True)
    save_project_timeline(
        ws / "workspace" / "projects" / "cli_proj",
        metadata={
            "project_id": "cli_proj",
            "preset": "ig_square_1_1",
            "width": 64,
            "height": 64,
            "fps": 6,
            "character_id_seed": 7,
            "scenery_mode": "near",
        },
        frame_images=[Image.new("RGB", (64, 64), (100, 120, 140)), Image.new("RGB", (64, 64), (120, 140, 160))],
    )

    # --root before subcommand
    assert cli.main(["--root", str(ws), "verify-offline"]) == 0
    v_out = json.loads(capsys.readouterr().out)
    assert v_out["ok"] is True

    # --root after subcommand
    assert cli.main(["activate-version", "--root", str(ws), "--version", "v2"]) == 0
    a_out = json.loads(capsys.readouterr().out)
    assert a_out["active_version"] == "v2"

    assert cli.main(["edit-frames", "--root", str(ws), "--project", "cli_proj", "--action", "reorder", "--order", "2", "1"]) == 0
    e_out = json.loads(capsys.readouterr().out)
    assert e_out["ok"] is True

    b_zip = ws / "backups" / "cli_backup.zip"
    assert cli.main(["backup", "--root", str(ws), "--out", str(b_zip)]) == 0
    b_out = json.loads(capsys.readouterr().out)
    assert b_out["ok"] is True

    assert cli.main(["restore", "--root", str(ws), "--archive", str(b_zip), "--dry-run"]) == 0
    r_out = json.loads(capsys.readouterr().out)
    assert r_out["dry_run"] is True


def test_activate_version_rejects_unlisted_weight_files_and_cli_rejects_blank_paths(tmp_path: Path) -> None:
    ws = _setup_isolated_studio(tmp_path, with_weights=True)
    cfg = load_config(repo_root=ws)

    # Ensure active version is v2
    assert activate_version("v2", cfg=cfg)["active_version"] == "v2"
    v2_active_sha = sha256_file(ws / "weights" / "active" / "cond_vocab.pt")

    # Place an unlisted .pt file inside registered version v1 (within budget)
    sneaky = ws / "weights" / "versions" / "v1" / "sneaky_extra.pt"
    sneaky.write_bytes(b"extra!")
    with pytest.raises(VersionSwitchError, match="Unlisted weight file"):
        activate_version("v1", cfg=cfg, verify_params=False)

    # weights/active/ must remain untouched at v2 without sneaky_extra.pt
    assert list_versions(cfg)["active_version"] == "v2"
    assert not (ws / "weights" / "active" / "sneaky_extra.pt").exists()
    assert sha256_file(ws / "weights" / "active" / "cond_vocab.pt") == v2_active_sha

    # _resolve_cli_path rejects empty/whitespace strings
    for blank in ("", "   ", "\t"):
        with pytest.raises(ValueError, match="empty or whitespace"):
            cli._resolve_cli_path(blank, ws)

