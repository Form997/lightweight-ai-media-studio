"""Unit tests for M2 scratch training, evaluation, registration, and CLI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from studio import cli
from studio.core.config import find_repo_root, load_config, save_config
from studio.core.manifest import load_active_manifest, load_registry, validate_active_manifest
from studio.core.offline import is_offline_mode
from studio.train.train_from_scratch import run_scratch_training, verify_processed_dataset


def _make_temp_workspace_cfg(tmp_path: Path, real_root: Path):
    shutil.copytree(real_root / "configs", tmp_path / "configs")
    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")
    return cfg


def test_rejects_non_scratch_and_pretrained_checkpoint(tmp_path: Path) -> None:
    real_root = find_repo_root()
    cfg = _make_temp_workspace_cfg(tmp_path, real_root)
    with pytest.raises(ValueError, match="scratch"):
        run_scratch_training(
            data_dir=real_root / "data" / "processed" / "v1",
            modules="cond_vocab",
            init_mode="finetune",
            config=cfg,
        )
    with pytest.raises(ValueError, match="Pretrained"):
        run_scratch_training(
            data_dir=real_root / "data" / "processed" / "v1",
            modules="cond_vocab",
            init_mode="scratch",
            pretrained_checkpoint="weights/active/cond_vocab.pt",
            config=cfg,
        )


def test_dataset_fingerprint_verification(tmp_path: Path) -> None:
    real_root = find_repo_root()
    real_data = real_root / "data" / "processed" / "v1"
    fp = verify_processed_dataset(real_data)
    assert fp["file_count"] == 16

    tampered = tmp_path / "data_copy"
    shutil.copytree(real_data, tampered)
    (tampered / "metadata.json").write_text('{"tampered": true}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_processed_dataset(tampered)


def test_deterministic_repeatability_and_registration(tmp_path: Path) -> None:
    real_root = find_repo_root()
    real_data = real_root / "data" / "processed" / "v1"

    ws_a = tmp_path / "ws_a"
    ws_b = tmp_path / "ws_b"
    cfg_a = _make_temp_workspace_cfg(ws_a, real_root)
    cfg_b = _make_temp_workspace_cfg(ws_b, real_root)

    res_a = run_scratch_training(
        data_dir=real_data,
        modules="cond_vocab,scenery_depth",
        seed=42,
        epochs=1,
        out_version="v1",
        init_mode="scratch",
        promote=True,
        config=cfg_a,
    )
    res_b = run_scratch_training(
        data_dir=real_data,
        modules="cond_vocab,scenery_depth",
        seed=42,
        epochs=1,
        out_version="v1",
        init_mode="scratch",
        promote=True,
        config=cfg_b,
    )

    assert res_a["ok"] is True
    assert res_a["offline_mode"] is True
    assert res_a["after_metrics"] == res_b["after_metrics"]
    assert res_a["active_manifest"]["sha256_map"] == res_b["active_manifest"]["sha256_map"]

    # Second version registration with parent_version="v1"
    res_v2 = run_scratch_training(
        data_dir=real_data,
        modules="cond_vocab,scenery_depth",
        seed=77,
        epochs=1,
        out_version="v2",
        parent_version="v1",
        init_mode="scratch",
        promote=True,
        config=cfg_a,
    )
    assert res_v2["ok"] is True
    assert res_v2["active_manifest"]["sha256_map"] != res_a["active_manifest"]["sha256_map"]

    reg = load_registry(ws_a / "weights" / "registry.json")
    assert [v["version"] for v in reg["versions"]] == ["v1", "v2"]
    assert reg["versions"][1]["parent_version"] == "v1"

    comp = json.loads((ws_a / "weights" / "comparison_log.json").read_text(encoding="utf-8"))
    assert len(comp["comparisons"]) == 2
    assert comp["comparisons"][1]["baseline"] == "version:v1"

    changelog = (ws_a / "weights" / "CHANGELOG_VN.md").read_text(encoding="utf-8")
    assert "Phiên bản `v1`" in changelog and "Phiên bản `v2`" in changelog

    manifest = load_active_manifest(ws_a / "weights" / "active_manifest.json")
    ok, errs = validate_active_manifest(manifest, base_dir=ws_a)
    assert ok is True, f"Manifest errors: {errs}"


def test_cli_train_scratch_smoke_in_temp_workspace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    real_root = find_repo_root()
    _make_temp_workspace_cfg(tmp_path, real_root)
    monkeypatch.setattr(cli, "find_repo_root", lambda: tmp_path)

    rc = cli.main(
        [
            "train-scratch",
            "--data",
            str(real_root / "data" / "processed" / "v1"),
            "--modules",
            "cond_vocab",
            "--seed",
            "11",
            "--epochs",
            "1",
            "--out-version",
            "v_cli",
            "--promote",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["version"] == "v_cli"
    assert payload["init_mode"] == "scratch"
    assert payload["promoted"] is True
    assert payload["offline_mode"] is True
    assert (tmp_path / "weights" / "active" / "cond_vocab.pt").is_file()
