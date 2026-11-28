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


def test_post_training_char_encoder_consistency_and_non_collapse(tmp_path: Path) -> None:
    import torch
    import torch.nn.functional as F

    from studio.models.character_id import CharacterIDBundle
    from studio.train.train_from_scratch import _augment_pair, _load_image_splits

    real_root = find_repo_root()
    real_data = real_root / "data" / "processed" / "v1"
    cfg = _make_temp_workspace_cfg(tmp_path, real_root)

    res = run_scratch_training(
        data_dir=real_data,
        modules="character_id",
        seed=42,
        epochs=2,
        out_version="v_char",
        init_mode="scratch",
        promote=False,
        config=cfg,
    )
    assert res["ok"] is True
    assert res["after_metrics"]["char_cosine_margin"] >= 0.50

    pt_path = tmp_path / "weights" / "versions" / "v_char" / "character_id.pt"
    model = CharacterIDBundle()
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    splits = _load_image_splits(real_data)
    c0 = splits["char_train"][0][1].unsqueeze(0)
    c1 = splits["char_train"][1][1].unsqueeze(0)
    pos = _augment_pair(c0[0], 991).unsqueeze(0)
    with torch.no_grad():
        cos_pos = model.cosine_similarity(c0, pos).item()
        cos_neg = model.cosine_similarity(c0, c1).item()
        z42, _ = model.identity_from_seed(42)
        z99, _ = model.identity_from_seed(99)
        cos_seeds = F.cosine_similarity(z42, z99).item()

    assert cos_pos >= 0.70, f"Positive pair consistency too low: {cos_pos}"
    assert cos_neg < 0.50, f"Negative pair collapsed: {cos_neg}"
    assert cos_seeds < 0.50, f"Seed identities collapsed: {cos_seeds}"


def test_out_version_sanitization_and_duplicate_pre_clobber_guard(tmp_path: Path) -> None:
    from studio.core.manifest import ManifestError

    real_root = find_repo_root()
    real_data = real_root / "data" / "processed" / "v1"
    cfg = _make_temp_workspace_cfg(tmp_path, real_root)

    for bad_ver in ("", "..", ".", "../escape", "sub/dir", "sub\\dir", "bad version"):
        with pytest.raises(ValueError, match="Invalid out_version"):
            run_scratch_training(
                data_dir=real_data,
                modules="cond_vocab",
                out_version=bad_ver,
                config=cfg,
            )

    run_scratch_training(
        data_dir=real_data,
        modules="cond_vocab",
        seed=42,
        epochs=1,
        out_version="v1",
        init_mode="scratch",
        promote=False,
        config=cfg,
    )
    pt_file = tmp_path / "weights" / "versions" / "v1" / "cond_vocab.pt"
    original_bytes = pt_file.read_bytes()

    with pytest.raises(ManifestError, match="Duplicate version"):
        run_scratch_training(
            data_dir=real_data,
            modules="cond_vocab",
            seed=99,
            epochs=1,
            out_version="v1",
            init_mode="scratch",
            promote=False,
            config=cfg,
        )
    assert pt_file.read_bytes() == original_bytes


def test_short_audio_mel_crop_padding(tmp_path: Path) -> None:
    import torch

    from studio.models.registry import build_module
    from studio.train.train_from_scratch import _train_music_audio_stage

    cond = build_module("cond_vocab")
    cond.eval()
    with torch.no_grad():
        t_v, p_v = cond.encode_prompts("calm acoustic guitar", modality="music", scenery="none")

    short_frames = 20
    short_samples = short_frames * 256
    audio_splits = {
        "train": [
            {
                "id": "short_sfx",
                "mel": torch.zeros((64, short_frames), dtype=torch.float32),
                "wave": torch.zeros((1, short_samples), dtype=torch.float32),
            }
        ],
        "val": [
            {
                "id": "short_sfx_val",
                "mel": torch.zeros((64, short_frames), dtype=torch.float32),
                "wave": torch.zeros((1, short_samples), dtype=torch.float32),
            }
        ],
    }
    b_m, a_m = _train_music_audio_stage(
        out_path=tmp_path / "music_audio.pt",
        audio_splits=audio_splits,
        cached_prompts={"music": (t_v, p_v)},
        seed=42,
        epochs=1,
        lr=3e-4,
    )
    assert "audio_mel_l1" in b_m and "audio_mel_l1" in a_m
    assert (tmp_path / "music_audio.pt").is_file()

