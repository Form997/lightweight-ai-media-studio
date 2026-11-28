"""Unit tests for M2 clean-room PyTorch models and lazy LRU ModelManager."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
import torch

from studio.core.budget import MIB, WeightBudgetAuditor
from studio.core.config import load_config
from studio.core.manifest import ActiveWeightManifest, sha256_file, write_active_manifest
from studio.models import (
    MODULE_SPECS,
    CharacterIDBundle,
    ImageGenBundle,
    ModelManager,
    MusicAudioBundle,
    SceneryLayerNet,
    SharedConditioner,
    TemporalMotionNet,
    build_module,
)


def _assert_every_param_has_grad(module: torch.nn.Module, loss: torch.Tensor) -> None:
    module.zero_grad(set_to_none=True)
    loss.backward()
    dead: list[str] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if param.grad is None or param.grad.abs().sum().item() == 0.0:
            dead.append(name)
    assert not dead, f"Found dead/untrained parameters: {dead}"


def test_total_parameter_count_and_fp32_budget() -> None:
    models = {name: build_module(name) for name in MODULE_SPECS}
    auditor = WeightBudgetAuditor()
    summary = auditor.audit_models(models)
    total_params = summary["total_params"]
    assert 24_500_000 <= total_params <= 25_500_000
    assert summary["within_target"] is True
    assert summary["within_budget"] is True
    assert summary["total_mb"] <= 100.0


def test_all_six_modules_full_gradient_flow_and_shapes() -> None:
    # 1. SharedConditioner
    cond = SharedConditioner()
    tok, pool = cond.encode_prompts(
        ["hero standing in misty valley", "upbeat guitar soundtrack"],
        modality=["character", "music"],
        scenery=["far", "none"],
    )
    assert tok.shape == (2, 32, 192)
    assert pool.shape == (2, 192)
    _assert_every_param_has_grad(cond, tok.pow(2).mean() + pool.pow(2).mean())

    # 2. ImageGenBundle
    img_bundle = ImageGenBundle()
    x_img = torch.rand(2, 3, 64, 64) * 2.0 - 1.0
    recon, mu, raw_scale = img_bundle.vae(x_img)
    assert recon.shape == (2, 3, 64, 64)
    assert mu.shape == (2, 8, 16, 16)
    assert raw_scale.shape == (2, 8, 16, 16)
    vel = img_bundle.unet(
        torch.randn(2, 8, 16, 16),
        torch.tensor([0.25, 0.75]),
        tok.detach(),
        pool.detach(),
    )
    assert vel.shape == (2, 8, 16, 16)
    _assert_every_param_has_grad(
        img_bundle,
        recon.pow(2).mean() + mu.pow(2).mean() + raw_scale.pow(2).mean() + vel.pow(2).mean(),
    )

    # 3. CharacterIDBundle
    char_bundle = CharacterIDBundle()
    z_id, c_tok = char_bundle.encode_identity(torch.rand(2, 3, 64, 64))
    assert z_id.shape == (2, 192)
    assert c_tok.shape == (2, 8, 192)
    norms = torch.linalg.vector_norm(z_id, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)
    adapted, delta_z = char_bundle.adapt(c_tok, tok.detach(), pool.detach())
    assert adapted.shape == (2, 8, 192)
    assert delta_z.shape == (2, 8, 16, 16)
    _assert_every_param_has_grad(
        char_bundle,
        z_id.pow(2).mean() + adapted.pow(2).mean() + delta_z.pow(2).mean(),
    )

    # 4. SceneryLayerNet
    scenery = SceneryLayerNet()
    scn_out = scenery(
        tok.detach(),
        pool.detach(),
        scenery_mode_id="near",
        ref_image=torch.rand(2, 3, 64, 64),
    )
    assert scn_out["composite"].shape == (2, 3, 64, 64)
    assert scn_out["far_rgb"].shape == (2, 3, 64, 64)
    assert scn_out["mid_rgba"].shape == (2, 4, 64, 64)
    assert scn_out["near_rgba"].shape == (2, 4, 64, 64)
    assert scn_out["depth"].shape == (2, 1, 64, 64)
    _assert_every_param_has_grad(
        scenery,
        scn_out["composite"].pow(2).mean() + scn_out["depth"].pow(2).mean(),
    )

    # 5. TemporalMotionNet
    motion = TemporalMotionNet()
    pred_seq = motion.forward_sequence(
        torch.randn(2, 4, 8, 16, 16),
        torch.randn(2, 8, 16, 16),
        pool.detach(),
        z_id.detach(),
    )
    assert pred_seq.shape == (2, 4, 8, 16, 16)
    _assert_every_param_has_grad(motion, pred_seq.pow(2).mean())

    # 6. MusicAudioBundle
    music = MusicAudioBundle()
    mel = music.generate_mel(tok.detach(), pool.detach(), bpm=110.0, duration_sec=0.3)
    assert mel.shape[0] == 2 and mel.shape[1] == 64
    wav = music.decode_waveform(mel)
    assert wav.shape == (2, 1, mel.shape[2] * MusicAudioBundle.HOP_LENGTH)
    _assert_every_param_has_grad(music, mel.pow(2).mean() + wav.pow(2).mean())


def test_scenery_modes_and_parallax_and_char_seed_and_motion_interp() -> None:
    cond = SharedConditioner()
    tok, pool = cond.encode_prompts(["sunny mountain scenery"], modality="scenery", scenery="far")

    scn = SceneryLayerNet()
    with torch.no_grad():
        for mode in ("near", "mid", "far", "custom"):
            out = scn(tok, pool, scenery_mode_id=mode)
            shifted = scn.render_parallax(out, shift_x=0.1, shift_y=-0.05)
            assert shifted.shape == (1, 3, 64, 64)
            assert float(shifted.min().item()) >= 0.0 and float(shifted.max().item()) <= 1.0

    ch = CharacterIDBundle()
    z1, t1 = ch.identity_from_seed(seed=42, batch_size=2)
    z2, t2 = ch.identity_from_seed(seed=42, batch_size=2)
    z3, _ = ch.identity_from_seed(seed=99, batch_size=2)
    assert torch.allclose(z1, z2)
    assert torch.allclose(t1, t2)
    assert not torch.allclose(z1, z3)

    vid = TemporalMotionNet()
    za = torch.randn(1, 8, 16, 16)
    zb = torch.randn(1, 8, 16, 16)
    i2 = vid.interpolate(za, zb, factor=2, cond_pooled=pool, char_id=z1[:1])
    i4 = vid.interpolate(za, zb, factor=4, cond_pooled=pool, char_id=z1[:1])
    assert i2.shape == (1, 3, 8, 16, 16)
    assert i4.shape == (1, 5, 8, 16, 16)
    assert torch.allclose(i2[:, 0], za) and torch.allclose(i2[:, -1], zb)
    assert torch.allclose(i4[:, 0], za) and torch.allclose(i4[:, -1], zb)
    with pytest.raises(ValueError):
        vid.interpolate(za, zb, factor=3)

    roll = vid.rollout(za, num_frames=5, cond_pooled=pool, char_id=z1[:1])
    assert roll.shape == (1, 5, 8, 16, 16)
    assert torch.allclose(roll[:, 0], za)

    img = ImageGenBundle()
    gen = torch.Generator(device="cpu").manual_seed(7)
    sampled = img.sample(tok, pool, num_steps=2, guidance_scale=1.5, generator=gen)
    assert sampled.shape == (1, 3, 64, 64)
    assert float(sampled.min()) >= 0.0 and float(sampled.max()) <= 1.0

    mus = MusicAudioBundle()
    wav, sr = mus.generate_audio(tok, pool, bpm=120.0, duration_sec=0.25)
    assert sr == 22050
    assert wav.ndim == 3 and wav.shape[0] == 1 and wav.shape[1] == 1


def test_model_manager_lazy_lru_and_sha256_verification(tmp_path: Path) -> None:
    wdir = tmp_path / "active"
    wdir.mkdir(parents=True)
    sha_map: dict[str, str] = {}
    total_bytes = 0
    for name in ("cond_vocab", "scenery_depth", "character_id"):
        mod = build_module(name)
        fpath = wdir / MODULE_SPECS[name].filename
        torch.save({k: v.detach().cpu() for k, v in mod.state_dict().items()}, fpath)
        sha_map[fpath.name] = sha256_file(fpath)
        total_bytes += fpath.stat().st_size

    manifest_path = tmp_path / "active_manifest.json"
    manifest = ActiveWeightManifest(
        active_version="vtest",
        weights_dir=str(wdir),
        total_bytes=total_bytes,
        total_mb=round(total_bytes / MIB, 4),
        sha256_map=sha_map,
    )
    write_active_manifest(manifest, manifest_path)

    cfg = load_config()
    mgr = ModelManager(
        weights_dir=wdir,
        max_loaded=2,
        lazy_unload=True,
        verify_manifest=True,
        manifest_path=manifest_path,
        config=cfg,
    )
    m1 = mgr.load("cond_vocab")
    assert isinstance(m1, SharedConditioner)
    assert mgr.loaded_modules() == ["cond_vocab"]

    mgr.load("scenery_depth")
    assert mgr.loaded_modules() == ["cond_vocab", "scenery_depth"]

    # Touch cond_vocab so scenery_depth becomes LRU, then load character_id -> scenery_depth evicted
    mgr.load("cond_vocab")
    mgr.load("character_id")
    assert mgr.loaded_modules() == ["cond_vocab", "character_id"]

    with mgr.acquire("scenery_depth") as (scn,):
        assert isinstance(scn, SceneryLayerNet)
    assert "scenery_depth" not in mgr.loaded_modules()

    # Corrupt file triggers SHA-256 verification error
    mgr.unload_all()
    corrupt_path = wdir / "cond_vocab.pt"
    shutil.copyfile(wdir / "character_id.pt", corrupt_path)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        mgr.load("cond_vocab")


def test_model_manager_non_active_dir_skips_default_active_manifest(tmp_path: Path) -> None:
    """Pointing ModelManager at an archived version dir with manifest_path=None must not verify against active_manifest."""
    from studio.core.config import save_config

    real_cfg = load_config()
    shutil.copytree(real_cfg.repo_root / "configs", tmp_path / "configs")
    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")

    active_dir = tmp_path / "weights" / "active"
    v1_dir = tmp_path / "weights" / "versions" / "v1"
    active_dir.mkdir(parents=True)
    v1_dir.mkdir(parents=True)

    # Save two distinct cond_vocab weights in active vs versions/v1
    torch.manual_seed(1)
    m_v1 = build_module("cond_vocab")
    v1_path = v1_dir / "cond_vocab.pt"
    torch.save({k: v.detach().cpu() for k, v in m_v1.state_dict().items()}, v1_path)

    torch.manual_seed(2)
    m_act = build_module("cond_vocab")
    act_path = active_dir / "cond_vocab.pt"
    torch.save({k: v.detach().cpu() for k, v in m_act.state_dict().items()}, act_path)

    write_active_manifest(
        ActiveWeightManifest(
            active_version="v2",
            weights_dir="weights/active",
            total_bytes=act_path.stat().st_size,
            total_mb=round(act_path.stat().st_size / MIB, 4),
            sha256_map={"cond_vocab.pt": sha256_file(act_path)},
        ),
        tmp_path / "weights" / "active_manifest.json",
    )

    mgr_v1 = ModelManager(weights_dir=v1_dir, verify_manifest=True, config=cfg)
    assert mgr_v1.manifest_path is None
    loaded_v1 = mgr_v1.load("cond_vocab")
    assert isinstance(loaded_v1, SharedConditioner)

    mgr_act = ModelManager(weights_dir=active_dir, verify_manifest=True, config=cfg)
    assert mgr_act.manifest_path == (tmp_path / "weights" / "active_manifest.json").resolve()
    assert isinstance(mgr_act.load("cond_vocab"), SharedConditioner)


def test_image_gen_sample_small_strength_executes_step() -> None:
    cond = SharedConditioner()
    tok, pool = cond.encode_prompts(["studio portrait"], modality="image", scenery="none")
    img = ImageGenBundle()
    init_lat = torch.randn(1, 8, 16, 16)
    gen = torch.Generator(device="cpu").manual_seed(5)
    out = img.sample(tok, pool, num_steps=4, guidance_scale=1.5, init_latent=init_lat, strength=0.05, generator=gen)
    assert out.shape == (1, 3, 64, 64)
    assert torch.isfinite(out).all()
    assert float(out.min().item()) >= 0.0 and float(out.max().item()) <= 1.0

