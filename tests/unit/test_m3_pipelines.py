"""Unit tests for M3 media pipelines (F7 Image, F8 Video, F9 Music) and Social Exporter (F10)."""

from __future__ import annotations

import json
import math
import shutil
import wave
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from studio import cli
from studio.core.config import find_repo_root, load_config, save_config
from studio.models.registry import ModelManager
from studio.pipeline.exporter import (
    ExportError,
    export_audio,
    export_video,
    load_presets,
    normalize_audio_loudness,
    read_mjpeg_avi_frames,
    read_wav_float32,
    resolve_ffmpeg,
    write_wav_pcm16,
)
from studio.pipeline.image import ImagePipelineError, run_image_pipeline
from studio.pipeline.music import MusicPipelineError, run_music_pipeline
from studio.pipeline.video import VideoPipelineError, run_video_pipeline


def _make_isolated_pipeline_cfg(tmp_path: Path):
    """Create isolated config in tmp_path while pointing read-only weights at real active weights."""
    real_root = find_repo_root()
    shutil.copytree(real_root / "configs", tmp_path / "configs")
    (tmp_path / "workspace" / "projects").mkdir(parents=True, exist_ok=True)
    (tmp_path / "backups").mkdir(parents=True, exist_ok=True)
    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")

    manager = ModelManager(
        weights_dir=real_root / "weights" / "active",
        manifest_path=real_root / "weights" / "active_manifest.json",
        max_loaded=2,
        lazy_unload=True,
        verify_manifest=True,
        config=cfg,
    )
    return cfg, manager, real_root


# --- F10: Presets & Exporter ---


def test_presets_schema_and_ffmpeg_discovery() -> None:
    real_root = find_repo_root()
    cfg = load_config(repo_root=real_root)
    presets = load_presets(config=cfg)
    assert presets["schema_version"] == "1.0.0"

    expected_video = {
        "vertical_9_16": (1080, 1920, 288, 512),
        "ig_square_1_1": (1080, 1080, 256, 256),
        "ig_portrait_4_5": (1080, 1350, 256, 320),
        "youtube_16_9": (1920, 1080, 512, 288),
    }
    for name, (w, h, dw, dh) in expected_video.items():
        p = presets["video_presets"][name]
        assert (p["width"], p["height"], p["draft_width"], p["draft_height"]) == (w, h, dw, dh)
        assert p["pix_fmt"] == "yuv420p"
        assert p["loudness_lufs"] == -14.0
        assert p["true_peak_dbtp"] == -1.0

    am = presets["audio_presets"]["audio_master"]
    assert am["sample_rate"] == 44100
    assert am["channels"] == 2
    assert am["loudness_lufs"] == -14.0
    assert am["true_peak_dbtp"] == -1.0

    ff = resolve_ffmpeg(cfg)
    assert ff["backend"] == "bin_ffmpeg"
    assert ff["ffmpeg_available"] is True


def test_exporter_pure_python_and_ffmpeg_paths(tmp_path: Path) -> None:
    real_root = find_repo_root()
    cfg = load_config(repo_root=real_root)

    # Pure-Python loudness normalization (-14 dBFS / -1.0 dBTP)
    t = np.linspace(0.0, 1.0, 44100, endpoint=False, dtype=np.float32)
    sine = 0.05 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
    norm_s, stats = normalize_audio_loudness(sine, 44100, target_lufs=-14.0, true_peak_dbtp=-1.0)
    assert -14.5 <= stats["rms_dbfs"] <= -13.5
    assert stats["peak_dbtp"] <= -0.99
    assert float(np.max(np.abs(norm_s))) <= 10 ** (-1.0 / 20.0) + 1e-4

    # Audio export pure-Python + FFmpeg AAC
    wav_out = export_audio(
        sine,
        44100,
        tmp_path / "audio_pp.wav",
        force_fallback=True,
        config=cfg,
    )
    assert wav_out["backend"] == "pure_python"
    assert Path(wav_out["output_path"]).is_file()

    m4a_out = export_audio(
        sine,
        44100,
        tmp_path / "audio_ff.m4a",
        output_format="aac",
        force_fallback=False,
        config=cfg,
    )
    assert m4a_out["backend"] == "bin_ffmpeg"
    assert Path(m4a_out["output_path"]).is_file()
    assert Path(m4a_out["output_path"]).stat().st_size > 100

    # Video export pure-Python fallback (PNG + GIF + MJPEG AVI + WAV)
    frames = [Image.new("RGB", (64, 64), (i * 40, 80, 160)) for i in range(4)]
    vid_pp = export_video(
        frames=frames,
        out_path=tmp_path / "pp" / "clip.mp4",
        preset_name="ig_square_1_1",
        fps=8,
        audio_path=wav_out["output_path"],
        draft=True,
        force_fallback=True,
        config=cfg,
    )
    assert vid_pp["backend"] == "pure_python"
    assert Path(vid_pp["avi_path"]).is_file()
    assert Path(vid_pp["gif_path"]).is_file()
    assert Path(vid_pp["audio_wav_path"]).is_file()
    decoded_avi = read_mjpeg_avi_frames(vid_pp["avi_path"])
    assert len(decoded_avi) == 4
    assert decoded_avi[0].size == (256, 256)

    # Video export via bin/ffmpeg.exe (H.264 MP4 + AAC)
    vid_ff = export_video(
        frames=frames,
        out_path=tmp_path / "ff" / "clip.mp4",
        preset_name="vertical_9_16",
        fps=8,
        audio_path=wav_out["output_path"],
        draft=True,
        force_fallback=False,
        config=cfg,
    )
    assert vid_ff["backend"] == "bin_ffmpeg"
    assert vid_ff["format"] == "mp4"
    assert Path(vid_ff["output_path"]).is_file()
    assert Path(vid_ff["output_path"]).stat().st_size > 500


# --- F7: Image Pipeline ---


def test_image_pipeline_generate_and_input_modes(tmp_path: Path) -> None:
    cfg, mgr, _ = _make_isolated_pipeline_cfg(tmp_path)

    # Generate 2 deterministic images with character seed & scenery
    gen1 = run_image_pipeline(
        mode="generate",
        prompt="hero portrait in forest",
        character_seed=77,
        scenery="far",
        scenery_text="distant mountain horizon",
        count=2,
        steps=4,
        seed=42,
        out_dir=tmp_path / "gen1",
        manager=mgr,
        config=cfg,
    )
    assert gen1["ok"] is True
    assert len(gen1["output_paths"]) == 2
    assert len(mgr.loaded_modules()) <= 2
    for p in gen1["output_paths"]:
        assert Path(p).is_file()

    # Near vs Far scenery produces distinct depth statistics
    gen_near = run_image_pipeline(
        mode="generate",
        prompt="hero portrait in forest",
        character_seed=77,
        scenery="near",
        scenery_text="close foliage leaves",
        count=1,
        steps=4,
        seed=42,
        out_dir=tmp_path / "gen_near",
        manager=mgr,
        config=cfg,
    )
    assert gen1["scenery_depth_mean"] != gen_near["scenery_depth_mean"]

    # Input mode: restyle, blend, extract-char, upscale
    in1 = Path(gen1["output_paths"][0])
    in2 = Path(gen1["output_paths"][1])

    restyle = run_image_pipeline(
        mode="input",
        action="restyle",
        input_paths=[in1],
        prompt="warm golden sunset",
        steps=4,
        out_dir=tmp_path / "in_restyle",
        manager=mgr,
        config=cfg,
    )
    assert Path(restyle["output_paths"][0]).is_file()

    blend = run_image_pipeline(
        mode="input",
        action="blend",
        input_paths=[in1, in2],
        prompt="blended portrait",
        steps=4,
        out_dir=tmp_path / "in_blend",
        manager=mgr,
        config=cfg,
    )
    assert len(blend["output_paths"]) == 1

    ext = run_image_pipeline(
        mode="input",
        action="extract-char",
        input_paths=[in1, in2],
        out_dir=tmp_path / "in_char",
        manager=mgr,
        config=cfg,
    )
    assert len(ext["z_id"]) == 192
    assert len(ext["pairwise_cosine"]) == 1

    up = run_image_pipeline(
        mode="input",
        action="upscale",
        input_paths=[in1],
        upscale_factor=2,
        out_dir=tmp_path / "in_up",
        manager=mgr,
        config=cfg,
    )
    with Image.open(up["output_paths"][0]) as up_im:
        assert up_im.size == (128, 128)

    # Error on missing inputs
    with pytest.raises(ImagePipelineError):
        run_image_pipeline(mode="input", input_paths=[], out_dir=tmp_path / "bad", manager=mgr, config=cfg)


# --- F8: Video Pipeline ---


def test_video_pipeline_generate_and_input_interpolation(tmp_path: Path) -> None:
    cfg, mgr, _ = _make_isolated_pipeline_cfg(tmp_path)

    # Generate clip with locked character z_id + near scenery
    v_gen = run_video_pipeline(
        mode="generate",
        prompt="character walking outdoors",
        character_seed=19,
        scenery="near",
        scenery_text="close bushes",
        preset="ig_square_1_1",
        frames=4,
        fps=8,
        steps=4,
        project_id="vid_gen",
        draft=True,
        force_fallback=True,
        out_dir=tmp_path / "vid_gen_out",
        manager=mgr,
        config=cfg,
    )
    assert v_gen["ok"] is True
    assert v_gen["frame_count"] == 4
    assert v_gen["char_consistency_mean"] >= 0.70
    assert v_gen["peak_rss_mb"] < 1536.0
    assert len(mgr.loaded_modules()) <= 2

    proj_dir = tmp_path / "workspace" / "projects" / "vid_gen"
    assert (proj_dir / "frames" / "frame_0001.png").is_file()
    assert (proj_dir / "raw_frames" / "raw_timeline.json").is_file()
    tl = json.loads((proj_dir / "timeline.json").read_text(encoding="utf-8"))
    assert len(tl["frames"]) == 4

    # Input mode: extract from AVI + 2x interpolation + palette alignment + scenery
    avi_input = Path(v_gen["export"]["avi_path"])
    v_in = run_video_pipeline(
        mode="input",
        input_paths=[avi_input],
        prompt="sunset meadow",
        scenery="far",
        preset="ig_square_1_1",
        fps=8,
        project_id="vid_in",
        interpolate_factor=2,
        align_palette=True,
        draft=True,
        force_fallback=True,
        out_dir=tmp_path / "vid_in_out",
        manager=mgr,
        config=cfg,
    )
    assert v_in["ok"] is True
    # 4 input frames interpolated 2x -> (4 - 1)*2 + 1 = 7 frames
    assert v_in["frame_count"] == 7

    with pytest.raises(VideoPipelineError):
        run_video_pipeline(mode="input", input_paths=[], project_id="bad_in", manager=mgr, config=cfg)


# --- F9: Music Pipeline ---


def test_music_pipeline_generate_and_input_modes(tmp_path: Path) -> None:
    cfg, mgr, _ = _make_isolated_pipeline_cfg(tmp_path)

    m_gen = run_music_pipeline(
        mode="generate",
        prompt="upbeat acoustic rhythm",
        bpm=120.0,
        duration_sec=1.5,
        beat_sync=True,
        force_fallback=True,
        out_dir=tmp_path / "music_gen",
        manager=mgr,
        config=cfg,
    )
    assert m_gen["ok"] is True
    out_wav = Path(m_gen["output_path"])
    assert out_wav.is_file()
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getframerate() == 44100
        assert wf.getnchannels() == 2
        assert wf.getnframes() > 0
    arr, _ = read_wav_float32(out_wav)
    assert float(np.max(np.abs(arr))) > 1e-4

    # Input mode: create 0.6s WAV, trim, loop to 1.5s, beat-sync, restyle & loudnorm
    src_wav = tmp_path / "src_tone.wav"
    t = np.linspace(0.0, 0.6, int(0.6 * 44100), endpoint=False, dtype=np.float32)
    tone = 0.2 * np.sin(2.0 * math.pi * 330.0 * t).astype(np.float32)
    write_wav_pcm16(src_wav, tone, sample_rate=44100)

    m_in = run_music_pipeline(
        mode="input",
        input_paths=[src_wav],
        prompt="warm electronic groove",
        bpm=120.0,
        duration_sec=1.5,
        trim_start=0.1,
        trim_end=0.5,
        loop=True,
        beat_sync=True,
        restyle_strength=0.25,
        force_fallback=True,
        out_dir=tmp_path / "music_in",
        manager=mgr,
        config=cfg,
    )
    assert m_in["ok"] is True
    assert Path(m_in["output_path"]).is_file()

    with pytest.raises(MusicPipelineError):
        run_music_pipeline(mode="input", input_paths=[], manager=mgr, config=cfg)


# --- CLI Pipeline Smoke in Isolated Temp Workspace ---


def test_cli_pipeline_commands_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg, _, real_root = _make_isolated_pipeline_cfg(tmp_path)
    # Link/copy minimal active weights directory so CLI commands resolve real weights under tmp_path
    shutil.copytree(real_root / "weights" / "active", tmp_path / "weights" / "active")
    shutil.copyfile(real_root / "weights" / "active_manifest.json", tmp_path / "weights" / "active_manifest.json")

    assert cli.main(
        [
            "run-image",
            "--root",
            str(tmp_path),
            "--mode",
            "generate",
            "--prompt",
            "sunset hills",
            "--scenery",
            "far",
            "--steps",
            "3",
            "--out",
            "workspace/projects/cli_img",
        ]
    ) == 0
    img_res = json.loads(capsys.readouterr().out)
    assert img_res["ok"] is True

    assert cli.main(
        [
            "run-music",
            "--root",
            str(tmp_path),
            "--mode",
            "generate",
            "--prompt",
            "soft piano",
            "--bpm",
            "120",
            "--duration-sec",
            "1.0",
            "--force-fallback",
            "--out",
            "workspace/projects/cli_mus",
        ]
    ) == 0
    mus_res = json.loads(capsys.readouterr().out)
    assert mus_res["ok"] is True


def test_m3_regression_empty_inputs_fallback_nonwav_and_single_axis_resize(tmp_path: Path) -> None:
    cfg, mgr, real_root = _make_isolated_pipeline_cfg(tmp_path)
    shutil.copytree(real_root / "weights" / "active", tmp_path / "weights" / "active")
    shutil.copyfile(real_root / "weights" / "active_manifest.json", tmp_path / "weights" / "active_manifest.json")

    # 1. Empty/whitespace input_paths rejected even when a stray PNG exists in root
    Image.new("RGB", (32, 32), (255, 0, 0)).save(tmp_path / "stray_root.png", format="PNG")
    with pytest.raises(ValueError, match="empty or whitespace"):
        cli.main(
            [
                "run-video",
                "--root",
                str(tmp_path),
                "--mode",
                "input",
                "--input-paths",
                "",
                "--project",
                "vid_empty_stray",
            ]
        )
    assert not (tmp_path / "workspace" / "projects" / "vid_empty_stray").exists()

    for blank in ("", "   "):
        with pytest.raises(VideoPipelineError, match="empty or whitespace"):
            run_video_pipeline(mode="input", input_paths=[blank], project_id="vid_blank", manager=mgr, config=cfg)
        with pytest.raises(ImagePipelineError, match="empty or whitespace"):
            run_image_pipeline(mode="input", input_paths=[blank], out_dir=tmp_path / "img_blank", manager=mgr, config=cfg)
        with pytest.raises(MusicPipelineError, match="empty or whitespace"):
            run_music_pipeline(mode="input", input_paths=[blank], out_dir=tmp_path / "mus_blank", manager=mgr, config=cfg)

    # 2. Pure-Python fallback video export rejects non-WAV audio with ExportError (not wave.Error)
    t = np.linspace(0.0, 0.5, 22050, endpoint=False, dtype=np.float32)
    sine = 0.1 * np.sin(2.0 * math.pi * 440.0 * t).astype(np.float32)
    m4a_res = export_audio(
        sine,
        44100,
        tmp_path / "track.m4a",
        output_format="aac",
        force_fallback=False,
        config=cfg,
    )
    frames = [Image.new("RGB", (64, 64), (40, 80, 120)) for _ in range(2)]
    with pytest.raises(ExportError, match=r"\.wav"):
        export_video(
            frames=frames,
            out_path=tmp_path / "fb_nonwav" / "clip.mp4",
            preset_name="ig_square_1_1",
            fps=8,
            audio_path=m4a_res["output_path"],
            draft=True,
            force_fallback=True,
            config=cfg,
        )

    # 3. Single-axis width=128 (or height=128) works proportionally in generate and upscale
    gen_w = run_image_pipeline(
        mode="generate",
        prompt="studio character",
        steps=2,
        width=128,
        out_dir=tmp_path / "gen_w128",
        manager=mgr,
        config=cfg,
    )
    with Image.open(gen_w["output_paths"][0]) as im_gw:
        assert im_gw.size == (128, 128)

    rect_in = tmp_path / "rect_80x120.png"
    Image.new("RGB", (80, 120), (10, 100, 200)).save(rect_in, format="PNG")
    up_w = run_image_pipeline(
        mode="input",
        action="upscale",
        input_paths=[rect_in],
        width=128,
        out_dir=tmp_path / "up_w128",
        manager=mgr,
        config=cfg,
    )
    with Image.open(up_w["output_paths"][0]) as im_uw:
        assert im_uw.size == (128, 192)

    up_h = run_image_pipeline(
        mode="input",
        action="upscale",
        input_paths=[rect_in],
        height=120,
        out_dir=tmp_path / "up_h120",
        manager=mgr,
        config=cfg,
    )
    with Image.open(up_h["output_paths"][0]) as im_uh:
        assert im_uh.size == (80, 120)

