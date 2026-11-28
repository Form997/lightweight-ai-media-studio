"""Dual-mode Music/Audio Pipeline (F9): generate stems at 22.05->44.1 kHz and input trim/loop/beat-sync/loudnorm."""

from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from studio.core.config import StudioConfig, load_config
from studio.core.hardware import configure_runtime, get_memory_snapshot
from studio.core.offline import offline_context
from studio.models.music_audio import MusicAudioBundle
from studio.models.registry import ModelManager
from studio.pipeline.exporter import (
    ensure_audio_channels,
    export_audio,
    read_wav_float32,
    resample_audio_linear,
    resolve_ffmpeg,
)


class MusicPipelineError(ValueError):
    """Raised when music pipeline inputs or parameters are invalid."""


def _mel_basis_torch(sample_rate: int = 22050, n_fft: int = 1024, n_mels: int = 64) -> torch.Tensor:
    low_mel = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
    high_mel = 2595.0 * math.log10(1.0 + (sample_rate * 0.5) / 700.0)
    mel_edges = torch.linspace(low_mel, high_mel, n_mels + 2)
    hz_edges = 700.0 * (torch.pow(10.0, mel_edges / 2595.0) - 1.0)
    fft_freqs = torch.linspace(0.0, sample_rate * 0.5, n_fft // 2 + 1)

    lower = hz_edges[:-2].unsqueeze(1)
    center = hz_edges[1:-1].unsqueeze(1)
    upper = hz_edges[2:].unsqueeze(1)

    up_slope = (fft_freqs.unsqueeze(0) - lower) / (center - lower).clamp(min=1e-6)
    down_slope = (upper - fft_freqs.unsqueeze(0)) / (upper - center).clamp(min=1e-6)
    return torch.clamp(torch.minimum(up_slope, down_slope), min=0.0)


def _waveform_to_log_mel_22k(wave_1n: torch.Tensor) -> torch.Tensor:
    n_fft = 1024
    hop = 256
    if wave_1n.shape[-1] < n_fft:
        pad = n_fft - wave_1n.shape[-1]
        wave_1n = torch.nn.functional.pad(wave_1n, (0, pad))
    mel_bank = _mel_basis_torch(sample_rate=22050, n_fft=n_fft, n_mels=64).to(wave_1n.device)
    window = torch.hann_window(n_fft, device=wave_1n.device, dtype=wave_1n.dtype)
    spec = torch.stft(
        wave_1n,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=window,
        center=False,
        return_complex=True,
    )
    power = spec.abs().pow(2)
    mel = torch.matmul(mel_bank, power.squeeze(0)).clamp(min=1e-7)
    return torch.log(mel).unsqueeze(0)  # (1, 64, T_mel)


def _decode_mel_chunked(
    bundle: MusicAudioBundle,
    mel: torch.Tensor,
    chunk_frames: int = 861,
    overlap_frames: int = 4,
    generator: torch.Generator | None = None,
) -> np.ndarray:
    """Decode mel spectrogram in <=10s chunks with linear crossfade to bound peak RAM."""
    t_mel = mel.shape[-1]
    hop = bundle.HOP_LENGTH
    if t_mel <= chunk_frames:
        wave = bundle.decode_waveform(mel, generator=generator)
        return wave.squeeze(0).squeeze(0).detach().cpu().numpy().astype(np.float32)

    step = max(1, chunk_frames - overlap_frames)
    ov_samples = overlap_frames * hop
    total_samples = t_mel * hop
    out = np.zeros((total_samples,), dtype=np.float32)
    weights = np.zeros((total_samples,), dtype=np.float32)

    start = 0
    while start < t_mel:
        end = min(t_mel, start + chunk_frames)
        sub_mel = mel[:, :, start:end]
        sub_wave = bundle.decode_waveform(sub_mel, generator=generator).squeeze(0).squeeze(0).detach().cpu().numpy()
        s_idx = start * hop
        e_idx = s_idx + len(sub_wave)

        win = np.ones((len(sub_wave),), dtype=np.float32)
        if start > 0 and len(sub_wave) > ov_samples:
            win[:ov_samples] = np.linspace(0.0, 1.0, num=ov_samples, dtype=np.float32)
        if end < t_mel and len(sub_wave) > ov_samples:
            win[-ov_samples:] = np.linspace(1.0, 0.0, num=ov_samples, dtype=np.float32)

        out[s_idx:e_idx] += sub_wave * win
        weights[s_idx:e_idx] += win
        if end >= t_mel:
            break
        start += step

    nonzero = weights > 1e-6
    out[nonzero] /= weights[nonzero]
    return out


def _crossfade_concat(segments: list[np.ndarray], sample_rate: int, fade_sec: float = 0.02) -> np.ndarray:
    if len(segments) == 1:
        return segments[0]
    fade_n = max(1, int(round(fade_sec * sample_rate)))
    cur = segments[0]
    for nxt in segments[1:]:
        ov = min(fade_n, cur.shape[-1] // 2, nxt.shape[-1] // 2)
        if ov < 2:
            cur = np.concatenate([cur, nxt], axis=-1)
            continue
        fade_out = np.linspace(1.0, 0.0, num=ov, dtype=np.float32)[np.newaxis, :]
        fade_in = np.linspace(0.0, 1.0, num=ov, dtype=np.float32)[np.newaxis, :]
        seam = cur[:, -ov:] * fade_out + nxt[:, :ov] * fade_in
        cur = np.concatenate([cur[:, :-ov], seam, nxt[:, ov:]], axis=-1)
    return cur


def _load_input_audio_44k(path: Path, cfg: StudioConfig) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise MusicPipelineError(f"Input audio file not found: {path}")
    suf = path.suffix.lower()
    if suf == ".wav":
        arr, sr = read_wav_float32(path)
        arr = ensure_audio_channels(arr, channels=2)
        if sr != 44100:
            arr = resample_audio_linear(arr, sr, 44100)
        return arr, 44100

    ff_info = resolve_ffmpeg(cfg)
    ffmpeg_exe = ff_info.get("executable")
    if not ffmpeg_exe:
        raise MusicPipelineError(f"Cannot decode non-WAV audio '{suf}' without FFmpeg: {path}")
    tmp_wav = path.parent / f".decode_{os.getpid()}.wav"
    try:
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(path),
            "-ar",
            "44100",
            "-ac",
            "2",
            "-c:a",
            "pcm_s16le",
            str(tmp_wav),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not tmp_wav.is_file():
            raise MusicPipelineError(f"FFmpeg failed decoding audio {path}: {proc.stderr.strip()}")
        arr, sr = read_wav_float32(tmp_wav)
        return ensure_audio_channels(arr, channels=2), sr
    finally:
        if tmp_wav.exists():
            tmp_wav.unlink(missing_ok=True)


def run_music_pipeline(
    mode: str = "generate",
    prompt: str = "",
    *,
    input_paths: Sequence[Path | str] | None = None,
    bpm: float = 120.0,
    duration_sec: float = 4.0,
    seed: int = 42,
    preset: str = "audio_master",
    output_format: str = "wav",
    trim_start: float = 0.0,
    trim_end: float | None = None,
    loop: bool = False,
    beat_sync: bool = False,
    normalize: bool = True,
    restyle_strength: float = 0.0,
    force_fallback: bool = False,
    out_dir: Path | str | None = None,
    manager: ModelManager | None = None,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Run F9 dual-mode music/audio pipeline at 22,050 -> 44,100 Hz with -14 LUFS mastering."""
    cfg = config or load_config()
    mode_norm = str(mode).strip().lower()
    if mode_norm not in ("generate", "input"):
        raise MusicPipelineError(f"Invalid music mode '{mode}'. Expected 'generate' or 'input'.")

    bpm_val = float(bpm)
    if bpm_val <= 0:
        raise MusicPipelineError(f"bpm must be > 0, got {bpm}")
    dur_val = float(duration_sec)
    if dur_val <= 0:
        raise MusicPipelineError(f"duration_sec must be > 0, got {duration_sec}")

    raw_inputs: list[Path | str] = []
    if mode_norm == "input":
        raw_inputs = list(input_paths or [])
        if not raw_inputs:
            raise MusicPipelineError("input_paths must be non-empty when mode='input'.")
        for raw_p in raw_inputs:
            if not str(raw_p).strip():
                raise MusicPipelineError("input_paths must not contain empty or whitespace-only paths.")

    target_out = Path(out_dir) if out_dir is not None else (cfg.resolve_path("projects_dir") / "music_outputs")
    target_out.mkdir(parents=True, exist_ok=True)
    fmt = str(output_format or "wav").lower().lstrip(".")
    ext = "m4a" if fmt in ("aac", "m4a") else ("mp3" if fmt == "mp3" else "wav")

    mgr = manager or ModelManager(
        max_loaded=2,
        lazy_unload=cfg.runtime.lazy_unload_models,
        verify_manifest=True,
        config=cfg,
    )

    with offline_context(allow_loopback=cfg.runtime.allow_loopback):
        configure_runtime(
            num_threads=cfg.runtime.num_threads,
            interop_threads=cfg.runtime.interop_threads,
            seed=int(seed),
            deterministic=True,
        )

        if mode_norm == "generate":
            eff_prompt = prompt or "calm ambient acoustic melody"
            eff_dur = dur_val
            if beat_sync:
                beat_sec = 60.0 / bpm_val
                beats = max(1, round(eff_dur / beat_sec))
                eff_dur = beats * beat_sec

            with mgr.acquire("cond_vocab") as (cond_mod,):
                with torch.no_grad():
                    cond_tokens, cond_pooled = cond_mod.encode_prompts(
                        eff_prompt,
                        modality="music",
                        scenery="none",
                    )
                    cond_tokens = cond_tokens.cpu()
                    cond_pooled = cond_pooled.cpu()

            with mgr.acquire("music_audio") as (music_mod,):
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    mel = music_mod.generate_mel(
                        cond_tokens=cond_tokens,
                        cond_pooled=cond_pooled,
                        bpm=bpm_val,
                        duration_sec=eff_dur,
                        generator=gen,
                    )
                    wave_22k = _decode_mel_chunked(music_mod, mel, generator=gen)

            wave_44k = resample_audio_linear(wave_22k, orig_sr=22050, target_sr=44100)
            target_samples = max(1, int(round(eff_dur * 44100)))
            if len(wave_44k) > target_samples:
                wave_44k = wave_44k[:target_samples]
            wave_44k_st = ensure_audio_channels(wave_44k, channels=2)

            out_file = target_out / f"music_generated.{ext}"
            exp = export_audio(
                waveform=wave_44k_st,
                sample_rate=44100,
                out_path=out_file,
                preset_name=preset,
                output_format=fmt,
                normalize=normalize,
                force_fallback=force_fallback,
                config=cfg,
            )
            snap = get_memory_snapshot()
            return {
                "ok": True,
                "mode": "generate",
                "prompt": eff_prompt,
                "bpm": bpm_val,
                "duration_sec": exp["duration_sec"],
                "beat_synced": bool(beat_sync),
                "export": exp,
                "output_path": exp["output_path"],
                "peak_rss_mb": snap.process_peak_rss_mb,
            }

        # mode == "input"
        paths = [Path(p) for p in raw_inputs]

        loaded_segments = [_load_input_audio_44k(p, cfg)[0] for p in paths]
        audio = _crossfade_concat(loaded_segments, sample_rate=44100, fade_sec=0.02)

        sr = 44100
        start_idx = max(0, int(round(float(trim_start) * sr)))
        end_idx = audio.shape[-1] if trim_end is None else min(audio.shape[-1], int(round(float(trim_end) * sr)))
        if end_idx <= start_idx:
            raise MusicPipelineError(f"Invalid trim range [{trim_start}, {trim_end}] for audio length.")
        audio = audio[:, start_idx:end_idx]

        if loop:
            target_n = max(1, int(round(dur_val * sr)))
            if audio.shape[-1] < target_n:
                chunks = [audio]
                cur_n = audio.shape[-1]
                while cur_n < target_n:
                    chunks.append(audio)
                    cur_n += audio.shape[-1]
                audio = _crossfade_concat(chunks, sample_rate=sr, fade_sec=0.02)
            audio = audio[:, :target_n]

        if beat_sync:
            beat_samples = max(1, int(round((60.0 / bpm_val) * sr)))
            beats = max(1, round(audio.shape[-1] / float(beat_samples)))
            snap_n = beats * beat_samples
            if audio.shape[-1] > snap_n:
                audio = audio[:, :snap_n]
            elif audio.shape[-1] < snap_n:
                pad_n = snap_n - audio.shape[-1]
                audio = np.pad(audio, ((0, 0), (0, pad_n)), mode="constant")

        # Smooth 10ms fade-out at tail to prevent clicks
        tail_n = min(int(0.01 * sr), audio.shape[-1] // 4)
        if tail_n > 1:
            audio = audio.copy()
            audio[:, -tail_n:] *= np.linspace(1.0, 0.0, num=tail_n, dtype=np.float32)[np.newaxis, :]

        if float(restyle_strength) > 0.0:
            eff_prompt = prompt or "warm studio remix"
            mono_22k = resample_audio_linear(audio.mean(axis=0), orig_sr=44100, target_sr=22050)
            wave_t = torch.from_numpy(mono_22k).unsqueeze(0)
            in_mel = _waveform_to_log_mel_22k(wave_t)

            with mgr.acquire("cond_vocab") as (cond_mod,):
                with torch.no_grad():
                    c_tok, c_pool = cond_mod.encode_prompts(eff_prompt, modality="music", scenery="none")
                    c_tok, c_pool = c_tok.cpu(), c_pool.cpu()

            with mgr.acquire("music_audio") as (music_mod,):
                with torch.no_grad():
                    gen = torch.Generator(device="cpu").manual_seed(int(seed))
                    styled_mel = music_mod.generate_mel(
                        cond_tokens=c_tok,
                        cond_pooled=c_pool,
                        bpm=bpm_val,
                        generator=gen,
                        input_mel=in_mel,
                        strength=float(restyle_strength),
                    )
                    styled_22k = _decode_mel_chunked(music_mod, styled_mel, generator=gen)
            styled_44k = resample_audio_linear(styled_22k, orig_sr=22050, target_sr=44100)
            audio = ensure_audio_channels(styled_44k, channels=2)

        out_file = target_out / f"music_processed.{ext}"
        exp = export_audio(
            waveform=audio,
            sample_rate=44100,
            out_path=out_file,
            preset_name=preset,
            output_format=fmt,
            normalize=normalize,
            force_fallback=force_fallback,
            config=cfg,
        )
        snap = get_memory_snapshot()
        return {
            "ok": True,
            "mode": "input",
            "input_count": len(paths),
            "bpm": bpm_val,
            "loop": bool(loop),
            "beat_synced": bool(beat_sync),
            "restyle_strength": float(restyle_strength),
            "duration_sec": exp["duration_sec"],
            "export": exp,
            "output_path": exp["output_path"],
            "peak_rss_mb": snap.process_peak_rss_mb,
        }
