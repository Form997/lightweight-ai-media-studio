"""Social media presets loader, FFmpeg runner, and pure-Python WAV/PNG/GIF/MJPEG-AVI fallback exporter."""

from __future__ import annotations

import io
import json
import math
import os
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from PIL import Image

from studio.core.config import StudioConfig, find_repo_root, load_config
from studio.core.offline import _validate_presets_payload


class ExportError(RuntimeError):
    """Raised when media export or preset resolution fails."""


def load_presets(
    repo_root: Path | None = None,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Load and validate configs/presets.json."""
    cfg = config or load_config(repo_root=repo_root)
    root = cfg.repo_root or (Path(repo_root).resolve() if repo_root else find_repo_root())
    presets_path = root / "configs" / "presets.json"
    if not presets_path.is_file():
        raise ExportError(f"Missing presets file: {presets_path}")
    try:
        raw = json.loads(presets_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExportError(f"Invalid JSON in presets file {presets_path}: {exc}") from exc

    errors = _validate_presets_payload(raw)
    if errors:
        raise ExportError("Preset validation failed: " + "; ".join(errors))
    return raw


def get_video_preset(
    preset_name: str,
    config: StudioConfig | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    presets = load_presets(repo_root=repo_root, config=config)
    video_presets = presets.get("video_presets", {})
    if preset_name not in video_presets:
        valid = ", ".join(sorted(video_presets.keys()))
        raise ExportError(f"Unknown video preset '{preset_name}'. Valid presets: {valid}")
    return dict(video_presets[preset_name])


def get_audio_preset(
    preset_name: str = "audio_master",
    config: StudioConfig | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    presets = load_presets(repo_root=repo_root, config=config)
    audio_presets = presets.get("audio_presets", {})
    if preset_name not in audio_presets:
        valid = ", ".join(sorted(audio_presets.keys()))
        raise ExportError(f"Unknown audio preset '{preset_name}'. Valid presets: {valid}")
    return dict(audio_presets[preset_name])


def resolve_ffmpeg(config: StudioConfig | None = None) -> dict[str, Any]:
    """Discover static bin/ffmpeg.exe, imageio_ffmpeg fallback, or pure-Python fallback."""
    cfg = config or load_config()
    preferred = cfg.resolve_path(cfg.ffmpeg.preferred_bin)
    if preferred.is_file():
        return {
            "backend": "bin_ffmpeg",
            "executable": str(preferred),
            "ffmpeg_available": True,
            "pure_python_fallback_allowed": bool(cfg.ffmpeg.allow_pure_python_fallback),
        }

    if cfg.ffmpeg.allow_imageio_ffmpeg:
        try:
            import imageio_ffmpeg

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and Path(exe).is_file():
                return {
                    "backend": "imageio_ffmpeg",
                    "executable": str(exe),
                    "ffmpeg_available": True,
                    "pure_python_fallback_allowed": bool(cfg.ffmpeg.allow_pure_python_fallback),
                }
        except Exception:
            pass

    if cfg.ffmpeg.allow_pure_python_fallback:
        return {
            "backend": "pure_python",
            "executable": None,
            "ffmpeg_available": False,
            "pure_python_fallback_allowed": True,
        }

    raise ExportError(
        "No FFmpeg binary found at preferred_bin or imageio_ffmpeg, and pure-Python fallback is disabled."
    )


def normalize_audio_loudness(
    samples: np.ndarray,
    sample_rate: int,
    target_lufs: float = -14.0,
    true_peak_dbtp: float = -1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Pure-Python RMS loudness normalization with true-peak ceiling limiter."""
    del sample_rate
    arr = np.asarray(samples, dtype=np.float32)
    if arr.size == 0:
        return arr.copy(), {"rms_dbfs": -120.0, "peak_dbtp": -120.0, "gain_db": 0.0}

    arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
    peak_cap = float(10.0 ** (float(true_peak_dbtp) / 20.0))
    target_rms = float(10.0 ** (float(target_lufs) / 20.0))

    rms = float(np.sqrt(np.mean(np.square(arr, dtype=np.float64))))
    if rms < 1e-8:
        return np.clip(arr, -peak_cap, peak_cap).astype(np.float32), {
            "rms_dbfs": -120.0,
            "peak_dbtp": -120.0,
            "gain_db": 0.0,
        }

    max_boost = float(10.0 ** (24.0 / 20.0))
    gain = min(target_rms / rms, max_boost)
    scaled = arr * np.float32(gain)

    # Soft-knee peak limiter above 0.90 * peak_cap followed by hard ceiling at peak_cap
    knee = peak_cap * 0.90
    abs_s = np.abs(scaled)
    over = abs_s > knee
    if np.any(over):
        excess = abs_s[over] - knee
        headroom = max(1e-6, peak_cap - knee)
        compressed = knee + headroom * np.tanh(excess / headroom)
        scaled = scaled.copy()
        scaled[over] = np.sign(scaled[over]) * compressed

    max_abs = float(np.max(np.abs(scaled)))
    if max_abs > peak_cap and max_abs > 0.0:
        scaled = scaled * np.float32(peak_cap / max_abs)

    final_rms = float(np.sqrt(np.mean(np.square(scaled, dtype=np.float64))))
    final_peak = float(np.max(np.abs(scaled)))
    rms_db = 20.0 * math.log10(max(final_rms, 1e-12))
    peak_db = 20.0 * math.log10(max(final_peak, 1e-12))
    gain_db = 20.0 * math.log10(max(gain, 1e-12))
    return scaled.astype(np.float32), {
        "rms_dbfs": round(rms_db, 3),
        "peak_dbtp": round(peak_db, 3),
        "gain_db": round(gain_db, 3),
    }


def ensure_audio_channels(samples: np.ndarray, channels: int = 2) -> np.ndarray:
    """Convert (T,) or (C, T) float array into exact (channels, T) float32 array."""
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    elif arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    cur_ch, _ = arr.shape
    if cur_ch == channels:
        return arr
    if channels == 1:
        return np.mean(arr, axis=0, keepdims=True, dtype=np.float32)
    if cur_ch == 1 and channels == 2:
        return np.repeat(arr, 2, axis=0)
    if cur_ch > channels:
        return arr[:channels, :]
    reps = (channels + cur_ch - 1) // cur_ch
    return np.tile(arr, (reps, 1))[:channels, :]


def resample_audio_linear(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample (T,) or (C, T) audio array deterministically using NumPy linear interpolation."""
    arr = np.asarray(samples, dtype=np.float32)
    if orig_sr == target_sr or arr.size == 0:
        return arr.copy()
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr[np.newaxis, :]
    ch, n_in = arr.shape
    n_out = max(1, int(round(n_in * float(target_sr) / float(orig_sr))))
    x_old = np.linspace(0.0, 1.0, num=n_in, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
    out = np.empty((ch, n_out), dtype=np.float32)
    for c in range(ch):
        out[c] = np.interp(x_new, x_old, arr[c]).astype(np.float32)
    return out[0] if was_1d else out


def write_wav_pcm16(path: Path | str, samples: np.ndarray, sample_rate: int = 44100) -> Path:
    """Atomically write mono or stereo float32 audio [-1, 1] to 16-bit PCM WAV."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(samples, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[np.newaxis, :]
    if arr.ndim != 2:
        raise ValueError(f"Expected 1D or 2D audio array, got shape {arr.shape}")

    channels, n_samples = arr.shape
    interleaved = arr.T.reshape(-1)
    pcm16 = np.clip(np.round(interleaved * 32767.0), -32768, 32767).astype("<i2")

    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    try:
        with wave.open(str(tmp), "wb") as wf:
            wf.setnchannels(int(channels))
            wf.setsampwidth(2)
            wf.setframerate(int(sample_rate))
            wf.setnframes(int(n_samples))
            wf.writeframes(pcm16.tobytes())
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


def read_wav_float32(path: Path | str) -> tuple[np.ndarray, int]:
    """Read 8/16/24/32-bit PCM WAV into (channels, samples) float32 array in [-1, 1]."""
    src = Path(path)
    if not src.is_file():
        raise FileNotFoundError(f"WAV file not found: {src}")
    with wave.open(str(src), "rb") as wf:
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        raw_u8 = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            raw_u8[:, 0].astype(np.int32)
            | (raw_u8[:, 1].astype(np.int32) << 8)
            | (raw_u8[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed >= 0x800000, signed - 0x1000000, signed)
        data = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ExportError(f"Unsupported WAV sample width {sampwidth} bytes in {src}")

    if channels > 1:
        arr = data.reshape(-1, channels).T.copy()
    else:
        arr = data.reshape(1, -1).copy()
    return arr.astype(np.float32), int(sample_rate)


def fit_image_to_size(
    img: Image.Image,
    target_w: int,
    target_h: int,
    fit_mode: str = "pad",
) -> Image.Image:
    """Resize RGB image to exact (target_w, target_h) via letterbox pad or center crop."""
    rgb = img.convert("RGB")
    src_w, src_h = rgb.size
    if src_w == target_w and src_h == target_h:
        return rgb

    mode = fit_mode.lower()
    if mode == "crop":
        scale = max(target_w / max(1, src_w), target_h / max(1, src_h))
        new_w = max(target_w, int(round(src_w * scale)))
        new_h = max(target_h, int(round(src_h * scale)))
        resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
        left = max(0, (new_w - target_w) // 2)
        top = max(0, (new_h - target_h) // 2)
        return resized.crop((left, top, left + target_w, top + target_h))

    scale = min(target_w / max(1, src_w), target_h / max(1, src_h))
    new_w = max(1, min(target_w, int(round(src_w * scale))))
    new_h = max(1, min(target_h, int(round(src_h * scale))))
    resized = rgb.resize((new_w, new_h), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (target_w, target_h), (0, 0, 0))
    offset_x = (target_w - new_w) // 2
    offset_y = (target_h - new_h) // 2
    canvas.paste(resized, (offset_x, offset_y))
    return canvas


def write_mjpeg_avi(
    frames: Iterable[Image.Image | Path | str],
    out_path: Path | str,
    width: int,
    height: int,
    fps: int = 12,
    fit_mode: str = "pad",
) -> tuple[Path, int]:
    """Stream frames into a clean-room RIFF/MJPEG AVI container with O(1) RAM per frame."""
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
    fps_val = max(1, int(fps))
    usec_per_frame = max(1, int(round(1_000_000 / float(fps_val))))

    index_entries: list[tuple[int, int]] = []
    max_chunk_size = 0
    total_jpeg_bytes = 0
    frame_count = 0

    try:
        with tmp.open("wb") as fh:
            # RIFF header (size patched at end)
            fh.write(b"RIFF")
            riff_size_pos = fh.tell()
            fh.write(struct.pack("<I", 0))
            fh.write(b"AVI ")

            # hdrl LIST
            fh.write(b"LIST")
            hdrl_size_pos = fh.tell()
            fh.write(struct.pack("<I", 0))
            hdrl_start = fh.tell()
            fh.write(b"hdrl")

            # avih (56 bytes payload)
            fh.write(b"avih")
            fh.write(struct.pack("<I", 56))
            avih_pos = fh.tell()
            fh.write(
                struct.pack(
                    "<14I",
                    usec_per_frame,
                    0,  # dwMaxBytesPerSec
                    0,  # dwPaddingGranularity
                    0x10,  # AVIF_HASINDEX
                    0,  # dwTotalFrames (patched)
                    0,  # dwInitialFrames
                    1,  # dwStreams
                    0,  # dwSuggestedBufferSize (patched)
                    int(width),
                    int(height),
                    0,
                    0,
                    0,
                    0,
                )
            )

            # strl LIST
            fh.write(b"LIST")
            strl_size_pos = fh.tell()
            fh.write(struct.pack("<I", 0))
            strl_start = fh.tell()
            fh.write(b"strl")

            # strh (56 bytes payload)
            fh.write(b"strh")
            fh.write(struct.pack("<I", 56))
            strh_pos = fh.tell()
            fh.write(
                struct.pack(
                    "<4s4sIHHIIIIIIIIhhhh",
                    b"vids",
                    b"MJPG",
                    0,  # flags
                    0,  # priority
                    0,  # language
                    0,  # initial frames
                    1,  # scale
                    fps_val,  # rate
                    0,  # start
                    0,  # length (patched)
                    0,  # suggested buffer size (patched)
                    10000,  # quality
                    0,  # sample size
                    0,
                    0,
                    int(width),
                    int(height),
                )
            )

            # strf BITMAPINFOHEADER (40 bytes payload)
            fh.write(b"strf")
            fh.write(struct.pack("<I", 40))
            fh.write(
                struct.pack(
                    "<IIIHH4sIIIII",
                    40,
                    int(width),
                    int(height),
                    1,
                    24,
                    b"MJPG",
                    int(width) * int(height) * 3,
                    0,
                    0,
                    0,
                    0,
                )
            )

            strl_end = fh.tell()
            fh.seek(strl_size_pos)
            fh.write(struct.pack("<I", strl_end - strl_start))
            fh.seek(strl_end)

            hdrl_end = fh.tell()
            fh.seek(hdrl_size_pos)
            fh.write(struct.pack("<I", hdrl_end - hdrl_start))
            fh.seek(hdrl_end)

            # movi LIST
            fh.write(b"LIST")
            movi_size_pos = fh.tell()
            fh.write(struct.pack("<I", 0))
            movi_start = fh.tell()
            fh.write(b"movi")

            for item in frames:
                if isinstance(item, Image.Image):
                    im = item
                    should_close = False
                else:
                    im = Image.open(Path(item))
                    should_close = True
                try:
                    fitted = fit_image_to_size(im, width, height, fit_mode=fit_mode)
                    buf = io.BytesIO()
                    fitted.save(buf, format="JPEG", quality=90)
                    jpeg_bytes = buf.getvalue()
                finally:
                    if should_close:
                        im.close()

                chunk_offset = fh.tell() - movi_start
                chunk_size = len(jpeg_bytes)
                fh.write(b"00dc")
                fh.write(struct.pack("<I", chunk_size))
                fh.write(jpeg_bytes)
                if chunk_size % 2 == 1:
                    fh.write(b"\x00")

                index_entries.append((chunk_offset, chunk_size))
                max_chunk_size = max(max_chunk_size, chunk_size)
                total_jpeg_bytes += chunk_size
                frame_count += 1

            movi_end = fh.tell()
            fh.seek(movi_size_pos)
            fh.write(struct.pack("<I", movi_end - movi_start))
            fh.seek(movi_end)

            # idx1 chunk
            fh.write(b"idx1")
            fh.write(struct.pack("<I", len(index_entries) * 16))
            for offset, size in index_entries:
                fh.write(struct.pack("<4sIII", b"00dc", 0x10, offset, size))

            file_end = fh.tell()
            fh.seek(riff_size_pos)
            fh.write(struct.pack("<I", file_end - 8))

            avg_bytes_per_sec = max(1, int(total_jpeg_bytes * fps_val / max(1, frame_count)))
            fh.seek(avih_pos)
            fh.write(
                struct.pack(
                    "<14I",
                    usec_per_frame,
                    avg_bytes_per_sec,
                    0,
                    0x10,
                    frame_count,
                    0,
                    1,
                    max_chunk_size,
                    int(width),
                    int(height),
                    0,
                    0,
                    0,
                    0,
                )
            )

            fh.seek(strh_pos)
            fh.write(
                struct.pack(
                    "<4s4sIHHIIIIIIIIhhhh",
                    b"vids",
                    b"MJPG",
                    0,
                    0,
                    0,
                    0,
                    1,
                    fps_val,
                    0,
                    frame_count,
                    max_chunk_size,
                    10000,
                    0,
                    0,
                    0,
                    int(width),
                    int(height),
                )
            )

        if frame_count == 0:
            raise ExportError("Cannot write MJPEG AVI with zero frames.")
        os.replace(tmp, dest)
        return dest, frame_count
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def read_mjpeg_avi_frames(avi_path: Path | str) -> list[Image.Image]:
    """Extract JPEG-encoded video frames from a RIFF AVI file in pure Python."""
    src = Path(avi_path)
    if not src.is_file():
        raise FileNotFoundError(f"AVI file not found: {src}")
    data = src.read_bytes()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"AVI ":
        raise ExportError(f"Not a valid RIFF AVI file: {src}")

    frames: list[Image.Image] = []
    pos = 12
    end = len(data)

    def _scan_chunks(start: int, limit: int) -> None:
        idx = start
        while idx + 8 <= limit:
            tag = data[idx : idx + 4]
            size = struct.unpack_from("<I", data, idx + 4)[0]
            payload_start = idx + 8
            payload_end = min(limit, payload_start + size)
            if tag in (b"LIST", b"RIFF"):
                if payload_start + 4 <= payload_end:
                    _scan_chunks(payload_start + 4, payload_end)
            elif tag in (b"00dc", b"00db"):
                chunk = data[payload_start:payload_end]
                if chunk:
                    with Image.open(io.BytesIO(chunk)) as im:
                        frames.append(im.convert("RGB"))
            idx = payload_start + size + (size % 2)

    _scan_chunks(pos, end)
    if not frames:
        raise ExportError(f"No readable video frames found inside AVI: {src}")
    return frames


def export_audio(
    waveform: np.ndarray,
    sample_rate: int,
    out_path: Path | str,
    preset_name: str = "audio_master",
    *,
    output_format: str | None = None,
    normalize: bool = True,
    force_fallback: bool = False,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Export audio waveform to mastered WAV, AAC (.m4a), or MP3 using FFmpeg or pure Python."""
    cfg = config or load_config()
    preset = get_audio_preset(preset_name, config=cfg)
    target_sr = int(preset["sample_rate"])
    target_ch = int(preset["channels"])
    target_lufs = float(preset["loudness_lufs"])
    true_peak = float(preset["true_peak_dbtp"])
    lra = float(preset.get("lra", 11.0))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fmt = (output_format or dest.suffix.lstrip(".") or "wav").lower()
    if fmt == "aac":
        fmt = "m4a"

    arr = ensure_audio_channels(waveform, channels=target_ch)
    if int(sample_rate) != target_sr:
        arr = resample_audio_linear(arr, int(sample_rate), target_sr)

    norm_stats = {"rms_dbfs": 0.0, "peak_dbtp": 0.0, "gain_db": 0.0}
    if normalize:
        arr, norm_stats = normalize_audio_loudness(
            arr,
            sample_rate=target_sr,
            target_lufs=target_lufs,
            true_peak_dbtp=true_peak,
        )

    wav_path = dest if fmt == "wav" else dest.with_suffix(".wav")
    write_wav_pcm16(wav_path, arr, sample_rate=target_sr)

    ff_info = resolve_ffmpeg(cfg)
    ffmpeg_exe = None if force_fallback else ff_info.get("executable")
    backend_used = "pure_python"
    final_path = wav_path

    if fmt in ("m4a", "mp3") and ffmpeg_exe:
        codec = "aac" if fmt == "m4a" else "libmp3lame"
        bitrate = str(preset.get("audio_bitrate", "192k"))
        tmp_out = dest.with_name(f"{dest.stem}.{os.getpid()}.tmp.{fmt}")
        cmd = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(wav_path),
            "-ar",
            str(target_sr),
            "-ac",
            str(target_ch),
        ]
        if normalize:
            cmd.extend(["-af", f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}"])
        cmd.extend(["-c:a", codec, "-b:a", bitrate, str(tmp_out)])
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 0:
                os.replace(tmp_out, dest)
                final_path = dest
                backend_used = str(ff_info["backend"])
            else:
                if tmp_out.exists():
                    tmp_out.unlink(missing_ok=True)
                if not cfg.ffmpeg.allow_pure_python_fallback:
                    raise ExportError(f"FFmpeg audio export failed: {proc.stderr.strip()}")
        except OSError as exc:
            if tmp_out.exists():
                tmp_out.unlink(missing_ok=True)
            if not cfg.ffmpeg.allow_pure_python_fallback:
                raise ExportError(f"FFmpeg audio export failed: {exc}") from exc
    elif fmt == "wav" and ffmpeg_exe and normalize:
        # Verify/master via FFmpeg loudnorm when audio is >= 0.5s; keep pure-Python WAV if ultra-short or error
        duration_sec = arr.shape[-1] / float(target_sr)
        if duration_sec >= 0.5:
            tmp_wav = wav_path.with_name(f"{wav_path.stem}.{os.getpid()}.loudnorm.wav")
            cmd = [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(wav_path),
                "-ar",
                str(target_sr),
                "-ac",
                str(target_ch),
                "-af",
                f"loudnorm=I={target_lufs}:TP={true_peak}:LRA={lra}",
                "-c:a",
                "pcm_s16le",
                str(tmp_wav),
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                if proc.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 44:
                    os.replace(tmp_wav, wav_path)
                    backend_used = str(ff_info["backend"])
                else:
                    tmp_wav.unlink(missing_ok=True)
            except OSError:
                tmp_wav.unlink(missing_ok=True)

    return dict(
        ok=True,
        preset=preset_name,
        backend=backend_used,
        format=final_path.suffix.lstrip(".").lower(),
        output_path=str(final_path),
        wav_path=str(wav_path),
        sample_rate=target_sr,
        channels=target_ch,
        duration_sec=round(arr.shape[-1] / float(target_sr), 4),
        loudness_target_lufs=target_lufs,
        true_peak_dbtp=true_peak,
        pure_python_stats=norm_stats,
    )


def _collect_frame_inputs(frames: Path | str | Sequence[Path | str | Image.Image]) -> list[Path | Image.Image]:
    if isinstance(frames, (Path, str)):
        fdir = Path(frames)
        if not fdir.is_dir():
            raise ExportError(f"Frames directory not found: {fdir}")
        paths = sorted(
            p for p in fdir.iterdir()
            if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp", ".webp")
        )
        if not paths:
            raise ExportError(f"No image frames found in {fdir}")
        return list(paths)

    collected: list[Path | Image.Image] = []
    for item in frames:
        if isinstance(item, Image.Image):
            collected.append(item)
        else:
            p = Path(item)
            if not p.is_file():
                raise ExportError(f"Missing frame file: {p}")
            collected.append(p)
    if not collected:
        raise ExportError("Cannot export video with zero frames.")
    return collected


def export_video(
    frames: Path | str | Sequence[Path | str | Image.Image],
    out_path: Path | str,
    preset_name: str = "vertical_9_16",
    fps: int | None = None,
    audio_path: Path | str | None = None,
    draft: bool = True,
    fit_mode: str = "pad",
    force_fallback: bool = False,
    config: StudioConfig | None = None,
) -> dict[str, Any]:
    """Export frame sequence (+ optional audio) using H.264/AAC FFmpeg or pure-Python PNG+GIF+AVI+WAV fallback."""
    cfg = config or load_config()
    preset = get_video_preset(preset_name, config=cfg)
    width = int(preset["draft_width"] if draft else preset["width"])
    height = int(preset["draft_height"] if draft else preset["height"])
    fps_val = max(1, int(fps if fps is not None else preset["fps"]))
    lufs = float(preset.get("loudness_lufs", -14.0))
    tp = float(preset.get("true_peak_dbtp", -1.0))
    lra = float(preset.get("lra", 11.0))

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    frame_items = _collect_frame_inputs(frames)

    audio_file: Path | None = None
    if audio_path is not None:
        audio_file = Path(audio_path)
        if not audio_file.is_file():
            raise ExportError(f"Audio file not found for video export: {audio_file}")

    ff_info = resolve_ffmpeg(cfg)
    ffmpeg_exe = None if force_fallback else ff_info.get("executable")

    if ffmpeg_exe:
        stage_dir: Path | None = None
        try:
            # Stage sequential PNG inputs if needed
            if isinstance(frames, (Path, str)) and all(
                isinstance(p, Path) and p.name == f"frame_{i:04d}.png"
                for i, p in enumerate(frame_items, start=1)
            ):
                input_pattern = str(Path(frames) / "frame_%04d.png")
            else:
                stage_dir = dest.parent / f".ffmpeg_stage_{os.getpid()}"
                if stage_dir.exists():
                    shutil.rmtree(stage_dir)
                stage_dir.mkdir(parents=True, exist_ok=True)
                for idx, item in enumerate(frame_items, start=1):
                    dst_frame = stage_dir / f"frame_{idx:04d}.png"
                    if isinstance(item, Image.Image):
                        item.convert("RGB").save(dst_frame, format="PNG")
                    elif item.suffix.lower() == ".png":
                        shutil.copyfile(item, dst_frame)
                    else:
                        with Image.open(item) as im:
                            im.convert("RGB").save(dst_frame, format="PNG")
                input_pattern = str(stage_dir / "frame_%04d.png")

            mp4_path = dest if dest.suffix.lower() == ".mp4" else dest.with_suffix(".mp4")
            tmp_mp4 = mp4_path.with_name(f"{mp4_path.stem}.{os.getpid()}.tmp.mp4")
            if fit_mode.lower() == "crop":
                vf = (
                    f"scale={width}:{height}:force_original_aspect_ratio=increase:flags=lanczos,"
                    f"crop={width}:{height},format={preset.get('pix_fmt', 'yuv420p')}"
                )
            else:
                vf = (
                    f"scale={width}:{height}:force_original_aspect_ratio=decrease:flags=lanczos,"
                    f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2:black,format={preset.get('pix_fmt', 'yuv420p')}"
                )

            cmd = [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-framerate",
                str(fps_val),
                "-i",
                input_pattern,
            ]
            if audio_file is not None:
                cmd.extend(["-i", str(audio_file)])
            cmd.extend(
                [
                    "-vf",
                    vf,
                    "-c:v",
                    str(preset.get("video_codec", "libx264")),
                    "-pix_fmt",
                    str(preset.get("pix_fmt", "yuv420p")),
                    "-preset",
                    str(preset.get("preset", "veryfast")),
                    "-crf",
                    str(preset.get("crf", 23)),
                    "-movflags",
                    "+faststart",
                ]
            )
            if audio_file is not None:
                cmd.extend(
                    [
                        "-c:a",
                        str(preset.get("audio_codec", "aac")),
                        "-b:a",
                        str(preset.get("audio_bitrate", "192k")),
                        "-ar",
                        str(preset.get("sample_rate", 44100)),
                        "-af",
                        f"loudnorm=I={lufs}:TP={tp}:LRA={lra}",
                        "-shortest",
                    ]
                )
            cmd.append(str(tmp_mp4))
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size > 0:
                os.replace(tmp_mp4, mp4_path)
                return {
                    "ok": True,
                    "preset": preset_name,
                    "backend": str(ff_info["backend"]),
                    "format": "mp4",
                    "output_path": str(mp4_path),
                    "width": width,
                    "height": height,
                    "fps": fps_val,
                    "frame_count": len(frame_items),
                    "draft": bool(draft),
                    "has_audio": audio_file is not None,
                }
            if tmp_mp4.exists():
                tmp_mp4.unlink(missing_ok=True)
            if not cfg.ffmpeg.allow_pure_python_fallback:
                raise ExportError(f"FFmpeg video export failed: {proc.stderr.strip()}")
        finally:
            if stage_dir is not None and stage_dir.exists():
                shutil.rmtree(stage_dir, ignore_errors=True)

    # Pure-Python fallback: stream PNG sequence + animated GIF + clean-room MJPEG AVI + mastered WAV
    if audio_file is not None and audio_file.suffix.lower() != ".wav":
        raise ExportError(
            f"Pure-Python fallback video export requires '.wav' audio, got '{audio_file.suffix or '<none>'}' ({audio_file})."
        )
    stem = dest.stem or "export"
    frames_export_dir = dest.parent / "frames_export" / stem
    frames_export_dir.mkdir(parents=True, exist_ok=True)
    for old_png in frames_export_dir.glob("frame_*.png"):
        old_png.unlink(missing_ok=True)

    exported_pngs: list[Path] = []
    for idx, item in enumerate(frame_items, start=1):
        if isinstance(item, Image.Image):
            fitted = fit_image_to_size(item, width, height, fit_mode=fit_mode)
        else:
            with Image.open(item) as im:
                fitted = fit_image_to_size(im, width, height, fit_mode=fit_mode)
        png_out = frames_export_dir / f"frame_{idx:04d}.png"
        fitted.save(png_out, format="PNG")
        exported_pngs.append(png_out)

    avi_path = dest.parent / f"{stem}.avi"
    write_mjpeg_avi(exported_pngs, avi_path, width=width, height=height, fps=fps_val, fit_mode=fit_mode)

    gif_path = dest.parent / f"{stem}.gif"
    gif_frames: list[Image.Image] = []
    try:
        for p in exported_pngs:
            with Image.open(p) as im:
                gif_frames.append(im.convert("RGB"))
        duration_ms = max(20, int(round(1000.0 / float(fps_val))))
        gif_frames[0].save(
            gif_path,
            format="GIF",
            save_all=True,
            append_images=gif_frames[1:],
            duration=duration_ms,
            loop=0,
        )
    finally:
        for gf in gif_frames:
            gf.close()

    audio_wav_path: str | None = None
    if audio_file is not None:
        wav_samples, wav_sr = read_wav_float32(audio_file)
        aud_res = export_audio(
            wav_samples,
            wav_sr,
            dest.parent / f"{stem}.wav",
            preset_name="audio_master",
            output_format="wav",
            normalize=True,
            force_fallback=True,
            config=cfg,
        )
        audio_wav_path = aud_res["output_path"]

    return {
        "ok": True,
        "preset": preset_name,
        "backend": "pure_python",
        "format": "avi",
        "output_path": str(avi_path),
        "avi_path": str(avi_path),
        "gif_path": str(gif_path),
        "frames_dir": str(frames_export_dir),
        "audio_wav_path": audio_wav_path,
        "width": width,
        "height": height,
        "fps": fps_val,
        "frame_count": len(exported_pngs),
        "draft": bool(draft),
        "has_audio": audio_wav_path is not None,
    }
