"""Deterministic data preprocessing and SHA-256 dataset fingerprinting."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import shutil
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from studio.core.config import find_repo_root
from studio.core.manifest import sha256_file
from studio.data.verify_sources import verify_manifest


def _center_crop_resize_rgb(src_path: Path, dst_path: Path, size: int = 64) -> None:
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        w, h = rgb.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        cropped = rgb.crop((left, top, left + side, top + side))
        resized = cropped.resize((size, size), Image.Resampling.BICUBIC)
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        resized.save(dst_path, format="PNG")


def _load_idx_images_subset(
    images_gz: Path,
    labels_gz: Path | None,
    count: int = 200,
    seed: int = 42,
    target_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    with gzip.open(images_gz, "rb") as fh:
        magic, n_imgs, rows, cols = struct.unpack(">IIII", fh.read(16))
        if magic != 2051:
            raise ValueError(f"Unexpected IDX3 magic {magic} in {images_gz}")
        raw_bytes = fh.read(n_imgs * rows * cols)
    imgs = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(n_imgs, rows, cols)

    if labels_gz is not None and labels_gz.is_file():
        with gzip.open(labels_gz, "rb") as fh:
            lmagic, n_lbls = struct.unpack(">II", fh.read(8))
            if lmagic != 2049:
                raise ValueError(f"Unexpected IDX1 magic {lmagic} in {labels_gz}")
            lbl_bytes = fh.read(n_lbls)
        labels = np.frombuffer(lbl_bytes, dtype=np.uint8)
    else:
        labels = np.zeros(n_imgs, dtype=np.uint8)

    rng = np.random.default_rng(seed)
    take = min(count, n_imgs)
    indices = np.sort(rng.choice(n_imgs, size=take, replace=False))

    out = np.zeros((take, 3, target_size, target_size), dtype=np.float32)
    for out_i, src_i in enumerate(indices):
        pil = Image.fromarray(imgs[src_i], mode="L").resize(
            (target_size, target_size), Image.Resampling.BICUBIC
        )
        arr = np.asarray(pil, dtype=np.float32) / 255.0
        out[out_i, 0] = arr
        out[out_i, 1] = arr
        out[out_i, 2] = arr

    return out, labels[indices].astype(np.int64)


def _read_wav_mono_16k(wav_path: Path, max_sec: float = 4.0, target_sr: int = 16000) -> np.ndarray:
    with wave.open(str(wav_path), "rb") as wf:
        n_channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sampwidth == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sampwidth == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sampwidth == 3:
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        signed = (
            arr[:, 0].astype(np.int32)
            | (arr[:, 1].astype(np.int32) << 8)
            | (arr[:, 2].astype(np.int32) << 16)
        )
        signed = np.where(signed & 0x800000, signed - 0x1000000, signed)
        samples = signed.astype(np.float32) / 8388608.0
    elif sampwidth == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width {sampwidth} in {wav_path}")

    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)

    max_src_frames = int(sr * max_sec)
    if len(samples) > max_src_frames:
        samples = samples[:max_src_frames]

    if sr != target_sr and len(samples) > 1:
        target_len = max(1, int(round(len(samples) * (target_sr / float(sr)))))
        x_old = np.linspace(0.0, 1.0, num=len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)

    peak = float(np.max(np.abs(samples))) if len(samples) else 0.0
    if peak > 1e-6:
        samples = (samples / peak * 0.95).astype(np.float32)
    return samples


def _write_wav_mono_16k(samples: np.ndarray, dst_path: Path, sr: int = 16000) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(dst_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64) -> np.ndarray:
    low_mel = 2595.0 * math.log10(1.0 + 20.0 / 700.0)
    high_mel = 2595.0 * math.log10(1.0 + (sr / 2.0) / 700.0)
    mel_pts = np.linspace(low_mel, high_mel, n_mels + 2, dtype=np.float64)
    hz_pts = 700.0 * (np.power(10.0, mel_pts / 2595.0) - 1.0)
    bins = np.floor((n_fft + 1) * hz_pts / sr).astype(int)

    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        f_left, f_center, f_right = int(bins[m - 1]), int(bins[m]), int(bins[m + 1])
        if f_center > f_left:
            for k in range(f_left, f_center):
                fb[m - 1, k] = (k - f_left) / float(f_center - f_left)
        if f_right > f_center:
            for k in range(f_center, f_right):
                fb[m - 1, k] = (f_right - k) / float(f_right - f_center)
    return fb


def _compute_log_mel(samples: np.ndarray, sr: int = 16000, n_fft: int = 512, hop: int = 256, n_mels: int = 64) -> np.ndarray:
    if len(samples) < n_fft:
        samples = np.pad(samples, (0, n_fft - len(samples)))
    window = np.hanning(n_fft).astype(np.float32)
    frames = []
    for start in range(0, len(samples) - n_fft + 1, hop):
        seg = samples[start : start + n_fft] * window
        spec = np.abs(np.fft.rfft(seg)) ** 2
        frames.append(spec)
    power = np.stack(frames, axis=1).astype(np.float32)  # (freq, time)
    fb = _mel_filterbank(sr=sr, n_fft=n_fft, n_mels=n_mels)
    mel = np.maximum(fb @ power, 1e-8)
    return np.log(mel).astype(np.float32)


def _find_ffmpeg_bin(repo_root: Path) -> Path | None:
    cand = repo_root / "bin" / "ffmpeg.exe"
    if cand.is_file():
        return cand
    found = shutil.which("ffmpeg")
    return Path(found) if found else None


def _decode_via_ffmpeg_to_wav(src_audio: Path, tmp_wav: Path, ffmpeg_bin: Path) -> bool:
    cmd = [
        str(ffmpeg_bin),
        "-y",
        "-i",
        str(src_audio),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-t",
        "4",
        "-f",
        "wav",
        str(tmp_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    return res.returncode == 0 and tmp_wav.is_file() and tmp_wav.stat().st_size > 44


def _assign_split(item_id: str, index: int) -> str:
    # Deterministic split ensuring both train and val are populated even on tiny seeds
    if index == 0:
        return "train"
    if index == 1:
        return "val"
    h = int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 5 == 0) else "train"


def prepare_dataset(
    manifest_path: Path | str = "sources/manifest.json",
    out_dir: Path | str = "data/processed/v1",
    seed: int = 42,
    version: str = "v1",
    repo_root: Path | None = None,
    offline: bool = True,
) -> dict[str, Any]:
    """Verify sources and deterministically build processed image/audio splits + fingerprint."""
    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    m_path = Path(manifest_path) if Path(manifest_path).is_absolute() else (root / manifest_path)
    target_out = Path(out_dir) if Path(out_dir).is_absolute() else (root / out_dir)

    gate = verify_manifest(m_path, offline=offline, repo_root=root)
    if not gate["ok"]:
        raise RuntimeError(f"Legal verification gate failed: {gate['failures']}")

    manifest = json.loads(m_path.read_text(encoding="utf-8"))
    entries = manifest["entries"]

    if target_out.exists():
        shutil.rmtree(target_out)
    img_dir = target_out / "images"
    aud_dir = target_out / "audio"
    img_dir.mkdir(parents=True, exist_ok=True)
    aud_dir.mkdir(parents=True, exist_ok=True)

    metadata_items: list[dict[str, Any]] = []
    img_entries = [e for e in entries if e["kind"] == "dataset_image"]
    aud_entries = [e for e in entries if e["kind"] == "dataset_audio"]

    # Track Fashion-MNIST pair if present
    fmnist_imgs = next((e for e in img_entries if "images-idx3-ubyte" in e["local_cache_path"]), None)
    fmnist_lbls = next((e for e in img_entries if "labels-idx1-ubyte" in e["local_cache_path"]), None)

    std_img_idx = 0
    for entry in img_entries:
        rel = entry["local_cache_path"]
        src_file = root / rel
        if "idx3-ubyte" in rel or "idx1-ubyte" in rel:
            continue
        tags = list(entry.get("tags", []))
        if "character" in tags:
            category = "character"
            scenery_depth = "none"
            char_id = entry["id"]
        elif "near_scenery" in tags:
            category = "near_scenery"
            scenery_depth = "near"
            char_id = None
        elif "far_scenery" in tags:
            category = "far_scenery"
            scenery_depth = "far"
            char_id = None
        else:
            category = "general"
            scenery_depth = "none"
            char_id = None

        split = _assign_split(entry["id"], std_img_idx)
        std_img_idx += 1
        out_png = img_dir / f"{entry['id']}.png"
        _center_crop_resize_rgb(src_file, out_png, size=64)
        metadata_items.append(
            {
                "id": entry["id"],
                "modality": "image",
                "category": category,
                "character_id": char_id,
                "scenery_depth": scenery_depth,
                "split": split,
                "rel_path": out_png.relative_to(target_out).as_posix(),
            }
        )

    if fmnist_imgs is not None:
        imgs_arr, lbls_arr = _load_idx_images_subset(
            root / fmnist_imgs["local_cache_path"],
            (root / fmnist_lbls["local_cache_path"]) if fmnist_lbls else None,
            count=200,
            seed=seed,
            target_size=64,
        )
        npy_imgs_path = img_dir / "fashion_subset_64x64.npy"
        npy_lbls_path = img_dir / "fashion_labels.npy"
        np.save(npy_imgs_path, imgs_arr)
        np.save(npy_lbls_path, lbls_arr)
        metadata_items.append(
            {
                "id": fmnist_imgs["id"],
                "modality": "image",
                "category": "fashion_item",
                "character_id": None,
                "scenery_depth": "none",
                "split": "train",
                "sample_count": int(imgs_arr.shape[0]),
                "rel_path": npy_imgs_path.relative_to(target_out).as_posix(),
            }
        )

    ffmpeg_bin = _find_ffmpeg_bin(root)
    aud_idx = 0
    for entry in aud_entries:
        src_file = root / entry["local_cache_path"]
        ext = src_file.suffix.lower()
        samples: np.ndarray | None = None
        status = "processed"

        if ext == ".wav":
            samples = _read_wav_mono_16k(src_file, max_sec=4.0, target_sr=16000)
        elif ffmpeg_bin is not None:
            with tempfile.TemporaryDirectory() as td:
                tmp_wav = Path(td) / f"{entry['id']}.wav"
                if _decode_via_ffmpeg_to_wav(src_file, tmp_wav, ffmpeg_bin):
                    samples = _read_wav_mono_16k(tmp_wav, max_sec=4.0, target_sr=16000)
                else:
                    status = "skipped_ffmpeg_decode_error"
        else:
            status = "skipped_no_ffmpeg"

        split = _assign_split(entry["id"], aud_idx)
        aud_idx += 1
        if samples is not None:
            out_wav = aud_dir / f"{entry['id']}.wav"
            out_mel = aud_dir / f"{entry['id']}_mel.npy"
            _write_wav_mono_16k(samples, out_wav, sr=16000)
            mel = _compute_log_mel(samples, sr=16000)
            np.save(out_mel, mel)
            metadata_items.append(
                {
                    "id": entry["id"],
                    "modality": "audio",
                    "category": "music",
                    "split": split,
                    "status": status,
                    "duration_sec": round(len(samples) / 16000.0, 4),
                    "mel_shape": list(mel.shape),
                    "rel_path": out_wav.relative_to(target_out).as_posix(),
                    "mel_rel_path": out_mel.relative_to(target_out).as_posix(),
                }
            )
        else:
            metadata_items.append(
                {
                    "id": entry["id"],
                    "modality": "audio",
                    "category": "music",
                    "split": split,
                    "status": status,
                }
            )

    metadata_path = target_out / "metadata.json"
    metadata_payload = {
        "schema_version": "1.0",
        "version": version,
        "seed": seed,
        "items": metadata_items,
    }
    metadata_path.write_text(json.dumps(metadata_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Compute deterministic fingerprint across all files in out_dir (except fingerprint itself)
    file_records: list[dict[str, Any]] = []
    total_bytes = 0
    item_lookup: dict[str, dict[str, Any]] = {}
    for it in metadata_items:
        if "rel_path" in it:
            item_lookup[it["rel_path"]] = it
        if "mel_rel_path" in it:
            item_lookup[it["mel_rel_path"]] = it

    for p in sorted(target_out.rglob("*")):
        if not p.is_file() or p.name == "dataset_fingerprint.json":
            continue
        rel_p = p.relative_to(target_out).as_posix()
        size_b = p.stat().st_size
        total_bytes += size_b
        digest = sha256_file(p)
        meta_ref = item_lookup.get(rel_p, {})
        mod = meta_ref.get("modality", "metadata" if rel_p == "metadata.json" else "image")
        spl = meta_ref.get("split", "shared")
        file_records.append(
            {
                "rel_path": rel_p,
                "sha256": digest,
                "bytes": size_b,
                "modality": mod,
                "split": spl,
            }
        )

    canonical_pairs = [[r["rel_path"], r["sha256"]] for r in sorted(file_records, key=lambda x: x["rel_path"])]
    dataset_sha256 = hashlib.sha256(
        json.dumps(canonical_pairs, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    fingerprint = {
        "version": version,
        "source_manifest": "sources/manifest.json",
        "seed": seed,
        "file_count": len(file_records),
        "total_bytes": total_bytes,
        "files": file_records,
        "dataset_sha256": dataset_sha256,
    }
    fp_path = target_out / "dataset_fingerprint.json"
    fp_path.write_text(json.dumps(fingerprint, indent=2) + "\n", encoding="utf-8")
    return fingerprint
