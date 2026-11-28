"""Tier 1 opaque-box E2E tests for F7 (Dual-Mode Image), F8 (Dual-Mode Video + Character/Scenery),
F9 (Dual-Mode Music/Audio), and F10 (Social Media Export Presets).

Derived strictly from ORIGINAL_REQUEST.md, PROJECT.md, and tests/e2e/harness.py + rubrics.py.
Zero imports from or inspection of studio/.
"""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional
import unittest
import uuid

from tests.e2e import harness, rubrics


def _make_tmpdir(tc: unittest.TestCase) -> Path:
    tmp = tempfile.TemporaryDirectory()
    tc.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def _register_project(tc: unittest.TestCase, prefix: str) -> tuple[str, Path]:
    project_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    proj_dir = harness.REPO_ROOT / "workspace" / "projects" / project_id
    tc.addCleanup(shutil.rmtree, proj_dir, ignore_errors=True)
    return project_id, proj_dir


def _collect_pngs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*.png") if p.is_file())


def _collect_wavs(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*.wav") if p.is_file())


def _collect_nonempty_files(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.stat().st_size > 0)


def _load_video_artifacts(
    tc: unittest.TestCase,
    proj_dir: Path,
    out_dir: Path,
    expected_project_id: str,
    expected_frames: int,
) -> tuple[dict[str, Any], list[Path], list[dict[str, Any]]]:
    timeline_path = proj_dir / "timeline.json"
    tc.assertTrue(timeline_path.is_file(), msg=f"Missing timeline.json at {timeline_path}")
    timeline = json.loads(timeline_path.read_text(encoding="utf-8"))

    tc.assertEqual(timeline.get("project_id"), expected_project_id)
    for key in ("preset", "width", "height", "fps", "scenery_mode", "frames"):
        tc.assertIn(key, timeline, msg=f"timeline.json missing key {key!r}: {timeline}")

    frame_entries = timeline["frames"]
    tc.assertEqual(len(frame_entries), expected_frames, msg=f"Expected {expected_frames} frames, got {len(frame_entries)}")

    frame_paths: list[Path] = []
    frame_infos: list[dict[str, Any]] = []
    for entry in frame_entries:
        fname = entry["filename"]
        cand = proj_dir / "frames" / fname
        if not cand.is_file():
            cand = proj_dir / fname
        tc.assertTrue(cand.is_file(), msg=f"Missing frame file {cand}")
        info = harness.validate_png_file(cand)
        tc.assertTrue(info["valid"], msg=f"Invalid PNG frame {cand}: {info}")
        tc.assertEqual(info["width"], int(timeline["width"]))
        tc.assertEqual(info["height"], int(timeline["height"]))
        if entry.get("sha256"):
            tc.assertEqual(harness.sha256_file(cand), entry["sha256"], msg=f"SHA-256 mismatch for {cand}")
        frame_paths.append(cand)
        frame_infos.append(info)

    exports = _collect_nonempty_files(out_dir)
    tc.assertGreaterEqual(len(exports), 1, msg=f"No exported output files in {out_dir}")
    return timeline, frame_paths, frame_infos


class TestT1F7DualModeImage(unittest.TestCase):
    """F7: Dual-Mode Image Pipeline (Generate & Input, Single & Batch, CLI & HTTP)."""

    def test_t1_f7_01_generate_single_png(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "out_single"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "a bright coastal lighthouse at dawn",
                "--count",
                "1",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        pngs = _collect_pngs(out_dir)
        self.assertEqual(len(pngs), 1, msg=f"Expected 1 PNG in {out_dir}, got {pngs}")
        info = harness.validate_png_file(pngs[0])
        self.assertTrue(info["valid"], msg=info)
        self.assertFalse(info["is_solid"], msg=f"Generated PNG should not be degenerate solid: {info}")

    def test_t1_f7_02_generate_batch_distinct_pngs(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "out_batch"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "generate",
                "--prompt",
                "colorful botanical garden path",
                "--count",
                "3",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        pngs = _collect_pngs(out_dir)
        self.assertEqual(len(pngs), 3, msg=f"Expected 3 PNGs in {out_dir}, got {pngs}")
        hashes: set[str] = set()
        for p in pngs:
            info = harness.validate_png_file(p)
            self.assertTrue(info["valid"], msg=info)
            self.assertFalse(info["is_solid"], msg=info)
            hashes.add(harness.sha256_file(p))
        self.assertEqual(len(hashes), 3, msg="Batch generated images must be 3 distinct files")

    def test_t1_f7_03_input_mode_single_and_batch_restyle(self) -> None:
        tmp = _make_tmpdir(self)
        in1 = harness.make_synthetic_png(tmp / "in1.png", 64, 64, pattern="character_a")
        in2 = harness.make_synthetic_png(tmp / "in2.png", 64, 64, pattern="near")
        out_dir = tmp / "out_input"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "input",
                "--input-paths",
                str(in1),
                str(in2),
                "--prompt",
                "restyle warm watercolor",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        pngs = _collect_pngs(out_dir)
        self.assertGreaterEqual(len(pngs), 2, msg=f"Expected >= 2 transformed PNGs, got {pngs}")
        for p in pngs:
            info = harness.validate_png_file(p)
            self.assertTrue(info["valid"], msg=info)
            self.assertFalse(info["is_solid"], msg=info)

    def test_t1_f7_04_character_ref_and_scenery_options(self) -> None:
        tmp = _make_tmpdir(self)
        char_ref = harness.make_synthetic_png(tmp / "char_ref.png", 64, 64, pattern="character_a")
        for scenery_mode, extra in (
            ("near", []),
            ("far", []),
            ("custom", ["--scenery-text", "mountain sunset"]),
        ):
            out_dir = tmp / f"out_{scenery_mode}"
            res = harness.run_cli(
                [
                    "run-image",
                    "--mode",
                    "generate",
                    "--prompt",
                    "traveler standing on trail",
                    "--character-ref",
                    str(char_ref),
                    "--scenery",
                    scenery_mode,
                    *extra,
                    "--count",
                    "1",
                    "--out",
                    str(out_dir),
                ]
            )
            self.assertEqual(
                res.returncode,
                0,
                msg=f"scenery={scenery_mode} failed.\nSTDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}",
            )
            pngs = _collect_pngs(out_dir)
            self.assertEqual(len(pngs), 1, msg=f"Expected 1 PNG for scenery={scenery_mode}")
            info = harness.validate_png_file(pngs[0])
            self.assertTrue(info["valid"], msg=info)
            self.assertFalse(info["is_solid"], msg=info)

    def test_t1_f7_05_http_generate_and_input_image(self) -> None:
        tmp = _make_tmpdir(self)
        in_png = harness.make_synthetic_png(tmp / "in.png", 64, 64, pattern="character_b")
        out_gen = tmp / "http_gen"
        out_in = tmp / "http_in"

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body={
                    "mode": "generate",
                    "prompt": "emerald meadow sunrise",
                    "count": 2,
                    "scenery": "far",
                    "out": str(out_gen),
                },
            )
            self.assertEqual(r_gen.status, 200, msg=f"HTTP generate failed: {r_gen}")
            self.assertIsNotNone(r_gen.json_data)
            gen_pngs = _collect_pngs(out_gen)
            self.assertEqual(len(gen_pngs), 2, msg=f"Expected 2 PNGs in {out_gen}, response={r_gen.json_data}")
            for p in gen_pngs:
                self.assertTrue(harness.validate_png_file(p)["valid"])

            r_in = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body={
                    "mode": "input",
                    "prompt": "enhance contrast and clarity",
                    "input_paths": [str(in_png)],
                    "out": str(out_in),
                },
            )
            self.assertEqual(r_in.status, 200, msg=f"HTTP input failed: {r_in}")
            self.assertIsNotNone(r_in.json_data)
            in_pngs = _collect_pngs(out_in)
            self.assertGreaterEqual(len(in_pngs), 1, msg=f"Expected >= 1 PNG in {out_in}")
            self.assertTrue(harness.validate_png_file(in_pngs[0])["valid"])


class TestT1F8DualModeVideoCharScenery(unittest.TestCase):
    """F8: Dual-Mode Video Pipeline + Character Lock (z_id) + Near/Far/Custom Scenery."""

    def test_t1_f8_01_generate_video_frames_and_timeline(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "vid_out"
        pid, proj_dir = _register_project(self, "e2e_t1_f8_01")

        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "animated character walking by river",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        timeline, frame_paths, _ = _load_video_artifacts(self, proj_dir, out_dir, pid, expected_frames=4)
        self.assertEqual(int(timeline["fps"]), 4)
        self.assertEqual(len(frame_paths), 4)

    def test_t1_f8_02_input_mode_video_frames_and_output(self) -> None:
        tmp = _make_tmpdir(self)
        in1 = harness.make_synthetic_png(tmp / "src1.png", 64, 64, pattern="character_a")
        in2 = harness.make_synthetic_png(tmp / "src2.png", 64, 64, pattern="near")
        out_dir = tmp / "vid_in_out"
        pid, proj_dir = _register_project(self, "e2e_t1_f8_02")

        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "input",
                "--input-paths",
                str(in1),
                str(in2),
                "--prompt",
                "stylize smooth motion",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        timeline, frame_paths, _ = _load_video_artifacts(self, proj_dir, out_dir, pid, expected_frames=4)
        self.assertEqual(len(frame_paths), 4)
        source_modes = {str(f.get("source_mode", "")).lower() for f in timeline["frames"]}
        self.assertTrue(any("input" in m for m in source_modes), msg=f"Expected input source_mode: {timeline}")

    def test_t1_f8_03_character_consistency_rubric(self) -> None:
        tmp = _make_tmpdir(self)
        char_a = harness.make_synthetic_png(tmp / "char_a.png", 64, 64, pattern="character_a")
        char_b = harness.make_synthetic_png(tmp / "char_b.png", 64, 64, pattern="character_b")
        out_a = tmp / "out_char_a"
        out_b = tmp / "out_char_b"
        pid_a, proj_a = _register_project(self, "e2e_t1_f8_03a")
        pid_b, proj_b = _register_project(self, "e2e_t1_f8_03b")

        res_a = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "character standing in courtyard",
                "--character-ref",
                str(char_a),
                "--scenery",
                "near",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_a,
                "--out",
                str(out_a),
            ]
        )
        self.assertEqual(res_a.returncode, 0, msg=f"Char A failed:\n{res_a.stderr}")

        res_b = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "character standing in courtyard",
                "--character-ref",
                str(char_b),
                "--scenery",
                "near",
                "--frames",
                "4",
                "--fps",
                "4",
                "--project",
                pid_b,
                "--out",
                str(out_b),
            ]
        )
        self.assertEqual(res_b.returncode, 0, msg=f"Char B failed:\n{res_b.stderr}")

        tl_a, frames_a, _ = _load_video_artifacts(self, proj_a, out_a, pid_a, expected_frames=4)
        tl_b, frames_b, _ = _load_video_artifacts(self, proj_b, out_b, pid_b, expected_frames=4)

        rubric_res = rubrics.evaluate_character_consistency(frames_a, diff_char_frames=frames_b)
        self.assertTrue(rubric_res["passed"], msg=f"Character consistency rubric failed: {rubric_res}")
        self.assertEqual(rubric_res["valid_png_count"], 4)
        self.assertEqual(rubric_res["non_solid_count"], 4)
        self.assertGreaterEqual(rubric_res["identity_separation"], 0.05)
        if tl_a.get("character_id_seed") is not None and tl_b.get("character_id_seed") is not None:
            self.assertNotEqual(tl_a["character_id_seed"], tl_b["character_id_seed"])

    def test_t1_f8_04_scenery_near_vs_far_rubric(self) -> None:
        tmp = _make_tmpdir(self)
        char_a = harness.make_synthetic_png(tmp / "char_a.png", 64, 64, pattern="character_a")
        out_near = tmp / "out_near"
        out_far = tmp / "out_far"
        pid_near, proj_near = _register_project(self, "e2e_t1_f8_04n")
        pid_far, proj_far = _register_project(self, "e2e_t1_f8_04f")

        res_near = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "close-up foreground garden detail",
                "--character-ref",
                str(char_a),
                "--scenery",
                "near",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid_near,
                "--out",
                str(out_near),
            ]
        )
        self.assertEqual(res_near.returncode, 0, msg=res_near.stderr)

        res_far = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "wide distant mountain horizon sky",
                "--character-ref",
                str(char_a),
                "--scenery",
                "far",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid_far,
                "--out",
                str(out_far),
            ]
        )
        self.assertEqual(res_far.returncode, 0, msg=res_far.stderr)

        tl_near, frames_near, _ = _load_video_artifacts(self, proj_near, out_near, pid_near, expected_frames=3)
        tl_far, frames_far, _ = _load_video_artifacts(self, proj_far, out_far, pid_far, expected_frames=3)
        self.assertEqual(tl_near["scenery_mode"], "near")
        self.assertEqual(tl_far["scenery_mode"], "far")

        comp = rubrics.evaluate_scenery_mode(frames_near, frames_far)
        self.assertTrue(comp["passed"], msg=f"Near vs Far comparative rubric failed: {comp}")
        self.assertGreaterEqual(comp["near_vs_far_distance"], 0.12)

        single_near = rubrics.evaluate_scenery_mode(frames_near, mode="near")
        self.assertTrue(single_near["passed"], msg=f"Single near rubric failed: {single_near}")
        single_far = rubrics.evaluate_scenery_mode(frames_far, mode="far")
        self.assertTrue(single_far["passed"], msg=f"Single far rubric failed: {single_far}")

    def test_t1_f8_05_scenery_custom_text_and_rubric(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "out_custom"
        pid, proj_dir = _register_project(self, "e2e_t1_f8_05")

        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "calm explorer looking at lake",
                "--scenery",
                "custom",
                "--scenery-text",
                "mountain sunset",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=res.stderr)
        timeline, frame_paths, _ = _load_video_artifacts(self, proj_dir, out_dir, pid, expected_frames=3)
        self.assertEqual(timeline["scenery_mode"], "custom")

        custom_rubric = rubrics.evaluate_scenery_mode(frame_paths, mode="custom")
        self.assertTrue(custom_rubric["passed"], msg=f"Custom scenery rubric failed: {custom_rubric}")

    def test_t1_f8_06_http_generate_and_input_video(self) -> None:
        tmp = _make_tmpdir(self)
        in_png = harness.make_synthetic_png(tmp / "frame_in.png", 64, 64, pattern="character_a")
        out_gen = tmp / "http_vid_gen"
        out_in = tmp / "http_vid_in"
        pid_gen, proj_gen = _register_project(self, "e2e_t1_f8_06g")
        pid_in, proj_in = _register_project(self, "e2e_t1_f8_06i")

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/video",
                body={
                    "mode": "generate",
                    "prompt": "traveler on ridge",
                    "scenery": "far",
                    "preset": "youtube_16_9",
                    "frames": 3,
                    "fps": 4,
                    "project": pid_gen,
                    "out": str(out_gen),
                },
            )
            self.assertEqual(r_gen.status, 200, msg=f"HTTP video generate failed: {r_gen}")
            self.assertIsNotNone(r_gen.json_data)
            _load_video_artifacts(self, proj_gen, out_gen, pid_gen, expected_frames=3)

            r_in = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/video",
                body={
                    "mode": "input",
                    "prompt": "animate gentle pan",
                    "input_paths": [str(in_png)],
                    "preset": "ig_square_1_1",
                    "frames": 3,
                    "fps": 4,
                    "project": pid_in,
                    "out": str(out_in),
                },
            )
            self.assertEqual(r_in.status, 200, msg=f"HTTP video input failed: {r_in}")
            self.assertIsNotNone(r_in.json_data)
            _load_video_artifacts(self, proj_in, out_in, pid_in, expected_frames=3)


class TestT1F9DualModeMusicAudio(unittest.TestCase):
    """F9: Dual-Mode Music/Audio Pipeline (Generate & Input, Single & Batch, CLI & HTTP)."""

    def test_t1_f9_01_generate_music_non_silent_wav(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "music_gen"
        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "calm lo-fi",
                "--bpm",
                "90",
                "--duration-sec",
                "2.0",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        wavs = _collect_wavs(out_dir)
        self.assertGreaterEqual(len(wavs), 1, msg=f"No WAV output in {out_dir}")
        info = harness.validate_wav_file(wavs[0], min_duration_sec=1.5)
        self.assertTrue(info["valid"], msg=info)
        self.assertTrue(info["non_silent"], msg=info)
        self.assertFalse(info["clipped"], msg=info)

    def test_t1_f9_02_generate_respects_duration_sec(self) -> None:
        tmp = _make_tmpdir(self)
        out_short = tmp / "music_1s"
        out_long = tmp / "music_3s"

        res1 = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "gentle acoustic pulse",
                "--bpm",
                "100",
                "--duration-sec",
                "1.0",
                "--out",
                str(out_short),
            ]
        )
        self.assertEqual(res1.returncode, 0, msg=res1.stderr)

        res3 = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "gentle acoustic pulse",
                "--bpm",
                "100",
                "--duration-sec",
                "3.0",
                "--out",
                str(out_long),
            ]
        )
        self.assertEqual(res3.returncode, 0, msg=res3.stderr)

        w1 = _collect_wavs(out_short)[0]
        w3 = _collect_wavs(out_long)[0]
        i1 = harness.validate_wav_file(w1, min_duration_sec=0.7)
        i3 = harness.validate_wav_file(w3, min_duration_sec=2.5)
        self.assertTrue(i1["valid"] and i1["non_silent"], msg=i1)
        self.assertTrue(i3["valid"] and i3["non_silent"], msg=i3)
        self.assertAlmostEqual(i1["duration_sec"], 1.0, delta=0.35)
        self.assertAlmostEqual(i3["duration_sec"], 3.0, delta=0.35)
        self.assertGreater(i3["duration_sec"], i1["duration_sec"])

    def test_t1_f9_03_input_mode_single_wav(self) -> None:
        tmp = _make_tmpdir(self)
        in_wav = harness.make_synthetic_wav(tmp / "in.wav", duration_sec=1.0, sample_rate=16000, freq_hz=440.0)
        out_dir = tmp / "music_in_single"

        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(in_wav),
                "--prompt",
                "loop",
                "--bpm",
                "120",
                "--duration-sec",
                "2.0",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        wavs = _collect_wavs(out_dir)
        self.assertGreaterEqual(len(wavs), 1, msg=f"No WAV output in {out_dir}")
        info = harness.validate_wav_file(wavs[0], min_duration_sec=1.5)
        self.assertTrue(info["valid"], msg=info)
        self.assertTrue(info["non_silent"], msg=info)

    def test_t1_f9_04_input_mode_multiple_wavs(self) -> None:
        tmp = _make_tmpdir(self)
        w1 = harness.make_synthetic_wav(tmp / "stem1.wav", duration_sec=1.0, sample_rate=16000, freq_hz=330.0)
        w2 = harness.make_synthetic_wav(tmp / "stem2.wav", duration_sec=1.0, sample_rate=16000, freq_hz=660.0)
        out_dir = tmp / "music_in_batch"

        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(w1),
                str(w2),
                "--prompt",
                "beat-sync blend",
                "--bpm",
                "120",
                "--duration-sec",
                "2.0",
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"STDERR:\n{res.stderr}\nSTDOUT:\n{res.stdout}")
        wavs = _collect_wavs(out_dir)
        self.assertGreaterEqual(len(wavs), 1, msg=f"No WAV output in {out_dir}")
        for w in wavs:
            info = harness.validate_wav_file(w, min_duration_sec=0.5)
            self.assertTrue(info["valid"], msg=info)
            self.assertTrue(info["non_silent"], msg=info)

    def test_t1_f9_05_http_generate_and_input_music(self) -> None:
        tmp = _make_tmpdir(self)
        in_wav = harness.make_synthetic_wav(tmp / "in_http.wav", duration_sec=1.0, sample_rate=16000, freq_hz=523.25)
        out_gen = tmp / "http_music_gen"
        out_in = tmp / "http_music_in"

        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r_gen = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/music",
                body={
                    "mode": "generate",
                    "prompt": "upbeat synthwave",
                    "bpm": 110,
                    "duration_sec": 1.5,
                    "out": str(out_gen),
                },
            )
            self.assertEqual(r_gen.status, 200, msg=f"HTTP music generate failed: {r_gen}")
            self.assertIsNotNone(r_gen.json_data)
            gen_wavs = _collect_wavs(out_gen)
            self.assertGreaterEqual(len(gen_wavs), 1)
            self.assertTrue(harness.validate_wav_file(gen_wavs[0], min_duration_sec=1.0)["non_silent"])

            r_in = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/music",
                body={
                    "mode": "input",
                    "prompt": "loudness balance",
                    "input_paths": [str(in_wav)],
                    "bpm": 120,
                    "duration_sec": 1.5,
                    "out": str(out_in),
                },
            )
            self.assertEqual(r_in.status, 200, msg=f"HTTP music input failed: {r_in}")
            self.assertIsNotNone(r_in.json_data)
            in_wavs = _collect_wavs(out_in)
            self.assertGreaterEqual(len(in_wavs), 1)
            self.assertTrue(harness.validate_wav_file(in_wavs[0], min_duration_sec=1.0)["non_silent"])


class TestT1F10SocialMediaPresets(unittest.TestCase):
    """F10: Social Media Export Presets (9:16, 1:1, 4:5, 16:9, audio_master -14 LUFS)."""

    def _assert_video_preset(self, preset: str, expected_ratio: float, ratio_tol: float = 0.03) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / f"out_{preset}"
        pid, proj_dir = _register_project(self, f"e2e_t1_f10_{preset}")

        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                f"social media export test {preset}",
                "--preset",
                preset,
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(out_dir),
            ]
        )
        self.assertEqual(res.returncode, 0, msg=f"Preset {preset} failed:\n{res.stderr}\n{res.stdout}")
        timeline, _, frame_infos = _load_video_artifacts(self, proj_dir, out_dir, pid, expected_frames=3)
        self.assertEqual(timeline["preset"], preset)

        for info in frame_infos:
            w, h = info["width"], info["height"]
            actual_ratio = w / float(h)
            self.assertAlmostEqual(
                actual_ratio,
                expected_ratio,
                delta=ratio_tol,
                msg=f"Preset {preset} produced {w}x{h} (ratio {actual_ratio:.4f} != {expected_ratio:.4f})",
            )

    def test_t1_f10_01_vertical_9_16_preset(self) -> None:
        self._assert_video_preset("vertical_9_16", 9.0 / 16.0)

    def test_t1_f10_02_ig_square_1_1_preset(self) -> None:
        self._assert_video_preset("ig_square_1_1", 1.0, ratio_tol=0.01)

    def test_t1_f10_03_ig_portrait_4_5_preset(self) -> None:
        self._assert_video_preset("ig_portrait_4_5", 4.0 / 5.0)

    def test_t1_f10_04_youtube_16_9_preset(self) -> None:
        self._assert_video_preset("youtube_16_9", 16.0 / 9.0)

    def test_t1_f10_05_audio_master_minus_14_lufs(self) -> None:
        tmp = _make_tmpdir(self)
        quiet_in = harness.make_synthetic_wav(
            tmp / "quiet.wav", duration_sec=1.5, sample_rate=16000, freq_hz=440.0, amplitude=0.04
        )
        out_gen = tmp / "out_master_gen"
        out_in = tmp / "out_master_in"

        res_gen = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "mastered social soundtrack",
                "--bpm",
                "100",
                "--duration-sec",
                "2.0",
                "--preset",
                "audio_master",
                "--out",
                str(out_gen),
            ]
        )
        self.assertEqual(res_gen.returncode, 0, msg=f"Generate audio_master failed:\n{res_gen.stderr}")
        gen_wavs = _collect_wavs(out_gen)
        self.assertGreaterEqual(len(gen_wavs), 1)
        gen_info = harness.validate_wav_file(gen_wavs[0], min_duration_sec=1.5)
        self.assertTrue(gen_info["valid"] and gen_info["non_silent"], msg=gen_info)
        self.assertFalse(gen_info["clipped"], msg=gen_info)
        self.assertGreaterEqual(gen_info["approx_lufs"], -18.5, msg=gen_info)
        self.assertLessEqual(gen_info["approx_lufs"], -9.5, msg=gen_info)

        res_in = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(quiet_in),
                "--prompt",
                "normalize loudness",
                "--duration-sec",
                "1.5",
                "--preset",
                "audio_master",
                "--out",
                str(out_in),
            ]
        )
        self.assertEqual(res_in.returncode, 0, msg=f"Input audio_master failed:\n{res_in.stderr}")
        in_wavs = _collect_wavs(out_in)
        self.assertGreaterEqual(len(in_wavs), 1)
        in_info = harness.validate_wav_file(in_wavs[0], min_duration_sec=1.0)
        self.assertTrue(in_info["valid"] and in_info["non_silent"], msg=in_info)
        self.assertFalse(in_info["clipped"], msg=in_info)
        self.assertGreaterEqual(in_info["approx_lufs"], -18.5, msg=in_info)
        self.assertLessEqual(in_info["approx_lufs"], -9.5, msg=in_info)


if __name__ == "__main__":
    unittest.main()
