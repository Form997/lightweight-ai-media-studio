"""Tier 2 opaque-box boundary, negative, and error-handling E2E tests for F7, F8, F9, and F10.

Derived strictly from ORIGINAL_REQUEST.md, PROJECT.md, and tests/e2e/harness.py.
Zero imports from or inspection of studio/.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import unittest
import uuid

from tests.e2e import harness


def _assert_clean_cli_rejection(
    testcase: unittest.TestCase,
    res: harness.CLIResult,
    context: str,
    allowed_invalid_choices: tuple[str, ...] = (),
) -> None:
    """Ensure CLI rejected invalid input genuinely (not via argparse usage crash or unhandled traceback)."""
    testcase.assertNotEqual(
        res.returncode,
        0,
        msg=f"Expected non-zero exit for {context}, got 0.\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}",
    )
    stderr_lower = res.stderr.lower()
    testcase.assertNotIn(
        "unrecognized arguments",
        stderr_lower,
        msg=f"Rejected due to unknown CLI flag instead of domain rule ({context}):\n{res.stderr}",
    )
    if "invalid choice:" in stderr_lower:
        if not allowed_invalid_choices or not any(
            f"invalid choice: '{val.lower()}'" in stderr_lower for val in allowed_invalid_choices
        ):
            testcase.fail(
                f"Rejected due to unimplemented subcommand or unexpected argparse choice error ({context}):\n{res.stderr}"
            )
    testcase.assertNotIn(
        "traceback (most recent call last):",
        stderr_lower,
        msg=f"Unhandled Python traceback during {context}:\n{res.stderr}",
    )


def _make_tmpdir(tc: unittest.TestCase) -> Path:
    tmp = tempfile.TemporaryDirectory()
    tc.addCleanup(tmp.cleanup)
    return Path(tmp.name)


def _register_project(tc: unittest.TestCase, prefix: str) -> tuple[str, Path]:
    project_id = f"{prefix}_{uuid.uuid4().hex[:8]}"
    proj_dir = harness.REPO_ROOT / "workspace" / "projects" / project_id
    tc.addCleanup(shutil.rmtree, proj_dir, ignore_errors=True)
    return project_id, proj_dir


class TestT2F7DualModeImageNegative(unittest.TestCase):
    """F7 negative/boundary tests: missing inputs, corrupt PNG, invalid mode/count, HTTP 4xx."""

    def test_t2_f7_01_input_mode_missing_input_paths(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "out"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "input",
                "--prompt",
                "restyle missing image",
                "--out",
                str(out_dir),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-image input mode missing --input-paths")
        self.assertEqual(list(out_dir.glob("*.png")) if out_dir.exists() else [], [])

    def test_t2_f7_02_input_mode_corrupt_non_png(self) -> None:
        tmp = _make_tmpdir(self)
        corrupt = tmp / "corrupt.png"
        corrupt.write_bytes(b"NOT_A_VALID_PNG_STREAM_1234567890")
        out_dir = tmp / "out"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "input",
                "--input-paths",
                str(corrupt),
                "--prompt",
                "restyle corrupt",
                "--out",
                str(out_dir),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-image input mode corrupt PNG")
        self.assertEqual(list(out_dir.glob("*.png")) if out_dir.exists() else [], [])

    def test_t2_f7_03_invalid_mode_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        out_dir = tmp / "out"
        res = harness.run_cli(
            [
                "run-image",
                "--mode",
                "invalid_mode",
                "--prompt",
                "test invalid mode",
                "--out",
                str(out_dir),
            ]
        )
        _assert_clean_cli_rejection(
            self,
            res,
            "run-image invalid --mode",
            allowed_invalid_choices=("invalid_mode",),
        )

    def test_t2_f7_04_zero_or_negative_count_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        for bad_count in ("0", "-2"):
            out_dir = tmp / f"out_{bad_count}"
            res = harness.run_cli(
                [
                    "run-image",
                    "--mode",
                    "generate",
                    "--prompt",
                    "test bad count",
                    "--count",
                    bad_count,
                    "--out",
                    str(out_dir),
                ]
            )
            _assert_clean_cli_rejection(self, res, f"run-image --count {bad_count}")

    def test_t2_f7_05_http_missing_required_fields(self) -> None:
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r_empty = harness.http_request(srv.base_url, "POST", "/api/generate/image", body={})
            self.assertIn(r_empty.status, (400, 422), msg=f"Expected 400/422 for empty payload, got {r_empty}")

            r_missing_in = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/image",
                body={"mode": "input", "prompt": "no paths provided"},
            )
            self.assertIn(
                r_missing_in.status,
                (400, 422),
                msg=f"Expected 400/422 for input mode without input_paths, got {r_missing_in}",
            )


class TestT2F8DualModeVideoNegative(unittest.TestCase):
    """F8 negative/boundary tests: missing inputs, invalid frames/fps/scenery/ref, corrupt bytes, HTTP 4xx."""

    def test_t2_f8_01_input_mode_missing_input_paths(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f8_01")
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "input",
                "--prompt",
                "missing video input",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-video input mode missing --input-paths")

    def test_t2_f8_02_zero_frames_or_fps_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid1, _ = _register_project(self, "e2e_t2_f8_02a")
        res_frames = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "zero frames",
                "--frames",
                "0",
                "--fps",
                "4",
                "--project",
                pid1,
                "--out",
                str(tmp / "out1"),
            ]
        )
        _assert_clean_cli_rejection(self, res_frames, "run-video --frames 0")

        pid2, _ = _register_project(self, "e2e_t2_f8_02b")
        res_fps = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "zero fps",
                "--frames",
                "3",
                "--fps",
                "0",
                "--project",
                pid2,
                "--out",
                str(tmp / "out2"),
            ]
        )
        _assert_clean_cli_rejection(self, res_fps, "run-video --fps 0")

    def test_t2_f8_03_invalid_scenery_mode_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f8_03")
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "bad scenery",
                "--scenery",
                "invalid_scenery",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(
            self,
            res,
            "run-video invalid --scenery",
            allowed_invalid_choices=("invalid_scenery",),
        )

    def test_t2_f8_04_missing_character_ref_file_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f8_04")
        missing_ref = tmp / "does_not_exist.png"
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "missing ref",
                "--character-ref",
                str(missing_ref),
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-video missing --character-ref")

    def test_t2_f8_05_input_mode_corrupt_bytes_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        corrupt = tmp / "corrupt_frame.png"
        corrupt.write_bytes(b"\x00\xff\x13\x37CORRUPT_IMAGE_BYTES")
        pid, _ = _register_project(self, "e2e_t2_f8_05")
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "input",
                "--input-paths",
                str(corrupt),
                "--prompt",
                "corrupt video input",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-video corrupt bytes input")

    def test_t2_f8_06_http_unknown_preset_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f8_06")
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/video",
                body={
                    "mode": "generate",
                    "prompt": "unknown preset via api",
                    "preset": "unknown_preset_42",
                    "frames": 3,
                    "fps": 4,
                    "project": pid,
                    "out": str(tmp / "out"),
                },
            )
            self.assertIn(r.status, (400, 422), msg=f"Expected 400/422 for unknown preset, got {r}")


class TestT2F9DualModeMusicNegative(unittest.TestCase):
    """F9 negative/boundary tests: missing inputs, corrupt WAV, bad BPM/duration, HTTP 4xx."""

    def test_t2_f9_01_input_mode_missing_input_paths(self) -> None:
        tmp = _make_tmpdir(self)
        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--prompt",
                "missing wav",
                "--duration-sec",
                "1.0",
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-music input mode missing --input-paths")

    def test_t2_f9_02_input_mode_corrupt_non_wav(self) -> None:
        tmp = _make_tmpdir(self)
        bad_wav = tmp / "corrupt.wav"
        bad_wav.write_bytes(b"NOT_A_RIFF_WAVE_FILE_987654321")
        out_dir = tmp / "out"
        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(bad_wav),
                "--prompt",
                "corrupt audio",
                "--duration-sec",
                "1.0",
                "--out",
                str(out_dir),
            ]
        )
        _assert_clean_cli_rejection(self, res, "run-music corrupt WAV input")
        self.assertEqual(list(out_dir.glob("*.wav")) if out_dir.exists() else [], [])

    def test_t2_f9_03_zero_or_negative_bpm_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        for bad_bpm in ("0", "-10"):
            res = harness.run_cli(
                [
                    "run-music",
                    "--mode",
                    "generate",
                    "--prompt",
                    "bad bpm",
                    "--bpm",
                    bad_bpm,
                    "--duration-sec",
                    "1.0",
                    "--out",
                    str(tmp / f"out_{bad_bpm}"),
                ]
            )
            _assert_clean_cli_rejection(self, res, f"run-music --bpm {bad_bpm}")

    def test_t2_f9_04_zero_or_negative_duration_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        for bad_dur in ("0", "-1.5"):
            res = harness.run_cli(
                [
                    "run-music",
                    "--mode",
                    "generate",
                    "--prompt",
                    "bad duration",
                    "--bpm",
                    "90",
                    "--duration-sec",
                    bad_dur,
                    "--out",
                    str(tmp / f"out_{bad_dur}"),
                ]
            )
            _assert_clean_cli_rejection(self, res, f"run-music --duration-sec {bad_dur}")

    def test_t2_f9_05_http_invalid_mode_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/music",
                body={
                    "mode": "invalid_audio_mode",
                    "prompt": "test invalid mode",
                    "bpm": 100,
                    "duration_sec": 1.0,
                    "out": str(tmp / "out"),
                },
            )
            self.assertIn(r.status, (400, 422), msg=f"Expected 400/422 for invalid music mode, got {r}")


class TestT2F10SocialPresetsNegative(unittest.TestCase):
    """F10 negative/boundary tests: unknown presets, pure-silence audio_master, corrupt media preset."""

    def test_t2_f10_01_unknown_video_preset_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f10_01")
        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "generate",
                "--prompt",
                "invalid video preset",
                "--preset",
                "tiktok_99_1",
                "--frames",
                "3",
                "--fps",
                "4",
                "--project",
                pid,
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(
            self,
            res,
            "run-video unknown --preset",
            allowed_invalid_choices=("tiktok_99_1",),
        )

    def test_t2_f10_02_unknown_music_preset_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "generate",
                "--prompt",
                "invalid audio preset",
                "--bpm",
                "100",
                "--duration-sec",
                "1.0",
                "--preset",
                "invalid_audio",
                "--out",
                str(tmp / "out"),
            ]
        )
        _assert_clean_cli_rejection(
            self,
            res,
            "run-music unknown --preset",
            allowed_invalid_choices=("invalid_audio",),
        )

    def test_t2_f10_03_audio_master_pure_silence_edge_case(self) -> None:
        tmp = _make_tmpdir(self)
        silent_wav = harness.make_synthetic_wav(
            tmp / "silence.wav", duration_sec=1.0, sample_rate=16000, freq_hz=440.0, amplitude=0.0
        )
        out_dir = tmp / "out_silence_master"
        res = harness.run_cli(
            [
                "run-music",
                "--mode",
                "input",
                "--input-paths",
                str(silent_wav),
                "--prompt",
                "master pure silence",
                "--duration-sec",
                "1.0",
                "--preset",
                "audio_master",
                "--out",
                str(out_dir),
            ]
        )
        self.assertNotIn("Traceback", res.stderr, msg=f"Unhandled crash on pure-silence WAV:\n{res.stderr}")
        if res.returncode == 0:
            wavs = sorted(out_dir.rglob("*.wav")) if out_dir.exists() else []
            self.assertGreaterEqual(len(wavs), 1, msg="Exit 0 must produce valid output WAV")
            info = harness.validate_wav_file(wavs[0], min_duration_sec=0.5)
            self.assertTrue(info["valid"], msg=info)
            self.assertFalse(info["clipped"], msg=info)
        else:
            _assert_clean_cli_rejection(self, res, "run-music pure silence audio_master")

    def test_t2_f10_04_video_preset_with_corrupt_input_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        corrupt = tmp / "corrupt_input.png"
        corrupt.write_bytes(b"CORRUPT_VIDEO_FRAME_BYTES")
        out_dir = tmp / "out_corrupt_preset"
        pid, _ = _register_project(self, "e2e_t2_f10_04")

        res = harness.run_cli(
            [
                "run-video",
                "--mode",
                "input",
                "--input-paths",
                str(corrupt),
                "--prompt",
                "apply preset to corrupt input",
                "--preset",
                "vertical_9_16",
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
        _assert_clean_cli_rejection(self, res, "run-video preset with corrupt input")
        self.assertEqual(list(out_dir.rglob("*.png")) if out_dir.exists() else [], [])

    def test_t2_f10_05_http_video_invalid_preset_rejected(self) -> None:
        tmp = _make_tmpdir(self)
        pid, _ = _register_project(self, "e2e_t2_f10_05")
        with harness.StudioServerContext(cwd=harness.REPO_ROOT) as srv:
            r_vid = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/video",
                body={
                    "mode": "generate",
                    "prompt": "bad social preset",
                    "preset": "tiktok_99_1",
                    "frames": 3,
                    "fps": 4,
                    "project": pid,
                    "out": str(tmp / "out_vid"),
                },
            )
            self.assertIn(r_vid.status, (400, 422), msg=f"Expected 400/422 for tiktok_99_1, got {r_vid}")

            r_aud = harness.http_request(
                srv.base_url,
                "POST",
                "/api/generate/music",
                body={
                    "mode": "generate",
                    "prompt": "bad audio preset",
                    "bpm": 100,
                    "duration_sec": 1.0,
                    "preset": "invalid_audio",
                    "out": str(tmp / "out_aud"),
                },
            )
            self.assertIn(r_aud.status, (400, 422), msg=f"Expected 400/422 for invalid_audio, got {r_aud}")


if __name__ == "__main__":
    unittest.main()
