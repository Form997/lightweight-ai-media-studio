"""Unit tests for M4 offline HTTP server, UI config validation/rollback, offline scan, and M3 tidyups."""

from __future__ import annotations

import json
import shutil
import threading
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from studio import cli
from studio.core.config import find_repo_root, load_config, save_config
from studio.core.offline import (
    OfflineViolationError,
    offline_context,
    run_self_check,
    scan_for_external_urls,
)
from studio.ops.ui_config import (
    UIConfigValidationError,
    default_ui_layout,
    load_ui_config,
    save_ui_config,
    validate_ui_layout,
)
from studio.pipeline.exporter import export_video
from studio.pipeline.image import run_image_pipeline
from studio.pipeline.video import run_video_pipeline
from studio.server.app import create_server


def _setup_isolated_server_root(tmp_path: Path, *, with_real_weights: bool = False) -> Path:
    real_root = find_repo_root()
    shutil.copytree(real_root / "configs", tmp_path / "configs")
    shutil.copytree(real_root / "studio" / "ui", tmp_path / "studio" / "ui")
    shutil.copyfile(real_root / "studio" / "__init__.py", tmp_path / "studio" / "__init__.py")
    shutil.copytree(real_root / "docs_vi", tmp_path / "docs_vi")
    shutil.copyfile(real_root / "README.md", tmp_path / "README.md")
    shutil.copyfile(real_root / "ATTRIBUTION.md", tmp_path / "ATTRIBUTION.md")
    shutil.copyfile(real_root / "PROVENANCE.md", tmp_path / "PROVENANCE.md")
    shutil.copytree(real_root / "sources", tmp_path / "sources")
    shutil.copytree(real_root / "scripts", tmp_path / "scripts")
    (tmp_path / "workspace" / "projects").mkdir(parents=True, exist_ok=True)
    (tmp_path / "backups").mkdir(parents=True, exist_ok=True)

    if with_real_weights:
        shutil.copytree(real_root / "weights" / "active", tmp_path / "weights" / "active")
        shutil.copyfile(real_root / "weights" / "active_manifest.json", tmp_path / "weights" / "active_manifest.json")
        shutil.copyfile(real_root / "weights" / "registry.json", tmp_path / "weights" / "registry.json")
        shutil.copyfile(real_root / "weights" / "comparison_log.json", tmp_path / "weights" / "comparison_log.json")
    else:
        (tmp_path / "weights" / "active").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(real_root / "weights" / "registry.json", tmp_path / "weights" / "registry.json")
        shutil.copyfile(real_root / "weights" / "comparison_log.json", tmp_path / "weights" / "comparison_log.json")

    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")
    return tmp_path


def _http_request(
    url: str,
    *,
    method: str = "GET",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def _build_multipart_body(
    fields: dict[str, str],
    files: list[tuple[str, str, bytes, str]],
) -> tuple[bytes, str]:
    boundary = "----StudioUnitTestBoundary7f8e9a"
    chunks: list[bytes] = []
    for k, v in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
                f"{v}\r\n"
            ).encode("utf-8")
        )
    for field_name, filename, content, ctype in files:
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                f"Content-Type: {ctype}\r\n\r\n"
            ).encode("utf-8")
            + content
            + b"\r\n"
        )
    chunks.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def test_create_server_enforces_loopback_host(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path)
    with offline_context(allow_loopback=True):
        with pytest.raises(OfflineViolationError, match="non-loopback"):
            create_server(host="0.0.0.0", port=0, repo_root=ws)
        with pytest.raises(OfflineViolationError, match="non-loopback"):
            create_server(host="192.168.1.50", port=0, repo_root=ws)


def test_server_static_health_docs_sources_ui_config_and_security(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path)
    # Create a sample file inside workspace/ and verified_raw/ to test /api/files and /api/media
    ws_sample = ws / "workspace" / "projects" / "hello.txt"
    ws_sample.write_text("xin chao studio", encoding="utf-8")

    with offline_context(allow_loopback=True):
        httpd, _ = create_server(host="127.0.0.1", port=0, repo_root=ws)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # 1. Static SPA routes
            for route, needle in (
                ("/", "Xưởng Sáng Tạo"),
                ("/app.js", "apiJson"),
                ("/styles.css", ".filmstrip"),
                ("/themes/light.css", "--bg:"),
                ("/themes/dark.css", "--bg:"),
                ("/locales/vi.json", "tab.studio"),
                ("/config/ui_layout.json", "schema_version"),
                ("/ui_layout.schema.json", "additionalProperties"),
            ):
                code, _, raw = _http_request(base + route)
                assert code == 200, f"GET {route} failed with {code}"
                assert needle in raw.decode("utf-8")

            # 2. Health, Sources, Weights, Docs
            code, _, raw = _http_request(f"{base}/api/health")
            assert code == 200
            health = json.loads(raw.decode("utf-8"))
            assert health["ok"] is True
            assert health["offline_mode"] is True

            code, _, raw = _http_request(f"{base}/api/sources")
            assert code == 200
            sources_data = json.loads(raw.decode("utf-8"))
            assert sources_data["entry_count"] >= 19

            code, _, raw = _http_request(f"{base}/api/docs")
            assert code == 200
            docs_list = json.loads(raw.decode("utf-8"))["docs"]
            assert any(d["name"] == "README.md" for d in docs_list)
            assert any(d["name"] == "06_TU_DIEN_BINH_DAN_VA_VI_DU.md" for d in docs_list)

            code, _, raw = _http_request(f"{base}/api/docs/00_BAT_DAU_TU_CON_SO_0.md")
            assert code == 200
            assert "bootstrap.ps1" in json.loads(raw.decode("utf-8"))["content"]

            # 3. /api/files and /api/media aliases
            for alias in ("/api/files", "/api/media"):
                code, _, raw = _http_request(f"{base}{alias}?path=workspace/projects/hello.txt")
                assert code == 200
                assert raw.decode("utf-8") == "xin chao studio"

            # 4. Path-traversal & restricted directory blocking -> 403
            for bad_url in (
                f"{base}/api/files?path=../../configs/studio_config.json",
                f"{base}/api/media?path=studio/__init__.py",
                f"{base}/api/files?path=C:/Windows/System32/drivers/etc/hosts",
                f"{base}/api/docs/../README.md",
                f"{base}/themes/../../configs/studio_config.json",
            ):
                code, _, _ = _http_request(bad_url)
                assert code == 403, f"Expected 403 for {bad_url}, got {code}"

            # 5. UI Config valid save -> invalid schema rejection + auto-rollback
            code, _, raw = _http_request(f"{base}/api/ui/config")
            assert code == 200
            cfg_payload = json.loads(raw.decode("utf-8"))["config"]
            cfg_payload["theme"] = "dark"
            cfg_payload["app_title"] = "Studio Tối Kiểm Thử"
            code, _, raw = _http_request(
                f"{base}/api/ui/config",
                method="POST",
                body=json.dumps(cfg_payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["config"]["theme"] == "dark"

            # Corrupt ui_layout.json on disk, then send invalid JSON -> rejects 400 AND auto-rolls back to last-good dark
            (ws / "studio" / "ui" / "config" / "ui_layout.json").write_text("{corrupt", encoding="utf-8")
            code, _, raw = _http_request(
                f"{base}/api/ui/config",
                method="POST",
                body=b'{"theme": "neon_invalid"}',
                headers={"Content-Type": "application/json"},
            )
            assert code == 400
            err_body = json.loads(raw.decode("utf-8"))
            assert err_body["ok"] is False
            assert err_body["rolled_back"] is True
            assert err_body["errors"]

            repaired = json.loads((ws / "studio" / "ui" / "config" / "ui_layout.json").read_text(encoding="utf-8"))
            assert repaired["theme"] == "dark"
            assert repaired["app_title"] == "Studio Tối Kiểm Thử"
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_server_dual_mode_workflows_frames_and_backup_restore(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path, with_real_weights=True)
    real_root = find_repo_root()
    shutil.copytree(real_root / "data", ws / "data")

    with offline_context(allow_loopback=True):
        httpd, _ = create_server(host="127.0.0.1", port=0, repo_root=ws)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        th = threading.Thread(target=httpd.serve_forever, daemon=True)
        th.start()
        try:
            # Verify sources via POST
            code, _, raw = _http_request(
                f"{base}/api/sources/verify",
                method="POST",
                body=json.dumps({"offline": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["checked_count"] >= 19

            # Dual-mode image generate
            code, _, raw = _http_request(
                f"{base}/api/generate/image",
                method="POST",
                body=json.dumps(
                    {
                        "mode": "generate",
                        "prompt": "chân dung giữa núi tuyết",
                        "scenery": "far",
                        "character_seed": 42,
                        "count": 1,
                        "steps": 2,
                        "out_dir": "srv_img_out",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            img_res = json.loads(raw.decode("utf-8"))
            assert img_res["ok"] is True
            assert img_res["preview_urls"]

            # Dual-mode image input via multipart/form-data upload
            png_bytes_io = ws / "tmp_upload_src.png"
            Image.new("RGB", (64, 64), (120, 180, 90)).save(png_bytes_io, format="PNG")
            mp_body, mp_ctype = _build_multipart_body(
                fields={"mode": "input", "action": "extract-char", "out_dir": "srv_char_out"},
                files=[("files", "portrait.png", png_bytes_io.read_bytes(), "image/png")],
            )
            code, _, raw = _http_request(
                f"{base}/api/generate/image",
                method="POST",
                body=mp_body,
                headers={"Content-Type": mp_ctype},
            )
            assert code == 200
            char_res = json.loads(raw.decode("utf-8"))
            assert char_res["action"] == "extract-char"
            assert Path(char_res["embedding_path"]).is_file()

            # Dual-mode video generate + frame list/edit/render
            code, _, raw = _http_request(
                f"{base}/api/generate/video",
                method="POST",
                body=json.dumps(
                    {
                        "mode": "generate",
                        "project_id": "srv_vid",
                        "prompt": "nhân vật đi dạo",
                        "character_ref": char_res["embedding_path"],
                        "scenery": "near",
                        "preset": "vertical_9_16",
                        "frames": 3,
                        "fps": 6,
                        "steps": 2,
                        "force_fallback": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            vid_res = json.loads(raw.decode("utf-8"))
            assert vid_res["frame_count"] == 3
            assert Path(vid_res["export"]["gif_path"]).is_file()

            code, _, raw = _http_request(f"{base}/api/projects")
            assert code == 200
            assert any(p["project_id"] == "srv_vid" for p in json.loads(raw.decode("utf-8"))["projects"])

            code, _, raw = _http_request(f"{base}/api/projects/srv_vid/frames")
            assert code == 200
            assert len(json.loads(raw.decode("utf-8"))["timeline"]["frames"]) == 3

            code, _, raw = _http_request(
                f"{base}/api/projects/srv_vid/frames/edit",
                method="POST",
                body=json.dumps({"action": "duplicate", "index": 1}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["frame_count"] == 4

            # Dual-mode music generate
            code, _, raw = _http_request(
                f"{base}/api/generate/music",
                method="POST",
                body=json.dumps(
                    {
                        "mode": "generate",
                        "prompt": "piano êm dịu",
                        "bpm": 120,
                        "duration_sec": 1.0,
                        "output_format": "wav",
                        "out_dir": "srv_music_out",
                        "force_fallback": True,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            mus_res = json.loads(raw.decode("utf-8"))
            assert Path(mus_res["output_path"]).is_file()

            # Backup + dry-run restore
            code, _, raw = _http_request(
                f"{base}/api/ops/backup",
                method="POST",
                body=json.dumps({"out_path": "srv_backup.zip"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            b_res = json.loads(raw.decode("utf-8"))
            code, _, raw = _http_request(
                f"{base}/api/ops/restore",
                method="POST",
                body=json.dumps({"archive_path": b_res["archive_path"], "dry_run": True}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            assert code == 200
            assert json.loads(raw.decode("utf-8"))["dry_run"] is True
        finally:
            httpd.shutdown()
            httpd.server_close()


def test_verify_offline_scans_ui_json_and_protocol_relative_urls(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path, with_real_weights=True)

    # Clean repo passes run_self_check including ui_config
    ok, report = run_self_check(repo_root=ws)
    assert ok is True
    assert report["checks"]["ui_config"]["valid"] is True
    assert report["checks"]["external_url_scan"]["clean"] is True

    # Protocol-relative CDN ref caught, JS // comment NOT false-positived
    probe_dir = tmp_path / "scan_probe"
    probe_dir.mkdir()
    (probe_dir / "app.js").write_text(
        '// normal js comment without external url: only // comment here\n'
        'const local = "//127.0.0.1:8765/api/health";\n'
        'fetch("//cdn.evil.example/payload.js");\n',
        encoding="utf-8",
    )
    (probe_dir / "index.html").write_text(
        '<script src="//cdn.another.example/lib.js"></script>\n',
        encoding="utf-8",
    )
    hits = scan_for_external_urls(probe_dir, extensions=(".html", ".css", ".js", ".json"))
    urls = {h["url"] for h in hits}
    assert "//cdn.evil.example/payload.js" in urls
    assert "//cdn.another.example/lib.js" in urls
    assert len(hits) == 2

    # https:// inside ui_layout.schema.json triggers external_url_scan violation
    schema_p = ws / "studio" / "ui" / "ui_layout.schema.json"
    schema_obj = json.loads(schema_p.read_text(encoding="utf-8"))
    schema_obj["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema_p.write_text(json.dumps(schema_obj, indent=2), encoding="utf-8")
    ok_bad, report_bad = run_self_check(repo_root=ws)
    assert ok_bad is False
    assert report_bad["checks"]["external_url_scan"]["clean"] is False

    # Restore clean schema and corrupt ui_layout.json -> ui_config fails
    schema_obj.pop("$schema", None)
    schema_p.write_text(json.dumps(schema_obj, indent=2), encoding="utf-8")
    (ws / "studio" / "ui" / "config" / "ui_layout.json").write_text('{"theme": "broken"}', encoding="utf-8")
    ok_cfg_bad, report_cfg_bad = run_self_check(repo_root=ws)
    assert ok_cfg_bad is False
    assert report_cfg_bad["checks"]["ui_config"]["valid"] is False


def test_ui_config_rejects_semantic_tab_errors(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path)
    layout = default_ui_layout()
    layout["tabs"][1]["id"] = "studio"  # duplicate tab ID
    errs = validate_ui_layout(layout, repo_root=ws)
    assert any("duplicate" in e for e in errs)

    with pytest.raises(UIConfigValidationError):
        save_ui_config(layout, repo_root=ws)
    assert load_ui_config(repo_root=ws)["theme"] == "light"


def test_m3_tidyups_frames_export_stem_and_character_embedding_json(tmp_path: Path) -> None:
    real_root = find_repo_root()
    shutil.copytree(real_root / "configs", tmp_path / "configs")
    shutil.copytree(real_root / "weights" / "active", tmp_path / "weights" / "active")
    shutil.copyfile(real_root / "weights" / "active_manifest.json", tmp_path / "weights" / "active_manifest.json")
    (tmp_path / "workspace" / "projects").mkdir(parents=True, exist_ok=True)
    cfg = load_config(path=tmp_path / "configs" / "studio_config.json", repo_root=tmp_path)
    save_config(cfg, tmp_path / "configs" / "studio_config.json")

    # 1. exporter.py scopes fallback frames_export/<stem>/
    f1 = Image.new("RGB", (64, 64), (200, 40, 40))
    f2 = Image.new("RGB", (64, 64), (40, 200, 40))
    exp_dir = tmp_path / "workspace" / "projects" / "exp_test"
    res_a = export_video([f1, f2], exp_dir / "clip_a.mp4", preset_name="ig_square_1_1", fps=6, draft=True, force_fallback=True, config=cfg)
    res_b = export_video([f1, f2], exp_dir / "clip_b.mp4", preset_name="ig_square_1_1", fps=6, draft=True, force_fallback=True, config=cfg)
    assert Path(res_a["frames_dir"]) == exp_dir / "frames_export" / "clip_a"
    assert Path(res_b["frames_dir"]) == exp_dir / "frames_export" / "clip_b"
    assert (Path(res_a["frames_dir"]) / "frame_0001.png").is_file()
    assert (Path(res_b["frames_dir"]) / "frame_0001.png").is_file()

    # 2. extract-char -> character_embedding.json works in run_image_pipeline & run_video_pipeline (generate + input align_palette)
    portrait = tmp_path / "char.png"
    f1.save(portrait, format="PNG")
    ext_res = run_image_pipeline(
        mode="input",
        action="extract-char",
        input_paths=[portrait],
        out_dir=tmp_path / "workspace" / "projects" / "char_ext",
        config=cfg,
    )
    emb_path = Path(ext_res["embedding_path"])
    emb_json = json.loads(emb_path.read_text(encoding="utf-8"))
    assert len(emb_json["z_id"]) == 192
    assert len(emb_json["char_tokens"]) == 8

    img_out = run_image_pipeline(
        mode="generate",
        prompt="nhân vật mỉm cười",
        character_ref=emb_path,
        steps=2,
        count=1,
        out_dir=tmp_path / "workspace" / "projects" / "img_from_emb",
        config=cfg,
    )
    assert img_out["character_locked"] is True

    vid_gen = run_video_pipeline(
        mode="generate",
        prompt="nhân vật bước đi",
        character_ref=emb_path,
        preset="ig_square_1_1",
        frames=2,
        fps=6,
        steps=2,
        project_id="vid_from_emb_gen",
        force_fallback=True,
        config=cfg,
    )
    assert vid_gen["ok"] is True

    vid_inp = run_video_pipeline(
        mode="input",
        input_paths=[portrait],
        character_ref=emb_path,
        align_palette=True,
        preset="ig_square_1_1",
        fps=6,
        steps=2,
        project_id="vid_from_emb_inp",
        force_fallback=True,
        config=cfg,
    )
    assert vid_inp["ok"] is True


def test_cli_serve_rejects_non_loopback_in_offline_mode(tmp_path: Path) -> None:
    ws = _setup_isolated_server_root(tmp_path)
    with pytest.raises(OfflineViolationError, match="non-loopback"):
        cli.main(["serve", "--root", str(ws), "--host", "0.0.0.0", "--port", "8765", "--no-open"])
