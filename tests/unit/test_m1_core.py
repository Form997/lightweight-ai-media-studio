"""Unit tests for M1 studio/core modules (16 cases)."""

from __future__ import annotations

import socket
import threading
import urllib.request
from pathlib import Path

import pytest
import torch

from studio.core.budget import (
    MIB,
    WeightBudgetAuditor,
    WeightBudgetExceededError,
)
from studio.core.config import (
    ConfigValidationError,
    find_repo_root,
    load_config,
    save_config,
)
from studio.core.hardware import (
    check_memory_headroom,
    configure_runtime,
    get_memory_snapshot,
)
from studio.core.manifest import (
    ActiveWeightManifest,
    ManifestError,
    VersionRegistryEntry,
    append_registry_entry,
    load_active_manifest,
    sha256_file,
    validate_active_manifest,
    write_active_manifest,
)
from studio.core.offline import (
    OfflineViolationError,
    is_offline_mode,
    offline_context,
    scan_for_external_urls,
)


def _create_sparse_file(path: Path, n_bytes: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        if n_bytes > 0:
            fh.seek(n_bytes - 1)
            fh.write(b"\0")
    return path


# --- Config (1-3) ---

def test_load_default_studio_config() -> None:
    root = find_repo_root()
    cfg = load_config(repo_root=root)
    assert cfg.runtime.num_threads == 2
    assert cfg.runtime.offline_mode is True
    assert cfg.weight_budget.target_mb == 100.0
    assert cfg.weight_budget.hard_ceiling_mb == 110.0
    assert cfg.server.host == "127.0.0.1"


def test_invalid_config_rejected(tmp_path: Path) -> None:
    root = find_repo_root()
    base = load_config(repo_root=root).to_dict()

    import copy
    import json

    bad_cases = [
        ("hard_ceiling_mb", lambda d: d["weight_budget"].__setitem__("hard_ceiling_mb", 0)),
        ("target_gt_ceiling", lambda d: d["weight_budget"].__setitem__("target_mb", 120.0)),
        ("num_threads_zero", lambda d: d["runtime"].__setitem__("num_threads", 0)),
        ("non_loopback_offline", lambda d: d["server"].__setitem__("host", "0.0.0.0")),
        ("bool_target_mb", lambda d: d["weight_budget"].__setitem__("target_mb", True)),
        ("bool_hard_ceiling_mb", lambda d: d["weight_budget"].__setitem__("hard_ceiling_mb", True)),
        ("bool_fp16_ceiling_mb", lambda d: d["weight_budget"].__setitem__("fp16_cache_ceiling_mb", False)),
        ("bool_max_process_ram", lambda d: d["runtime"].__setitem__("max_process_ram_mb", True)),
        ("bool_min_free_ram", lambda d: d["runtime"].__setitem__("min_free_ram_warn_mb", False)),
    ]
    for name, mutator in bad_cases:
        d = copy.deepcopy(base)
        mutator(d)
        cfg_file = tmp_path / f"{name}.json"
        cfg_file.write_text(json.dumps(d), encoding="utf-8")
        with pytest.raises(ConfigValidationError):
            load_config(cfg_file, repo_root=root)


def test_save_config_atomic_roundtrip(tmp_path: Path) -> None:
    root = find_repo_root()
    cfg = load_config(repo_root=root)
    cfg.server.port = 9001
    out = tmp_path / "roundtrip_config.json"
    save_config(cfg, out)
    reloaded = load_config(out, repo_root=root)
    assert reloaded.to_dict() == cfg.to_dict()


# --- Hardware & Thread Cap (4-6) ---

def test_configure_runtime_thread_cap_and_idempotency() -> None:
    import os

    res1 = configure_runtime(num_threads=2, interop_threads=1, seed=42)
    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["MKL_NUM_THREADS"] == "2"
    assert torch.get_num_threads() == 2
    assert res1["num_threads"] == 2

    res2 = configure_runtime(num_threads=2, interop_threads=1, seed=42)
    assert res2["num_threads"] == 2


def test_memory_snapshot_windows_fields() -> None:
    snap = get_memory_snapshot()
    assert snap.total_ram_mb > 0
    assert snap.avail_ram_mb > 0
    assert snap.process_rss_mb > 0
    assert 0.0 <= snap.memory_load_pct <= 100.0


def test_memory_headroom_pass_and_fail() -> None:
    ok_pass, snap, msg = check_memory_headroom(min_free_mb=1.0, max_process_rss_mb=16384.0)
    assert ok_pass is True
    assert msg == "OK"
    assert snap.process_rss_mb > 0

    ok_fail, _, fail_msg = check_memory_headroom(min_free_mb=1.0, max_process_rss_mb=0.001)
    assert ok_fail is False
    assert "exceeds limit" in fail_msg


# --- Offline Guard (7-9) ---

def test_offline_blocks_external_sockets_and_urllib() -> None:
    with offline_context(allow_loopback=True):
        assert is_offline_mode() is True
        with pytest.raises(OfflineViolationError):
            socket.create_connection(("example.com", 80), timeout=1)
        with pytest.raises(OfflineViolationError):
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                sock.connect(("8.8.8.8", 53))
            finally:
                sock.close()
        with pytest.raises(OfflineViolationError):
            urllib.request.urlopen("https://pypi.org/", timeout=1)


def test_offline_allows_loopback_and_restores_on_exit() -> None:
    with offline_context(allow_loopback=True):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]

        received: list[bytes] = []

        def _accept() -> None:
            conn, _ = srv.accept()
            received.append(conn.recv(16))
            conn.close()

        t = threading.Thread(target=_accept, daemon=True)
        t.start()
        cli = socket.create_connection(("127.0.0.1", port), timeout=2)
        cli.sendall(b"ping")
        cli.close()
        t.join(timeout=2)
        srv.close()
        assert received == [b"ping"]

    with offline_context(allow_loopback=False):
        with pytest.raises(OfflineViolationError):
            socket.create_connection(("127.0.0.1", 80), timeout=1)

    # Restored cleanly on exit (not monkeypatched)
    assert is_offline_mode() is False


def test_scan_for_external_urls(tmp_path: Path) -> None:
    html = tmp_path / "index.html"
    html.write_text(
        '<script src="https://cdn.example.com/lib.js"></script>\n'
        '<a href="http://127.0.0.1:8765/api/health">ok</a>\n'
        '<svg xmlns="http://www.w3.org/2000/svg"></svg>\n',
        encoding="utf-8",
    )
    hits = scan_for_external_urls(tmp_path)
    assert len(hits) == 1
    assert hits[0]["url"] == "https://cdn.example.com/lib.js"


# --- Weight Budget (10-13) ---

def test_weight_budget_100mb_pass(tmp_path: Path) -> None:
    _create_sparse_file(tmp_path / "model.safetensors", 100 * MIB)
    auditor = WeightBudgetAuditor()
    report = auditor.audit_directory(tmp_path)
    assert report.within_target is True
    assert report.within_budget is True
    assert report.total_mb == 100.0


def test_weight_budget_110mb_boundary_pass(tmp_path: Path) -> None:
    _create_sparse_file(tmp_path / "model.safetensors", 110 * MIB)
    auditor = WeightBudgetAuditor()
    report = auditor.audit_directory(tmp_path)
    assert report.within_target is False
    assert report.within_budget is True
    auditor.assert_within_budget(report)


def test_weight_budget_110_1mb_fail(tmp_path: Path) -> None:
    single_dir = tmp_path / "single"
    _create_sparse_file(single_dir / "over.pt", int(110.1 * MIB))
    auditor = WeightBudgetAuditor()
    rep1 = auditor.audit_directory(single_dir)
    assert rep1.within_budget is False
    with pytest.raises(WeightBudgetExceededError):
        auditor.assert_within_budget(rep1)

    multi_dir = tmp_path / "multi"
    _create_sparse_file(multi_dir / "part1.pt", 60 * MIB)
    _create_sparse_file(multi_dir / "part2.pt", int(50.1 * MIB))
    rep2 = auditor.audit_directory(multi_dir)
    assert rep2.within_budget is False
    with pytest.raises(WeightBudgetExceededError):
        auditor.assert_within_budget(rep2)


def test_audit_models_param_cap() -> None:
    layer = torch.nn.Linear(10, 10)  # 110 params
    aud_ok = WeightBudgetAuditor(max_total_params=27_500_000)
    res_ok = aud_ok.audit_models({"linear": layer})
    assert res_ok["total_params"] == 110
    assert res_ok["within_budget"] is True

    aud_small = WeightBudgetAuditor(max_total_params=50)
    res_fail = aud_small.audit_models({"linear": layer})
    assert res_fail["within_budget"] is False


# --- Manifest (14-16) ---

def test_active_manifest_valid_and_tamper_detection(tmp_path: Path) -> None:
    weights_dir = tmp_path / "weights" / "active"
    weights_dir.mkdir(parents=True)
    w_file = weights_dir / "m.pt"
    w_file.write_bytes(b"clean-weight-payload")

    manifest = ActiveWeightManifest(
        active_version="v1",
        weights_dir="weights/active",
        total_bytes=w_file.stat().st_size,
        total_mb=round(w_file.stat().st_size / MIB, 4),
        sha256_map={"m.pt": sha256_file(w_file)},
        created_at_utc="2026-11-27T00:00:00Z",
    )
    m_path = tmp_path / "weights" / "active_manifest.json"
    write_active_manifest(manifest, m_path)
    loaded = load_active_manifest(m_path)

    ok, errs = validate_active_manifest(loaded, tmp_path)
    assert ok is True
    assert errs == []

    # Flip 1 byte to simulate tampering
    w_file.write_bytes(b"Xlean-weight-payload")
    ok_bad, errs_bad = validate_active_manifest(loaded, tmp_path)
    assert ok_bad is False
    assert any("SHA-256 mismatch" in e for e in errs_bad)


def test_active_manifest_missing_or_over_budget(tmp_path: Path) -> None:
    weights_dir = tmp_path / "weights" / "active"
    weights_dir.mkdir(parents=True)

    # Missing file
    m_missing = ActiveWeightManifest(
        active_version="v1",
        weights_dir="weights/active",
        total_bytes=100,
        total_mb=0.0001,
        sha256_map={"missing.pt": "0" * 64},
    )
    ok_miss, errs_miss = validate_active_manifest(m_missing, tmp_path)
    assert ok_miss is False
    assert any("Missing weight file" in e for e in errs_miss)

    # Over-budget 110.1 MiB weight
    big_file = _create_sparse_file(weights_dir / "big.pt", int(110.1 * MIB))
    m_big = ActiveWeightManifest(
        active_version="v1",
        weights_dir="weights/active",
        total_bytes=big_file.stat().st_size,
        total_mb=round(big_file.stat().st_size / MIB, 4),
        sha256_map={"big.pt": sha256_file(big_file)},
    )
    ok_big, errs_big = validate_active_manifest(m_big, tmp_path)
    assert ok_big is False
    assert any("exceeds hard ceiling" in e for e in errs_big)


def test_registry_append_and_duplicate_rejection(tmp_path: Path) -> None:
    reg_path = tmp_path / "weights" / "registry.json"
    e1 = VersionRegistryEntry(
        version="v1",
        created_at_utc="2026-11-27T00:00:00Z",
        init_mode="scratch",
        seed=42,
        dataset_sha256="a" * 64,
        total_bytes=1024,
        total_mb=0.001,
        total_params=256,
        weights_dir="weights/versions/v1",
        sha256_map={"m.pt": "b" * 64},
    )
    reg = append_registry_entry(reg_path, e1)
    assert len(reg["versions"]) == 1

    with pytest.raises(ManifestError):
        append_registry_entry(reg_path, e1)

    e2 = VersionRegistryEntry(
        version="v2",
        created_at_utc="2026-11-27T01:00:00Z",
        init_mode="scratch",
        seed=43,
        dataset_sha256="a" * 64,
        total_bytes=1024,
        total_mb=0.001,
        total_params=256,
        weights_dir="weights/versions/v2",
        sha256_map={"m.pt": "c" * 64},
        parent_version="v1",
    )
    reg2 = append_registry_entry(reg_path, e2)
    assert len(reg2["versions"]) == 2
    assert reg2["versions"][1]["parent_version"] == "v1"


# --- M1 Iteration 2 Regression Tests ---

def test_offline_blocks_sendto_gethostbyname_and_restores_hf_env(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    for key in ("OFFLINE_MODE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        monkeypatch.delenv(key, raising=False)

    with offline_context(allow_loopback=True):
        assert os.environ.get("OFFLINE_MODE") == "1"
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        assert os.environ.get("TRANSFORMERS_OFFLINE") == "1"

        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            with pytest.raises(OfflineViolationError):
                udp.sendto(b"\x00", ("192.0.2.1", 53))
        finally:
            udp.close()

        with pytest.raises(OfflineViolationError):
            socket.gethostbyname("example.com")

        assert socket.gethostbyname("127.0.0.1") == "127.0.0.1"

    assert os.environ.get("OFFLINE_MODE") is None
    assert os.environ.get("HF_HUB_OFFLINE") is None
    assert os.environ.get("TRANSFORMERS_OFFLINE") is None

    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    with offline_context(allow_loopback=True):
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
    assert os.environ.get("HF_HUB_OFFLINE") == "0"


def test_weight_budget_110mib_plus_1_byte_rejected_and_safetensors_params(tmp_path: Path) -> None:
    import json
    import struct

    over_dir = tmp_path / "over_1b"
    _create_sparse_file(over_dir / "model.pt", 110 * MIB + 1)
    auditor = WeightBudgetAuditor()
    rep = auditor.audit_directory(over_dir)
    assert rep.total_bytes == 110 * MIB + 1
    assert rep.within_budget is False
    assert any("exceeds hard ceiling" in v for v in rep.violations)
    with pytest.raises(WeightBudgetExceededError):
        auditor.assert_within_budget(rep)

    # Valid .safetensors header parameter count
    st_dir = tmp_path / "st_valid"
    st_dir.mkdir()
    header = {
        "__metadata__": {"format": "pt"},
        "w": {"dtype": "F32", "shape": [4, 5], "data_offsets": [0, 80]},
        "b": {"dtype": "F32", "shape": [5], "data_offsets": [80, 100]},
    }
    hb = json.dumps(header).encode("utf-8")
    (st_dir / "tiny.safetensors").write_bytes(struct.pack("<Q", len(hb)) + hb + b"\x00" * 100)
    rep_st = auditor.audit_directory(st_dir, count_params=True)
    assert rep_st.total_params == 25
    assert rep_st.within_budget is True

    # Uncountable sparse .safetensors reports total_params=None instead of 0
    bad_st_dir = tmp_path / "st_sparse"
    _create_sparse_file(bad_st_dir / "sparse.safetensors", 1024)
    rep_bad_st = auditor.audit_directory(bad_st_dir, count_params=True)
    assert rep_bad_st.total_params is None


def test_active_manifest_rejects_unlisted_weight_files(tmp_path: Path) -> None:
    weights_dir = tmp_path / "weights" / "active"
    weights_dir.mkdir(parents=True)
    clean_file = weights_dir / "core.pt"
    clean_file.write_bytes(b"valid-core")
    unlisted_file = weights_dir / "rogue_unlisted.pt"
    unlisted_file.write_bytes(b"rogue")

    manifest = ActiveWeightManifest(
        active_version="v1",
        weights_dir="weights/active",
        total_bytes=clean_file.stat().st_size,
        total_mb=round(clean_file.stat().st_size / MIB, 4),
        sha256_map={"core.pt": sha256_file(clean_file)},
    )
    ok, errs = validate_active_manifest(manifest, tmp_path)
    assert ok is False
    assert any("unlisted weight file" in e.lower() for e in errs)


# --- M1 Iteration 3 Regression Tests ---


def _write_safetensors_header(path: Path, header: dict) -> Path:
    import json
    import struct

    hb = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb)
    return path


def test_weight_budget_mixed_valid_50m_and_corrupt_safetensors_fails(tmp_path: Path) -> None:
    _write_safetensors_header(
        tmp_path / "a_huge.safetensors",
        {"big": {"dtype": "F32", "shape": [50_000_000], "data_offsets": [0, 0]}},
    )
    (tmp_path / "b_corrupt.safetensors").write_bytes(b"\x01\x02\x03")

    auditor = WeightBudgetAuditor()
    rep = auditor.audit_directory(tmp_path, count_params=True)
    assert rep.total_params is None
    assert rep.within_budget is False
    assert any("exceeds ceiling" in v for v in rep.violations)
    assert any("b_corrupt.safetensors" in v for v in rep.violations)


def test_weight_budget_negative_safetensors_shape_dim_rejected(tmp_path: Path) -> None:
    _write_safetensors_header(
        tmp_path / "neg.safetensors",
        {
            "big": {"dtype": "F32", "shape": [50_000_000], "data_offsets": [0, 0]},
            "neg": {"dtype": "F32", "shape": [-50_000_000], "data_offsets": [0, 0]},
        },
    )
    auditor = WeightBudgetAuditor()
    rep = auditor.audit_directory(tmp_path, count_params=True)
    assert rep.total_params is None
    assert rep.within_budget is False
    assert any("neg.safetensors" in v for v in rep.violations)


def test_weight_budget_corrupt_pt_fails_cleanly_without_unpickling_error(tmp_path: Path) -> None:
    (tmp_path / "corrupt.pt").write_bytes(b"not a valid torch pickle or zip")

    auditor = WeightBudgetAuditor()
    rep = auditor.audit_directory(tmp_path, count_params=True)
    assert rep.total_params is None
    assert rep.within_budget is False
    assert any("corrupt.pt" in v for v in rep.violations)


def test_validate_config_rejects_nan_inf_floats_and_bool_seed() -> None:
    import copy
    from studio.core.config import validate_config

    root = find_repo_root()
    base = load_config(repo_root=root).to_dict()

    for bad_val in (float("nan"), float("inf"), float("-inf")):
        for section, key in (
            ("runtime", "max_process_ram_mb"),
            ("runtime", "min_free_ram_warn_mb"),
            ("weight_budget", "target_mb"),
            ("weight_budget", "hard_ceiling_mb"),
            ("weight_budget", "fp16_cache_ceiling_mb"),
        ):
            cfg = copy.deepcopy(base)
            cfg[section][key] = bad_val
            errs = validate_config(cfg, repo_root=root)
            assert errs, f"Expected validation error for {section}.{key}={bad_val}"

    for bool_seed in (True, False):
        cfg = copy.deepcopy(base)
        cfg["runtime"]["deterministic_seed"] = bool_seed
        errs = validate_config(cfg, repo_root=root)
        assert any("deterministic_seed" in e for e in errs)


def test_offline_blocks_gethostbyname_ex_and_restores_on_exit() -> None:
    orig_gethostbyname_ex = socket.gethostbyname_ex
    with offline_context(allow_loopback=True):
        with pytest.raises(OfflineViolationError):
            socket.gethostbyname_ex("example.com")
        res = socket.gethostbyname_ex("127.0.0.1")
        assert isinstance(res, tuple) and len(res) == 3

    with offline_context(allow_loopback=False):
        with pytest.raises(OfflineViolationError):
            socket.gethostbyname_ex("127.0.0.1")

    assert socket.gethostbyname_ex is orig_gethostbyname_ex
