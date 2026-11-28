"""Opaque-box E2E test harness (100% Python 3.11 standard library).

Optional PIL / NumPy imports are strictly isolated inside try/except ImportError
and are never required for any validator or fixture builder.
"""

from __future__ import annotations

from dataclasses import dataclass
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import time
from typing import Any, Optional
import urllib.error
import urllib.request
import wave
import zlib

try:
    from PIL import Image as _PILImage  # type: ignore
except ImportError:
    _PILImage = None

try:
    import psutil as _psutil  # type: ignore
except ImportError:
    _psutil = None


REPO_ROOT: Path = Path(__file__).resolve().parents[2]
PNG_SIG: bytes = b"\x89PNG\r\n\x1a\n"
MAX_PNG_DIM: int = 8192

_LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


@dataclass
class CLIResult:
    returncode: int
    stdout: str
    stderr: str
    json_output: Optional[Any]
    elapsed_sec: float
    peak_rss_mb: Optional[float]


@dataclass
class HTTPResult:
    status: int
    headers: dict[str, str]
    body_bytes: bytes
    json_data: Optional[Any]


def _is_windowsapps_stub(path: Path) -> bool:
    parts_lower = [p.lower() for p in path.parts]
    if "windowsapps" in parts_lower:
        return True
    try:
        if path.exists() and path.stat().st_size == 0:
            return True
    except OSError:
        return True
    return False


def find_python_executable(repo_root: Path = REPO_ROOT) -> str:
    """Resolve canonical Python executable, rejecting WindowsApps stubs."""
    candidates: list[Path] = []
    env_py = os.environ.get("STUDIO_PYTHON", "").strip()
    if env_py:
        candidates.append(Path(env_py))

    candidates.append(repo_root / ".venv" / "Scripts" / "python.exe")
    candidates.append(repo_root / ".venv" / "bin" / "python")

    if sys.executable:
        candidates.append(Path(sys.executable))

    for cand in candidates:
        if cand.is_file() and not _is_windowsapps_stub(cand):
            return str(cand)

    raise FileNotFoundError(
        "No usable Python executable found (checked STUDIO_PYTHON, .venv, sys.executable; "
        "WindowsApps stubs are rejected)."
    )


def build_offline_env(
    repo_root: Path = REPO_ROOT,
    extra: Optional[dict[str, str]] = None,
) -> dict[str, str]:
    """Build subprocess environment enforcing offline isolation and deterministic UTF-8."""
    env = os.environ.copy()
    env.update(
        {
            "OFFLINE_MODE": "1",
            "HTTP_PROXY": "",
            "HTTPS_PROXY": "",
            "ALL_PROXY": "",
            "http_proxy": "",
            "https_proxy": "",
            "all_proxy": "",
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "PYTHONPATH": str(repo_root),
            "PYTHONUNBUFFERED": "1",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    if extra:
        for k, v in extra.items():
            if v is None:
                env.pop(k, None)
            else:
                env[k] = str(v)
    return env


def _win32_peak_rss_from_handle(handle: int) -> Optional[float]:
    if sys.platform != "win32" or not handle:
        return None

    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)

    for dll_name, fn_name in (
        ("kernel32", "K32GetProcessMemoryInfo"),
        ("psapi", "GetProcessMemoryInfo"),
    ):
        try:
            dll = getattr(ctypes.windll, dll_name)
            fn = getattr(dll, fn_name)
            fn.argtypes = [ctypes.c_void_p, ctypes.POINTER(PROCESS_MEMORY_COUNTERS), ctypes.c_ulong]
            fn.restype = ctypes.c_int
            if fn(ctypes.c_void_p(handle), ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / (1024.0 * 1024.0), 3)
        except Exception:
            continue
    return None


def get_process_peak_rss_mb(pid_or_handle: int, is_handle: Optional[bool] = None) -> Optional[float]:
    """Return peak working set / RSS in MB for a live process PID or Windows handle."""
    if not pid_or_handle:
        return None

    if _psutil is not None and is_handle is not True:
        try:
            mem = _psutil.Process(int(pid_or_handle)).memory_info()
            peak_bytes = getattr(mem, "peak_wset", None) or getattr(mem, "rss", None)
            if peak_bytes is not None:
                return round(float(peak_bytes) / (1024.0 * 1024.0), 3)
        except Exception:
            pass

    if sys.platform == "win32":
        if is_handle is True:
            return _win32_peak_rss_from_handle(int(pid_or_handle))

        # Try treating argument as PID via OpenProcess first
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        PROCESS_VM_READ = 0x0010
        kernel32 = ctypes.windll.kernel32
        kernel32.OpenProcess.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        kernel32.CloseHandle.restype = ctypes.c_int

        h_proc = kernel32.OpenProcess(
            PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ,
            False,
            int(pid_or_handle),
        )
        if not h_proc:
            h_proc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid_or_handle))
        if h_proc:
            try:
                val = _win32_peak_rss_from_handle(int(h_proc))
                if val is not None:
                    return val
            finally:
                kernel32.CloseHandle(h_proc)

        if is_handle is None:
            return _win32_peak_rss_from_handle(int(pid_or_handle))

    # POSIX fallback via /proc/<pid>/status VmHWM
    proc_status = Path(f"/proc/{int(pid_or_handle)}/status")
    if proc_status.is_file():
        try:
            text = proc_status.read_text(encoding="utf-8", errors="ignore")
            m = re.search(r"^VmHWM:\s+(\d+)\s+kB", text, re.MULTILINE)
            if m:
                return round(int(m.group(1)) / 1024.0, 3)
        except OSError:
            pass

    return None


def _parse_json_from_stdout(stdout: str) -> Optional[Any]:
    text = stdout.strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Try parsing the last JSON object/array from stdout lines
    lines = text.splitlines()
    for idx in range(len(lines) - 1, -1, -1):
        candidate = "\n".join(lines[idx:]).strip()
        if candidate.startswith("{") or candidate.startswith("["):
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                continue
    return None


def run_cli(
    args: list[str],
    cwd: Optional[Path] = None,
    env_overrides: Optional[dict[str, str]] = None,
    timeout: int = 120,
    offline: bool = True,
) -> CLIResult:
    """Invoke `python -m studio.cli <args>` and capture output, timing, and peak RSS."""
    py_exe = find_python_executable(REPO_ROOT)
    workdir = Path(cwd) if cwd is not None else REPO_ROOT

    if offline:
        env = build_offline_env(REPO_ROOT, extra=env_overrides)
    else:
        env = os.environ.copy()
        env.setdefault("PYTHONPATH", str(REPO_ROOT))
        env.setdefault("PYTHONUNBUFFERED", "1")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        if env_overrides:
            for k, v in env_overrides.items():
                if v is None:
                    env.pop(k, None)
                else:
                    env[k] = str(v)

    cmd = [py_exe, "-m", "studio.cli", *args]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(workdir),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    peak_rss: Optional[float] = None
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
        elapsed = time.perf_counter() - t0
        handle = getattr(proc, "_handle", None)
        if handle:
            peak_rss = get_process_peak_rss_mb(int(handle), is_handle=True)
        if peak_rss is None and proc.pid:
            peak_rss = get_process_peak_rss_mb(proc.pid, is_handle=False)
    except subprocess.TimeoutExpired:
        handle = getattr(proc, "_handle", None)
        if handle:
            peak_rss = get_process_peak_rss_mb(int(handle), is_handle=True)
        proc.kill()
        stdout, stderr = proc.communicate()
        raise subprocess.TimeoutExpired(cmd=cmd, timeout=timeout, output=stdout, stderr=stderr)

    return CLIResult(
        returncode=proc.returncode,
        stdout=stdout,
        stderr=stderr,
        json_output=_parse_json_from_stdout(stdout),
        elapsed_sec=round(elapsed, 4),
        peak_rss_mb=peak_rss,
    )


def _find_free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


class StudioServerContext:
    """Context manager launching `studio.cli serve` on an ephemeral local TCP port."""

    def __init__(
        self,
        cwd: Path = REPO_ROOT,
        host: str = "127.0.0.1",
        port: Optional[int] = None,
        env_overrides: Optional[dict[str, str]] = None,
        startup_timeout: float = 15.0,
    ) -> None:
        self.cwd = Path(cwd)
        self.host = host
        self.port = port if port and port > 0 else _find_free_port(host)
        self.env_overrides = env_overrides
        self.startup_timeout = startup_timeout
        self._proc: Optional[subprocess.Popen[str]] = None
        self._stdout_file: Optional[Any] = None
        self._stderr_file: Optional[Any] = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def __enter__(self) -> "StudioServerContext":
        py_exe = find_python_executable(REPO_ROOT)
        env = build_offline_env(REPO_ROOT, extra=self.env_overrides)
        cmd = [
            py_exe,
            "-m",
            "studio.cli",
            "serve",
            "--host",
            self.host,
            "--port",
            str(self.port),
        ]
        stdout_f = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
        stderr_f = tempfile.TemporaryFile(mode="w+t", encoding="utf-8", errors="replace")
        self._stdout_file = stdout_f
        self._stderr_file = stderr_f
        try:
            self._proc = subprocess.Popen(
                cmd,
                cwd=str(self.cwd),
                env=env,
                stdout=stdout_f,
                stderr=stderr_f,
                text=True,
                encoding="utf-8",
                errors="replace",
            )

            deadline = time.perf_counter() + self.startup_timeout
            last_err: Optional[str] = None
            while time.perf_counter() < deadline:
                if self._proc.poll() is not None:
                    self._proc.wait()
                    stdout_f.seek(0)
                    stderr_f.seek(0)
                    out = stdout_f.read()
                    err = stderr_f.read()
                    raise RuntimeError(
                        f"Studio server exited early (code={self._proc.returncode}).\n"
                        f"STDOUT:\n{out}\nSTDERR:\n{err}"
                    )
                try:
                    res = http_request(self.base_url, "GET", "/api/health", timeout=1.5)
                    if res.status == 200:
                        return self
                    last_err = f"HTTP {res.status}"
                except Exception as exc:
                    last_err = str(exc)
                time.sleep(0.15)

            raise TimeoutError(
                f"Studio server at {self.base_url} failed to respond /api/health within "
                f"{self.startup_timeout}s (last error: {last_err})"
            )
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        proc = self._proc
        self._proc = None
        stdout_f = self._stdout_file
        stderr_f = self._stderr_file
        self._stdout_file = None
        self._stderr_file = None
        try:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=3.0)
        finally:
            for stream in (
                getattr(proc, "stdout", None) if proc is not None else None,
                getattr(proc, "stderr", None) if proc is not None else None,
                stdout_f,
                stderr_f,
            ):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass


def http_request(
    base_url: str,
    method: str,
    path: str,
    body: Optional[Any] = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 30.0,
) -> HTTPResult:
    """Execute HTTP request via stdlib urllib (never raises on 4xx/5xx HTTP responses)."""
    if path.startswith("http://") or path.startswith("https://"):
        url = path
    else:
        url = base_url.rstrip("/") + "/" + path.lstrip("/")

    req_headers: dict[str, str] = {}
    if headers:
        req_headers.update(headers)

    payload: Optional[bytes] = None
    if body is not None:
        if isinstance(body, (dict, list)):
            payload = json.dumps(body).encode("utf-8")
            if not any(k.lower() == "content-type" for k in req_headers):
                req_headers["Content-Type"] = "application/json"
        elif isinstance(body, str):
            payload = body.encode("utf-8")
        elif isinstance(body, (bytes, bytearray)):
            payload = bytes(body)
        else:
            raise TypeError(f"Unsupported HTTP body type: {type(body).__name__}")

    req = urllib.request.Request(url=url, data=payload, headers=req_headers, method=method.upper())
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read()
            resp_headers = {k: v for k, v in resp.headers.items()}
            status = int(resp.status)
    except urllib.error.HTTPError as err:
        try:
            raw = err.read()
            resp_headers = {k: v for k, v in err.headers.items()} if err.headers else {}
            status = int(err.code)
        finally:
            err.close()

    parsed_json: Optional[Any] = None
    if raw:
        try:
            parsed_json = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            parsed_json = None

    return HTTPResult(status=status, headers=resp_headers, body_bytes=raw, json_data=parsed_json)


# ---------------------------------------------------------------------------
# Pure-Python PNG Encoder, Decoder & Validator
# ---------------------------------------------------------------------------

def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_png(width: int, height: int, rgb_bytes: bytes) -> bytes:
    """Encode flat RGB bytearray (width * height * 3) into valid 8-bit RGB PNG bytes."""
    if width <= 0 or height <= 0:
        raise ValueError("PNG width and height must be positive")
    expected_len = width * height * 3
    if len(rgb_bytes) != expected_len:
        raise ValueError(f"Expected {expected_len} RGB bytes, got {len(rgb_bytes)}")

    stride = width * 3
    raw_rows = bytearray()
    for y in range(height):
        raw_rows.append(0)  # Filter type 0 (None)
        start = y * stride
        raw_rows.extend(rgb_bytes[start : start + stride])

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    idat = zlib.compress(bytes(raw_rows), level=6)
    return PNG_SIG + _png_chunk(b"IHDR", ihdr) + _png_chunk(b"IDAT", idat) + _png_chunk(b"IEND", b"")


def _clamp_u8(val: float) -> int:
    return max(0, min(255, int(round(val))))


def make_synthetic_png(
    path: Path,
    width: int = 64,
    height: int = 64,
    rgb: tuple[int, int, int] = (40, 120, 200),
    pattern: str = "solid",
) -> Path:
    """Create a deterministic pure-Python PNG file for tests and fixtures."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = bytearray(width * height * 3)
    base_r, base_g, base_b = rgb

    for y in range(height):
        ny = y / max(height - 1, 1)
        for x in range(width):
            nx = x / max(width - 1, 1)
            idx = (y * width + x) * 3

            if pattern == "solid":
                r, g, b = base_r, base_g, base_b

            elif pattern == "character_a":
                # Neutral cool slate background + distinct warm crimson/gold centered character
                r, g, b = 215, 222, 232
                dx = (nx - 0.5) * 2.0
                dy_head = (ny - 0.34) * 2.4
                in_head = (dx * dx + dy_head * dy_head) <= 0.16
                in_torso = (0.36 <= nx <= 0.64) and (0.48 <= ny <= 0.78)
                if in_head:
                    r, g, b = _clamp_u8(215 + base_r * 0.1), 165, 110
                    # Dark eyes & hair band for crisp center edges
                    if 0.43 <= nx <= 0.47 and 0.31 <= ny <= 0.35:
                        r, g, b = 30, 25, 25
                    elif 0.53 <= nx <= 0.57 and 0.31 <= ny <= 0.35:
                        r, g, b = 30, 25, 25
                    elif ny < 0.27:
                        r, g, b = 155, 35, 30
                elif in_torso:
                    # Striped warm tunic
                    stripe = ((x + y) // 4) % 2 == 0
                    r, g, b = (195, 45, 35) if stripe else (235, 185, 50)

            elif pattern == "character_b":
                # Neutral warm cream background + distinct cool emerald/indigo centered character
                r, g, b = 230, 225, 210
                dx = (nx - 0.5) * 2.0
                dy_head = (ny - 0.36) * 2.4
                in_head = (dx * dx + dy_head * dy_head) <= 0.14
                in_torso = (0.33 <= nx <= 0.67) and (0.50 <= ny <= 0.80)
                if in_head:
                    r, g, b = 110, 175, 210
                    if ny < 0.29:
                        r, g, b = 45, 30, 130
                    elif 0.44 <= nx <= 0.56 and 0.33 <= ny <= 0.37:
                        r, g, b = 20, 40, 80
                elif in_torso:
                    checker = ((x // 4) + (y // 4)) % 2 == 0
                    r, g, b = (25, 120, 165) if checker else (40, 185, 130)

            elif pattern == "near":
                # High-detail foreground texture concentrated in center 50% (close-up subject)
                in_center = (0.20 <= nx <= 0.80) and (0.18 <= ny <= 0.82)
                if in_center:
                    cell = ((x // 3) + (y // 3)) % 3
                    if cell == 0:
                        r, g, b = 230, 95, 45
                    elif cell == 1:
                        r, g, b = 35, 65, 145
                    else:
                        r, g, b = 240, 225, 170
                else:
                    r, g, b = 135, 142, 148

            elif pattern == "far":
                # Wide distant horizon: bright blue sky top 45%, crisp horizon band, earthy ground bottom
                if ny < 0.44:
                    fade = ny / 0.44
                    r = _clamp_u8(95 + 85 * fade)
                    g = _clamp_u8(155 + 65 * fade)
                    b = _clamp_u8(245 - 15 * fade)
                elif ny < 0.50:
                    # Distant mountain ridge along horizon
                    ridge = 0.46 + 0.025 * math.sin(nx * 14.0)
                    if ny < ridge:
                        r, g, b = 165, 205, 235
                    else:
                        r, g, b = 85, 95, 120
                else:
                    fade = (ny - 0.50) / 0.50
                    r = _clamp_u8(65 - 20 * fade)
                    g = _clamp_u8(110 - 30 * fade)
                    b = _clamp_u8(50 - 15 * fade)

            elif pattern == "custom":
                # Sunset mountain & lake reflection (distinct from both solid, near, and far)
                if ny < 0.52:
                    r = _clamp_u8(240 - 40 * ny)
                    g = _clamp_u8(90 + 110 * (1.0 - ny))
                    b = _clamp_u8(160 * (1.0 - ny) + 40)
                    ridge = 0.48 - 0.14 * abs(math.sin(nx * math.pi * 2.5))
                    if ny > ridge:
                        r, g, b = 60, 35, 75
                else:
                    wave_rip = 15.0 * math.sin(ny * 40.0 + nx * 10.0)
                    r = _clamp_u8(140 + wave_rip)
                    g = _clamp_u8(75 + wave_rip * 0.5)
                    b = _clamp_u8(135 - wave_rip)
            else:
                raise ValueError(f"Unknown synthetic PNG pattern: {pattern!r}")

            buf[idx] = r
            buf[idx + 1] = g
            buf[idx + 2] = b

    path.write_bytes(encode_rgb_png(width, height, bytes(buf)))
    return path


def _paeth_predictor(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgb(path: Path | str) -> tuple[int, int, bytes]:
    """Read PNG into (width, height, flat_rgb_bytes), pure-Python primary with PIL interlace fallback."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"PNG file not found: {p}")
    data = p.read_bytes()
    if len(data) < 33 or data[:8] != PNG_SIG:
        raise ValueError("Invalid PNG signature")

    pos = 8
    width = height = bit_depth = color_type = compression = filter_method = interlace = -1
    ihdr_seen = False
    iend_seen = False
    plte_bytes = b""
    idat_parts: list[bytes] = []

    while pos + 12 <= len(data):
        length = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        payload_start = pos + 8
        payload_end = payload_start + length
        if payload_end + 4 > len(data):
            raise ValueError(f"Truncated PNG chunk {ctype!r}")
        payload = data[payload_start:payload_end]
        expected_crc = struct.unpack(">I", data[payload_end : payload_end + 4])[0]
        actual_crc = zlib.crc32(ctype + payload) & 0xFFFFFFFF
        if actual_crc != expected_crc:
            raise ValueError(f"CRC32 mismatch in chunk {ctype!r}")

        if ctype == b"IHDR":
            if len(payload) != 13:
                raise ValueError("Invalid IHDR chunk length")
            width, height, bit_depth, color_type, compression, filter_method, interlace = struct.unpack(
                ">IIBBBBB", payload
            )
            ihdr_seen = True
        elif ctype == b"PLTE":
            if len(payload) % 3 != 0:
                raise ValueError("Invalid PLTE chunk length")
            plte_bytes = payload
        elif ctype == b"IDAT":
            idat_parts.append(payload)
        elif ctype == b"IEND":
            iend_seen = True
            break

        pos = payload_end + 4

    if not ihdr_seen:
        raise ValueError("Missing IHDR chunk")
    if not iend_seen:
        raise ValueError("Missing IEND chunk")
    if width <= 0 or height <= 0 or width > MAX_PNG_DIM or height > MAX_PNG_DIM:
        raise ValueError(f"Invalid PNG dimensions: {width}x{height}")
    if compression != 0 or filter_method != 0:
        raise ValueError(f"Unsupported PNG compression/filter: {compression}/{filter_method}")
    if color_type not in (0, 2, 3, 4, 6):
        raise ValueError(f"Unsupported PNG color_type: {color_type}")
    if color_type == 3 and not plte_bytes:
        raise ValueError("Indexed PNG missing PLTE chunk")
    if not idat_parts:
        raise ValueError("Missing IDAT chunk")
    if bit_depth in (1, 2, 4):
        if color_type not in (0, 3):
            raise ValueError(f"Unsupported PNG bit_depth {bit_depth} for color_type {color_type}")
        if _PILImage is not None:
            with _PILImage.open(p) as im:
                rgb_im = im.convert("RGB")
                return rgb_im.width, rgb_im.height, rgb_im.tobytes()
        raise ValueError(f"Unsupported PNG bit_depth: {bit_depth}")
    if color_type == 3 and bit_depth != 8:
        raise ValueError(f"Unsupported indexed PNG bit_depth: {bit_depth}")
    if bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG bit_depth: {bit_depth}")

    if interlace != 0:
        if _PILImage is not None:
            with _PILImage.open(p) as im:
                rgb_im = im.convert("RGB")
                return rgb_im.width, rgb_im.height, rgb_im.tobytes()
        raise ValueError("Adam7 interlaced PNG requires Pillow fallback")

    try:
        raw = zlib.decompress(b"".join(idat_parts))
    except zlib.error as exc:
        raise ValueError(f"Corrupt IDAT zlib stream: {exc}") from exc

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color_type]
    bytes_per_sample = 2 if bit_depth == 16 else 1
    bpp = channels * bytes_per_sample
    row_bytes = width * bpp
    expected_raw = height * (1 + row_bytes)
    if len(raw) != expected_raw:
        raise ValueError(f"Decompressed IDAT size mismatch: {len(raw)} != {expected_raw}")

    prev_row = bytearray(row_bytes)
    rgb_out = bytearray(width * height * 3)
    out_idx = 0

    for y in range(height):
        row_start = y * (1 + row_bytes)
        ftype = raw[row_start]
        src = raw[row_start + 1 : row_start + 1 + row_bytes]
        recon = bytearray(row_bytes)

        if ftype == 0:
            recon[:] = src
        elif ftype == 1:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                recon[i] = (src[i] + left) & 0xFF
        elif ftype == 2:
            for i in range(row_bytes):
                recon[i] = (src[i] + prev_row[i]) & 0xFF
        elif ftype == 3:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                recon[i] = (src[i] + ((left + up) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(row_bytes):
                left = recon[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                recon[i] = (src[i] + _paeth_predictor(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG scanline filter type: {ftype}")

        step = bytes_per_sample
        if color_type == 2:  # RGB
            if step == 1:
                rgb_out[out_idx : out_idx + width * 3] = recon
                out_idx += width * 3
            else:
                for x in range(width):
                    p0 = x * 6
                    rgb_out[out_idx] = recon[p0]
                    rgb_out[out_idx + 1] = recon[p0 + 2]
                    rgb_out[out_idx + 2] = recon[p0 + 4]
                    out_idx += 3
        elif color_type == 6:  # RGBA -> RGB
            for x in range(width):
                p0 = x * 4 * step
                rgb_out[out_idx] = recon[p0]
                rgb_out[out_idx + 1] = recon[p0 + step]
                rgb_out[out_idx + 2] = recon[p0 + 2 * step]
                out_idx += 3
        elif color_type == 0:  # Grayscale -> RGB
            for x in range(width):
                g = recon[x * step]
                rgb_out[out_idx] = g
                rgb_out[out_idx + 1] = g
                rgb_out[out_idx + 2] = g
                out_idx += 3
        elif color_type == 4:  # Grayscale+Alpha -> RGB
            for x in range(width):
                g = recon[x * 2 * step]
                rgb_out[out_idx] = g
                rgb_out[out_idx + 1] = g
                rgb_out[out_idx + 2] = g
                out_idx += 3
        elif color_type == 3:  # Indexed PLTE
            max_idx = len(plte_bytes) // 3 - 1
            for x in range(width):
                cidx = recon[x]
                if cidx > max_idx:
                    raise ValueError(f"PLTE index out of range: {cidx}")
                p0 = cidx * 3
                rgb_out[out_idx] = plte_bytes[p0]
                rgb_out[out_idx + 1] = plte_bytes[p0 + 1]
                rgb_out[out_idx + 2] = plte_bytes[p0 + 2]
                out_idx += 3

        prev_row = recon

    return width, height, bytes(rgb_out)


def downsample_rgb(
    width: int, height: int, rgb_bytes: bytes, max_dim: int = 64
) -> tuple[int, int, list[tuple[int, int, int]]]:
    """Nearest-neighbor downsample to <= max_dim x max_dim list of (R, G, B) pixels."""
    dw = min(width, max_dim)
    dh = min(height, max_dim)
    pixels: list[tuple[int, int, int]] = []
    for dy in range(dh):
        sy = int(dy * height / dh)
        row_off = sy * width
        for dx in range(dw):
            sx = int(dx * width / dw)
            idx = (row_off + sx) * 3
            pixels.append((rgb_bytes[idx], rgb_bytes[idx + 1], rgb_bytes[idx + 2]))
    return dw, dh, pixels


def validate_png_file(path: Path | str) -> dict[str, Any]:
    """Validate PNG structure, CRC32, decompression, and basic pixel/edge statistics."""
    p = Path(path)
    base_err = {
        "valid": False,
        "width": 0,
        "height": 0,
        "bit_depth": 0,
        "color_type": -1,
        "channels": 0,
        "size_bytes": p.stat().st_size if p.is_file() else 0,
        "is_solid": False,
        "mean_rgb": (0.0, 0.0, 0.0),
        "std_rgb": (0.0, 0.0, 0.0),
        "edge_energy": 0.0,
        "error": None,
    }
    if not p.is_file():
        base_err["error"] = f"Missing file: {p}"
        return base_err

    raw_bytes = p.read_bytes()
    if len(raw_bytes) < 33 or raw_bytes[:8] != PNG_SIG:
        base_err["error"] = "Invalid PNG signature"
        return base_err

    try:
        ihdr_len = struct.unpack(">I", raw_bytes[8:12])[0]
        if raw_bytes[12:16] != b"IHDR" or ihdr_len != 13:
            raise ValueError("Invalid IHDR header")
        _, _, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", raw_bytes[16:29])
        width, height, rgb_bytes = read_png_rgb(p)
    except Exception as exc:
        base_err["error"] = str(exc)
        return base_err

    dw, dh, pixels = downsample_rgb(width, height, rgb_bytes, max_dim=64)
    n = max(len(pixels), 1)
    sr = sum(px[0] for px in pixels)
    sg = sum(px[1] for px in pixels)
    sb = sum(px[2] for px in pixels)
    mr, mg, mb = sr / n, sg / n, sb / n
    vr = sum((px[0] - mr) ** 2 for px in pixels) / n
    vg = sum((px[1] - mg) ** 2 for px in pixels) / n
    vb = sum((px[2] - mb) ** 2 for px in pixels) / n
    std_rgb = (round(math.sqrt(vr), 4), round(math.sqrt(vg), 4), round(math.sqrt(vb), 4))

    # Normalized luminance gradient edge energy over downsampled grid
    lumas = [(0.299 * px[0] + 0.587 * px[1] + 0.114 * px[2]) / 255.0 for px in pixels]
    edge_sum = 0.0
    edge_cnt = 0
    for y in range(dh - 1):
        row = y * dw
        for x in range(dw - 1):
            c = lumas[row + x]
            edge_sum += abs(lumas[row + x + 1] - c) + abs(lumas[row + dw + x] - c)
            edge_cnt += 1
    edge_energy = round(edge_sum / max(edge_cnt, 1), 6)

    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}.get(color_type, 3)
    return {
        "valid": True,
        "width": width,
        "height": height,
        "bit_depth": bit_depth,
        "color_type": color_type,
        "channels": channels,
        "size_bytes": len(raw_bytes),
        "is_solid": max(std_rgb) < 1.5,
        "mean_rgb": (round(mr, 4), round(mg, 4), round(mb, 4)),
        "std_rgb": std_rgb,
        "edge_energy": edge_energy,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Pure-Python WAV Encoder & Validator
# ---------------------------------------------------------------------------

def make_synthetic_wav(
    path: Path,
    duration_sec: float = 1.0,
    sample_rate: int = 16000,
    freq_hz: float = 440.0,
    amplitude: float = 0.3,
) -> Path:
    """Create a deterministic 16-bit mono PCM WAV file using stdlib wave/struct/math."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nframes = max(int(round(duration_sec * sample_rate)), 1)
    amp = max(0.0, min(1.0, float(amplitude)))
    scale = 32767.0 * amp

    samples = bytearray()
    two_pi_f_over_sr = 2.0 * math.pi * freq_hz / float(sample_rate)
    for i in range(nframes):
        val = int(round(scale * math.sin(two_pi_f_over_sr * i)))
        val = max(-32768, min(32767, val))
        samples.extend(struct.pack("<h", val))

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(bytes(samples))
    return path


def _biquad_coeffs_k_weighting(sample_rate: int) -> Optional[tuple[tuple[float, ...], tuple[float, ...]]]:
    """Return ITU-R BS.1770 K-weighting biquad (stage1_shelf, stage2_hp) coeffs for 48k/44.1k."""
    if sample_rate == 48000:
        s1 = (1.53512485958697, -2.69169618940638, 1.19839281085285, -1.69065929318241, 0.73248077421585)
        s2 = (1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621)
        return s1, s2
    if sample_rate == 44100:
        s1 = (1.5308412300503478, -2.6509799951547297, 1.1690790799215869, -1.6636551132560204, 0.7125954280732254)
        s2 = (1.0, -2.0, 1.0, -1.9891696736297957, 0.9891990357870394)
        return s1, s2
    return None


def validate_wav_file(
    path: Path | str,
    min_duration_sec: float = 0.1,
    expected_sample_rate: Optional[int] = None,
) -> dict[str, Any]:
    """Validate RIFF/WAV 8/16/24/32-bit PCM file and compute RMS, peak, and approx LUFS."""
    p = Path(path)
    res: dict[str, Any] = {
        "valid": False,
        "channels": 0,
        "sample_width": 0,
        "sample_rate": 0,
        "nframes": 0,
        "duration_sec": 0.0,
        "rms": 0.0,
        "rms_dbfs": -120.0,
        "peak": 0.0,
        "peak_dbfs": -120.0,
        "approx_lufs": -120.0,
        "non_silent": False,
        "clipped": False,
        "error": None,
    }
    if not p.is_file():
        res["error"] = f"Missing WAV file: {p}"
        return res

    try:
        with p.open("rb") as fh:
            hdr = fh.read(12)
        if len(hdr) < 12 or hdr[:4] != b"RIFF" or hdr[8:12] != b"WAVE":
            res["error"] = "Invalid RIFF/WAVE header"
            return res

        with wave.open(str(p), "rb") as wf:
            nchannels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            framerate = wf.getframerate()
            nframes = wf.getnframes()

            res.update(
                {
                    "channels": nchannels,
                    "sample_width": sampwidth,
                    "sample_rate": framerate,
                    "nframes": nframes,
                }
            )

            if nchannels < 1 or sampwidth not in (1, 2, 3, 4):
                res["error"] = f"Unsupported channels/sampwidth: {nchannels}/{sampwidth}"
                return res
            if not (8000 <= framerate <= 192000) or nframes <= 0:
                res["error"] = f"Invalid framerate/nframes: {framerate}/{nframes}"
                return res

            duration_sec = nframes / float(framerate)
            res["duration_sec"] = round(duration_sec, 6)

            if expected_sample_rate is not None and framerate != expected_sample_rate:
                res["error"] = f"Sample rate mismatch: {framerate} != {expected_sample_rate}"
                return res
            if duration_sec < min_duration_sec:
                res["error"] = f"Duration {duration_sec:.4f}s < min {min_duration_sec:.4f}s"
                return res

            k_coeffs = _biquad_coeffs_k_weighting(framerate)
            s1_x1 = s1_x2 = s1_y1 = s1_y2 = 0.0
            s2_x1 = s2_x2 = s2_y1 = s2_y2 = 0.0

            sq_sum = 0.0
            k_sq_sum = 0.0
            peak = 0.0
            total_mono_samples = 0

            chunk_frames = 8192
            frames_left = nframes
            while frames_left > 0:
                to_read = min(chunk_frames, frames_left)
                raw = wf.readframes(to_read)
                if not raw:
                    break
                actual_frames = len(raw) // (nchannels * sampwidth)
                if actual_frames <= 0:
                    break
                frames_left -= actual_frames

                # Decode chunk to normalized floats [-1, 1]
                if sampwidth == 1:
                    vals = [(b - 128) / 128.0 for b in raw]
                elif sampwidth == 2:
                    count = actual_frames * nchannels
                    vals = [v / 32768.0 for v in struct.unpack(f"<{count}h", raw[: count * 2])]
                elif sampwidth == 3:
                    count = actual_frames * nchannels
                    vals = [
                        int.from_bytes(raw[i * 3 : i * 3 + 3], "little", signed=True) / 8388608.0
                        for i in range(count)
                    ]
                else:  # sampwidth == 4
                    count = actual_frames * nchannels
                    vals = [v / 2147483648.0 for v in struct.unpack(f"<{count}i", raw[: count * 4])]

                for f_idx in range(actual_frames):
                    mono = 0.0
                    base = f_idx * nchannels
                    for ch in range(nchannels):
                        s = vals[base + ch]
                        a = abs(s)
                        if a > peak:
                            peak = a
                        mono += s
                    mono /= float(nchannels)
                    sq_sum += mono * mono
                    total_mono_samples += 1

                    if k_coeffs is not None:
                        (b0, b1, b2, a1, a2), (hb0, hb1, hb2, ha1, ha2) = k_coeffs
                        y1 = b0 * mono + b1 * s1_x1 + b2 * s1_x2 - a1 * s1_y1 - a2 * s1_y2
                        s1_x2, s1_x1 = s1_x1, mono
                        s1_y2, s1_y1 = s1_y1, y1
                        y2 = hb0 * y1 + hb1 * s2_x1 + hb2 * s2_x2 - ha1 * s2_y1 - ha2 * s2_y2
                        s2_x2, s2_x1 = s2_x1, y1
                        s2_y2, s2_y1 = s2_y1, y2
                        k_sq_sum += y2 * y2

            if total_mono_samples == 0:
                res["error"] = "No audio frames decoded"
                return res

            rms = math.sqrt(sq_sum / total_mono_samples)
            rms_dbfs = 20.0 * math.log10(max(rms, 1e-12))
            peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
            if k_coeffs is not None:
                k_mean_sq = max(k_sq_sum / total_mono_samples, 1e-12)
                approx_lufs = -0.691 + 10.0 * math.log10(k_mean_sq)
            else:
                approx_lufs = rms_dbfs - 0.691

            res.update(
                {
                    "valid": True,
                    "rms": round(rms, 6),
                    "rms_dbfs": round(rms_dbfs, 3),
                    "peak": round(peak, 6),
                    "peak_dbfs": round(peak_dbfs, 3),
                    "approx_lufs": round(approx_lufs, 3),
                    "non_silent": (rms > 1e-4 and peak > 1e-3),
                    "clipped": (peak >= 0.999),
                    "error": None,
                }
            )
            return res
    except Exception as exc:
        res["error"] = str(exc)
        return res


# ---------------------------------------------------------------------------
# Workspace & Disk Helpers
# ---------------------------------------------------------------------------

def make_isolated_workdir(base_dir: Path, seed_fixtures: bool = True) -> Path:
    """Create isolated test subdirectories and optional synthetic PNG/WAV inputs."""
    root = Path(base_dir)
    inputs_dir = root / "inputs"
    outputs_dir = root / "outputs"
    projects_dir = root / "projects"
    backups_dir = root / "backups"
    for d in (inputs_dir, outputs_dir, projects_dir, backups_dir):
        d.mkdir(parents=True, exist_ok=True)

    if seed_fixtures:
        make_synthetic_png(inputs_dir / "char_a.png", 64, 64, pattern="character_a")
        make_synthetic_png(inputs_dir / "char_b.png", 64, 64, pattern="character_b")
        make_synthetic_png(inputs_dir / "near.png", 64, 64, pattern="near")
        make_synthetic_png(inputs_dir / "far.png", 64, 64, pattern="far")
        make_synthetic_wav(inputs_dir / "sample.wav", duration_sec=1.0, sample_rate=16000, freq_hz=440.0)

    return root


def measure_dir_bytes(path: Path | str) -> int:
    """Recursively measure total byte size of regular files under `path`."""
    root = Path(path)
    if not root.exists():
        return 0
    if root.is_file():
        return root.stat().st_size
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Offline UI / Zero-CDN Asset Validators
# ---------------------------------------------------------------------------

_XMLNS_RE = re.compile(
    r"""\bxmlns(?::[A-Za-z0-9_-]+)?\s*=\s*["']https?://www\.w3\.org/[^"']+["']""",
    re.IGNORECASE,
)
_ABS_URL_RE = re.compile(r"""((?:https?|wss?)://[^\s"'<>)\]`]+)""", re.IGNORECASE)
_PROTO_REL_RE = re.compile(
    r"""(?:(?:src|href|action|poster|data-src|url|fetch|WebSocket)\s*(?:[:=]\s*["'`]?|\(\s*["'`]?)|srcset\s*=\s*["'](?:[^"'\n,]+,\s*)*|\b(?:import|from)\s*(?:\(\s*["'`]|["'`]))\s*(//[A-Za-z0-9.-]+[^\s"'<>)\]`]*)""",
    re.IGNORECASE,
)
_LOCAL_REF_RE = re.compile(
    r"""<(?:script[^>]+src|link[^>]+href)\s*=\s*["']([^"']+)["']""",
    re.IGNORECASE,
)


def _extract_host(url: str) -> str:
    after_scheme = url.split("://", 1)[1] if "://" in url else url.lstrip("/")
    host_port = after_scheme.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
    host_port = host_port.rsplit("@", 1)[-1]
    if host_port.startswith("["):
        end = host_port.find("]")
        return host_port[: end + 1].lower() if end != -1 else host_port.lower()
    return host_port.split(":", 1)[0].lower()


def find_external_urls(text: str) -> list[str]:
    """Return deduplicated non-local external URLs found in HTML/CSS/JS/JSON text."""
    cleaned = _XMLNS_RE.sub("", text)
    found: list[str] = []
    seen: set[str] = set()

    for match in _ABS_URL_RE.finditer(cleaned):
        url = match.group(1).rstrip(".,;:")
        host = _extract_host(url)
        if host not in _LOCAL_HOSTS and url not in seen:
            seen.add(url)
            found.append(url)

    for match in _PROTO_REL_RE.finditer(cleaned):
        url = match.group(1).rstrip(".,;:")
        host = _extract_host(url)
        if host not in _LOCAL_HOSTS and url not in seen:
            seen.add(url)
            found.append(url)

    return found


def assert_no_external_urls(text: str) -> None:
    """Assert that UI text contains zero remote/CDN network references."""
    urls = find_external_urls(text)
    if urls:
        raise AssertionError(f"External/CDN URLs detected in offline UI asset: {urls}")


def scan_ui_offline_assets(ui_dir: Path | str) -> dict[str, Any]:
    """Scan all UI files in `ui_dir` for external URLs and missing relative asset refs."""
    root = Path(ui_dir)
    if not root.is_dir():
        return {
            "passed": False,
            "files_scanned": 0,
            "external_urls": {},
            "missing_local_refs": [f"Missing UI directory: {root}"],
        }

    ext_violations: dict[str, list[str]] = {}
    missing_refs: list[str] = []
    files_scanned = 0

    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() not in {".html", ".htm", ".css", ".js", ".json"}:
            continue
        files_scanned += 1
        content = p.read_text(encoding="utf-8", errors="replace")
        rel_name = str(p.relative_to(root))

        urls = find_external_urls(content)
        if urls:
            ext_violations[rel_name] = urls

        if p.suffix.lower() in {".html", ".htm"}:
            for ref in _LOCAL_REF_RE.findall(content):
                ref_clean = ref.split("?", 1)[0].split("#", 1)[0].strip()
                if not ref_clean or ref_clean.startswith(("data:", "http://", "https://", "//")):
                    continue
                target = (root / ref_clean.lstrip("/")) if ref_clean.startswith("/") else (p.parent / ref_clean)
                if not target.is_file():
                    missing_refs.append(f"{rel_name} -> {ref}")

    return {
        "passed": (files_scanned > 0 and not ext_violations and not missing_refs),
        "files_scanned": files_scanned,
        "external_urls": ext_violations,
        "missing_local_refs": missing_refs,
    }
