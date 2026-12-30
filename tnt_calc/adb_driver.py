# -*- coding: utf-8 -*-
"""Background Android ADB touchscreen & framebuffer capture driver (100% touch-only, zero keyboard events).

Designed for Android emulators (LDPlayer/雷电, MuMu, BlueStacks, Nox, MEmu):
- Automatically locates the emulator's matching `adb.exe` (avoiding mismatched system32 adb conflicts).
- Captures crisp native RGB888 frames directly from Android's framebuffer (`exec-out screencap`)
  even when the emulator window is behind other desktop windows.
- Sends ONLY pure touchscreen events (`input tap` / `input swipe` touch-hold) — zero keyboard
  mapping dependency and zero Win32 foreground mouse hijacking.
"""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import glob
import os
import re
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
from PySide6.QtGui import QImage

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_COMMON_EMULATOR_ADB_PORTS: Tuple[str, ...] = (
    "127.0.0.1:5555",
    "127.0.0.1:5557",
    "127.0.0.1:16384",
    "127.0.0.1:7555",
    "127.0.0.1:62001",
    "127.0.0.1:21503",
)

_EMULATOR_PROC_KEYWORDS: Tuple[str, ...] = (
    "dnplayer",
    "ldplayer",
    "ld9box",
    "mumu",
    "nemu",
    "bluestacks",
    "hd-player",
    "nox",
    "memu",
    "adb",
)

_EMULATOR_ADB_GLOBS: Tuple[str, ...] = (
    r"C:\leidian\LDPlayer*\adb.exe",
    r"D:\leidian\LDPlayer*\adb.exe",
    r"E:\leidian\LDPlayer*\adb.exe",
    r"F:\leidian\LDPlayer*\adb.exe",
    r"G:\leidian\LDPlayer*\adb.exe",
    r"C:\LDPlayer\LDPlayer*\adb.exe",
    r"D:\LDPlayer\LDPlayer*\adb.exe",
    r"E:\LDPlayer\LDPlayer*\adb.exe",
    r"C:\Program Files\Netease\MuMuPlayer*\shell\adb.exe",
    r"D:\Program Files\Netease\MuMuPlayer*\shell\adb.exe",
    r"C:\Program Files\Netease\MuMu*\emulator\nemu\vmonitor\bin\adb_server.exe",
    r"C:\Program Files\BlueStacks*\HD-Adb.exe",
    r"D:\Program Files\BlueStacks*\HD-Adb.exe",
    r"C:\Program Files (x86)\Nox\bin\nox_adb.exe",
    r"D:\Program Files\Nox\bin\nox_adb.exe",
    r"D:\Microvirt\MEmu\adb.exe",
)


@dataclass
class AdbDevice:
    """One detected Android ADB device / emulator instance."""

    serial: str
    state: str
    model: str = ""
    width: int = 0
    height: int = 0

    @property
    def display_label(self) -> str:
        parts = [self.serial]
        if self.model:
            parts.append(self.model)
        if self.width > 0 and self.height > 0:
            parts.append(f"{self.width}×{self.height}")
        return " · ".join(parts)


def _iter_running_emulator_dirs() -> List[Path]:
    """Read-only Win32 process snapshot to locate directories of running emulators/adb (<5 ms)."""
    if sys.platform != "win32":
        return []
    dirs: List[Path] = []
    seen: set[str] = set()
    try:
        kernel32 = ctypes.windll.kernel32
        TH32CS_SNAPPROCESS = 0x00000002
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

        class _PROCESSENTRY32W(ctypes.Structure):
            _fields_ = [
                ("dwSize", wt.DWORD),
                ("cntUsage", wt.DWORD),
                ("th32ProcessID", wt.DWORD),
                ("th32DefaultHeapID", ctypes.c_size_t),
                ("th32ModuleID", wt.DWORD),
                ("cntThreads", wt.DWORD),
                ("th32ParentProcessID", wt.DWORD),
                ("pcPriClassBase", wt.LONG),
                ("dwFlags", wt.DWORD),
                ("szExeFile", wt.WCHAR * 260),
            ]

        snap = kernel32.CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0)
        if snap == wt.HANDLE(-1).value or not snap:
            return []
        try:
            pe = _PROCESSENTRY32W()
            pe.dwSize = ctypes.sizeof(_PROCESSENTRY32W)
            ok = kernel32.Process32FirstW(snap, ctypes.byref(pe))
            while ok:
                exe_low = pe.szExeFile.lower()
                if any(k in exe_low for k in _EMULATOR_PROC_KEYWORDS):
                    hproc = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pe.th32ProcessID)
                    if hproc:
                        try:
                            buf = ctypes.create_unicode_buffer(1024)
                            sz = wt.DWORD(1024)
                            if kernel32.QueryFullProcessImageNameW(hproc, 0, buf, ctypes.byref(sz)):
                                full_p = Path(buf.value)
                                # Skip generic Windows\System32\adb.exe so emulator-bundled adb wins
                                low_str = str(full_p).lower()
                                if "\\windows\\system32\\" not in low_str:
                                    parent = full_p.parent
                                    key = str(parent).lower()
                                    if key not in seen:
                                        seen.add(key)
                                        dirs.append(parent)
                        finally:
                            kernel32.CloseHandle(hproc)
                ok = kernel32.Process32NextW(snap, ctypes.byref(pe))
        finally:
            kernel32.CloseHandle(snap)
    except Exception:
        pass
    return dirs


def discover_adb_executable(preferred: str = "") -> Optional[str]:
    """Locate the best matching `adb.exe`, prioritizing running emulator installations over system32."""
    if preferred:
        p = Path(preferred)
        if p.is_file():
            return str(p)

    # 1. Running emulator / adb process directories (highest priority: avoids adb server mismatch)
    for d in _iter_running_emulator_dirs():
        for name in ("adb.exe", "HD-Adb.exe", "nox_adb.exe", "adb_server.exe"):
            cand = d / name
            if cand.is_file():
                return str(cand)
            cand_shell = d / "shell" / name
            if cand_shell.is_file():
                return str(cand_shell)

    # 2. Common Windows emulator installation directories (newest version first, e.g. LDPlayer14 > LDPlayer9)
    for pattern in _EMULATOR_ADB_GLOBS:
        matches = sorted(glob.glob(pattern), reverse=True)
        for m in matches:
            if Path(m).is_file():
                return str(Path(m))

    # 3. Fallback to PATH (`adb`)
    found = shutil.which("adb")
    if found and Path(found).is_file():
        return found
    return None


def escape_adb_input_text(text: str) -> str:
    """Escape arbitrary ASCII account/password text for `adb shell input text <arg>`.

    Android's `input text` interprets `%s` as space; wrapping in single quotes for Android `sh`
    (escaping embedded `'` as `'\\''`) prevents `!`, `$`, `&`, `*`, `(`, `)`, `;` corruption.
    """
    if not text:
        return "''"
    safe = text.replace(" ", "%s").replace("'", "'\\''")
    return f"'{safe}'"


def parse_adb_devices_output(text: str) -> List[AdbDevice]:
    """Parse stdout of `adb devices -l` into structured AdbDevice entries."""
    out: List[AdbDevice] = []
    for raw_line in (text or "").splitlines():
        line = raw_line.strip()
        if not line or line.lower().startswith("list of devices") or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 2:
            continue
        serial, state = parts[0], parts[1]
        model = ""
        for tok in parts[2:]:
            if tok.startswith("model:"):
                model = tok.split(":", 1)[1].replace("_", " ")
                break
        out.append(AdbDevice(serial=serial, state=state, model=model))
    return out


def _canonical_emulator_key(serial: str) -> str:
    """Map equivalent Android emulator ADB aliases of the SAME VM instance to one canonical key.

    LDPlayer / Android Emulator instance `N` exposes BOTH:
      - Console auto-discovery serial `emulator-(5554 + 2*N)` (e.g. `emulator-5554`)
      - TCP loopback daemon address   `127.0.0.1:(5555 + 2*N)` (e.g. `127.0.0.1:5555`)
    Both point to the exact same VM and map here to `emu:(5554 + 2*N)`.
    """
    s = (serial or "").strip()
    m_emu = re.fullmatch(r"emulator-(\d+)", s)
    if m_emu:
        port = int(m_emu.group(1))
        if port >= 5554 and port % 2 == 0:
            return f"emu:{port}"
    m_tcp = re.fullmatch(r"(?:127\.0\.0\.1|localhost):(\d+)", s, flags=re.IGNORECASE)
    if m_tcp:
        port = int(m_tcp.group(1))
        if 5555 <= port <= 5681 and port % 2 == 1:
            return f"emu:{port - 1}"
        return f"tcp:{port}"
    return s


def deduplicate_adb_devices(devices: List[AdbDevice]) -> List[AdbDevice]:
    """Collapse duplicate ADB transport aliases pointing to the same local emulator instance.

    When both `127.0.0.1:5555` and `emulator-5554` appear for the same VM, prefers the native
    `emulator-5554` serial while retaining any populated `model` / `width` / `height` fields.
    """
    by_key: dict[str, AdbDevice] = {}
    order: List[str] = []
    for dev in devices:
        key = _canonical_emulator_key(dev.serial)
        existing = by_key.get(key)
        if existing is None:
            by_key[key] = dev
            order.append(key)
            continue
        prefer_new = dev.serial.startswith("emulator-") and not existing.serial.startswith("emulator-")
        if prefer_new:
            if not dev.model and existing.model:
                dev.model = existing.model
            if (dev.width <= 0 or dev.height <= 0) and existing.width > 0 and existing.height > 0:
                dev.width, dev.height = existing.width, existing.height
            by_key[key] = dev
        else:
            if not existing.model and dev.model:
                existing.model = dev.model
            if (existing.width <= 0 or existing.height <= 0) and dev.width > 0 and dev.height > 0:
                existing.width, existing.height = dev.width, dev.height
    return [by_key[k] for k in order]


def decode_raw_screencap(raw: bytes) -> Optional[np.ndarray]:
    """Decode Android raw `screencap` RGBA framebuffer bytes into an RGB888 uint8 (H, W, 3) array.

    Supports both Android <=7 (12-byte header: w, h, format) and Android 8+ (16-byte header:
    w, h, format, colorSpace) without PNG compression overhead.
    """
    if not raw or len(raw) < 20:
        return None
    w, h, fmt = struct.unpack_from("<III", raw, 0)
    if w < 120 or h < 120 or w > 8192 or h > 8192:
        return None
    # Android PixelFormat: 1 = RGBA_8888, 2 = RGBX_8888, 5 = BGRA_8888
    if fmt not in (1, 2, 5):
        return None
    payload_bytes = w * h * 4
    header_len = len(raw) - payload_bytes
    if header_len not in (12, 16, 20):
        return None
    buf = np.frombuffer(raw, dtype=np.uint8, count=payload_bytes, offset=header_len).reshape((h, w, 4))
    # Zero-copy strided RGB views backed by immutable `raw` bytes (~0.01 ms vs ~9.7 ms full 1080p copy).
    # Downstream Qt/QImage encoders already normalize via `np.ascontiguousarray(...)` on demand.
    if fmt == 5:
        return buf[:, :, 2::-1]
    return buf[:, :, :3]


def decode_png_screencap(png_bytes: bytes) -> Optional[np.ndarray]:
    """Fallback decoder for `adb exec-out screencap -p` PNG bytes via PySide6 QImage."""
    if not png_bytes or len(png_bytes) < 64:
        return None
    # Guard against Windows CRLF corruption if a buggy adb translated \n -> \r\n
    if png_bytes[:8] != b"\x89PNG\r\n\x1a\n" and b"\r\r\n" in png_bytes[:32]:
        png_bytes = png_bytes.replace(b"\r\n", b"\n")
    qi = QImage.fromData(png_bytes, "PNG")
    if qi.isNull():
        return None
    qi = qi.convertToFormat(QImage.Format.Format_RGB888)
    w, h, bpl = qi.width(), qi.height(), qi.bytesPerLine()
    if w < 120 or h < 120:
        return None
    return np.frombuffer(qi.constBits(), dtype=np.uint8).reshape(h, bpl)[:, : w * 3].reshape(h, w, 3).copy()


class AdbDriver:
    """Thread-safe pure-touch ADB background controller for a single Android emulator/device.

    Talks directly to the local ADB server smart-socket (`127.0.0.1:5037`) to eliminate the
    ~50 ms Windows `adb.exe` child-process spawn overhead on every screencap/tap/swipe,
    with automatic transparent fallback to `subprocess.run([adb.exe, ...])` whenever the
    daemon has not started yet or an older emulator rejects a direct protocol command.
    """

    def __init__(
        self,
        adb_path: str = "",
        serial: str = "",
        *,
        use_direct_socket: bool = True,
        adb_host: str = "127.0.0.1",
        adb_port: int = 5037,
    ) -> None:
        self.adb_path: str = discover_adb_executable(adb_path) or adb_path
        self.serial: str = serial.strip()
        self.screen_width: int = 0
        self.screen_height: int = 0
        self.last_error: str = ""
        self._use_direct_socket: bool = bool(use_direct_socket)
        self._adb_host: str = adb_host
        self._adb_port: int = int(adb_port)
        self._shell_v2_supported: bool = True

    def ensure_adb_path(self) -> Optional[str]:
        if self.adb_path and Path(self.adb_path).is_file():
            return self.adb_path
        found = discover_adb_executable()
        if found:
            self.adb_path = found
        return self.adb_path or None

    @staticmethod
    def _sock_recv_exact(sock: socket.socket, n: int) -> bytes:
        if n <= 0:
            return b""
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            chunk = sock.recv_into(mv[got:], n - got)
            if chunk <= 0:
                raise EOFError(f"ADB socket closed after {got}/{n} bytes")
            got += chunk
        return bytes(buf)

    @staticmethod
    def _sock_recv_all(sock: socket.socket, chunk_size: int = 262144) -> bytes:
        chunks: List[bytes] = []
        while True:
            data = sock.recv(chunk_size)
            if not data:
                break
            chunks.append(data)
        return b"".join(chunks)

    @classmethod
    def _adb_send_req(cls, sock: socket.socket, req: str) -> Tuple[bool, str]:
        payload = req.encode("utf-8")
        sock.sendall(f"{len(payload):04x}".encode("ascii") + payload)
        status = cls._sock_recv_exact(sock, 4)
        if status == b"OKAY":
            return (True, "")
        if status == b"FAIL":
            n_hex = cls._sock_recv_exact(sock, 4).decode("ascii", errors="replace")
            n = int(n_hex, 16)
            msg = cls._sock_recv_exact(sock, n).decode("utf-8", errors="replace")
            return (False, msg)
        raise OSError(f"Unexpected ADB status: {status!r}")

    @classmethod
    def _adb_read_len_str(cls, sock: socket.socket) -> str:
        n_hex = cls._sock_recv_exact(sock, 4).decode("ascii", errors="replace")
        n = int(n_hex, 16)
        return cls._sock_recv_exact(sock, n).decode("utf-8", errors="replace")

    def _open_adb_socket(self, timeout: float) -> socket.socket:
        conn_t = min(0.35, max(0.08, float(timeout)))
        sock = socket.create_connection((self._adb_host, self._adb_port), timeout=conn_t)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        sock.settimeout(max(0.25, float(timeout)))
        return sock

    def _run_via_socket(
        self,
        args: List[str],
        *,
        timeout: float,
        text: bool,
    ) -> Optional[Tuple[int, Any, str]]:
        """Fast direct-socket execution against local ADB server (returns None to fall back to adb.exe)."""
        if not self._use_direct_socket or not args:
            return None

        # 1. `adb devices -l`
        if args == ["devices", "-l"]:
            try:
                with self._open_adb_socket(timeout) as sock:
                    ok, err = self._adb_send_req(sock, "host:devices-l")
                    if not ok:
                        return None
                    body = self._adb_read_len_str(sock)
                    out_s = "List of devices attached\n" + body
                    return (0, out_s if text else out_s.encode("utf-8"), "")
            except (OSError, EOFError, ValueError):
                return None

        # 2. `adb connect <addr>`
        if len(args) == 2 and args[0] == "connect":
            try:
                with self._open_adb_socket(timeout) as sock:
                    ok, err = self._adb_send_req(sock, f"host:connect:{args[1]}")
                    if not ok:
                        return None
                    reply = self._adb_read_len_str(sock)
                    return (0, reply if text else reply.encode("utf-8"), "")
            except (OSError, EOFError, ValueError):
                return None

        # Device-targeted commands: `["-s", serial, "exec-out" | "shell", ...]`
        if len(args) >= 4 and args[0] == "-s":
            serial = args[1]
            sub = args[2]
            cmd_str = " ".join(args[3:])

            # 3. `adb -s <serial> exec-out <cmd...>` (raw binary framebuffer streaming, zero CRLF mangling!)
            if sub == "exec-out":
                try:
                    with self._open_adb_socket(timeout) as sock:
                        ok_t, _ = self._adb_send_req(sock, f"host:transport:{serial}")
                        if not ok_t:
                            return None
                        ok_e, _ = self._adb_send_req(sock, f"exec:{cmd_str}")
                        if not ok_e:
                            return None
                        raw = self._sock_recv_all(sock, chunk_size=262144)
                        if text:
                            return (0, raw.decode("utf-8", errors="replace"), "")
                        return (0, raw, "")
                except socket.timeout:
                    self.last_error = f"ADB 命令超时 ({timeout:.1f}s)"
                    return (-2, "" if text else b"", self.last_error)
                except (OSError, EOFError, ValueError):
                    return None

            # 4. `adb -s <serial> shell <cmd...>`
            if sub == "shell":
                if self._shell_v2_supported:
                    try:
                        with self._open_adb_socket(timeout) as sock:
                            ok_t, _ = self._adb_send_req(sock, f"host:transport:{serial}")
                            if not ok_t:
                                return None
                            ok_s, _ = self._adb_send_req(sock, f"shell,v2,raw:{cmd_str}")
                            if ok_s:
                                out_chunks: List[bytes] = []
                                err_chunks: List[bytes] = []
                                exit_code = 0
                                while True:
                                    try:
                                        hdr = self._sock_recv_exact(sock, 5)
                                    except EOFError:
                                        break
                                    pkt_id = hdr[0]
                                    pkt_len = struct.unpack_from("<I", hdr, 1)[0]
                                    payload = self._sock_recv_exact(sock, pkt_len) if pkt_len > 0 else b""
                                    if pkt_id == 1:
                                        out_chunks.append(payload)
                                    elif pkt_id == 2:
                                        err_chunks.append(payload)
                                    elif pkt_id == 3:
                                        if payload:
                                            exit_code = int(payload[0])
                                        break
                                raw_out = b"".join(out_chunks)
                                err_str = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
                                if exit_code != 0 and err_str:
                                    self.last_error = err_str
                                if text:
                                    return (exit_code, raw_out.decode("utf-8", errors="replace"), err_str)
                                return (exit_code, raw_out, err_str)
                            # Older adbd doesn't support shell,v2 -> remember and try legacy v1 shell
                            self._shell_v2_supported = False
                    except socket.timeout:
                        self.last_error = f"ADB 命令超时 ({timeout:.1f}s)"
                        return (-2, "" if text else b"", self.last_error)
                    except (OSError, EOFError, ValueError):
                        return None

                # Legacy universal v1 `shell:` fallback (still avoids spawning adb.exe!)
                if text:
                    marker = "__TNT_RC__"
                    try:
                        with self._open_adb_socket(timeout) as sock:
                            ok_t, _ = self._adb_send_req(sock, f"host:transport:{serial}")
                            if not ok_t:
                                return None
                            ok_s, _ = self._adb_send_req(sock, f"shell:{cmd_str}; echo {marker}$?")
                            if not ok_s:
                                return None
                            raw_txt = self._sock_recv_all(sock, chunk_size=65536).decode("utf-8", errors="replace")
                            idx_m = raw_txt.rfind(marker)
                            if idx_m < 0:
                                return None
                            rc_tail = raw_txt[idx_m + len(marker) :].strip().splitlines()
                            rc_val = int(rc_tail[0].strip()) if rc_tail else 0
                            body_txt = raw_txt[:idx_m].replace("\r\n", "\n")
                            return (rc_val, body_txt, "")
                    except socket.timeout:
                        self.last_error = f"ADB 命令超时 ({timeout:.1f}s)"
                        return (-2, "", self.last_error)
                    except (OSError, EOFError, ValueError):
                        return None

        return None

    def _run(self, args: List[str], *, timeout: float = 5.0, text: bool = True) -> Tuple[int, Any, str]:
        adb = self.ensure_adb_path()
        if not adb:
            self.last_error = "未找到 adb.exe（请确认雷电/MuMu等模拟器已安装）"
            return (-1, "" if text else b"", self.last_error)
        fast = self._run_via_socket(args, timeout=timeout, text=text)
        if fast is not None:
            return fast
        cmd = [adb] + args
        try:
            proc = subprocess.run(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                creationflags=_CREATE_NO_WINDOW,
            )
            err = proc.stderr.decode("utf-8", errors="replace").strip()
            if text:
                out: Any = proc.stdout.decode("utf-8", errors="replace")
            else:
                out = proc.stdout
            if proc.returncode != 0 and err:
                self.last_error = err
            return (proc.returncode, out, err)
        except subprocess.TimeoutExpired:
            self.last_error = f"ADB 命令超时 ({timeout:.1f}s)"
            return (-2, "" if text else b"", self.last_error)
        except Exception as exc:
            self.last_error = f"ADB 执行异常: {exc}"
            return (-3, "" if text else b"", self.last_error)

    def _discover_ldplayer_ports(self) -> List[str]:
        """Query `ldconsole.exe list2` beside adb.exe for running LDPlayer instance ADB ports."""
        adb = self.ensure_adb_path()
        if not adb:
            return []
        ldconsole = Path(adb).parent / "ldconsole.exe"
        if not ldconsole.is_file():
            return []
        ports: List[str] = []
        try:
            proc = subprocess.run(
                [str(ldconsole), "list2"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=2.5,
                creationflags=_CREATE_NO_WINDOW,
            )
            txt = proc.stdout.decode("gbk", errors="replace")
            for line in txt.splitlines():
                cols = [c.strip() for c in line.split(",")]
                if len(cols) >= 7:
                    try:
                        idx = int(cols[0])
                        running_flag = int(cols[4])
                        pid = int(cols[5])
                    except ValueError:
                        continue
                    if running_flag == 1 or pid > 0:
                        ports.append(f"127.0.0.1:{5555 + idx * 2}")
        except Exception:
            pass
        return ports

    @staticmethod
    def _is_tcp_endpoint_open(addr: str, timeout: float = 0.16) -> bool:
        """Fast non-blocking TCP check (<160 ms) so closed emulator ports never stall `adb connect` for 1.2s each."""
        if ":" not in addr:
            return False
        host, port_s = addr.rsplit(":", 1)
        try:
            port = int(port_s)
        except ValueError:
            return False
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            return False

    def list_devices(self, *, auto_connect: bool = True) -> List[AdbDevice]:
        """Return online ADB devices, optionally probing running emulator local ports."""
        rc, out, _ = self._run(["devices", "-l"], timeout=6.0, text=True)
        devs = [d for d in parse_adb_devices_output(out) if d.state == "device"] if rc == 0 else []

        if not devs and auto_connect:
            saved_err = self.last_error if rc != 0 else ""
            ld_ports = self._discover_ldplayer_ports()
            probe_ports: List[str] = []
            for p in ld_ports + list(_COMMON_EMULATOR_ADB_PORTS):
                if p not in probe_ports and (p in ld_ports or self._is_tcp_endpoint_open(p)):
                    probe_ports.append(p)
            connected_any = False
            for addr in probe_ports:
                c_rc, c_out, _ = self._run(["connect", addr], timeout=1.8, text=True)
                if c_rc == 0 and ("connected" in c_out.lower() or "already" in c_out.lower()):
                    connected_any = True
                    break
            if connected_any:
                rc, out, _ = self._run(["devices", "-l"], timeout=5.0, text=True)
                devs = [d for d in parse_adb_devices_output(out) if d.state == "device"] if rc == 0 else []
            if not devs:
                self.last_error = saved_err or "未检测到运行中的模拟器"

        return deduplicate_adb_devices(devs)

    def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
        """Bind `self.serial` to `preferred_serial` (if online) or the first online emulator."""
        devs = self.list_devices(auto_connect=True)
        if not devs:
            self.last_error = "未检测到在线模拟器（请先启动模拟器并在设置中开启 ADB 调试）"
            return None
        chosen = devs[0]
        if preferred_serial:
            pref_key = _canonical_emulator_key(preferred_serial)
            for d in devs:
                if d.serial == preferred_serial or _canonical_emulator_key(d.serial) == pref_key:
                    chosen = d
                    break
        self.serial = chosen.serial
        # Probe actual landscape framebuffer size via screencap first, fallback to wm size
        frame = self.capture_frame()
        if frame is not None:
            chosen.height, chosen.width = int(frame.shape[0]), int(frame.shape[1])
            self.screen_width, self.screen_height = chosen.width, chosen.height
        else:
            w, h = self.query_wm_size()
            chosen.width, chosen.height = w, h
        return chosen

    def query_wm_size(self) -> Tuple[int, int]:
        if not self.serial:
            return (0, 0)
        rc, out, _ = self._run(["-s", self.serial, "shell", "wm", "size"], timeout=3.0, text=True)
        if rc != 0:
            return (0, 0)
        matches = re.findall(r"(\d+)\s*x\s*(\d+)", out)
        if not matches:
            return (0, 0)
        w, h = int(matches[-1][0]), int(matches[-1][1])
        self.screen_width, self.screen_height = w, h
        return (w, h)

    def capture_frame(self) -> Optional[np.ndarray]:
        """Capture native-resolution RGB888 uint8 (H, W, 3) frame directly from Android framebuffer."""
        if not self.serial:
            self.last_error = "未选择 ADB 设备"
            return None

        # Fast path: raw uncompressed RGBA framebuffer (~70–150 ms)
        rc, raw, _ = self._run(["-s", self.serial, "exec-out", "screencap"], timeout=4.0, text=False)
        if rc == 0 and raw:
            rgb = decode_raw_screencap(raw)
            if rgb is not None:
                self.screen_height, self.screen_width = int(rgb.shape[0]), int(rgb.shape[1])
                return rgb

        # Fallback: PNG screencap
        rc2, png_raw, _ = self._run(["-s", self.serial, "exec-out", "screencap", "-p"], timeout=5.0, text=False)
        if rc2 == 0 and png_raw:
            rgb = decode_png_screencap(png_raw)
            if rgb is not None:
                self.screen_height, self.screen_width = int(rgb.shape[0]), int(rgb.shape[1])
                return rgb

        if not self.last_error:
            self.last_error = "ADB 截屏失败"
        return None

    def norm_to_px(self, rx: float, ry: float) -> Tuple[int, int]:
        """Convert normalized [0..1] viewport coordinates to clamped native Android pixel coords."""
        w = self.screen_width if self.screen_width > 0 else 1600
        h = self.screen_height if self.screen_height > 0 else 900
        px = int(round(max(0.0, min(0.999, rx)) * w))
        py = int(round(max(0.0, min(0.999, ry)) * h))
        return (px, py)

    def tap(self, x: int, y: int) -> bool:
        """Pure touchscreen tap (`input tap x y`) — zero keyboard events."""
        if not self.serial:
            self.last_error = "未选择 ADB 设备"
            return False
        rc, _, _ = self._run(
            ["-s", self.serial, "shell", "input", "tap", str(int(x)), str(int(y))],
            timeout=3.0,
            text=True,
        )
        return rc == 0

    def touch_hold(self, x: int, y: int, duration_ms: int = 65) -> bool:
        """Pure touchscreen press-and-hold (`input swipe x y x y duration_ms`) — zero keyboard events."""
        if not self.serial:
            self.last_error = "未选择 ADB 设备"
            return False
        dur = max(20, min(5600, int(duration_ms)))
        ix, iy = int(x), int(y)
        rc, _, _ = self._run(
            ["-s", self.serial, "shell", "input", "swipe", str(ix), str(iy), str(ix), str(iy), str(dur)],
            timeout=max(3.0, dur / 1000.0 + 2.5),
            text=True,
        )
        return rc == 0

    def tap_norm(self, rx: float, ry: float) -> Tuple[bool, Tuple[int, int]]:
        px, py = self.norm_to_px(rx, ry)
        return (self.tap(px, py), (px, py))

    def touch_hold_norm(self, rx: float, ry: float, duration_ms: int = 65) -> Tuple[bool, Tuple[int, int]]:
        px, py = self.norm_to_px(rx, ry)
        return (self.touch_hold(px, py, duration_ms=duration_ms), (px, py))

    # ---- App Lifecycle, Package Discovery & Login Text Input ----
    def is_boot_completed(self) -> bool:
        """Return True once Android system property `sys.boot_completed` equals `'1'`."""
        if not self.serial:
            return False
        rc, out, _ = self._run(["-s", self.serial, "shell", "getprop", "sys.boot_completed"], timeout=3.0, text=True)
        return rc == 0 and str(out).strip() == "1"

    def list_third_party_packages(self) -> List[str]:
        """List installed third-party Android package names (`pm list packages -3`)."""
        if not self.serial:
            self.last_error = "未选择 ADB 设备"
            return []
        rc, out, _ = self._run(["-s", self.serial, "shell", "pm", "list", "packages", "-3"], timeout=5.0, text=True)
        if rc != 0:
            return []
        pkgs: List[str] = []
        for raw_line in str(out).splitlines():
            line = raw_line.strip()
            if line.startswith("package:"):
                pkg = line.split("package:", 1)[1].strip()
                if pkg:
                    pkgs.append(pkg)
        return pkgs

    def resolve_launcher_component(self, package_name: str) -> str:
        """Resolve `<package>/<activity>` MAIN/LAUNCHER component via Android PackageManager."""
        pkg = package_name.strip()
        if not self.serial or not pkg:
            return ""
        rc, out, _ = self._run(
            ["-s", self.serial, "shell", "cmd", "package", "resolve-activity", "--brief", pkg],
            timeout=4.5,
            text=True,
        )
        if rc != 0:
            return ""
        lines = [ln.strip() for ln in str(out).splitlines() if "/" in ln and not ln.strip().startswith("priority=")]
        return lines[-1] if lines else ""

    def start_package(self, package_name: str, launcher_component: str = "") -> bool:
        """Launch an Android package cleanly via `am start -n <component>` (Android 7–14 compatible)."""
        pkg = package_name.strip()
        if not self.serial or not pkg:
            self.last_error = "未选择 ADB 设备或目标包名为空"
            return False
        comp = launcher_component.strip() or self.resolve_launcher_component(pkg)
        if comp:
            rc, out, _ = self._run(["-s", self.serial, "shell", "am", "start", "-n", comp], timeout=6.0, text=True)
            if rc == 0 and "error:" not in str(out).lower():
                return True
        # Fallback: implicit MAIN/LAUNCHER intent by package
        rc2, out2, _ = self._run(
            [
                "-s",
                self.serial,
                "shell",
                "am",
                "start",
                "-a",
                "android.intent.action.MAIN",
                "-c",
                "android.intent.category.LAUNCHER",
                "-p",
                pkg,
            ],
            timeout=6.0,
            text=True,
        )
        return rc2 == 0 and "error:" not in str(out2).lower()

    def force_stop_package(self, package_name: str) -> bool:
        """Terminate an Android app (`am force-stop <pkg>`) for crash/freeze recovery or clean exit."""
        pkg = package_name.strip()
        if not self.serial or not pkg:
            return False
        rc, _, _ = self._run(["-s", self.serial, "shell", "am", "force-stop", pkg], timeout=4.5, text=True)
        return rc == 0

    def get_top_package(self) -> str:
        """Return currently resumed foreground Android package name (or `''` if unknown)."""
        if not self.serial:
            return ""
        rc, out, _ = self._run(
            ["-s", self.serial, "shell", "dumpsys", "activity", "activities"],
            timeout=4.5,
            text=True,
        )
        if rc != 0:
            return ""
        for line in str(out).splitlines():
            if any(k in line for k in ("topResumedActivity", "mResumedActivity", "ResumedActivity")):
                m = re.search(r"([a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)+)/", line)
                if m:
                    return m.group(1)
        return ""

    def keyevents(self, keycodes: List[int]) -> bool:
        """Send one or more Android keycodes in a single `input keyevent` invocation (used only for login text clearing)."""
        if not self.serial or not keycodes:
            return False
        args = ["-s", self.serial, "shell", "input", "keyevent"] + [str(int(k)) for k in keycodes]
        rc, _, _ = self._run(args, timeout=max(3.5, 0.08 * len(keycodes) + 2.5), text=True)
        return rc == 0

    def input_text(self, text: str) -> bool:
        """Type shell-escaped ASCII credentials via `adb shell input text`."""
        if not self.serial:
            self.last_error = "未选择 ADB 设备"
            return False
        if not text:
            return True
        escaped = escape_adb_input_text(text)
        rc, _, _ = self._run(
            ["-s", self.serial, "shell", f"input text {escaped}"],
            timeout=4.5,
            text=True,
        )
        return rc == 0

    def clear_and_input_text_norm(
        self,
        rx: float,
        ry: float,
        text: str,
        *,
        clear_count: int = 20,
        focus_delay_s: float = 0.40,
    ) -> bool:
        """Tap normalized input box, delete pre-filled characters (`MOVE_END` + `DEL*N`), and enter `text`."""
        ok_tap, _ = self.tap_norm(rx, ry)
        if not ok_tap:
            return False
        if focus_delay_s > 0:
            time.sleep(focus_delay_s)
        if clear_count > 0:
            # KEYCODE_MOVE_END (123) + N * KEYCODE_DEL (67)
            self.keyevents([123] + [67] * int(clear_count))
            time.sleep(0.18)
        return self.input_text(text)


class AdbFrameGrabber:
    """Strictly read-only background Android framebuffer grabber for live ballistic assistance.

    Runs `AdbDriver.capture_frame()` on a lightweight daemon thread so the Qt UI thread
    reads the newest crisp 1:1 RGB888 frame in O(1) without ever blocking or sending any
    touch/key input to the emulator. Eliminates DPI blur, emulator keycap overlays, and
    desktop window occlusion.
    """

    def __init__(
        self,
        adb_path: str = "",
        serial: str = "",
        *,
        poll_interval_s: float = 0.10,
        driver: Optional[AdbDriver] = None,
    ) -> None:
        self._preferred_adb_path = adb_path.strip()
        self._preferred_serial = serial.strip()
        self._poll_interval_s = max(0.05, float(poll_interval_s))
        self.driver = driver or AdbDriver(adb_path=self._preferred_adb_path, serial=self._preferred_serial)

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._wake_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._frame: Optional[np.ndarray] = None
        self._frame_seq: int = 0
        self._frame_ts: float = 0.0
        self._device_label: str = ""
        self._status: str = "未启动"
        self._connected: bool = False

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def poll_interval_s(self) -> float:
        with self._lock:
            return self._poll_interval_s

    def set_poll_interval(self, interval_s: float) -> None:
        """Dynamically align ADB capture cadence with the live consumer without wasting emulator CPU.

        When the requested interval shrinks (e.g., idle lobby -> active battle), immediately wakes the
        sleeping grabber thread so the first fresh frame arrives with zero transition delay.
        """
        clamped = max(0.05, min(2.0, float(interval_s)))
        wake = False
        with self._lock:
            if abs(clamped - self._poll_interval_s) < 1e-3:
                return
            wake = clamped < self._poll_interval_s
            self._poll_interval_s = clamped
        if wake:
            self._wake_event.set()

    def start(self) -> None:
        if self.is_running:
            return
        self._stop_event.clear()
        self._wake_event.clear()
        with self._lock:
            self._frame = None
            self._frame_seq = 0
            self._frame_ts = 0.0
            self._connected = False
            self._status = "正在连接 ADB 模拟器..."
        self._thread = threading.Thread(target=self._loop, name="tnt-adb-live-grabber", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 2.5) -> None:
        self._stop_event.set()
        self._wake_event.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=timeout)
        self._thread = None
        with self._lock:
            self._connected = False
            self._status = "已停止"

    def latest_frame(self) -> Tuple[Optional[np.ndarray], int, str, str]:
        """Return `(frame_u8, frame_seq, device_label, status_text)` in O(1) without blocking."""
        with self._lock:
            return (self._frame, self._frame_seq, self._device_label, self._status)

    def _loop(self) -> None:
        fail_streak = 0
        while not self._stop_event.is_set():
            if not self._connected:
                dev = self.driver.connect_first_available(self._preferred_serial)
                if dev is None:
                    err = self.driver.last_error or "未发现在线模拟器（请开启 ADB 调试）"
                    with self._lock:
                        self._connected = False
                        self._device_label = ""
                        self._status = err
                    self._stop_event.wait(1.6)
                    continue
                with self._lock:
                    self._connected = True
                    self._device_label = dev.display_label
                    self._status = f"已连接 {dev.display_label}"
                fail_streak = 0

            t0 = time.monotonic()
            frame = self.driver.capture_frame()
            if frame is not None:
                fail_streak = 0
                h, w = int(frame.shape[0]), int(frame.shape[1])
                with self._lock:
                    self._frame = frame
                    self._frame_seq += 1
                    self._frame_ts = time.monotonic()
                    if not self._device_label:
                        self._device_label = f"{self.driver.serial} · {w}×{h}"
                    self._status = f"ADB原生 {w}×{h}"
            else:
                fail_streak += 1
                err = self.driver.last_error or "ADB 截屏失败"
                with self._lock:
                    self._status = f"ADB 重试中 ({fail_streak}/5): {err}"
                if fail_streak >= 5:
                    with self._lock:
                        self._connected = False
                    self._stop_event.wait(1.2)
                    continue

            elapsed = time.monotonic() - t0
            with self._lock:
                target_iv = self._poll_interval_s
            rem = max(0.015, target_iv - elapsed)
            self._wake_event.wait(rem)
            self._wake_event.clear()
