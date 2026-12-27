# -*- coding: utf-8 -*-
"""Multi-instance Android emulator lifecycle manager (cold boot, readiness handshake, shutdown, reboot).

Supports LDPlayer 9 / LDPlayer 14 (`ldconsole.exe` / `dnconsole.exe`) out of the box and
exposes clean instance descriptors (`index`, `name`, `is_running`, `is_booting`, `preferred_serial`,
`tcp_serial`) for both single-instance one-click runs and multi-instance concurrent / sequential queues.
"""

from __future__ import annotations

import glob
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

from .adb_driver import AdbDriver, _iter_running_emulator_dirs, discover_adb_executable

_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0

_LDCONSOLE_GLOBS = (
    r"C:\leidian\LDPlayer*\ldconsole.exe",
    r"D:\leidian\LDPlayer*\ldconsole.exe",
    r"E:\leidian\LDPlayer*\ldconsole.exe",
    r"F:\leidian\LDPlayer*\ldconsole.exe",
    r"G:\leidian\LDPlayer*\ldconsole.exe",
    r"C:\LDPlayer\LDPlayer*\ldconsole.exe",
    r"D:\LDPlayer\LDPlayer*\ldconsole.exe",
    r"E:\LDPlayer\LDPlayer*\ldconsole.exe",
)


@dataclass
class EmulatorInstance:
    """One discovered emulator VM instance (e.g. LDPlayer index 0, 1, 2...)."""

    index: int
    name: str
    android_state: int = 0  # 0 = stopped, 2 = booting, 1 = android started
    top_hwnd: int = 0
    bind_hwnd: int = 0
    player_pid: int = -1
    vbox_pid: int = -1
    width: int = 0
    height: int = 0
    dpi: int = 0
    backend: str = "ldplayer"

    @property
    def instance_key(self) -> str:
        return f"{self.backend}:{self.index}"

    @property
    def is_running(self) -> bool:
        return self.android_state == 1

    @property
    def is_booting(self) -> bool:
        return self.android_state == 2 or (self.android_state == 0 and self.player_pid > 0)

    @property
    def preferred_serial(self) -> str:
        return f"emulator-{5554 + self.index * 2}"

    @property
    def tcp_serial(self) -> str:
        return f"127.0.0.1:{5555 + self.index * 2}"

    @property
    def display_label(self) -> str:
        st = "运行中" if self.is_running else ("启动中" if self.is_booting else "未启动")
        res = f" · {self.width}×{self.height}" if (self.width > 0 and self.height > 0) else ""
        return f"[{self.index}] {self.name} ({st}{res})"


def discover_ldconsole_executable(preferred_adb_or_dir: str = "") -> Optional[str]:
    """Locate `ldconsole.exe` or `dnconsole.exe` matching the user's LDPlayer installation."""
    if preferred_adb_or_dir:
        p = Path(preferred_adb_or_dir)
        base = p if p.is_dir() else p.parent
        for exe_name in ("ldconsole.exe", "dnconsole.exe"):
            cand = base / exe_name
            if cand.is_file():
                return str(cand)

    for d in _iter_running_emulator_dirs():
        for exe_name in ("ldconsole.exe", "dnconsole.exe"):
            cand = d / exe_name
            if cand.is_file():
                return str(cand)

    for pattern in _LDCONSOLE_GLOBS:
        matches = sorted(glob.glob(pattern), reverse=True)
        for m in matches:
            if Path(m).is_file():
                return str(Path(m))

    adb = discover_adb_executable()
    if adb:
        base = Path(adb).parent
        for exe_name in ("ldconsole.exe", "dnconsole.exe"):
            cand = base / exe_name
            if cand.is_file():
                return str(cand)
    return None


def parse_ldconsole_list2(output: str) -> List[EmulatorInstance]:
    """Parse `ldconsole.exe list2` CSV output into structured `EmulatorInstance` objects.

    Format: `index,title,top_hwnd,bind_hwnd,android_started(0/2/1),player_pid,vbox_pid,width,height,dpi`
    """
    instances: List[EmulatorInstance] = []
    for raw_line in (output or "").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < 7:
            continue
        try:
            idx = int(cols[0])
            name = cols[1] or f"雷电模拟器-{idx}"
            top_hwnd = int(cols[2])
            bind_hwnd = int(cols[3])
            android_state = int(cols[4])
            player_pid = int(cols[5])
            vbox_pid = int(cols[6])
            width = int(cols[7]) if len(cols) > 7 else 0
            height = int(cols[8]) if len(cols) > 8 else 0
            dpi = int(cols[9]) if len(cols) > 9 else 0
        except ValueError:
            continue
        instances.append(
            EmulatorInstance(
                index=idx,
                name=name,
                android_state=android_state,
                top_hwnd=top_hwnd,
                bind_hwnd=bind_hwnd,
                player_pid=player_pid,
                vbox_pid=vbox_pid,
                width=width,
                height=height,
                dpi=dpi,
                backend="ldplayer",
            )
        )
    return instances


class EmulatorManager:
    """Controller for discovering, cold-booting, binding ADB, and shutting down emulator instances."""

    def __init__(self, adb_path: str = "", console_path: str = "") -> None:
        self.console_path: str = console_path or (discover_ldconsole_executable(adb_path) or "")
        if adb_path and Path(adb_path).is_file():
            self.adb_path = adb_path
        elif self.console_path:
            sibling_adb = Path(self.console_path).parent / "adb.exe"
            self.adb_path = str(sibling_adb) if sibling_adb.is_file() else (discover_adb_executable() or "")
        else:
            self.adb_path = discover_adb_executable() or ""
        self.last_error: str = ""

    def ensure_console_path(self) -> Optional[str]:
        if self.console_path and Path(self.console_path).is_file():
            return self.console_path
        found = discover_ldconsole_executable(self.adb_path)
        if found:
            self.console_path = found
            if not self.adb_path or not Path(self.adb_path).is_file():
                sib = Path(found).parent / "adb.exe"
                if sib.is_file():
                    self.adb_path = str(sib)
        return self.console_path or None

    def _run_console(self, args: List[str], *, timeout: float = 6.0) -> tuple[int, str]:
        exe = self.ensure_console_path()
        if not exe:
            self.last_error = "未找到雷电 ldconsole.exe（请确认已安装雷电模拟器或手动指定 ADB 目录）"
            return (-1, "")
        try:
            proc = subprocess.run(
                [exe] + args,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
                creationflags=_CREATE_NO_WINDOW,
            )
            raw = proc.stdout
            try:
                txt = raw.decode("gbk")
            except UnicodeDecodeError:
                txt = raw.decode("utf-8", errors="replace")
            if proc.returncode != 0:
                err = proc.stderr.decode("gbk", errors="replace").strip()
                if err:
                    self.last_error = err
            return (proc.returncode, txt)
        except subprocess.TimeoutExpired:
            self.last_error = f"模拟器控制命令超时 ({timeout:.1f}s)"
            return (-2, "")
        except Exception as exc:
            self.last_error = f"模拟器控制异常: {exc}"
            return (-3, "")

    def list_instances(self) -> List[EmulatorInstance]:
        rc, txt = self._run_console(["list2"], timeout=4.0)
        if rc != 0:
            return []
        return parse_ldconsole_list2(txt)

    def get_instance(self, index: int) -> Optional[EmulatorInstance]:
        for inst in self.list_instances():
            if inst.index == int(index):
                return inst
        return None

    def launch_instance(self, index: int) -> bool:
        rc, _ = self._run_console(["launch", "--index", str(int(index))], timeout=6.0)
        return rc == 0

    def quit_instance(self, index: int) -> bool:
        rc, _ = self._run_console(["quit", "--index", str(int(index))], timeout=6.0)
        return rc == 0

    def reboot_instance(self, index: int) -> bool:
        rc, _ = self._run_console(["reboot", "--index", str(int(index))], timeout=6.0)
        return rc == 0

    def bind_driver_for_instance(self, inst: EmulatorInstance) -> Optional[AdbDriver]:
        """Connect an `AdbDriver` strictly to the specified `EmulatorInstance`."""
        drv = AdbDriver(adb_path=self.adb_path)
        devs = drv.list_devices(auto_connect=True)
        candidates = (inst.preferred_serial, inst.tcp_serial)
        for d in devs:
            if d.serial in candidates:
                drv.serial = d.serial
                return drv
        # Explicitly try `adb connect 127.0.0.1:<port>` for this instance
        c_rc, c_out, _ = drv._run(["connect", inst.tcp_serial], timeout=2.0, text=True)
        if c_rc == 0 and ("connected" in c_out.lower() or "already" in c_out.lower()):
            devs2 = drv.list_devices(auto_connect=False)
            for d in devs2:
                if d.serial in candidates:
                    drv.serial = d.serial
                    return drv
        # Single-instance fallback when only 1 device is online and index == 0
        if inst.index == 0 and len(devs) == 1:
            drv.serial = devs[0].serial
            return drv
        self.last_error = f"未能绑定实例 [{inst.index}] {inst.name} 的 ADB 端口 ({inst.preferred_serial})"
        return None

    def ensure_instance_ready(
        self,
        index: int = 0,
        *,
        timeout_s: float = 95.0,
        stop_event: Optional[threading.Event] = None,
        on_progress: Optional[Callable[[str], None]] = None,
    ) -> Optional[AdbDriver]:
        """Cold-boot emulator instance `index` if not running and wait until Android & ADB framebuffer are ready."""
        inst = self.get_instance(index)
        if inst is None:
            # Fallback if non-LDPlayer emulator is already running on ADB
            drv = AdbDriver(adb_path=self.adb_path)
            dev = drv.connect_first_available()
            if dev is not None:
                return drv
            self.last_error = f"未找到索引为 {index} 的雷电模拟器实例"
            return None

        if not inst.is_running and not inst.is_booting:
            if on_progress:
                on_progress(f"正在冷启动模拟器 [{inst.index}] {inst.name}...")
            if not self.launch_instance(index):
                return None

        deadline = time.monotonic() + max(15.0, float(timeout_s))
        while time.monotonic() < deadline:
            if stop_event is not None and stop_event.is_set():
                self.last_error = "用户已取消启动等待"
                return None

            cur = self.get_instance(index)
            if cur is not None and cur.is_running:
                drv = self.bind_driver_for_instance(cur)
                if drv is not None and drv.is_boot_completed():
                    frame = drv.capture_frame()
                    if frame is not None:
                        if on_progress:
                            on_progress(
                                f"模拟器 [{cur.index}] {cur.name} 已就绪 ({drv.serial} · {drv.screen_width}×{drv.screen_height})"
                            )
                        return drv

            if on_progress:
                elapsed = int(max(0.0, float(timeout_s) - (deadline - time.monotonic())))
                on_progress(f"等待模拟器 [{inst.index}] {inst.name} 系统与 ADB 就绪 ({elapsed}s)...")
            if stop_event is not None:
                if stop_event.wait(1.8):
                    self.last_error = "用户已取消启动等待"
                    return None
            else:
                time.sleep(1.8)

        self.last_error = f"等待模拟器 [{inst.index}] {inst.name} 开机超时 ({timeout_s:.0f}s)"
        return None
