# -*- coding: utf-8 -*-
"""Comprehensive regression & performance tests for v2.14.0 responsiveness optimizations:
- Fast safeguarded physics solver (headwind non-monotonic peaks, downhill negative angles, LRU cache isolation)
- Optimized vision kernels (`_connected_components`, flat-bytearray flood-fill, `MinimapTerrainCache`, `hint_color`)
- Direct local ADB server TCP smart-socket protocol (`devices -l`, `exec-out`, `shell,v2,raw`, v1 fallback, subprocess fallback)
- MainWindow lazy panel instantiation & off-GUI-thread live vision worker
- SniperAutoFarmer non-battle ROI skip & sniper-mode terrain skip
"""

from __future__ import annotations

import os
import socket
import struct
import threading
import time
from pathlib import Path
from typing import List, Optional, Tuple

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from tnt_calc import physics, vision
from tnt_calc.adb_driver import AdbDevice, AdbDriver, AdbFrameGrabber
from tnt_calc.auto_farm import AutoFarmConfig, SniperAutoFarmer
from tnt_calc.physics import PhysicsParams, landing_x, recommend_shots, solve_force_for_angle
from tnt_calc.profiles import AppConfig
from tnt_calc.ui.main_window import MainWindow
from tnt_calc.ui.styles import APP_STYLESHEET
from tnt_calc.vision import (
    DotCandidate,
    MinimapTerrainCache,
    _connected_components,
    analyze_rois,
    build_terrain_mask,
    detect_viewport_box,
    recommend_tiered_shots,
)


def _get_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
        app.setStyleSheet(APP_STYLESHEET)
    return app


# =============================================================================
# 1. Physics Solver Accuracy, Edge Cases & Cache Isolation
# =============================================================================


def test_fast_physics_solver_handles_headwind_downhill_and_cache_isolation():
    params = PhysicsParams(wind_accel=0.025)
    # Sweep across tailwind, strong headwind, uphill, and downhill negative-angle shots
    cases = [
        (10.0, 0.0, 0.0, 65.0),
        (14.0, 2.5, -4.0, 55.0),     # uphill + strong headwind
        (8.0, -3.5, +3.5, -15.0),    # downhill negative angle + strong tailwind (non-monotonic!)
        (8.0, -3.5, -3.5, -10.0),    # downhill negative angle + strong headwind
        (18.0, 1.0, -3.0, 42.0),     # long headwind uphill
        (4.0, 2.2, -5.0, 72.0),      # high-angle steep headwind
        (12.0, -2.0, +4.0, 25.0),    # low-angle downhill tailwind
    ]
    for dx, dy, wind_eff, ang in cases:
        sol = solve_force_for_angle(dx, dy, wind_eff, ang, params)
        assert sol is not None, f"Expected valid solution for {(dx, dy, wind_eff, ang)}"
        assert 0.0 < sol.force <= 100.0
        x_off = min(dx * 0.5, params.x_offset) if dx <= params.x_offset else params.x_offset
        hit = landing_x(ang, sol.force, dy, wind_eff, params, branch=sol.branch, x_offset_override=x_off)
        assert hit is not None
        assert abs(hit[0] - dx) < 1e-3, f"Landing mismatch for {(dx, dy, wind_eff, ang)}: {hit[0]} vs {dx}"

    # Verify cache returns fresh mutable ShotSolution instances (mutating one NEVER corrupts next hit!)
    s1 = solve_force_for_angle(12.0, 1.5, -2.5, 60.0, params, label="first")
    assert s1 is not None
    s1.tag = "MUTATED_TAG"
    s1.label = "MUTATED_LABEL"
    s2 = solve_force_for_angle(12.0, 1.5, -2.5, 60.0, params, label="second")
    assert s2 is not None
    assert s2 is not s1
    assert s2.tag == ""
    assert s2.label == "second"
    assert abs(s2.force - s1.force) < 1e-12

    # Verify headwind + elevated recommend_shots runs swiftly even from a cold cache
    physics._solve_force_cached.cache_clear()
    t0 = time.perf_counter()
    recs = recommend_shots(12.0, 2.0, -3.0, 15.0, 85.0, PhysicsParams())
    cold_ms = (time.perf_counter() - t0) * 1000.0
    assert len(recs) >= 4
    assert cold_ms < 80.0, f"Cold headwind recommend_shots unexpectedly slow: {cold_ms:.1f}ms"


# =============================================================================
# 2. Vision Kernels & Cross-Frame MinimapTerrainCache
# =============================================================================


def test_connected_components_and_terrain_flood_fill_exactness():
    mask = np.zeros((40, 60), dtype=bool)
    # 1. Single isolated pixel
    mask[3, 4] = True
    # 2. Diagonal 8-connected chain
    mask[10, 10] = True
    mask[11, 11] = True
    mask[12, 12] = True
    # 3. Rectangular block
    mask[20:26, 30:40] = True

    comps = sorted(_connected_components(mask), key=lambda c: len(c[4]))
    assert len(comps) == 3
    assert comps[0][:4] == (4, 3, 4, 3) and len(comps[0][4]) == 1
    assert comps[1][:4] == (10, 10, 12, 12) and len(comps[1][4]) == 3
    assert comps[2][:4] == (30, 20, 39, 25) and len(comps[2][4]) == 60

    # Synthetic minimap with floating platform (air underneath!) and enclosed hollow pillar
    mm = np.full((198, 320, 3), [0.55, 0.78, 0.94], dtype=np.float32)
    # Dark outer bezel
    mm[3:5, 8:312] = 0.05
    mm[192:194, 8:312] = 0.05
    mm[3:194, 8:10] = 0.05
    mm[3:194, 310:312] = 0.05
    # Enclosed hollow hill/pillar (dark outline around light interior -> flood fill seals interior!)
    mm[110:190, 40:110] = [0.65, 0.55, 0.45]
    mm[110:113, 40:110] = 0.04
    mm[110:190, 40:43] = 0.04
    mm[110:190, 107:110] = 0.04
    # Floating bridge platform with open sky underneath
    mm[80:94, 150:250] = [0.42, 0.30, 0.20]
    mm[80:82, 150:250] = 0.04
    mm[92:94, 150:250] = 0.04

    solid, _ = build_terrain_mask(mm, None, [], [], bounds=(8, 4, 311, 193))
    # Interior of hollow enclosed pillar must be sealed solid
    assert solid[140:170, 60:90].mean() > 0.90
    # Open air directly underneath floating bridge must remain non-solid!
    assert solid[115:145, 175:225].mean() < 0.05


def test_minimap_terrain_cache_hits_steady_frames_and_invalidates_on_crater():
    mm = np.full((198, 320, 3), [0.50, 0.74, 0.92], dtype=np.float32)
    mm[4:6, 8:312] = 0.05
    mm[192:194, 8:312] = 0.05
    mm[4:194, 8:10] = 0.05
    mm[4:194, 310:312] = 0.05
    # Solid rock hill in the center-bottom (doesn't mimic a full-width dark bezel!)
    mm[110:188, 95:225] = [0.38, 0.27, 0.16]
    mm[110:188:3, 95:225:3] = [0.14, 0.09, 0.05]
    mm[110:113, 95:225] = 0.04
    mm[110:188, 95:98] = 0.04
    mm[110:188, 222:225] = 0.04
    wind = np.zeros((96, 160, 3), dtype=np.float32)

    cache = MinimapTerrainCache(max_reuse_frames=4)
    det1 = analyze_rois(mm, wind, terrain_cache=cache)
    assert cache.misses == 1 and cache.hits == 0
    assert det1.terrain_mask is not None

    # Identical frame -> cache hit!
    det2 = analyze_rois(mm, wind, terrain_cache=cache)
    assert cache.hits == 1 and cache.misses == 1
    assert det2.terrain_mask is not None

    # Blast a large crater right through the hill -> cache MUST invalidate immediately!
    mm_crater = mm.copy()
    mm_crater[108:175, 115:205] = [0.50, 0.74, 0.92]
    det3 = analyze_rois(mm_crater, wind, terrain_cache=cache)
    assert cache.misses == 2
    assert det3.terrain_mask is not None
    # Verify recomputed terrain reflects the blasted crater
    assert det3.terrain_mask[125:165, 130:190].mean() < det1.terrain_mask[125:165, 130:190].mean()


# =============================================================================
# 3. Direct Local ADB Server Smart-Socket Protocol (`127.0.0.1:5037`)
# =============================================================================


class _MockAdbServer:
    """Minimal RFC-compliant local ADB smart-socket test server on an ephemeral loopback port."""

    def __init__(self, *, support_shell_v2: bool = True) -> None:
        self.support_shell_v2 = support_shell_v2
        self.requests: List[str] = []
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(8)
        self.port: int = self._sock.getsockname()[1]
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

        # Tiny 160x120 RGBA test frame with 16-byte Android 8+ header
        rgba = np.zeros((120, 160, 4), dtype=np.uint8)
        rgba[:, :, 0] = 42
        rgba[:, :, 1] = 180
        rgba[:, :, 2] = 99
        rgba[:, :, 3] = 255
        self.raw_frame = struct.pack("<IIII", 160, 120, 1, 0) + rgba.tobytes()

    @staticmethod
    def _recv_exact(conn: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = conn.recv(n - len(buf))
            if not chunk:
                raise EOFError
            buf.extend(chunk)
        return bytes(buf)

    @staticmethod
    def _send_len_str(conn: socket.socket, s: str) -> None:
        b = s.encode("utf-8")
        conn.sendall(f"{len(b):04x}".encode("ascii") + b)

    def _handle(self, conn: socket.socket) -> None:
        with conn:
            conn.settimeout(2.0)
            try:
                while True:
                    n = int(self._recv_exact(conn, 4).decode("ascii"), 16)
                    req = self._recv_exact(conn, n).decode("utf-8")
                    self.requests.append(req)
                    if req == "host:devices-l":
                        conn.sendall(b"OKAY")
                        self._send_len_str(conn, "emulator-5554          device model:LDPlayer14\n")
                        return
                    if req.startswith("host:connect:"):
                        conn.sendall(b"OKAY")
                        self._send_len_str(conn, f"connected to {req.split('host:connect:', 1)[1]}")
                        return
                    if req.startswith("host:transport:"):
                        conn.sendall(b"OKAY")
                        continue
                    if req == "exec:screencap":
                        conn.sendall(b"OKAY")
                        conn.sendall(self.raw_frame)
                        return
                    if req.startswith("shell,v2,raw:"):
                        if not self.support_shell_v2:
                            conn.sendall(b"FAIL")
                            self._send_len_str(conn, "unknown host service")
                            return
                        cmd = req.split("shell,v2,raw:", 1)[1]
                        conn.sendall(b"OKAY")
                        out_b = b"1\n" if "sys.boot_completed" in cmd else b""
                        if out_b:
                            conn.sendall(struct.pack("<BI", 1, len(out_b)) + out_b)
                        conn.sendall(struct.pack("<BI", 3, 1) + bytes([0]))
                        return
                    if req.startswith("shell:"):
                        cmd = req.split("shell:", 1)[1]
                        conn.sendall(b"OKAY")
                        if "sys.boot_completed" in cmd:
                            conn.sendall(b"1\r\n__TNT_RC__0\r\n")
                        else:
                            conn.sendall(b"__TNT_RC__0\r\n")
                        return
                    conn.sendall(b"FAIL")
                    self._send_len_str(conn, "unsupported")
                    return
            except Exception:
                return

    def _serve(self) -> None:
        self._sock.settimeout(0.2)
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def test_adb_direct_socket_accelerates_devices_screencap_and_shell_without_subprocess(tmp_path: Path, monkeypatch):
    fake_adb = tmp_path / "adb.exe"
    fake_adb.write_bytes(b"")

    def _forbid_subprocess(*_a, **_kw):
        raise AssertionError("subprocess.run must NOT be called when direct ADB socket succeeds!")

    import tnt_calc.adb_driver as adb_mod

    monkeypatch.setattr(adb_mod.subprocess, "run", _forbid_subprocess)

    # 1. Modern ADB server with shell,v2,raw + exec:screencap
    srv = _MockAdbServer(support_shell_v2=True)
    try:
        drv = AdbDriver(adb_path=str(fake_adb), serial="emulator-5554", use_direct_socket=True, adb_port=srv.port)
        devs = drv.list_devices(auto_connect=False)
        assert len(devs) == 1 and devs[0].serial == "emulator-5554"

        frame = drv.capture_frame()
        assert frame is not None and frame.shape == (120, 160, 3)
        assert tuple(frame[10, 10]) == (42, 180, 99)

        assert drv.is_boot_completed() is True
        assert drv.tap(500, 300) is True
        assert drv.touch_hold(1400, 770, duration_ms=80) is True
        assert any(r.startswith("shell,v2,raw:input tap 500 300") for r in srv.requests)
        assert any(r == "exec:screencap" for r in srv.requests)
    finally:
        srv.close()

    # 2. Legacy ADB server rejecting shell,v2,raw -> seamlessly degrades to v1 `shell:` (still zero subprocess!)
    srv_v1 = _MockAdbServer(support_shell_v2=False)
    try:
        drv_v1 = AdbDriver(adb_path=str(fake_adb), serial="emulator-5554", use_direct_socket=True, adb_port=srv_v1.port)
        assert drv_v1.is_boot_completed() is True
        assert drv_v1._shell_v2_supported is False
        assert drv_v1.tap(100, 200) is True
        assert any(r.startswith("shell:input tap 100 200") for r in srv_v1.requests)
    finally:
        srv_v1.close()


def test_adb_direct_socket_falls_back_cleanly_to_subprocess_when_daemon_offline(tmp_path: Path, monkeypatch):
    fake_adb = tmp_path / "adb.exe"
    fake_adb.write_bytes(b"")

    # Allocate and immediately close an ephemeral port so connect raises ConnectionRefusedError
    tmp_s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    tmp_s.bind(("127.0.0.1", 0))
    dead_port = tmp_s.getsockname()[1]
    tmp_s.close()

    called: List[List[str]] = []

    class _FakeCompleted:
        returncode = 0
        stdout = b"List of devices attached\nemulator-5554\tdevice\n"
        stderr = b""

    import tnt_calc.adb_driver as adb_mod

    def _fake_subproc(cmd, **_kw):
        called.append(list(cmd))
        return _FakeCompleted()

    monkeypatch.setattr(adb_mod.subprocess, "run", _fake_subproc)
    drv = AdbDriver(adb_path=str(fake_adb), use_direct_socket=True, adb_port=dead_port)
    devs = drv.list_devices(auto_connect=False)
    assert len(devs) == 1 and devs[0].serial == "emulator-5554"
    assert len(called) == 1


# =============================================================================
# 4. MainWindow Lazy Panel Init & Off-GUI-Thread Live Worker
# =============================================================================


def test_mainwindow_lazy_panels_and_off_thread_live_worker(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    app = _get_app()
    win = MainWindow()
    win._recorder.base_dir = tmp_path / "battle_logs"

    # Automation panels are NOT constructed at cold startup
    assert win._farm_panel is None
    assert win._battle_panel is None

    # Switching tabs or reading properties lazily builds only the requested panel
    win._switch_mode("farm")
    assert win._farm_panel is not None
    assert win._battle_panel is None
    win._switch_mode("battle")
    assert win._battle_panel is not None
    win._switch_mode("assist")

    # Exercise off-GUI-thread live vision worker in ADB mode
    frame_u8 = np.full((360, 640, 3), 75, dtype=np.uint8)

    class _MockAdb(AdbDriver):
        def connect_first_available(self, preferred_serial: str = "") -> Optional[AdbDevice]:
            self.serial = "emulator-5554"
            return AdbDevice(serial=self.serial, state="device", model="Mock", width=640, height=360)

        def capture_frame(self) -> Optional[np.ndarray]:
            return frame_u8

    grabber = AdbFrameGrabber(driver=_MockAdb(adb_path="mock", serial="emulator-5554"), poll_interval_s=0.05)
    grabber.start()
    try:
        win._config.capture_mode = "adb"
        win._config.auto_mini_hud = False
        win._adb_grabber = grabber
        win._live_active = True
        win._start_live_worker()
        assert win._live_worker_thread is not None and win._live_worker_thread.is_alive()

        deadline = time.monotonic() + 3.0
        committed = False
        while time.monotonic() < deadline:
            win._on_live_timer_tick()
            app.processEvents()
            if win._last_adb_seq >= 1:
                committed = True
                break
            time.sleep(0.03)
        assert committed is True
        assert "ADB原生" in win.lbl_live_status.text()
    finally:
        win._stop_live_capture()
        grabber.stop(timeout=2.0)
        assert win._live_worker_thread is None
        win.close()
        app.processEvents()


# =============================================================================
# 5. SniperAutoFarmer Non-Battle ROI Skip & Sniper Terrain Skip
# =============================================================================


def test_autofarmer_skips_analyze_rois_outside_battle_and_skips_terrain_in_sniper_mode(monkeypatch):
    import tnt_calc.auto_farm as af_mod

    roi_calls: List[bool] = []
    orig_analyze = af_mod.analyze_rois

    def _spy_analyze(*args, **kwargs):
        roi_calls.append(bool(kwargs.get("skip_terrain", False)))
        return orig_analyze(*args, **kwargs)

    monkeypatch.setattr(af_mod, "analyze_rois", _spy_analyze)

    farmer = SniperAutoFarmer(
        config=AutoFarmConfig(combat_mode="sniper_farm", save_debug_screens=False),
        driver=AdbDriver(adb_path="mock", serial="emulator-5554"),
    )
    # Uniform dark non-battle frame -> classify_game_scene returns non-battle -> analyze_rois skipped completely!
    lobby_u8 = np.full((360, 640, 3), 35, dtype=np.uint8)
    sc, det = farmer._analyze_battle_frame(lobby_u8)
    assert sc.scene != "battle"
    assert len(roi_calls) == 0

    # Once inside battle (`_in_match = True`), sniper_farm mode invokes analyze_rois with `skip_terrain=True`!
    farmer._in_match = True
    farmer._analyze_battle_frame(lobby_u8)
    assert len(roi_calls) >= 1
    assert all(flag is True for flag in roi_calls)


# =============================================================================
# 6. Fast Coarse-to-Fine In-World HP Bar Detector (`detect_inworld_hp_bars_both`)
# =============================================================================


def test_fast_inworld_hp_bars_both_accuracy_dark_cave_and_speed():
    from tnt_calc.hud_detectors import detect_inworld_hp_bars_both

    def _draw_hp_bar(frame: np.ndarray, cx_frac: float, cy_frac: float, team: str, hp_frac: float) -> None:
        H, W, _ = frame.shape
        full_w = int(round(W * 0.096))
        border_gap = int(round(H * 0.0145))
        b_band = int(round(H * 0.0033))
        st_off = int(round(H * 0.021))
        st_band = int(round(H * 0.0055))
        div_px = max(2, int(round(W * 0.0018)))
        x0 = int(round(W * cx_frac)) - full_w // 2
        y0 = int(round(H * cy_frac)) - border_gap // 2
        frame[y0 : y0 + b_band, x0 : x0 + full_w] = (15, 15, 15)
        frame[y0 + border_gap : y0 + border_gap + b_band, x0 : x0 + full_w] = (15, 15, 15)
        yi1, yi2 = y0 + b_band, y0 + border_gap
        frame[yi1:yi2, x0 : x0 + full_w] = (28, 28, 28)
        fill_w = int(round(full_w * hp_frac))
        color = (220, 40, 40) if team == "red" else (45, 145, 240)
        frame[yi1:yi2, x0 : x0 + fill_w] = color
        seg_w = max(8, full_w // 12)
        for sx in range(0, full_w, seg_w):
            frame[yi1:yi2, x0 + sx : x0 + min(full_w, sx + div_px)] = (12, 12, 12)
        frame[y0 + st_off : y0 + st_off + st_band, x0 : x0 + full_w] = (50, 210, 60)

    rng = np.random.default_rng(7)
    for (H, W) in ((720, 1280), (1080, 1920)):
        frame = rng.integers(80, 220, size=(H, W, 3), dtype=np.uint8)
        _draw_hp_bar(frame, 0.35, 0.55, "blue", hp_frac=0.28)
        _draw_hp_bar(frame, 0.68, 0.48, "red", hp_frac=1.0)
        blue_bar, red_bar = detect_inworld_hp_bars_both(frame)
        assert blue_bar is not None and abs(blue_bar.bar_rx - 0.35) < 0.015 and abs(blue_bar.bar_ry - 0.55) < 0.015
        assert red_bar is not None and abs(red_bar.bar_rx - 0.68) < 0.015 and abs(red_bar.bar_ry - 0.48) < 0.015

        # Dense dark-cave stress frame (>500 coarse candidates) must still lock the real HP bar cleanly
        cave = np.full((H, W, 3), 20, dtype=np.uint8)
        cave[::3, ::2] = 120
        _draw_hp_bar(cave, 0.52, 0.60, "red", hp_frac=0.85)
        _, red_cave = detect_inworld_hp_bars_both(cave)
        assert red_cave is not None and abs(red_cave.bar_rx - 0.52) < 0.030 and abs(red_cave.bar_ry - 0.60) < 0.015

    # Speed sanity check on 1080p frame
    f1080 = rng.integers(80, 220, size=(1080, 1920, 3), dtype=np.uint8)
    detect_inworld_hp_bars_both(f1080)
    t0 = time.perf_counter()
    for _ in range(3):
        detect_inworld_hp_bars_both(f1080)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    assert avg_ms < 25.0, f"1080p detect_inworld_hp_bars_both unexpectedly slow: {avg_ms:.1f}ms"
