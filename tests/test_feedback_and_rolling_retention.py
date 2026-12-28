# -*- coding: utf-8 -*-
"""End-to-end tests for v2.6.0:
- Unified version tagging across crash logs, MatchRecorder, AutoBattleMatchRecorder, and feedback bundles
- Unified cross-mode 100-match rolling retention (Assist + Battle AI + AFK combined) + 10-session cap
- Synchronized cleanup of stale out-of-match `auto_farm/*.jpg` + zero duplicate in-match flat screenshots
- 720p (1280x720, q=80) full-screen archival downscaling without upscaling smaller frames
- Fast non-recompressing (`ZIP_STORED` for images, `ZIP_DEFLATED` for text) feedback exporter with
  exact progress callbacks, cooperative cancellation, atomic temp-file cleanup, and QThread worker
"""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import numpy as np
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from tnt_calc import crash_guard, profiles
from tnt_calc.account_vault import AccountVault
from tnt_calc.auto_farm import AutoFarmConfig, SniperAutoFarmer
from tnt_calc.auto_match_recorder import (
    DEFAULT_MAX_FRAMES_PER_AUTO_MATCH,
    DEFAULT_MAX_RECORDED_MATCHES,
    AutoBattleMatchRecorder,
    record_prebattle_event,
)
from tnt_calc.ballistic_ai import BallisticTurnConfig, BallisticTurnExecutor, PowerChargeCalibrator
from tnt_calc.feedback_bundle import (
    FeedbackExportCancelled,
    export_feedback_bundle,
    sanitize_config_for_feedback,
)
from tnt_calc.match_recorder import (
    DEFAULT_MAX_KEYFRAMES_PER_MATCH,
    DEFAULT_MAX_MATCH_DURATION_S,
    DEFAULT_MAX_SESSION_DURATION_S,
    DEFAULT_MAX_SESSION_SCREENS,
    DEFAULT_MAX_SESSIONS,
    DEFAULT_MAX_TOTAL_LOG_MB,
    DEFAULT_UNIFIED_MAX_MATCHES,
    MatchRecorder,
    enforce_logs_disk_budget,
    prune_unified_matches,
    save_full_screen_jpg,
    trim_log_file_if_needed,
)
from tnt_calc.physics import PhysicsParams
from tnt_calc.profiles import AppConfig, is_dev_unlimited_recording
from tnt_calc.server_registry import ServerRegistry
from tnt_calc.ui.auto_farm_dialog import AutoFarmPanel
from tnt_calc.ui.battle_ai_panel import BattleAiPanel
from tnt_calc.ui.main_window import MainWindow, _FeedbackExportWorker
from tnt_calc.ui.settings_dialog import SettingsDialog
from tnt_calc.version import APP_VERSION
from tnt_calc.vision import DotCandidate, FrameDetection


def _app() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_version_stamped_in_crash_log_and_match_recorder_with_session_rolling_prune(tmp_path: Path):
    # 1. Crash log includes App=v{APP_VERSION}
    crash_log = tmp_path / "battle_logs" / "crash.log"
    fh = crash_guard.install_crash_handlers(log_path=crash_log, install_global_hooks=False)
    assert fh is not None
    fh.close()
    assert f"App=v{APP_VERSION}" in crash_log.read_text(encoding="utf-8")

    # 2. MatchRecorder stamps app_version and prunes old sessions beyond max_sessions=3
    rec = MatchRecorder(
        base_dir=tmp_path / "battle_logs",
        enabled=True,
        max_matches=2,
        max_sessions=3,
        max_total_mb=None,
        async_write=False,
    )
    for i in range(5):
        sdir = rec.begin_session(
            window_label=f"win_{i}",
            profile_name="默认",
            params=PhysicsParams(),
        )
        assert sdir is not None
        rec.record_app_event("session_probe", {"idx": i})
        rec.end_session(reason="done")

    sess_dirs = sorted((tmp_path / "battle_logs" / "sessions").glob("session_*"))
    assert len(sess_dirs) == 3

    ev_lines = [
        json.loads(line)
        for line in (sess_dirs[-1] / "session_events.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert ev_lines[0]["event"] == "session_start" and ev_lines[0]["app_version"] == APP_VERSION
    assert ev_lines[-1]["event"] == "session_end" and ev_lines[-1]["app_version"] == APP_VERSION


def test_unified_cross_mode_match_pruning_and_stale_autofarm_cleanup(tmp_path: Path):
    assert DEFAULT_UNIFIED_MAX_MATCHES == 100
    assert DEFAULT_MAX_RECORDED_MATCHES == 100
    assert DEFAULT_MAX_SESSIONS == 10

    logs = tmp_path / "battle_logs"
    am = logs / "auto_matches"
    af = logs / "auto_farm"
    am.mkdir(parents=True)
    af.mkdir(parents=True)

    # Interleaved chronological Assist & Auto matches:
    # t1 (assist), t2 (auto), t3 (assist), t4 (auto)
    (logs / "match_20261227_190000_000_01").mkdir()
    (am / "auto_match_20261227_193000_000_01").mkdir()
    (logs / "match_20261227_200000_000_02").mkdir()
    (am / "auto_match_20261227_201000_000_02").mkdir()

    # Out-of-match auto_farm images: one stale (18:00), one right before oldest retained match (19:55), one recent (20:15)
    stale_img = af / "prebattle_20261227_180000_000_bag_fail.jpg"
    grace_img = af / "prebattle_20261227_195500_000_bag_ok.jpg"
    fresh_img = af / "20261227_201500_000_popup.jpg"
    for p in (stale_img, grace_img, fresh_img):
        p.write_bytes(b"\xff\xd8\xff\xd9")

    # Enforce unified cap=3 while making room for 1 new match -> should leave 2 newest existing (20:00 assist + 20:10 auto)
    removed = prune_unified_matches(logs, max_matches=3, keep_slots_for_new=1)
    assert removed == 2
    assert not (logs / "match_20261227_190000_000_01").exists()
    assert not (am / "auto_match_20261227_193000_000_01").exists()
    assert (logs / "match_20261227_200000_000_02").is_dir()
    assert (am / "auto_match_20261227_201000_000_02").is_dir()

    # Stale 18:00 image removed; 19:55 (within 10-min pre-match grace of 20:00) & 20:15 preserved!
    assert not stale_img.exists()
    assert grace_img.is_file()
    assert fresh_img.is_file()


def test_720p_archive_downscaling_and_no_duplicate_flat_inmatch_images(tmp_path: Path):
    _app()
    # 1. 1920x1080 downscales cleanly to 1280x720
    big_1080 = np.full((1080, 1920, 3), 90, dtype=np.uint8)
    out_720 = tmp_path / "fhd_archived.jpg"
    assert save_full_screen_jpg(out_720, big_1080) is True
    qi_big = QImage(str(out_720))
    assert not qi_big.isNull() and qi_big.width() == 1280 and qi_big.height() == 720

    # 2. 640x360 stays native 640x360 (never upscaled)
    small_360 = np.full((360, 640, 3), 110, dtype=np.uint8)
    out_small = tmp_path / "small_archived.jpg"
    assert save_full_screen_jpg(out_small, small_360) is True
    qi_small = QImage(str(out_small))
    assert not qi_small.isNull() and qi_small.width() == 640 and qi_small.height() == 360

    # 3. SniperAutoFarmer._save_debug_frame routes in-match frames strictly into active match archive
    af_dir = tmp_path / "battle_logs" / "auto_farm"
    farmer = SniperAutoFarmer(
        driver=None,  # type: ignore[arg-type]
        config=AutoFarmConfig(save_debug_screens=True),
        debug_dir=af_dir,
    )
    # Out-of-match anomaly -> saved to flat `auto_farm/`
    farmer._save_debug_frame(small_360, "popup_lobby")
    assert len(list(af_dir.glob("*.jpg"))) == 1

    # Active match -> saved ONLY inside `auto_matches/auto_match_*/frames/`, NOT duplicated in `auto_farm/`!
    md = farmer._match_recorder.begin_match(combat_mode="sniper_farm", first_frame=small_360)
    assert md is not None
    farmer._save_debug_frame(small_360, "no_enemy_row")
    assert len(list(af_dir.glob("*.jpg"))) == 1
    assert any("no_enemy_row" in p.name for p in (md / "frames").glob("*.jpg"))
    farmer._match_recorder.end_match(reason="done")


def test_auto_battle_match_recorder_100_default_pruning_and_ballistic_full_telemetry(tmp_path: Path):
    assert DEFAULT_MAX_RECORDED_MATCHES == 100

    # 1. Verify rolling deletion beyond max_matches=3
    am_dir = tmp_path / "battle_logs" / "auto_matches"
    rec = AutoBattleMatchRecorder(am_dir, enabled=True, max_matches=3)
    dummy = np.full((180, 320, 3), 80, dtype=np.uint8)
    created_names = []
    for i in range(5):
        md = rec.begin_match(combat_mode="ballistic_ai", device_label="emulator-5554", first_frame=dummy)
        assert md is not None
        created_names.append(md.name)
        rec.record_team_locked("blue", 3, "battle_info_row0")
        rec.record_ballistic_turn(
            telemetry={"dx": 14.5, "dy": -1.2, "wind_eff": 2.5, "props_used": ["+43%增伤", "+43%增伤"], "fired": True},
            start_frame=dummy,
            pre_fire_frame=dummy,
            post_shot_frame=dummy,
        )
        rec.end_match(reason="battle_exited")

    kept = sorted(p.name for p in am_dir.glob("auto_match_*"))
    assert len(kept) == 3
    assert kept == created_names[-3:]

    latest = am_dir / kept[-1]
    ev_rows = [json.loads(ln) for ln in (latest / "events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    ev_types = [r["event"] for r in ev_rows]
    assert ev_types == ["match_start", "team_locked", "ballistic_turn", "match_end"]
    assert ev_rows[0]["app_version"] == APP_VERSION
    turn_row = ev_rows[2]
    assert set(turn_row["frames"].keys()) == {"turn_start", "pre_fire", "post_shot"}
    for rel in turn_row["frames"].values():
        assert (latest / rel).is_file()
    assert (latest / "summary.json").is_file()
    assert (am_dir / "index.jsonl").is_file()

    # 2. Verify BallisticTurnExecutor populates full telemetry & all 3 frames on a live simulated turn
    from tests.test_ballistic_ai_phase3 import _SimulatedBallisticBattleDriver

    sim = _SimulatedBallisticBattleDriver(stamina=260)
    sim.rage_ready = False
    sim.facing = "right"
    sim.sector_min_deg, sim.sector_max_deg, sim.angle_deg = 25.0, 75.0, 48.0
    ex = BallisticTurnExecutor(
        driver=sim,  # type: ignore[arg-type]
        params=PhysicsParams(),
        calibrator=PowerChargeCalibrator(ms_per_force=50.0, offset_ms=0.0),
        turn_cfg=BallisticTurnConfig(use_all_in_props=True, use_ultimate=True, step_delay_s=0.01),
    )
    det = FrameDetection(
        self_dot=DotCandidate(x=60.0, y=100.0, score=7.5, ring_ratio=0.95),
        enemy_dot=DotCandidate(x=204.0, y=100.0, score=7.5, ring_ratio=0.95),
        box_width=144.0,
        dx=12.0,
        dy=0.0,
        facing=1,
        wind_dir=1,
        wind_mag=1.5,
        wind_conf=0.9,
        pass_visible=True,
    )
    rep = ex.execute_turn(sim.capture_frame(), det, match_team="blue")
    assert rep.fired is True
    assert rep.start_frame is not None and rep.pre_fire_frame is not None and rep.post_shot_frame is not None
    assert rep.telemetry["dx"] == 12.0
    assert rep.telemetry["plan"]["tier_tag"]
    assert len(rep.telemetry["skill_slots_before"]) == 6
    assert "calibrator_before" in rep.telemetry and "calibrator_after" in rep.telemetry

    # 3. Verify pre-battle anomaly snapshot helper writes JSONL + JPG and links to ensuing match
    pb_img = record_prebattle_event(
        tmp_path / "battle_logs" / "auto_farm",
        tag="bag_missing_monocle_lens",
        detail="未找齐探索镜片",
        frame=dummy,
    )
    assert pb_img is not None and pb_img.is_file()
    md_after_pb = rec.begin_match(combat_mode="sniper_farm", first_frame=dummy)
    assert md_after_pb is not None
    first_ev = json.loads((md_after_pb / "events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert any(r["tag"] == "bag_missing_monocle_lens" for r in first_ev.get("recent_prebattle", []))
    rec.end_match(reason="done")


def test_export_feedback_bundle_fast_stored_images_progress_and_cancel(tmp_path: Path):
    logs = tmp_path / "battle_logs"
    (logs / "auto_farm").mkdir(parents=True)
    (logs / "crash.log").write_text(f"=== App=v{APP_VERSION} ===\nsample crash line\n", encoding="utf-8")
    (logs / "auto_farm" / "auto_farm.log").write_text("[20:00:00] test farm log\n", encoding="utf-8")
    (logs / "auto_farm" / "prebattle_events.jsonl").write_text('{"tag":"bag_open_failed"}\n', encoding="utf-8")

    # Plant forbidden secret files inside logs dir to prove hard privacy filter blocks them!
    (logs / "automation_vault.json").write_text('{"password": "SUPER_SECRET_PASSWORD"}', encoding="utf-8")
    (logs / "auto_farm" / "my_secret_token.txt").write_text("TOP_SECRET", encoding="utf-8")

    for i in range(1, 4):
        md = logs / f"match_20261227_20000{i}_000_0{i}"
        (md / "frames").mkdir(parents=True)
        (md / "events.jsonl").write_text(json.dumps({"event": "match_start", "app_version": APP_VERSION}) + "\n", encoding="utf-8")

    for i in range(1, 3):
        ad = logs / "auto_matches" / f"auto_match_20261227_20000{i}_000_0{i}"
        (ad / "frames").mkdir(parents=True)
        (ad / "events.jsonl").write_text(json.dumps({"event": "match_start", "app_version": APP_VERSION}) + "\n", encoding="utf-8")
        (ad / "frames" / "f001_t01_pvp_start.jpg").write_bytes(b"\xff\xd8\xff\xd9" * 50)

    sd = logs / "sessions" / "session_20261227_200000_000"
    (sd / "screens").mkdir(parents=True)
    (sd / "session_events.jsonl").write_text('{"event":"session_start"}\n', encoding="utf-8")
    for k in range(10):
        (sd / "screens" / f"scr_{k:06d}_battle.jpg").write_bytes(b"\xff\xd8\xff\xd9" * 50)

    for k in range(6):
        (logs / "auto_farm" / f"prebattle_20261227_20000{k}_000_bag.jpg").write_bytes(b"\xff\xd8\xff\xd9" * 50)

    cfg = AppConfig(
        auto_account_id="PRIVATE_ACCOUNT_100001",
        farm_adb_path=r"C:\Users\AlicePrivate\leidian\adb.exe",
        farm_use_sniper=False,
        farm_afk_turn_action="dig_bury",
    )
    san = sanitize_config_for_feedback(cfg)
    assert "auto_account_id" not in san
    assert "farm_adb_path" not in san
    assert san["farm_use_sniper"] is False and san["farm_afk_turn_action"] == "dig_bury"

    snap = np.full((120, 160, 3), 120, dtype=np.uint8)
    out_dir = tmp_path / "desktop_out"
    progress_events = []
    res = export_feedback_bundle(
        logs_root=logs,
        output_dir=out_dir,
        config=cfg,
        active_mode="battle",
        ui_console_logs={"⚔ 对战日志": "sample console line"},
        live_frame_u8=snap,
        progress_cb=lambda df, tf, db, tb, lbl: progress_events.append((df, tf, db, tb, lbl)),
    )

    assert res.zip_path.is_file()
    assert not list(out_dir.glob("*.tmp"))
    assert f"v{APP_VERSION}" in res.zip_path.name
    assert res.matches_count == 3
    assert res.auto_matches_count == 2
    assert res.sessions_count == 1
    assert res.farm_images_count == 6
    assert len(progress_events) >= 3
    assert progress_events[0][0] == 0 and progress_events[-1][0] == progress_events[-1][1]
    assert progress_events[-1][2] == progress_events[-1][3]

    with zipfile.ZipFile(res.zip_path, "r") as zf:
        infos = {info.filename: info for info in zf.infolist()}
        names = list(infos.keys())
        assert "manifest.json" in names
        assert "live_snapshot.jpg" in names
        assert "logs/crash.log" in names
        assert "logs/auto_farm.log" in names
        assert "logs/prebattle_events.jsonl" in names
        assert "logs/ui_console_tail.txt" in names
        # Images must use ZIP_STORED (zero CPU recompression); text/json uses ZIP_DEFLATED!
        assert infos["live_snapshot.jpg"].compress_type == zipfile.ZIP_STORED
        assert infos["manifest.json"].compress_type == zipfile.ZIP_DEFLATED
        assert infos["logs/crash.log"].compress_type == zipfile.ZIP_DEFLATED
        for jpg_name in [n for n in names if n.endswith(".jpg")]:
            assert infos[jpg_name].compress_type == zipfile.ZIP_STORED

        # Privacy invariants: zero secret/vault files or account IDs anywhere in archive!
        assert not any("vault" in n.lower() or "secret" in n.lower() or "password" in n.lower() for n in names)
        manifest_raw = zf.read("manifest.json").decode("utf-8")
        assert "PRIVATE_ACCOUNT_100001" not in manifest_raw
        assert "AlicePrivate" not in manifest_raw
        manifest = json.loads(manifest_raw)
        assert manifest["app_version"] == APP_VERSION
        assert manifest["active_mode"] == "battle"
        assert len([n for n in names if "/screens/scr_" in n]) == 10
        assert len([n for n in names if n.startswith("auto_matches/") and n.endswith(".jpg")]) == 2
        assert len([n for n in names if n.startswith("auto_farm_screens/")]) == 6

    # Cooperative cancellation leaves ZERO output zip & ZERO leftover temp file
    cancel_dir = tmp_path / "cancel_out"
    seen = [0]

    def _cancel_midway() -> bool:
        seen[0] += 1
        return seen[0] >= 5

    cancelled_hit = False
    try:
        export_feedback_bundle(
            logs_root=logs,
            output_dir=cancel_dir,
            config=cfg,
            cancel_check=_cancel_midway,
        )
    except FeedbackExportCancelled:
        cancelled_hit = True
    assert cancelled_hit is True
    assert list(cancel_dir.glob("*.zip")) == []
    assert list(cancel_dir.glob("*.tmp")) == []


def test_feedback_export_worker_thread_and_standard_100_match_10_session_defaults(tmp_path: Path, monkeypatch):
    app = _app()
    monkeypatch.delenv("TNT_PURE_RELEASE", raising=False)
    monkeypatch.delenv("TNT_DEV_UNLIMITED", raising=False)
    monkeypatch.setattr(AppConfig, "save", lambda self, *a, **kw: None)
    monkeypatch.setattr(profiles, "get_app_dir", lambda: tmp_path)

    # 1. Standard end user: unified 100-match cap + 10-session cap, clean UI
    assert is_dev_unlimited_recording() is False
    win = MainWindow()
    win._farm_scanned_once = True
    win._battle_scanned_once = True
    assert f"v{APP_VERSION}" in win.windowTitle()
    assert win._recorder.enabled is True
    assert win._recorder.max_matches == 100
    assert win._recorder.max_sessions == 10
    assert win._recorder.max_session_duration_s == DEFAULT_MAX_SESSION_DURATION_S
    assert win._recorder.max_session_screens == DEFAULT_MAX_SESSION_SCREENS
    assert win._recorder.max_match_duration_s == DEFAULT_MAX_MATCH_DURATION_S
    assert win._recorder.max_keyframes_per_match == DEFAULT_MAX_KEYFRAMES_PER_MATCH
    assert win._recorder.max_total_mb == DEFAULT_MAX_TOTAL_LOG_MB
    assert hasattr(win, "btn_feedback") and "📝" in win.btn_feedback.text()
    assert hasattr(win, "btn_settings") and "⚙" in win.btn_settings.text()

    cfg = AppConfig()
    reg = ServerRegistry(path=tmp_path / "state.json")
    vault = AccountVault(path=tmp_path / "vault.json")
    f_panel = AutoFarmPanel(cfg, registry=reg, vault=vault)
    b_panel = BattleAiPanel(cfg)
    assert f_panel.btn_open_dbg.isHidden() is True
    assert f_panel.chk_debug_save.isHidden() is True
    assert f_panel.build_pipeline_config().save_debug_screens is True
    assert b_panel.btn_open_dbg.isHidden() is True
    assert b_panel.chk_debug_save.isHidden() is True
    assert b_panel.build_combat_config().save_debug_screens is True

    dlg = SettingsDialog()
    assert "100" in dlg.chk_record_matches.text() and "10" in dlg.chk_record_matches.text()
    assert dlg.btn_export_feedback.isHidden() is False
    assert dlg.btn_open_logs.isHidden() is True
    dlg.close()

    # Synchronous headless export check
    fb = win.export_feedback_report(output_dir=tmp_path / "out_std", show_dialog=False)
    assert fb is not None and fb.zip_path.is_file() and f"v{APP_VERSION}" in fb.zip_path.name
    with zipfile.ZipFile(fb.zip_path, "r") as zf:
        m = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert m["build_flavor"] == "standard_100_matches"
        assert m["retention_policy"]["unified_max_matches"] == 100
        assert m["retention_policy"]["max_sessions"] == 10
        assert m["retention_policy"]["max_session_duration_s"] == DEFAULT_MAX_SESSION_DURATION_S
        assert m["retention_policy"]["max_session_screens"] == DEFAULT_MAX_SESSION_SCREENS
        assert m["retention_policy"]["max_match_duration_s"] == DEFAULT_MAX_MATCH_DURATION_S
        assert m["retention_policy"]["max_keyframes_per_match"] == DEFAULT_MAX_KEYFRAMES_PER_MATCH
        assert m["retention_policy"]["max_frames_per_auto_match"] == DEFAULT_MAX_FRAMES_PER_AUTO_MATCH
        assert m["retention_policy"]["max_total_log_mb"] == DEFAULT_MAX_TOTAL_LOG_MB

    # Background QThread worker emits progress & succeeds off the main thread
    w_prog = []
    w_res = []
    worker = _FeedbackExportWorker(
        flush_fn=None,
        logs_root=tmp_path / "battle_logs",
        output_dir=tmp_path / "out_async",
        config=cfg,
        active_mode="assist",
        ui_console_logs={},
        live_frame_u8=None,
        extra_meta={"test": True},
    )
    worker.progressChanged.connect(lambda df, tf, db, tb, lbl: w_prog.append((df, tf)))
    worker.succeeded.connect(lambda res: w_res.append(res))
    worker.start()
    assert worker.wait(5000) is True
    app.processEvents()
    assert len(w_res) == 1 and w_res[0].zip_path.is_file()
    assert len(w_prog) >= 2

    f_panel.close()
    b_panel.close()
    win.close()

    # 2. Developer local machine (`dev_unlimited.flag` exists): unlimited MatchRecorder,
    # while keeping UI clean & unified (raw debug buttons/checkboxes stay hidden)!
    (tmp_path / "dev_unlimited.flag").write_text("dev\n", encoding="utf-8")
    assert is_dev_unlimited_recording() is True
    win_dev = MainWindow()
    win_dev._farm_scanned_once = True
    win_dev._battle_scanned_once = True
    assert win_dev._recorder.max_matches is None
    assert win_dev._recorder.max_sessions is None
    assert win_dev._recorder.max_session_duration_s is None
    assert win_dev._recorder.max_session_screens is None
    assert win_dev._recorder.max_match_duration_s is None
    assert win_dev._recorder.max_keyframes_per_match == 0
    assert win_dev._recorder.max_total_mb is None

    f_dev = AutoFarmPanel(cfg, registry=reg, vault=vault)
    b_dev = BattleAiPanel(cfg)
    dlg_dev = SettingsDialog()
    assert f_dev.btn_open_dbg.isHidden() is True
    assert f_dev.chk_debug_save.isHidden() is True
    assert f_dev.build_pipeline_config().save_debug_screens is True
    assert b_dev.btn_open_dbg.isHidden() is True
    assert b_dev.chk_debug_save.isHidden() is True
    assert b_dev.build_combat_config().save_debug_screens is True
    assert dlg_dev.btn_open_logs.isHidden() is True

    dlg_dev.close()
    f_dev.close()
    b_dev.close()
    win_dev.close()
    app.processEvents()


def test_session_auto_rotation_duration_screens_and_midbattle_deferral(tmp_path: Path):
    """Long-running Assist sessions MUST auto-rotate by duration or screen count & prune old segments,
    while NEVER splitting an active in-progress match across two sessions."""
    _app()
    assert DEFAULT_MAX_SESSION_DURATION_S == 1800.0
    assert DEFAULT_MAX_SESSION_SCREENS == 1500

    # 1. Duration-based auto-rotation over a simulated long idle run -> strictly capped at max_sessions=3
    logs1 = tmp_path / "dur_logs"
    rec1 = MatchRecorder(
        base_dir=logs1,
        enabled=True,
        max_matches=10,
        max_sessions=3,
        max_session_duration_s=60.0,
        max_session_screens=1500,
        async_write=False,
    )
    frame_a = np.full((180, 320, 3), 50, dtype=np.uint8)
    s0 = rec1.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s0 is not None
    seen_dirs = [s0]
    for step in range(1, 32):
        t = step * 10.0  # 10s -> 310s (> 5 x 60s segments!)
        rec1.record_non_battle_frame(
            now=t,
            scene="lobby",
            full_u8=frame_a,
            window_label="雷电模拟器",
            profile_name="默认",
            params=PhysicsParams(),
        )
        if rec1.current_session_dir is not None and rec1.current_session_dir != seen_dirs[-1]:
            seen_dirs.append(rec1.current_session_dir)
    rec1.close(reason="stopped", now=320.0)

    assert len(seen_dirs) >= 5, f"Expected >=5 rotated segments over 310s, got {len(seen_dirs)}"
    kept = sorted((logs1 / "sessions").glob("session_*"))
    assert len(kept) == 3, f"Expected rolling prune to keep 3 sessions, got {len(kept)}"
    # Latest rotated session must record continued_from & rotate_reason
    first_ev = json.loads((kept[-1] / "session_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert first_ev["event"] == "session_start"
    assert first_ev.get("continued_from")
    assert first_ev.get("rotate_reason") == "auto_rotate_duration"

    # 2. Screen-count threshold hit mid-battle MUST defer rotation until end_match()!
    logs2 = tmp_path / "scr_logs"
    rec2 = MatchRecorder(
        base_dir=logs2,
        enabled=True,
        max_matches=10,
        max_sessions=2,
        max_session_duration_s=1800.0,
        max_session_screens=3,
        async_write=False,
    )
    s_init = rec2.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s_init is not None
    mm = np.full((60, 100, 3), 0.3, dtype=np.float32)
    wi = np.full((30, 50, 3), 0.4, dtype=np.float32)
    det_b = FrameDetection(
        scene="battle",
        box_rect=(10.0, 10.0, 60.0, 40.0),
        box_color="green",
        box_width=50.0,
        self_dot=DotCandidate(20.0, 25.0, 6.0, 0.9),
        enemy_dot=DotCandidate(55.0, 25.0, 6.0, 0.9),
        dx=10.0,
        dy=0.0,
    )
    for k in range(6):
        rec2.record_frame(
            now=5.0 + k * 0.6,
            mm_rgb=mm,
            wind_rgb=wi,
            pass_rgb=None,
            raw_det=det_b,
            smooth_det=det_b,
            recs=[],
            self_team="blue",
            team_src="auto2",
            hud_status="● 10.0距",
            window_label="雷电模拟器",
            region=(0, 0, 320, 180),
            profile_name="默认",
            params=PhysicsParams(),
            frame_ms=10.0,
            in_battle=True,
            full_u8=frame_a,
        )
        # Must NEVER rotate mid-match even after exceeding 3 screens!
        assert rec2.current_session_dir == s_init

    assert rec2._session_screen_count >= 4
    rec2.end_match(reason="room_return", now=12.0)
    # Immediately rotated to a fresh segment once match ended!
    assert rec2.current_session_dir is not None and rec2.current_session_dir != s_init
    s_next = rec2.current_session_dir
    old_last = json.loads((s_init / "session_events.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    new_first = json.loads((s_next / "session_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert old_last["end_reason"] == "auto_rotate_screens"
    assert new_first["continued_from"] == s_init.name
    assert new_first["rotate_reason"] == "auto_rotate_screens"
    rec2.close(reason="stopped", now=13.0)


def test_non_battle_static_and_ambient_jitter_screen_throttling(tmp_path: Path):
    """Outside battle, static or slight ambient-animation lobby screens (diff < 0.012) must throttle
    to 30s/frame instead of spamming 1s/frame, while genuine UI/scene transitions still save immediately."""
    _app()
    logs = tmp_path / "throttle_logs"
    rec = MatchRecorder(base_dir=logs, enabled=True, async_write=False)
    sdir = rec.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert sdir is not None

    base_u8 = np.full((180, 320, 3), 60, dtype=np.uint8)
    # Simulate 2 minutes (t=3..123s, past initial 2s open burst) of calm lobby with mild +/-2px ambient sparkle jitter
    for sec in range(3, 124):
        jitter = 2 if (sec % 2 == 0) else 0  # mean abs diff ~ 2/255 = 0.0078 < 0.012 static threshold!
        f = base_u8.copy()
        f[:, :, 0] = np.clip(base_u8[:, :, 0].astype(np.int16) + jitter, 0, 255).astype(np.uint8)
        rec.record_non_battle_frame(
            now=float(sec),
            scene="lobby",
            full_u8=f,
            window_label="雷电模拟器",
            profile_name="默认",
            params=PhysicsParams(),
        )

    calm_count = rec._session_screen_count
    # Over 120s of calm lobby, should only save ~5-8 frames (initial + ~4 at 30s cadence), NEVER 120 frames!
    assert 3 <= calm_count <= 10, f"Expected calm lobby throttling (~5-8 frames in 120s), got {calm_count}"

    # Now trigger a real visual UI transition (diff >> 0.042) -> must capture immediately!
    bright_u8 = np.full((180, 320, 3), 185, dtype=np.uint8)
    rec.record_non_battle_frame(
        now=124.0,
        scene="lobby",
        full_u8=bright_u8,
        window_label="雷电模拟器",
        profile_name="默认",
        params=PhysicsParams(),
    )
    assert rec._session_screen_count == calm_count + 1
    rec.close(reason="stopped", now=125.0)


def test_disk_safety_fuses_phantom_battle_cap_auto_frame_cap_index_trim_and_global_budget(tmp_path: Path):
    """Verify all 4 physical disk-safety fuses prevent unbounded growth under worst-case stuck/loop faults."""
    _app()
    assert DEFAULT_MAX_MATCH_DURATION_S == 1200.0
    assert DEFAULT_MAX_KEYFRAMES_PER_MATCH == 300
    assert DEFAULT_MAX_FRAMES_PER_AUTO_MATCH == 120
    assert DEFAULT_MAX_TOTAL_LOG_MB == 1024.0

    # 1. Phantom-battle deadlock fuse: match hitting max_match_duration_s force-closes AND unblocks session rotation,
    #    while periodic keyframes respect max_keyframes_per_match!
    logs1 = tmp_path / "fuse_match"
    rec = MatchRecorder(
        base_dir=logs1,
        enabled=True,
        max_matches=5,
        max_sessions=3,
        max_session_duration_s=100.0,
        max_match_duration_s=60.0,
        max_keyframes_per_match=3,
        async_write=False,
    )
    s0 = rec.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s0 is not None
    mm = np.full((60, 100, 3), 0.3, dtype=np.float32)
    wi = np.full((30, 50, 3), 0.4, dtype=np.float32)
    full = np.full((180, 320, 3), 70, dtype=np.uint8)
    det_b = FrameDetection(
        scene="battle",
        box_rect=(10.0, 10.0, 60.0, 40.0),
        box_color="green",
        box_width=50.0,
        self_dot=DotCandidate(20.0, 25.0, 6.0, 0.9),
        enemy_dot=DotCandidate(55.0, 25.0, 6.0, 0.9),
        dx=10.0,
        dy=0.0,
    )
    # Feed 8 periodic frames across t=10..18s -> match opens and periodic keyframes cap at 3!
    for k in range(8):
        rec.record_frame(
            now=10.0 + k * 1.2,
            mm_rgb=mm,
            wind_rgb=wi,
            pass_rgb=None,
            raw_det=det_b,
            smooth_det=det_b,
            recs=[],
            self_team="blue",
            team_src="auto2",
            hud_status="● 10.0距",
            window_label="雷电模拟器",
            region=(0, 0, 320, 180),
            profile_name="默认",
            params=PhysicsParams(),
            frame_ms=8.0,
            in_battle=True,
            full_u8=full,
        )
    m1_dir = rec.current_match_dir
    assert m1_dir is not None
    assert rec._keyframe_count == 3  # Strictly capped at max_keyframes_per_match=3!

    # Jump to t=130s (exceeds BOTH max_match_duration_s=60s AND max_session_duration_s=100s!)
    rec.record_frame(
        now=130.0,
        mm_rgb=mm,
        wind_rgb=wi,
        pass_rgb=None,
        raw_det=det_b,
        smooth_det=det_b,
        recs=[],
        self_team="blue",
        team_src="auto2",
        hud_status="● 10.0距",
        window_label="雷电模拟器",
        region=(0, 0, 320, 180),
        profile_name="默认",
        params=PhysicsParams(),
        frame_ms=8.0,
        in_battle=True,
        full_u8=full,
    )
    # Match 1 was force-closed with max_duration_reached, session rotated away from s0, and a fresh match opened!
    assert rec.current_match_dir != m1_dir
    assert rec.current_session_dir != s0
    m1_last = json.loads((m1_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert m1_last["event"] == "match_end" and m1_last["end_reason"] == "max_duration_reached"
    rec.close(reason="stopped", now=135.0)

    # 2. AutoBattleMatchRecorder per-match frame cap fuse
    am_dir = tmp_path / "fuse_auto" / "auto_matches"
    arec = AutoBattleMatchRecorder(am_dir, enabled=True, max_matches=5, max_frames_per_match=4)
    md = arec.begin_match(combat_mode="sniper_farm", first_frame=full)
    assert md is not None
    for idx in range(10):
        arec.record_anomaly(tag=f"loop_{idx}", frame=full)
    arec.end_match(reason="done")
    saved_jpgs = list((md / "frames").glob("*.jpg"))
    assert len(saved_jpgs) == 4  # Strictly capped at max_frames_per_match=4!

    # 3. trim_log_file_if_needed keeps append-only index.jsonl strictly bounded on newline boundaries
    idx_file = tmp_path / "big_index.jsonl"
    idx_file.write_text(("{\"match\": 1, \"pad\": \"" + "x" * 200 + "\"}\n") * 80, encoding="utf-8")
    assert idx_file.stat().st_size > 8192
    trim_log_file_if_needed(idx_file, max_bytes=8192, keep_bytes=4096)
    trimmed_text = idx_file.read_text(encoding="utf-8")
    assert idx_file.stat().st_size <= 4096
    # Every surviving line must be valid JSON (clean newline boundary!)
    for ln in trimmed_text.splitlines():
        assert json.loads(ln)["match"] == 1

    # 4. Global hard disk budget circuit breaker (`enforce_logs_disk_budget`) evicts oldest across ALL 3 archive types
    blog = tmp_path / "budget_logs"
    m_old = blog / "match_20261227_100000_000_01"
    s_mid = blog / "sessions" / "session_20261227_110000_000"
    a_new = blog / "auto_matches" / "auto_match_20261227_120000_000_01"
    for d in (m_old, s_mid, a_new):
        d.mkdir(parents=True)
        (d / "blob.bin").write_bytes(b"A" * (600 * 1024))  # 600 KB each -> 1.8 MB total

    evicted = enforce_logs_disk_budget(blog, max_total_mb=1.0, active_dirs=[a_new])
    assert evicted == 2
    assert not m_old.exists()
    assert not s_mid.exists()
    assert a_new.is_dir()


def test_redteam_edge_cases_battle_wait_rotation_session_hard_cap_and_autoclicker_throttle(tmp_path: Path):
    """Verify the final 2 red-team edge cases are completely sealed:
    1. `record_frame(in_battle=True)` with `is_battle_signal=False` (no minimap box/dots) MUST still rotate
       sessions and prune old segments instead of bypassing rotation forever.
    2. Even while an active match defers rotation, `_save_session_screen_async` enforces an absolute 1.5x
       hard screenshot ceiling (`max_session_screens=6` -> `<= 9`).
    3. Rapid auto-clicker input spam (10 clicks/sec) throttles input snapshot JPGs to >=0.25s intervals
       while still logging every click to `input_events.jsonl`.
    """
    _app()
    mm = np.full((60, 100, 3), 0.3, dtype=np.float32)
    wi = np.full((30, 50, 3), 0.4, dtype=np.float32)
    full = np.full((180, 320, 3), 85, dtype=np.uint8)
    empty_det = FrameDetection(scene="battle")  # No box_rect, no dots -> is_battle_signal=False!

    # 1. `in_battle=True` + `is_battle_signal=False` bypass must still rotate & prune!
    logs_a = tmp_path / "bypass_logs"
    rec_a = MatchRecorder(
        base_dir=logs_a,
        enabled=True,
        max_matches=5,
        max_sessions=2,
        max_session_duration_s=1800.0,
        max_session_screens=3,
        async_write=False,
    )
    s0 = rec_a.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s0 is not None
    seen = [s0]
    for i in range(18):
        rec_a.record_frame(
            now=1.0 + i * 0.6,
            mm_rgb=mm,
            wind_rgb=wi,
            pass_rgb=None,
            raw_det=empty_det,
            smooth_det=empty_det,
            recs=[],
            self_team="blue",
            team_src="auto1",
            hud_status="◐ 假战斗等待",
            window_label="雷电模拟器",
            region=(0, 0, 320, 180),
            profile_name="默认",
            params=PhysicsParams(),
            frame_ms=6.0,
            in_battle=True,
            full_u8=full,
        )
        if rec_a.current_session_dir != seen[-1]:
            seen.append(rec_a.current_session_dir)
    rec_a.close(reason="stopped", now=20.0)
    assert len(seen) >= 4, f"Expected multiple rotations on battle_wait bypass, got {len(seen)}"
    assert len(list((logs_a / "sessions").glob("session_*"))) == 2

    # 2. Active-match deferred rotation still respects 1.5x absolute per-segment hard screenshot cap
    logs_b = tmp_path / "hardcap_logs"
    rec_b = MatchRecorder(
        base_dir=logs_b,
        enabled=True,
        max_matches=5,
        max_sessions=2,
        max_session_screens=6,  # hard_cap = 9
        async_write=False,
    )
    s_b = rec_b.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s_b is not None
    det_b = FrameDetection(
        scene="battle",
        box_rect=(10.0, 10.0, 60.0, 40.0),
        box_color="green",
        box_width=50.0,
        self_dot=DotCandidate(20.0, 25.0, 6.0, 0.9),
        enemy_dot=DotCandidate(55.0, 25.0, 6.0, 0.9),
        dx=10.0,
        dy=0.0,
    )
    for k in range(20):
        rec_b.record_frame(
            now=3.0 + k * 0.6,
            mm_rgb=mm,
            wind_rgb=wi,
            pass_rgb=None,
            raw_det=det_b,
            smooth_det=det_b,
            recs=[],
            self_team="blue",
            team_src="auto2",
            hud_status="● 10.0距",
            window_label="雷电模拟器",
            region=(0, 0, 320, 180),
            profile_name="默认",
            params=PhysicsParams(),
            frame_ms=8.0,
            in_battle=True,
            full_u8=full,
        )
    assert rec_b.current_session_dir == s_b
    assert rec_b._session_screen_count == 9
    assert len(list((s_b / "screens").glob("*.jpg"))) == 9
    rec_b.close(reason="stopped", now=30.0)

    # 3. High-frequency auto-clicker (10 clicks/sec for 1.0s) throttles JPG snapshots while logging every click
    logs_c = tmp_path / "click_logs"
    rec_c = MatchRecorder(base_dir=logs_c, enabled=True, async_write=False)
    s_c = rec_c.begin_session(now=0.0, window_label="雷电模拟器", profile_name="默认", params=PhysicsParams())
    assert s_c is not None
    for idx in range(10):
        rec_c.record_input_event(
            input_type="mouse_down",
            now=5.0 + idx * 0.10,
            button="left",
            rx=0.5,
            ry=0.5,
            scene="lobby",
            in_battle=False,
            full_u8=full,
            region=(0, 0, 320, 180),
        )
    rec_c.close(reason="stopped", now=7.0)
    # 10 clicks at 0.10s spacing with 0.25s snapshot throttle -> only 3-4 JPGs saved, all 10 logged!
    saved_cnt = len(list((s_c / "screens").glob("*.jpg")))
    assert 3 <= saved_cnt <= 4, f"Expected 3-4 throttled click snapshots, got {saved_cnt}"
    tl_lines = [ln for ln in (s_c / "input_events.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(tl_lines) == 10
