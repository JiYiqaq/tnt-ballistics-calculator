# -*- coding: utf-8 -*-
"""Phase 2 daily welfare automation: Two-stage Sign-in Book (`签到本`) detection & claiming.

Game rule calibrated on live 1920x1080 TNT clients:
1. Stage 1 (Login sign-in): Every day upon entering Main City, `签到本` allows 1 direct claim (`领取签到奖励`).
2. Stage 2 (8-battle sign-in): After completing 8 battles (`8/8`), `签到本` unlocks a 2nd claim on the
   same `领取签到奖励` button `(0.5013, 0.8208)`.
3. Visual invariant: When `领取签到奖励` is already claimed / unavailable, its interior `(0.465..0.538, 0.803..0.839)`
   renders in neutral monochrome gray (`90th-percentile RGB ptp == 0.0`, `max <= 3`). When claimable, it lights up
   with warm/vivid color (`p90 RGB ptp >= 14.0`).
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np

from .adb_driver import AdbDriver
from .hud_detectors import detect_settlement_or_popup
from .loadout_inspector import load_template_rgb, match_template_ncc
from .server_registry import ServerManifest

TPL_CITY_SIGNIN_BTN = "assets/templates/common/city_signin_book_btn.png"
TPL_SIGNIN_BOOK_HDR = "assets/templates/common/hdr_signin_book.png"
TPL_SIGNIN_CLAIM_BTN = "assets/templates/common/btn_signin_claim_gray.png"
TPL_SIGNIN_REWARD_HDR = "assets/templates/common/hdr_signin_reward.png"
TPL_DARK_CONFIRM_BTN = "assets/templates/common/btn_dark_confirm.png"

CITY_SIGNIN_BTN_FALLBACK_XY: Tuple[float, float] = (0.5807, 0.0731)
SIGNIN_CLOSE_X_XY: Tuple[float, float] = (0.6594, 0.1700)
SIGNIN_CLAIM_BTN_XY: Tuple[float, float] = (0.5013, 0.8208)

# Interior region of `领取签到奖励` excluding outer 3px dark border frame
SIGNIN_CLAIM_INTERIOR_ROI: Tuple[float, float, float, float] = (0.465, 0.803, 0.538, 0.839)


@dataclass
class SignInCheckReport:
    """Result summary of opening `签到本`, claiming available rewards, and closing the dialog."""

    opened: bool = False
    claims_clicked: int = 0
    already_claimed: bool = False
    closed_cleanly: bool = False


def find_city_signin_button(
    frame_u8: np.ndarray,
    *,
    fallback_xy: Tuple[float, float] = CITY_SIGNIN_BTN_FALLBACK_XY,
) -> Tuple[float, float, float]:
    """Locate the top-right `签到本` calendar button dynamically (handles event icon shifts on the top bar)."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return (fallback_xy[0], fallback_xy[1], 0.0)
    tpl = load_template_rgb(TPL_CITY_SIGNIN_BTN)
    hit = match_template_ncc(frame_u8, tpl, roi_norm=(0.32, 0.01, 0.96, 0.17))
    if hit is not None and hit[2] >= 0.72:
        return hit
    score = hit[2] if hit is not None else 0.0
    return (fallback_xy[0], fallback_xy[1], score)


def detect_signin_book_open(frame_u8: np.ndarray) -> bool:
    """Return True if the `签到本` modal dialog is currently open on screen."""
    if frame_u8 is None or frame_u8.ndim != 3:
        return False
    tpl = load_template_rgb(TPL_SIGNIN_BOOK_HDR)
    hit = match_template_ncc(frame_u8, tpl, roi_norm=(0.24, 0.10, 0.52, 0.25))
    return bool(hit is not None and hit[2] >= 0.78)


def detect_reward_confirm_button(frame_u8: np.ndarray) -> Optional[Tuple[float, float]]:
    """Detect a centered '确 定' button on a reward/notice modal over Main City or `签到本`.

    Covers BOTH standard TNT styles:
    1. Dark-teal gold-bordered `确 定` button (`btn_dark_confirm.png`, used by `签到奖励` / `你获得了...` modals).
    2. `签到奖励` header (`hdr_signin_reward.png`) direct fallback `(0.500, 0.655)`.
    3. Bright warm-orange `确定` pill button over a dark modal panel.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return None
    H, W, _ = frame_u8.shape
    if H < 240 or W < 360:
        return None

    # 1. Exact template match for TNT dark-teal `确 定` button (e.g. `签到奖励` popup at (0.500, 0.655))
    tpl_dark_ok = load_template_rgb(TPL_DARK_CONFIRM_BTN)
    hit_ok = match_template_ncc(frame_u8, tpl_dark_ok, roi_norm=(0.35, 0.44, 0.65, 0.84))
    if hit_ok is not None and hit_ok[2] >= 0.78:
        return (hit_ok[0], hit_ok[1])

    # 2. Fallback on `签到奖励` modal title bar (`hdr_signin_reward.png`)
    tpl_rw_hdr = load_template_rgb(TPL_SIGNIN_REWARD_HDR)
    hit_hdr = match_template_ncc(frame_u8, tpl_rw_hdr, roi_norm=(0.28, 0.25, 0.55, 0.44))
    if hit_hdr is not None and hit_hdr[2] >= 0.78:
        return (0.500, 0.655)

    step = 2 if H >= 720 else 1
    sub = frame_u8[::step, ::step, :]
    sh, sw, _ = sub.shape
    zx1, zx2 = int(sw * 0.36), int(sw * 0.64)
    zy1, zy2 = int(sh * 0.52), int(sh * 0.73)
    zone = sub[zy1:zy2, zx1:zx2]
    zr = zone[:, :, 0].astype(np.int16)
    zg = zone[:, :, 1].astype(np.int16)
    zb = zone[:, :, 2].astype(np.int16)

    orange = (zr > 185) & (zg > 90) & (zg < 195) & (zb < 70) & ((zr - zb) > 120)
    min_w, max_w = max(14, int(sw * 0.055)), int(sw * 0.22)
    min_h, max_h = max(6, int(sh * 0.030)), int(sh * 0.095)

    ys, xs = np.where(orange)
    if len(xs) < min_w * min_h * 0.45:
        return None

    visited = np.zeros_like(orange, dtype=bool)
    mh, mw = orange.shape
    best: Optional[Tuple[float, float, float]] = None
    for py, px in zip(ys[::3], xs[::3]):
        if visited[py, px]:
            continue
        stack = [(int(py), int(px))]
        visited[py, px] = True
        x0 = x1 = int(px)
        y0 = y1 = int(py)
        cnt = 0
        while stack:
            cy, cx = stack.pop()
            cnt += 1
            if cx < x0:
                x0 = cx
            if cx > x1:
                x1 = cx
            if cy < y0:
                y0 = cy
            if cy > y1:
                y1 = cy
            for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                if 0 <= ny < mh and 0 <= nx < mw and orange[ny, nx] and not visited[ny, nx]:
                    visited[ny, nx] = True
                    stack.append((ny, nx))
        bw = x1 - x0 + 1
        bh = y1 - y0 + 1
        if not (min_w <= bw <= max_w and min_h <= bh <= max_h):
            continue
        aspect = bw / max(1.0, float(bh))
        fill = cnt / max(1.0, float(bw * bh))
        if not (1.7 <= aspect <= 5.8 and fill >= 0.50):
            continue
        # Verify dark modal backing right above the button so bright Main City roofs never false-trigger
        above_y0 = max(0, zy1 + y0 - int(sh * 0.08))
        above_y1 = max(above_y0 + 2, zy1 + y0 - 2)
        above_patch = sub[above_y0:above_y1, zx1 + x0 : zx1 + x1 + 1]
        if float(above_patch.mean()) > 95.0:
            continue
        rx = (zx1 + (x0 + x1) * 0.5) / float(sw)
        ry = (zy1 + (y0 + y1) * 0.5) / float(sh)
        score = fill * cnt
        if best is None or score > best[2]:
            best = (round(rx, 4), round(ry, 4), score)

    return (best[0], best[1]) if best is not None else None
def inspect_signin_claim_button(frame_u8: np.ndarray) -> Tuple[bool, float]:
    """Inspect whether `领取签到奖励` inside an open `签到本` dialog is active/claimable or disabled gray.

    Returns `(is_claimable, p90_chroma)`.
    """
    if frame_u8 is None or frame_u8.ndim != 3:
        return (False, 0.0)
    H, W, _ = frame_u8.shape
    x1 = max(0, int(round(SIGNIN_CLAIM_INTERIOR_ROI[0] * W)))
    y1 = max(0, int(round(SIGNIN_CLAIM_INTERIOR_ROI[1] * H)))
    x2 = min(W, int(round(SIGNIN_CLAIM_INTERIOR_ROI[2] * W)))
    y2 = min(H, int(round(SIGNIN_CLAIM_INTERIOR_ROI[3] * H)))
    if y2 <= y1 or x2 <= x1:
        return (False, 0.0)

    patch = frame_u8[y1:y2, x1:x2]
    ptp = np.ptp(patch, axis=2).astype(np.float32)
    p90_chroma = float(np.percentile(ptp, 90))
    colored_frac = float((ptp >= 16.0).mean())
    is_claimable = (p90_chroma >= 14.0) or (colored_frac >= 0.12)
    return (is_claimable, round(p90_chroma, 2))


class SignInBookInspector:
    """Automates opening `签到本` in Main City, claiming 1..2 active rewards, and closing `签到本`."""

    def __init__(
        self,
        driver: AdbDriver,
        manifest: ServerManifest,
        *,
        stop_event: Optional[threading.Event] = None,
        on_log: Optional[Callable[[str], None]] = None,
        on_frame: Optional[Callable[[np.ndarray], None]] = None,
        step_delay_s: float = 0.90,
    ) -> None:
        self.driver = driver
        self.manifest = manifest
        self._stop_event = stop_event
        self._on_log = on_log
        self._on_frame = on_frame
        self._delay = max(0.01, float(step_delay_s))

    def _log(self, msg: str) -> None:
        if self._on_log is not None:
            try:
                self._on_log(f"[签到] {msg}")
            except Exception:
                pass

    def _sleep(self, sec: float) -> bool:
        if self._stop_event is not None:
            return not self._stop_event.wait(max(0.0, sec))
        time.sleep(max(0.0, sec))
        return True

    def _grab(self) -> Optional[np.ndarray]:
        f = self.driver.capture_frame()
        if f is not None and self._on_frame is not None:
            try:
                self._on_frame(f)
            except Exception:
                pass
        return f

    def run_signin_check(
        self,
        *,
        stage_label: str = "每日签到",
        max_claims: int = 2,
    ) -> SignInCheckReport:
        rep = SignInCheckReport()
        nav = self.manifest.nav_layout
        fallback_btn_xy = getattr(nav, "city_signin_book_xy", CITY_SIGNIN_BTN_FALLBACK_XY)
        claim_xy = getattr(nav, "signin_claim_btn_xy", SIGNIN_CLAIM_BTN_XY)
        close_xy = getattr(nav, "signin_close_x_xy", SIGNIN_CLOSE_X_XY)

        frame = self._grab()
        if frame is None:
            self._log(f"⚠ {stage_label}：无法获取画面")
            return rep

        # 1. Open `签到本` if not already open
        if not detect_signin_book_open(frame):
            for attempt in range(3):
                # Dismiss any unexpected centered popup blocking Main City icons
                kind, pop_xy = detect_settlement_or_popup(frame, "lobby")
                if kind == "modal_confirm" and pop_xy is not None:
                    self.driver.tap_norm(pop_xy[0], pop_xy[1])
                    if not self._sleep(self._delay * 0.8):
                        return rep
                    f_pop = self._grab()
                    if f_pop is not None:
                        frame = f_pop

                bx, by, bscore = find_city_signin_button(frame, fallback_xy=fallback_btn_xy)
                self._log(f"点击主城右上【签到本】({bx:.3f}, {by:.3f}, score={bscore:.2f}) · {stage_label}")
                self.driver.tap_norm(bx, by)
                if not self._sleep(self._delay):
                    return rep
                f_next = self._grab()
                if f_next is not None:
                    frame = f_next
                    if detect_signin_book_open(frame):
                        break

        if not detect_signin_book_open(frame):
            self._log(f"⚠ {stage_label}：未能打开【签到本】界面")
            return rep

        rep.opened = True

        # 2. Claim active `领取签到奖励` up to `max_claims` times (handles both single claim & double catch-up)
        for _ in range(max(1, int(max_claims))):
            claimable, chroma = inspect_signin_claim_button(frame)
            if not claimable:
                if rep.claims_clicked == 0:
                    rep.already_claimed = True
                    self._log(f"【签到本】按钮呈灰态 (chroma={chroma:.1f})，{stage_label}当前已领取完毕")
                break

            self._log(f"✓ 检测到【领取签到奖励】亮起可领 (chroma={chroma:.1f})，点击领取！")
            self.driver.tap_norm(*claim_xy)
            rep.claims_clicked += 1
            if not self._sleep(self._delay * 1.15):
                return rep

            f_after = self._grab()
            if f_after is None:
                break
            frame = f_after

            # Dismiss reward confirmation popup ("签到奖励 · 你获得了 · 确定")
            for _ in range(2):
                pop_xy = detect_reward_confirm_button(frame)
                if pop_xy is None:
                    kind, k_xy = detect_settlement_or_popup(frame, "lobby")
                    if kind == "modal_confirm":
                        pop_xy = k_xy
                if pop_xy is None:
                    break
                self._log(f"关闭【签到奖励】确定弹窗 ({pop_xy[0]:.3f}, {pop_xy[1]:.3f})")
                self.driver.tap_norm(pop_xy[0], pop_xy[1])
                if not self._sleep(self._delay * 0.85):
                    return rep
                f_after2 = self._grab()
                if f_after2 is not None:
                    frame = f_after2

            if not detect_signin_book_open(frame):
                rep.closed_cleanly = True
                return rep

        # 3. Close `签到本` cleanly via top-right cyan `X` (clearing any late-popping reward sub-modal first!)
        for _ in range(4):
            pop_xy = detect_reward_confirm_button(frame)
            if pop_xy is not None:
                self._log(f"关闭延迟弹出的奖励确认框 ({pop_xy[0]:.3f}, {pop_xy[1]:.3f})")
                self.driver.tap_norm(pop_xy[0], pop_xy[1])
                if not self._sleep(self._delay * 0.85):
                    return rep
                f_unblocked = self._grab()
                if f_unblocked is not None:
                    frame = f_unblocked

            if not detect_signin_book_open(frame):
                rep.closed_cleanly = True
                break
            self.driver.tap_norm(*close_xy)
            if not self._sleep(self._delay * 0.85):
                return rep
            f_closed = self._grab()
            if f_closed is not None:
                frame = f_closed
                if not detect_signin_book_open(frame) and detect_reward_confirm_button(frame) is None:
                    rep.closed_cleanly = True
                    break

        return rep
