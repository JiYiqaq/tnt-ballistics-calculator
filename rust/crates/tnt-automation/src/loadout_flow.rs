//! Pre-battle bag loadout inspector (`LoadoutInspector`): strips non-essential costumes
//! in AFK farm mode, verifies & auto-equips talisman (`禁忌血杯`), handheld weapon (`手持类`),
//! monocle (`探索镜片`), azure star (`蔚蓝之星`), or custom server templates.

use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map};
use tnt_ai::BattleDevice;
use tnt_core::server_registry::{EquipmentRule, ServerManifest};
use tnt_platform::frame::RgbFrame;
use tnt_vision::loadout::{
    BAG_CLOSE_X_XY, BAG_GRID_COLS, BAG_GRID_ROWS, BAG_HEADER_DISMISS_XY, BAG_PAGE_NEXT_XY,
    BAG_TAB_COSTUME_XY, BAG_TAB_TALISMAN_XY, BAG_TAB_WEAPON_XY, SLOT_EYEWEAR_XY, SLOT_FACE_XY,
    SLOT_WEAPON_XY, STRIP_ALWAYS_SLOTS,
};
use tnt_vision::{
    bag_grid_unchanged, detect_login_or_splash_screen, detect_room_matching_countdown,
    find_dock_bag_button, is_bag_content_ready, is_bag_open, is_cell_occupied,
    is_paperdoll_slot_occupied, is_room_or_hall_dock_screen, load_template_rgb, match_template_ncc,
    paperdoll_slots_changed,
};

use crate::daily_rewards::{detect_reward_confirm_button, detect_signin_book_open};
use crate::recorder::record_prebattle_event;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadoutCheckItemResult {
    pub key: String,
    pub label: String,
    pub satisfied: bool,
    pub action_taken: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadoutInspectionReport {
    pub bag_opened: bool,
    pub blocked_on_login: bool,
    pub results: Vec<LoadoutCheckItemResult>,
    pub stripped_slots: Vec<String>,
}

impl LoadoutInspectionReport {
    pub fn all_satisfied(&self) -> bool {
        self.results.iter().all(|r| r.satisfied)
    }

    pub fn missing_labels(&self) -> Vec<String> {
        self.results
            .iter()
            .filter(|r| !r.satisfied)
            .map(|r| r.label.clone())
            .collect()
    }
}

/// Automated visual inspector & equipper for pre-battle talisman, handheld weapon, and drop gear.
pub struct LoadoutInspector<'a, D: BattleDevice> {
    pub driver: &'a mut D,
    pub manifest: &'a ServerManifest,
    pub combat_mode: String,
    pub use_sniper_skill: bool,
    pub afk_turn_action: String,
    debug_dir: Option<PathBuf>,
    stop_flag: Option<Arc<AtomicBool>>,
    #[allow(clippy::type_complexity)]
    on_log: Option<Box<dyn FnMut(&str) + 'a>>,
    #[allow(clippy::type_complexity)]
    on_frame: Option<Box<dyn FnMut(&RgbFrame) + 'a>>,
    step_delay_s: f64,
    blocked_on_login: bool,
}

impl<'a, D: BattleDevice> LoadoutInspector<'a, D> {
    pub fn effective_rules_for_combat_mode(
        rules: &[EquipmentRule],
        combat_mode: &str,
        use_sniper_skill: bool,
        afk_turn_action: &str,
    ) -> Vec<EquipmentRule> {
        if combat_mode == "ballistic_ai" {
            return Vec::new();
        }
        rules
            .iter()
            .filter(|r| {
                r.enabled
                    && !(r.key == "handheld_weapon" && !use_sniper_skill)
                    && !(r.key == "forbidden_blood_chalice" && afk_turn_action != "self_damage")
            })
            .cloned()
            .collect()
    }

    pub fn new(
        driver: &'a mut D,
        manifest: &'a ServerManifest,
        combat_mode: &str,
        use_sniper_skill: bool,
        afk_turn_action: &str,
        step_delay_s: f64,
    ) -> Self {
        Self {
            driver,
            manifest,
            combat_mode: combat_mode.to_string(),
            use_sniper_skill,
            afk_turn_action: if afk_turn_action.is_empty() {
                "self_damage".to_string()
            } else {
                afk_turn_action.to_string()
            },
            debug_dir: None,
            stop_flag: None,
            on_log: None,
            on_frame: None,
            step_delay_s: step_delay_s.max(0.01),
            blocked_on_login: false,
        }
    }

    pub fn with_debug_dir(mut self, dir: Option<PathBuf>) -> Self {
        self.debug_dir = dir;
        self
    }

    pub fn with_stop_flag(mut self, flag: Arc<AtomicBool>) -> Self {
        self.stop_flag = Some(flag);
        self
    }

    pub fn with_on_log<F: FnMut(&str) + 'a>(mut self, f: F) -> Self {
        self.on_log = Some(Box::new(f));
        self
    }

    pub fn with_on_frame<F: FnMut(&RgbFrame) + 'a>(mut self, f: F) -> Self {
        self.on_frame = Some(Box::new(f));
        self
    }

    fn cancelled(&self) -> bool {
        self.stop_flag
            .as_ref()
            .is_some_and(|f| f.load(Ordering::Relaxed))
    }

    fn sleep_check(&self, sec: f64) -> bool {
        let deadline = Instant::now() + Duration::from_secs_f64(sec.max(0.0));
        while Instant::now() < deadline {
            if self.cancelled() {
                return false;
            }
            let rem = deadline.saturating_duration_since(Instant::now());
            thread::sleep(rem.min(Duration::from_millis(20)));
        }
        !self.cancelled()
    }

    fn log(&mut self, msg: &str) {
        if let Some(ref mut cb) = self.on_log {
            cb(msg);
        }
    }

    fn grab(&mut self) -> Option<RgbFrame> {
        let f = self.driver.capture_frame();
        if let (Some(ref fr), Some(ref mut cb)) = (&f, &mut self.on_frame) {
            cb(fr);
        }
        f
    }

    fn tap_and_wait(&mut self, rx: f64, ry: f64, wait_s: Option<f64>) -> Option<RgbFrame> {
        if self.cancelled() {
            return None;
        }
        self.driver.tap_norm(rx, ry);
        if !self.sleep_check(wait_s.unwrap_or(self.step_delay_s)) {
            return None;
        }
        self.grab()
    }

    fn dismiss_tooltip(&mut self) -> Option<RgbFrame> {
        self.tap_and_wait(
            BAG_HEADER_DISMISS_XY.0,
            BAG_HEADER_DISMISS_XY.1,
            Some(self.step_delay_s * 0.7),
        )
    }

    fn tap_equip_in_open_tooltip(&mut self, frame: &RgbFrame) -> bool {
        let Some(tpl) = load_template_rgb("assets/templates/common/btn_tooltip_equip.png") else {
            return false;
        };
        if let Some((rx, ry, sc)) =
            match_template_ncc(frame, &tpl, Some([0.00, 0.22, 0.98, 0.98]), 1080)
        {
            if sc >= 0.68 {
                let _ = self.tap_and_wait(rx, ry, None);
                return true;
            }
        }
        false
    }

    fn tap_unequip_in_open_tooltip(&mut self, frame: &RgbFrame) -> bool {
        let Some(tpl) = load_template_rgb("assets/templates/common/btn_tooltip_unequip.png") else {
            return false;
        };
        if let Some((rx, ry, sc)) =
            match_template_ncc(frame, &tpl, Some([0.00, 0.22, 0.98, 0.98]), 1080)
        {
            if sc >= 0.72 {
                let _ = self.tap_and_wait(rx, ry, None);
                return true;
            }
        }
        false
    }

    fn unequip_paperdoll_slot(
        &mut self,
        frame: RgbFrame,
        slot_name: &str,
        xy: (f64, f64),
        stripped_out: &mut Vec<String>,
    ) -> (bool, RgbFrame) {
        if !is_paperdoll_slot_occupied(&frame, xy.0, xy.1) {
            return (false, frame);
        }
        let Some(f_tip) = self.tap_and_wait(xy.0, xy.1, None) else {
            return (false, frame);
        };
        if self.tap_unequip_in_open_tooltip(&f_tip) {
            self.log(&format!("✓ 挂机轻装降血：已脱下【{slot_name}】装扮"));
            if !stripped_out.iter().any(|s| s == slot_name) {
                stripped_out.push(slot_name.to_string());
            }
            let mut f_after = self.grab().unwrap_or(frame);
            if is_paperdoll_slot_occupied(&f_after, xy.0, xy.1)
                && self.sleep_check((self.step_delay_s * 0.8).clamp(0.01, 0.45))
            {
                if let Some(f_re) = self.grab() {
                    f_after = f_re;
                }
            }
            return (true, f_after);
        }
        self.log(&format!(
            "⚠ 【{slot_name}】槽检测到装扮但未找到【脱卸】按钮，已跳过"
        ));
        record_prebattle_event(
            self.debug_dir.as_deref(),
            &format!("bag_unequip_miss_{slot_name}"),
            &format!("未找到【{slot_name}】脱卸按钮"),
            Some(&f_tip),
            None,
        );
        let f_clean = self.dismiss_tooltip().unwrap_or(frame);
        (false, f_clean)
    }

    fn strip_non_essential_costumes(
        &mut self,
        mut frame: RgbFrame,
        active_rule_keys: &HashSet<&str>,
        stripped_out: &mut Vec<String>,
    ) -> RgbFrame {
        let mut slots_to_strip: Vec<(&str, (f64, f64))> = STRIP_ALWAYS_SLOTS.to_vec();
        if !active_rule_keys.contains("azure_star") {
            slots_to_strip.push(("五官", SLOT_FACE_XY));
        }
        if !active_rule_keys.contains("monocle_lens") {
            slots_to_strip.push(("面饰", SLOT_EYEWEAR_XY));
        }
        let before_cnt = stripped_out.len();
        for (slot_name, xy) in slots_to_strip {
            if self.cancelled() {
                break;
            }
            let (_, next_f) = self.unequip_paperdoll_slot(frame, slot_name, xy, stripped_out);
            frame = next_f;
        }
        if !self.cancelled() && stripped_out.len() == before_cnt {
            self.log("✓ 挂机轻装核对：常规装扮槽均已清空");
        }
        frame
    }

    fn wait_bag_content_ready(&mut self, mut cur: RgbFrame) -> RgbFrame {
        let poll_s = (self.step_delay_s * 0.7).clamp(0.01, 0.40);
        let mut logged_wait = false;
        for _ in 0..12 {
            if self.cancelled() || is_bag_content_ready(&cur) {
                break;
            }
            if !logged_wait {
                self.log("检测到【我的背包】窗口刚打开，等待装扮与物品数据加载...");
                logged_wait = true;
            }
            if !self.sleep_check(poll_s) {
                return cur;
            }
            if let Some(f_next) = self.grab() {
                cur = f_next;
            }
        }
        let settle_s = (self.step_delay_s * 0.6).clamp(0.01, 0.35);
        for _ in 0..2 {
            if self.cancelled() || !self.sleep_check(settle_s) {
                break;
            }
            let Some(f_settle) = self.grab() else {
                break;
            };
            let changed = paperdoll_slots_changed(&cur, &f_settle);
            cur = f_settle;
            if !changed {
                break;
            }
        }
        cur
    }

    pub fn ensure_bag_open(&mut self) -> Option<RgbFrame> {
        self.blocked_on_login = false;
        let mut frame = self.grab()?;
        let ls0 = detect_login_or_splash_screen(&frame);
        if ls0 != "none" {
            self.blocked_on_login = true;
            self.log(&format!(
                "⚠ 当前停留在开屏/登录界面 ({ls0})，尚未登录进服，取消打开【我的背包】"
            ));
            return None;
        }
        if is_bag_open(&frame) {
            frame = self.wait_bag_content_ready(frame);
            return Some(self.dismiss_tooltip().unwrap_or(frame));
        }

        let nav = &self.manifest.nav_layout;
        let close_signin_xy = (nav.signin_close_x_xy[0], nav.signin_close_x_xy[1]);
        let city_bag_xy = (nav.dock_bag_xy[0], nav.dock_bag_xy[1]);
        let room_bag_xy = (nav.room_dock_bag_xy[0], nav.room_dock_bag_xy[1]);

        for attempt in 0..4 {
            let ls_cur = detect_login_or_splash_screen(&frame);
            if ls_cur != "none" {
                self.blocked_on_login = true;
                self.log(&format!(
                    "⚠ 检测到画面停留在开屏/登录界面 ({ls_cur})，停止尝试打开【我的背包】"
                ));
                return None;
            }
            if detect_room_matching_countdown(&frame).0 {
                self.log("开背包前先取消房间匹配倒计时...");
                if let Some(f_c) = self.tap_and_wait(0.892, 0.665, None) {
                    frame = f_c;
                }
            }
            if let Some((px, py)) = detect_reward_confirm_button(&frame) {
                self.log(&format!("开背包前先关闭阻塞弹窗 ({px:.3}, {py:.3})..."));
                if let Some(f_p) = self.tap_and_wait(px, py, None) {
                    frame = f_p;
                }
            }
            if detect_signin_book_open(&frame) {
                self.log("开背包前先关闭未退出的【签到本】窗口...");
                if let Some(f_cl) = self.tap_and_wait(close_signin_xy.0, close_signin_xy.1, None) {
                    frame = f_cl;
                }
            }

            let bag_xy = if let Some(det_xy) = find_dock_bag_button(&frame) {
                det_xy
            } else {
                let in_rh = is_room_or_hall_dock_screen(&frame);
                let (prim, sec) = if in_rh {
                    (room_bag_xy, city_bag_xy)
                } else {
                    (city_bag_xy, room_bag_xy)
                };
                if attempt % 2 == 0 { prim } else { sec }
            };

            self.log(&format!(
                "正在打开【我的背包】进行战前装备核对 ({:.3}, {:.3})...",
                bag_xy.0, bag_xy.1
            ));
            if let Some(f2) =
                self.tap_and_wait(bag_xy.0, bag_xy.1, Some((self.step_delay_s * 1.4).max(0.02)))
            {
                frame = f2;
                if is_bag_open(&frame) {
                    return Some(self.wait_bag_content_ready(frame));
                }
            }
        }
        None
    }

    pub fn close_bag(&mut self) {
        if let Some(frame) = self.grab() {
            if is_bag_open(&frame) {
                let _ = self.dismiss_tooltip();
                let _ = self.tap_and_wait(BAG_CLOSE_X_XY.0, BAG_CLOSE_X_XY.1, None);
            }
        }
    }

    fn ensure_chalice(&mut self, frame: &RgbFrame, rule: &EquipmentRule) -> LoadoutCheckItemResult {
        let Some(tpl) = load_template_rgb("assets/templates/common/slot_chalice_inner.png") else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_template".to_string(),
            };
        };
        if let Some((_, _, sc)) =
            match_template_ncc(frame, &tpl, Some([0.155, 0.640, 0.235, 0.755]), 1080)
        {
            if sc >= 0.70 {
                self.log(&format!(
                    "✓ 战前核对通过：{} 已穿戴 (匹配度 {sc:.2})",
                    rule.label
                ));
                return LoadoutCheckItemResult {
                    key: rule.key.clone(),
                    label: rule.label.clone(),
                    satisfied: true,
                    action_taken: "already_equipped".to_string(),
                };
            }
        }

        self.log(&format!(
            "○ 未检测到已装备【{}】，切换【宝物】栏自动查找穿戴...",
            rule.label
        ));
        let Some(mut f_tab) = self.tap_and_wait(BAG_TAB_TALISMAN_XY.0, BAG_TAB_TALISMAN_XY.1, None)
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_in_bag".to_string(),
            };
        };

        for page in 0..3 {
            if let Some((gx, gy, sc)) =
                match_template_ncc(&f_tab, &tpl, Some([0.47, 0.20, 0.85, 0.85]), 1080)
            {
                if sc >= 0.66 {
                    if let Some(f_tip) = self.tap_and_wait(gx, gy, None) {
                        if self.tap_equip_in_open_tooltip(&f_tip) {
                            self.log(&format!("✓ 已从背包自动穿戴：{}", rule.label));
                            return LoadoutCheckItemResult {
                                key: rule.key.clone(),
                                label: rule.label.clone(),
                                satisfied: true,
                                action_taken: "auto_equipped".to_string(),
                            };
                        }
                    }
                    let _ = self.dismiss_tooltip();
                }
            }
            if page < 2 {
                let Some(f_next) =
                    self.tap_and_wait(BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1, None)
                else {
                    break;
                };
                if bag_grid_unchanged(&f_tab, &f_next) {
                    break;
                }
                f_tab = f_next;
            }
        }
        self.log(&format!("⚠ 背包中未找到【{}】", rule.label));
        LoadoutCheckItemResult {
            key: rule.key.clone(),
            label: rule.label.clone(),
            satisfied: false,
            action_taken: "missing_in_bag".to_string(),
        }
    }

    fn ensure_handheld_weapon(
        &mut self,
        frame: &RgbFrame,
        rule: &EquipmentRule,
    ) -> LoadoutCheckItemResult {
        let Some(glyph) = load_template_rgb("assets/templates/common/glyph_weapon_handheld.png")
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_template".to_string(),
            };
        };
        if is_cell_occupied(frame, SLOT_WEAPON_XY.0, SLOT_WEAPON_XY.1) {
            if let Some(f_tip) = self.tap_and_wait(SLOT_WEAPON_XY.0, SLOT_WEAPON_XY.1, None) {
                let hit = match_template_ncc(&f_tip, &glyph, Some([0.28, 0.16, 0.70, 0.70]), 1080);
                let _ = self.dismiss_tooltip();
                if let Some((_, _, sc)) = hit {
                    if sc >= 0.72 {
                        self.log(&format!(
                            "✓ 战前核对通过：当前武器确认为【手持类】 (匹配度 {sc:.2})"
                        ));
                        return LoadoutCheckItemResult {
                            key: rule.key.clone(),
                            label: rule.label.clone(),
                            satisfied: true,
                            action_taken: "already_equipped".to_string(),
                        };
                    }
                }
            }
        }

        self.log("○ 当前未装备手持类武器，切换【武器】栏自动检索手持类武器...");
        let Some(mut f_tab) = self.tap_and_wait(BAG_TAB_WEAPON_XY.0, BAG_TAB_WEAPON_XY.1, None)
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_in_bag".to_string(),
            };
        };

        for page in 0..3 {
            for &r_y in &BAG_GRID_ROWS {
                for &c_x in &BAG_GRID_COLS {
                    if !is_cell_occupied(&f_tab, c_x, r_y) {
                        continue;
                    }
                    let Some(f_tip) = self.tap_and_wait(c_x, r_y, None) else {
                        continue;
                    };
                    if let Some((_, _, sc)) =
                        match_template_ncc(&f_tip, &glyph, Some([0.00, 0.12, 0.96, 0.84]), 1080)
                    {
                        if sc >= 0.72 && self.tap_equip_in_open_tooltip(&f_tip) {
                            self.log("✓ 已自动切换并穿戴【手持类武器】（神枪手可用）");
                            return LoadoutCheckItemResult {
                                key: rule.key.clone(),
                                label: rule.label.clone(),
                                satisfied: true,
                                action_taken: "auto_equipped".to_string(),
                            };
                        }
                    }
                    if let Some(f_clean) = self.dismiss_tooltip() {
                        f_tab = f_clean;
                    }
                }
            }
            if page < 2 {
                let Some(f_next) =
                    self.tap_and_wait(BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1, None)
                else {
                    break;
                };
                if bag_grid_unchanged(&f_tab, &f_next) {
                    break;
                }
                f_tab = f_next;
            }
        }
        self.log("⚠ 背包武器栏未检索到可用的【手持类武器】");
        LoadoutCheckItemResult {
            key: rule.key.clone(),
            label: rule.label.clone(),
            satisfied: false,
            action_taken: "missing_in_bag".to_string(),
        }
    }

    fn ensure_monocle(
        &mut self,
        mut frame: RgbFrame,
        rule: &EquipmentRule,
        stripped_out: &mut Vec<String>,
    ) -> LoadoutCheckItemResult {
        let Some(icon_tpl) = load_template_rgb("assets/templates/common/slot_monocle_inner.png")
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_template".to_string(),
            };
        };
        let title_tpl = load_template_rgb("assets/templates/common/title_monocle.png");

        if let Some((_, _, sc)) =
            match_template_ncc(&frame, &icon_tpl, Some([0.395, 0.325, 0.468, 0.430]), 1080)
        {
            if sc >= 0.72 {
                self.log(&format!(
                    "✓ 战前核对通过：{} 已穿戴 (匹配度 {sc:.2})",
                    rule.label
                ));
                return LoadoutCheckItemResult {
                    key: rule.key.clone(),
                    label: rule.label.clone(),
                    satisfied: true,
                    action_taken: "already_equipped".to_string(),
                };
            }
        }

        if is_paperdoll_slot_occupied(&frame, SLOT_EYEWEAR_XY.0, SLOT_EYEWEAR_XY.1) {
            let (_, f_new) =
                self.unequip_paperdoll_slot(frame, "面饰", SLOT_EYEWEAR_XY, stripped_out);
            frame = f_new;
        }
        let _ = frame;

        self.log(&format!(
            "○ 未穿戴【{}】，切换【装扮】栏自动穿戴...",
            rule.label
        ));
        let Some(mut f_tab) = self.tap_and_wait(BAG_TAB_COSTUME_XY.0, BAG_TAB_COSTUME_XY.1, None)
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_in_bag".to_string(),
            };
        };

        let mut best_grid_sc = 0.0f64;
        for page in 0..3 {
            if let Some((gx, gy, sc)) =
                match_template_ncc(&f_tab, &icon_tpl, Some([0.47, 0.20, 0.85, 0.85]), 1080)
            {
                best_grid_sc = best_grid_sc.max(sc);
                if sc >= 0.64 {
                    if let Some(f_tip) = self.tap_and_wait(gx, gy, None) {
                        let title_ok = match title_tpl.as_ref() {
                            Some(tt) => {
                                match_template_ncc(&f_tip, tt, Some([0.00, 0.10, 0.96, 0.80]), 1080)
                                    .is_none_or(|(_, _, tsc)| tsc >= 0.66)
                            }
                            None => true,
                        };
                        if title_ok && self.tap_equip_in_open_tooltip(&f_tip) {
                            self.log(&format!("✓ 已从背包自动穿戴：{}", rule.label));
                            return LoadoutCheckItemResult {
                                key: rule.key.clone(),
                                label: rule.label.clone(),
                                satisfied: true,
                                action_taken: "auto_equipped".to_string(),
                            };
                        }
                    }
                    if let Some(f_clean) = self.dismiss_tooltip() {
                        f_tab = f_clean;
                    }
                }
            }
            if page < 2 {
                let Some(f_next) =
                    self.tap_and_wait(BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1, None)
                else {
                    break;
                };
                if bag_grid_unchanged(&f_tab, &f_next) {
                    break;
                }
                f_tab = f_next;
            }
        }
        self.log(&format!(
            "⚠ 背包中未找到【{}】（最高图标匹配 {best_grid_sc:.2}，可能今日镜片已耗尽或未购买）",
            rule.label
        ));
        LoadoutCheckItemResult {
            key: rule.key.clone(),
            label: rule.label.clone(),
            satisfied: false,
            action_taken: "missing_in_bag".to_string(),
        }
    }

    fn ensure_azure_star(
        &mut self,
        frame: &RgbFrame,
        rule: &EquipmentRule,
        stripped_out: &mut Vec<String>,
    ) -> LoadoutCheckItemResult {
        let Some(icon_tpl) = load_template_rgb("assets/templates/common/slot_azure_star_inner.png")
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_template".to_string(),
            };
        };
        let Some(title_tpl) = load_template_rgb("assets/templates/common/title_azure_star.png")
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_template".to_string(),
            };
        };

        if is_paperdoll_slot_occupied(frame, SLOT_FACE_XY.0, SLOT_FACE_XY.1) {
            if let Some(f_tip) = self.tap_and_wait(SLOT_FACE_XY.0, SLOT_FACE_XY.1, None) {
                if let Some((_, _, sc)) =
                    match_template_ncc(&f_tip, &title_tpl, Some([0.34, 0.12, 0.76, 0.48]), 1080)
                {
                    if sc >= 0.72 {
                        let _ = self.dismiss_tooltip();
                        self.log(&format!(
                            "✓ 战前核对通过：{} 已穿戴 (匹配度 {sc:.2})",
                            rule.label
                        ));
                        return LoadoutCheckItemResult {
                            key: rule.key.clone(),
                            label: rule.label.clone(),
                            satisfied: true,
                            action_taken: "already_equipped".to_string(),
                        };
                    }
                }
                if self.tap_unequip_in_open_tooltip(&f_tip) {
                    self.log("✓ 挂机轻装降血：已脱下【五官】非蔚蓝之星装扮");
                    if !stripped_out.iter().any(|s| s == "五官") {
                        stripped_out.push("五官".to_string());
                    }
                } else {
                    let _ = self.dismiss_tooltip();
                }
            }
        }

        self.log(&format!(
            "○ 未穿戴【{}】，切换【装扮】栏自动查找穿戴...",
            rule.label
        ));
        let Some(mut f_tab) = self.tap_and_wait(BAG_TAB_COSTUME_XY.0, BAG_TAB_COSTUME_XY.1, None)
        else {
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_in_bag".to_string(),
            };
        };

        for page in 0..3 {
            let mut candidates: Vec<(f64, f64, f64)> = Vec::new();
            for &r_y in &BAG_GRID_ROWS {
                for &c_x in &BAG_GRID_COLS {
                    if !is_cell_occupied(&f_tab, c_x, r_y) {
                        continue;
                    }
                    let cell_roi = [c_x - 0.032, r_y - 0.055, c_x + 0.032, r_y + 0.055];
                    let score = match_template_ncc(&f_tab, &icon_tpl, Some(cell_roi), 1080)
                        .map_or(0.0, |(_, _, s)| s);
                    if score >= 0.55 {
                        candidates.push((score, c_x, r_y));
                    }
                }
            }
            candidates.sort_by(|a, b| b.0.total_cmp(&a.0));
            for &(_, c_x, r_y) in candidates.iter().take(6) {
                let Some(f_tip) = self.tap_and_wait(c_x, r_y, None) else {
                    continue;
                };
                if let Some((_, _, sc)) =
                    match_template_ncc(&f_tip, &title_tpl, Some([0.00, 0.10, 0.96, 0.80]), 1080)
                {
                    if sc >= 0.70 && self.tap_equip_in_open_tooltip(&f_tip) {
                        self.log(&format!("✓ 已从背包自动穿戴：{}", rule.label));
                        return LoadoutCheckItemResult {
                            key: rule.key.clone(),
                            label: rule.label.clone(),
                            satisfied: true,
                            action_taken: "auto_equipped".to_string(),
                        };
                    }
                }
                if let Some(f_clean) = self.dismiss_tooltip() {
                    f_tab = f_clean;
                }
            }
            if page < 2 {
                let Some(f_next) =
                    self.tap_and_wait(BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1, None)
                else {
                    break;
                };
                if bag_grid_unchanged(&f_tab, &f_next) {
                    break;
                }
                f_tab = f_next;
            }
        }
        self.log(&format!(
            "⚠ 背包中未找到【{}】（可能今日蔚蓝之星已耗尽或未购买）",
            rule.label
        ));
        LoadoutCheckItemResult {
            key: rule.key.clone(),
            label: rule.label.clone(),
            satisfied: false,
            action_taken: "missing_in_bag".to_string(),
        }
    }

    fn ensure_custom_template_rule(
        &mut self,
        frame: &RgbFrame,
        rule: &EquipmentRule,
    ) -> LoadoutCheckItemResult {
        let Some(tpl) = load_template_rgb(&rule.template_relpath) else {
            self.log(&format!(
                "⚠ 自定义装备【{}】尚未绑定图标模板，跳过核对",
                rule.label
            ));
            return LoadoutCheckItemResult {
                key: rule.key.clone(),
                label: rule.label.clone(),
                satisfied: false,
                action_taken: "missing_in_bag".to_string(),
            };
        };

        if let Some((_, _, sc)) =
            match_template_ncc(frame, &tpl, Some([0.15, 0.21, 0.48, 0.76]), 1080)
        {
            if sc >= 0.72 {
                self.log(&format!("✓ 战前核对通过：{} 已穿戴", rule.label));
                return LoadoutCheckItemResult {
                    key: rule.key.clone(),
                    label: rule.label.clone(),
                    satisfied: true,
                    action_taken: "already_equipped".to_string(),
                };
            }
        }

        let tab_xy = match rule.slot_category.as_str() {
            "talisman" => BAG_TAB_TALISMAN_XY,
            "weapon" => BAG_TAB_WEAPON_XY,
            _ => BAG_TAB_COSTUME_XY,
        };
        if let Some(mut f_tab) = self.tap_and_wait(tab_xy.0, tab_xy.1, None) {
            for page in 0..3 {
                if let Some((gx, gy, sc)) =
                    match_template_ncc(&f_tab, &tpl, Some([0.47, 0.20, 0.85, 0.85]), 1080)
                {
                    if sc >= 0.68 {
                        if let Some(f_tip) = self.tap_and_wait(gx, gy, None) {
                            if self.tap_equip_in_open_tooltip(&f_tip) {
                                self.log(&format!("✓ 已自动穿戴自定义装备：{}", rule.label));
                                return LoadoutCheckItemResult {
                                    key: rule.key.clone(),
                                    label: rule.label.clone(),
                                    satisfied: true,
                                    action_taken: "auto_equipped".to_string(),
                                };
                            }
                        }
                        if let Some(f_clean) = self.dismiss_tooltip() {
                            f_tab = f_clean;
                        }
                    }
                }
                if page < 2 {
                    let Some(f_next) =
                        self.tap_and_wait(BAG_PAGE_NEXT_XY.0, BAG_PAGE_NEXT_XY.1, None)
                    else {
                        break;
                    };
                    if bag_grid_unchanged(&f_tab, &f_next) {
                        break;
                    }
                    f_tab = f_next;
                }
            }
        }
        self.log(&format!("⚠ 背包中未找到自定义装备【{}】", rule.label));
        LoadoutCheckItemResult {
            key: rule.key.clone(),
            label: rule.label.clone(),
            satisfied: false,
            action_taken: "missing_in_bag".to_string(),
        }
    }

    pub fn inspect_and_equip_all(&mut self) -> LoadoutInspectionReport {
        let active_rules = Self::effective_rules_for_combat_mode(
            &self.manifest.required_equipments,
            &self.combat_mode,
            self.use_sniper_skill,
            &self.afk_turn_action,
        );
        let mut report = LoadoutInspectionReport::default();
        if active_rules.is_empty() {
            self.log("当前战斗模式无需强制更换装备，保留角色现有主力装");
            return report;
        }

        let Some(mut frame) = self.ensure_bag_open() else {
            report.blocked_on_login = self.blocked_on_login;
            let f_snap = self.grab();
            record_prebattle_event(
                self.debug_dir.as_deref(),
                if self.blocked_on_login {
                    "bag_blocked_on_login"
                } else {
                    "bag_open_failed"
                },
                &if self.blocked_on_login {
                    format!("{} 停留在登录/开屏界面，无法打开背包", self.manifest.name)
                } else {
                    format!("{} 未能打开我的背包", self.manifest.name)
                },
                f_snap.as_ref(),
                None,
            );
            for r in active_rules {
                report.results.push(LoadoutCheckItemResult {
                    key: r.key,
                    label: r.label,
                    satisfied: false,
                    action_taken: "bag_open_failed".to_string(),
                });
            }
            return report;
        };

        report.bag_opened = true;
        let active_keys: HashSet<&str> = active_rules.iter().map(|r| r.key.as_str()).collect();
        frame = self.strip_non_essential_costumes(frame, &active_keys, &mut report.stripped_slots);

        for rule in &active_rules {
            if self.cancelled() {
                break;
            }
            let cur = self.grab().unwrap_or_else(|| frame.clone());
            let res = match rule.key.as_str() {
                "forbidden_blood_chalice" => self.ensure_chalice(&cur, rule),
                "handheld_weapon" => self.ensure_handheld_weapon(&cur, rule),
                "monocle_lens" => self.ensure_monocle(cur.clone(), rule, &mut report.stripped_slots),
                "azure_star" => self.ensure_azure_star(&cur, rule, &mut report.stripped_slots),
                _ => self.ensure_custom_template_rule(&cur, rule),
            };
            if !res.satisfied {
                let f_miss = self.grab().unwrap_or(cur);
                let mut ex = Map::new();
                ex.insert("server".to_string(), json!(self.manifest.server_id));
                ex.insert("rule_key".to_string(), json!(rule.key));
                record_prebattle_event(
                    self.debug_dir.as_deref(),
                    &format!("bag_missing_{}", rule.key),
                    &format!("未找齐装备：{} ({})", rule.label, res.action_taken),
                    Some(&f_miss),
                    Some(&ex),
                );
            }
            report.results.push(res);
        }

        if !self.cancelled() {
            self.close_bag();
        }
        report
    }
}
