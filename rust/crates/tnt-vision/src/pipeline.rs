//! Full battle-frame analysis pipeline, in-world HP bar fusion, team rebinding,
//! two-stage tall-minimap fallback, and `TemporalSmoother`.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::hud::{InWorldHpBar, TALL_MINIMAP_ROI};
use crate::image_ops::{median_f64, resize_rgb_aa, Mask2D, RgbF32};
use crate::minimap::{
    build_terrain_and_ceiling_masks, detect_border_merged_dot, detect_minimap_bounds_ex,
    detect_minimap_dots, detect_viewport_box, DotCandidate, MinimapTerrainCache, CANON_MM_H,
};
use crate::scene::{
    classify_game_scene, classify_rois_scene, detect_pass_button, infer_self_team,
    SceneClassification, SCENE_BATTLE, SCENE_UNKNOWN,
};
use crate::wind::detect_wind;
use crate::{MINIMAP_ROI, PASS_ROI, WIND_ROI};

/// Structured recognition result from one battle viewport frame.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FrameDetection {
    pub box_rect: Option<[f64; 4]>,
    pub box_color: Option<String>,
    pub box_width: Option<f64>,
    pub box_height: Option<f64>,
    pub viewport_aspect: Option<f64>,
    pub minimap_bounds: Option<(usize, usize, usize, usize)>,
    pub bezel_quality: f64,
    #[serde(skip)]
    pub terrain_mask: Option<Mask2D>,
    #[serde(skip)]
    pub ceiling_mask: Option<Mask2D>,
    pub terrain_source: String,
    pub terrain_scale: f64,
    pub blue_dots: Vec<DotCandidate>,
    pub red_dots: Vec<DotCandidate>,
    pub self_dot: Option<DotCandidate>,
    pub enemy_dot: Option<DotCandidate>,
    pub enemy_count: usize,
    pub enemy_index: usize,

    pub scene: String,
    pub scene_confidence: f64,
    pub scene_cues: BTreeMap<String, f64>,

    pub pass_visible: Option<bool>,
    pub inferred_team: Option<String>,
    pub inferred_team_tier: u8,

    pub dx: Option<f64>,
    pub dy: Option<f64>,
    pub facing: Option<i32>,

    pub wind_dir: Option<i32>,
    pub wind_mag: Option<f64>,
    pub wind_conf: f64,
    pub wind_arrow_rect: Option<(usize, usize, usize, usize)>,

    pub used_tall_minimap: bool,
    pub border_dot_rescued: bool,
    pub dial_facing: Option<i32>,
    pub dial_angle_deg: Option<f64>,
    pub dial_sector_min: Option<f64>,
    pub dial_sector_max: Option<f64>,
    pub dial_confidence: f64,
    pub turn_countdown_active: Option<bool>,
    pub chat_open: bool,
    pub battle_info_rows_count: usize,
    pub alive_blue: Option<usize>,
    pub alive_red: Option<usize>,
    pub inworld_fusion_source: String,
    pub inworld_self_norm: Option<(f64, f64)>,
    pub inworld_enemy_norm: Option<(f64, f64)>,
    pub power_fill: f64,
    pub power_mark: Option<f64>,
    pub sub_scene: String,
}

impl Default for FrameDetection {
    fn default() -> Self {
        Self {
            box_rect: None,
            box_color: None,
            box_width: None,
            box_height: None,
            viewport_aspect: None,
            minimap_bounds: None,
            bezel_quality: 0.0,
            terrain_mask: None,
            ceiling_mask: None,
            terrain_source: String::new(),
            terrain_scale: 1.0,
            blue_dots: Vec::new(),
            red_dots: Vec::new(),
            self_dot: None,
            enemy_dot: None,
            enemy_count: 0,
            enemy_index: 0,
            scene: SCENE_UNKNOWN.to_string(),
            scene_confidence: 0.0,
            scene_cues: BTreeMap::new(),
            pass_visible: None,
            inferred_team: None,
            inferred_team_tier: 0,
            dx: None,
            dy: None,
            facing: None,
            wind_dir: None,
            wind_mag: None,
            wind_conf: 0.0,
            wind_arrow_rect: None,
            used_tall_minimap: false,
            border_dot_rescued: false,
            dial_facing: None,
            dial_angle_deg: None,
            dial_sector_min: None,
            dial_sector_max: None,
            dial_confidence: 0.0,
            turn_countdown_active: None,
            chat_open: false,
            battle_info_rows_count: 0,
            alive_blue: None,
            alive_red: None,
            inworld_fusion_source: String::new(),
            inworld_self_norm: None,
            inworld_enemy_norm: None,
            power_fill: 0.0,
            power_mark: None,
            sub_scene: String::new(),
        }
    }
}

/// Parameters controlling `analyze_rois`.
#[derive(Debug, Clone)]
pub struct AnalyzeRoisOptions<'a> {
    pub units_per_screen: f64,
    pub self_team: &'a str,
    pub enemy_index: usize,
    pub fallback_box_w: Option<f64>,
    pub viewport_aspect: Option<f64>,
    pub pass_rgb: Option<&'a RgbF32>,
    pub scene_cls: Option<SceneClassification>,
    pub roi_h_frac: f64,
    pub alive_counts: Option<(usize, usize)>,
    pub inworld_blue: Option<&'a InWorldHpBar>,
    pub inworld_red: Option<&'a InWorldHpBar>,
    pub terrain_cache: Option<&'a MinimapTerrainCache>,
    pub skip_terrain: bool,
}

impl Default for AnalyzeRoisOptions<'_> {
    fn default() -> Self {
        Self {
            units_per_screen: 12.0,
            self_team: "blue",
            enemy_index: 0,
            fallback_box_w: None,
            viewport_aspect: None,
            pass_rgb: None,
            scene_cls: None,
            roi_h_frac: 0.31,
            alive_counts: None,
            inworld_blue: None,
            inworld_red: None,
            terrain_cache: None,
            skip_terrain: false,
        }
    }
}

fn recompute_geometry_from_dots(det: &mut FrameDetection, units_per_screen: f64) {
    if let (Some(sd), Some(ed), Some(bw)) =
        (det.self_dot.as_ref(), det.enemy_dot.as_ref(), det.box_width)
    {
        if bw > 20.0 {
            let dx_px = ed.x - sd.x;
            let dy_px = sd.y - ed.y;
            det.facing = Some(if dx_px >= 0.0 { 1 } else { -1 });
            let ppu_x = bw / units_per_screen.max(1.0);
            let mut ppu_y = ppu_x;
            if let (Some(bh), Some(va)) = (det.box_height, det.viewport_aspect) {
                if bh > 12.0 && (1.1..=2.6).contains(&va) {
                    let cand = bh / (units_per_screen / va).max(1.0);
                    if (0.55 * ppu_x..=1.50 * ppu_x).contains(&cand) {
                        ppu_y = cand;
                    }
                }
            }
            det.dx = Some(dx_px.abs() / ppu_x);
            det.dy = Some(dy_px / ppu_y);
            return;
        }
    }
    det.dx = None;
    det.dy = None;
    det.facing = None;
}

/// Analyze pre-cropped minimap and wind RGB float32 `[0, 1]` patches directly.
pub fn analyze_rois(
    mm_rgb: &RgbF32,
    wind_rgb: &RgbF32,
    opts: &AnalyzeRoisOptions<'_>,
) -> FrameDetection {
    let mut det = FrameDetection {
        viewport_aspect: opts.viewport_aspect,
        ..Default::default()
    };

    let mm_h = mm_rgb.height;
    let mm_w = mm_rgb.width;
    let (mm_box_owned, box_scale) = if mm_h > 380 && mm_w >= 50 {
        let bs = 340.0 / mm_h as f64;
        (
            Some(resize_rgb_aa(
                mm_rgb,
                340,
                ((mm_w as f64 * bs).round() as usize).max(50),
            )),
            bs,
        )
    } else {
        (None, 1.0)
    };
    let mm_box = mm_box_owned.as_ref().unwrap_or(mm_rgb);
    let inv_box = 1.0 / box_scale;

    let hint_col = opts.terrain_cache.and_then(|c| c.last_box_color());
    let (box_hi, mut box_color) = detect_viewport_box(mm_box, hint_col.as_deref());
    if let Some(cache) = opts.terrain_cache {
        if box_color.is_some() {
            cache.set_last_box_color(box_color.clone());
        }
    }
    let mut box_orig = box_hi.map(|b| [b[0] * inv_box, b[1] * inv_box, b[2] * inv_box, b[3] * inv_box]);

    let mut b_orig = None;
    if mm_h >= 40 && mm_w >= 50 {
        let (bo, bq) = detect_minimap_bounds_ex(mm_rgb, box_orig);
        b_orig = Some(bo);
        det.minimap_bounds = Some(bo);
        det.bezel_quality = bq;
    }

    if let (Some(bo), Some((mx1, my1, mx2, my2))) = (box_orig, b_orig) {
        let mm_inner_w = (mx2.saturating_sub(mx1) as f64).max(1.0);
        let mm_inner_h = (my2.saturating_sub(my1) as f64).max(1.0);
        let bw_o = bo[2] - bo[0];
        let bh_o = bo[3] - bo[1];
        let is_full_cyan = box_color.as_deref() == Some("cyan")
            && bw_o >= mm_inner_w * 0.93
            && bh_o >= mm_inner_h * 0.90;
        if bw_o < mm_inner_w * 0.22
            || bo[0] < (mx1 as f64) - 10.0
            || bo[2] > (mx2 as f64) + 12.0
            || bo[3] > (my2 as f64) + 12.0
            || is_full_cyan
        {
            box_orig = None;
            box_color = None;
        }
    }

    let (mm_work_owned, mm_scale) = if mm_h >= 40 && mm_w >= 50 && mm_h.abs_diff(CANON_MM_H) > 12 {
        let ms = CANON_MM_H as f64 / mm_h as f64;
        (
            Some(resize_rgb_aa(
                mm_rgb,
                CANON_MM_H,
                ((mm_w as f64 * ms).round() as usize).max(40),
            )),
            ms,
        )
    } else {
        (None, 1.0)
    };
    let mm_work = mm_work_owned.as_ref().unwrap_or(mm_rgb);
    let inv_mm = 1.0 / mm_scale;

    det.box_color = box_color.clone();
    let mut box_work = None;
    let box_w_work = if let Some(bo) = box_orig {
        det.box_rect = Some(bo);
        det.box_width = Some(bo[2] - bo[0]);
        det.box_height = Some(bo[3] - bo[1]);
        let bw_k = [
            bo[0] * mm_scale,
            bo[1] * mm_scale,
            bo[2] * mm_scale,
            bo[3] * mm_scale,
        ];
        box_work = Some(bw_k);
        bw_k[2] - bw_k[0]
    } else if let Some(fbw) = opts.fallback_box_w {
        if fbw > 20.0 {
            det.box_width = Some(fbw);
            fbw * mm_scale
        } else {
            (mm_work.width as f64 * 0.45).max(40.0)
        }
    } else {
        (mm_work.width as f64 * 0.45).max(40.0)
    };

    let scale_bounds =
        |bo: (usize, usize, usize, usize), sc: f64, tw: usize, th: usize| -> (usize, usize, usize, usize) {
            (
                ((bo.0 as f64 * sc).round() as usize).min(tw.saturating_sub(2)),
                ((bo.1 as f64 * sc).round() as usize).min(th.saturating_sub(2)),
                ((bo.2 as f64 * sc).round() as usize)
                    .max(1)
                    .min(tw.saturating_sub(1)),
                ((bo.3 as f64 * sc).round() as usize)
                    .max(1)
                    .min(th.saturating_sub(1)),
            )
        };
    let b_work = b_orig.map(|bo| scale_bounds(bo, mm_scale, mm_work.width, mm_work.height));
    let b_box = b_orig.map(|bo| scale_bounds(bo, box_scale, mm_box.width, mm_box.height));

    let box_w_hi = box_hi
        .map(|b| b[2] - b[0])
        .unwrap_or(box_w_work * inv_mm * box_scale);
    let (blues_hi, reds_hi) = detect_minimap_dots(mm_box, box_w_hi, b_box, Some(mm_rgb));
    let mut blues: Vec<DotCandidate> = blues_hi
        .iter()
        .map(|d| DotCandidate {
            x: d.x * inv_box,
            y: d.y * inv_box,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();
    let mut reds: Vec<DotCandidate> = reds_hi
        .iter()
        .map(|d| DotCandidate {
            x: d.x * inv_box,
            y: d.y * inv_box,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();
    let mut blues_w: Vec<DotCandidate> = blues
        .iter()
        .map(|d| DotCandidate {
            x: d.x * mm_scale,
            y: d.y * mm_scale,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();
    let mut reds_w: Vec<DotCandidate> = reds
        .iter()
        .map(|d| DotCandidate {
            x: d.x * mm_scale,
            y: d.y * mm_scale,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();

    // Rescue border-merged dots
    if let Some(bo) = box_orig {
        let want_b = opts.alive_counts.map(|c| c.0).unwrap_or(1).max(1);
        let want_r = opts.alive_counts.map(|c| c.1).unwrap_or(1).max(1);
        if blues.len() < want_b {
            if let Some(rb) =
                detect_border_merged_dot(mm_rgb, bo, "blue", b_orig, opts.roi_h_frac, &blues)
            {
                blues_w.push(DotCandidate {
                    x: rb.x * mm_scale,
                    y: rb.y * mm_scale,
                    score: rb.score,
                    ring_ratio: rb.ring_ratio,
                });
                blues.push(rb);
                det.border_dot_rescued = true;
            }
        }
        if reds.len() < want_r {
            if let Some(rr) =
                detect_border_merged_dot(mm_rgb, bo, "red", b_orig, opts.roi_h_frac, &reds)
            {
                reds_w.push(DotCandidate {
                    x: rr.x * mm_scale,
                    y: rr.y * mm_scale,
                    score: rr.score,
                    ring_ratio: rr.ring_ratio,
                });
                reds.push(rr);
                det.border_dot_rescued = true;
            }
        }
    }

    if let Some(prgb) = opts.pass_rgb {
        det.pass_visible = Some(detect_pass_button(prgb));
    }

    // Camera-box anchor tiebreak + inworld projection anchor
    if let Some([bx1_o, by1_o, bx2_o, by2_o]) = box_orig {
        let bw_o = (bx2_o - bx1_o).max(1.0);
        let bh_o = (by2_o - by1_o).max(1.0);
        let pad_o = 6.0;
        let in_box_o = |d: &DotCandidate| {
            (bx1_o - pad_o) <= d.x
                && d.x <= (bx2_o + pad_o)
                && (by1_o - pad_o) <= d.y
                && d.y <= (by2_o + pad_o)
        };
        let b_in_idx: Vec<usize> = blues
            .iter()
            .enumerate()
            .filter_map(|(i, d)| if in_box_o(d) { Some(i) } else { None })
            .collect();
        let r_in_idx: Vec<usize> = reds
            .iter()
            .enumerate()
            .filter_map(|(i, d)| if in_box_o(d) { Some(i) } else { None })
            .collect();
        let own_turn_pass = det.pass_visible == Some(true);

        if b_in_idx.len() == 1
            && r_in_idx.is_empty()
            && blues.len() > 1
            && (!own_turn_pass || opts.self_team == "blue")
        {
            let ai = b_in_idx[0];
            let top_sc = blues.iter().map(|d| d.score).fold(f64::NEG_INFINITY, f64::max);
            if blues[ai].ring_ratio >= 0.62 && blues[ai].score >= top_sc - 1.2 {
                let anchor_pos = (blues[ai].x, blues[ai].y);
                blues.sort_by(|a, b| {
                    let sa = a.score
                        + if (a.x, a.y) == anchor_pos { 1.4 } else { 0.0 };
                    let sb = b.score
                        + if (b.x, b.y) == anchor_pos { 1.4 } else { 0.0 };
                    sb.total_cmp(&sa)
                });
            }
        } else if r_in_idx.len() == 1
            && b_in_idx.is_empty()
            && reds.len() > 1
            && (!own_turn_pass || opts.self_team == "red")
        {
            let ai = r_in_idx[0];
            let top_sc = reds.iter().map(|d| d.score).fold(f64::NEG_INFINITY, f64::max);
            if reds[ai].ring_ratio >= 0.62 && reds[ai].score >= top_sc - 1.2 {
                let anchor_pos = (reds[ai].x, reds[ai].y);
                reds.sort_by(|a, b| {
                    let sa = a.score
                        + if (a.x, a.y) == anchor_pos { 1.4 } else { 0.0 };
                    let sb = b.score
                        + if (b.x, b.y) == anchor_pos { 1.4 } else { 0.0 };
                    sb.total_cmp(&sa)
                });
            }
        }

        let anchor_rad = (bw_o * 0.14).max(14.0);
        for (iw_bar, team_dots) in [
            (opts.inworld_blue, &mut blues),
            (opts.inworld_red, &mut reds),
        ] {
            let Some(bar) = iw_bar else {
                continue;
            };
            let proj_x = bx1_o + bar.body_rx * bw_o;
            let proj_y = by1_o + (bar.body_ry + 0.055).min(1.0) * bh_o;
            if !team_dots.is_empty() {
                if let Some((near_idx, near_dist)) = team_dots
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (i, (d.x - proj_x).hypot(d.y - proj_y)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                {
                    if near_dist <= anchor_rad {
                        let ap = (team_dots[near_idx].x, team_dots[near_idx].y);
                        team_dots.sort_by(|a, b| {
                            let sa = a.score + if (a.x, a.y) == ap { 3.0 } else { 0.0 };
                            let sb = b.score + if (b.x, b.y) == ap { 3.0 } else { 0.0 };
                            sb.total_cmp(&sa)
                        });
                        if det.inworld_fusion_source.is_empty() {
                            det.inworld_fusion_source = "inworld_anchor".to_string();
                        }
                    }
                }
            } else {
                team_dots.push(DotCandidate {
                    x: proj_x,
                    y: proj_y,
                    score: 6.4,
                    ring_ratio: 0.75,
                });
                if det.inworld_fusion_source.is_empty() {
                    det.inworld_fusion_source = "inworld_anchor".to_string();
                }
            }
        }
    }

    if let Some((ab, ar)) = opts.alive_counts {
        det.alive_blue = Some(ab);
        det.alive_red = Some(ar);
        if ab >= 1 && blues.len() > ab {
            blues.truncate(ab);
        }
        if ar >= 1 && reds.len() > ar {
            reds.truncate(ar);
        }
    }

    let (inf_team, inf_tier) = infer_self_team(
        mm_work,
        box_work,
        box_color.as_deref(),
        &blues_w,
        &reds_w,
        det.pass_visible,
    );
    det.inferred_team = inf_team;
    det.inferred_team_tier = inf_tier;

    if let Some(bw_bnds) = b_work {
        if !opts.skip_terrain {
            let (t_mask, c_mask, _, t_src) = if let Some(cache) = opts.terrain_cache {
                cache.get_or_build(mm_work, box_work, &blues_w, &reds_w, bw_bnds)
            } else {
                build_terrain_and_ceiling_masks(
                    mm_work,
                    box_work,
                    &blues_w,
                    &reds_w,
                    Some(bw_bnds),
                    true,
                )
            };
            det.terrain_mask = Some(t_mask);
            det.ceiling_mask = c_mask;
            det.terrain_source = t_src;
            det.terrain_scale = mm_scale;
        }
    }

    det.blue_dots = blues;
    det.red_dots = reds;

    let (self_list, enemy_list) = if opts.self_team == "blue" {
        (&det.blue_dots, &det.red_dots)
    } else {
        (&det.red_dots, &det.blue_dots)
    };
    det.enemy_count = enemy_list.len();
    det.self_dot = self_list.first().cloned();
    if !enemy_list.is_empty() {
        let idx = opts.enemy_index % enemy_list.len();
        det.enemy_index = idx;
        det.enemy_dot = Some(enemy_list[idx].clone());
    }

    recompute_geometry_from_dots(&mut det, opts.units_per_screen);

    // Same-screen dual in-world HP bar precision fusion
    let (iw_self, iw_enemy) = if opts.self_team == "blue" {
        (opts.inworld_blue, opts.inworld_red)
    } else {
        (opts.inworld_red, opts.inworld_blue)
    };
    det.inworld_self_norm = iw_self.map(|b| (b.body_rx, b.body_ry));
    det.inworld_enemy_norm = iw_enemy.map(|b| (b.body_rx, b.body_ry));
    if let (Some(is), Some(ie)) = (iw_self, iw_enemy) {
        let va = opts
            .viewport_aspect
            .filter(|v| (1.1..=2.6).contains(v))
            .unwrap_or(16.0 / 9.0);
        let dx_iw = (ie.body_rx - is.body_rx).abs() * opts.units_per_screen.max(1.0);
        let dy_iw = (is.body_ry - ie.body_ry) * (opts.units_per_screen.max(1.0) / va);
        let facing_iw = if ie.body_rx >= is.body_rx { 1 } else { -1 };
        let hud_clipped = is.span_ratio < 0.72 || ie.span_ratio < 0.72;
        if dx_iw >= 0.15 {
            if hud_clipped && det.dx.is_some_and(|d| (dx_iw - d).abs() > 0.45) {
                det.dy = Some(dy_iw);
                det.inworld_fusion_source = "inworld_hybrid".to_string();
            } else {
                det.dx = Some(dx_iw);
                det.dy = Some(dy_iw);
                det.facing = Some(facing_iw);
                det.inworld_fusion_source = "inworld_both".to_string();
            }
        }
    }

    // Wind analysis
    let wh = wind_rgb.height;
    let ww = wind_rgb.width;
    let (wind_work_owned, w_scale) = if wh > 180 && ww >= 30 {
        let ws = 144.0 / wh as f64;
        (
            Some(resize_rgb_aa(
                wind_rgb,
                144,
                ((ww as f64 * ws).round() as usize).max(30),
            )),
            ws,
        )
    } else {
        (None, 1.0)
    };
    let wind_work = wind_work_owned.as_ref().unwrap_or(wind_rgb);
    let inv_w = 1.0 / w_scale;

    let wdet = detect_wind(wind_work);
    det.wind_dir = Some(wdet.direction);
    det.wind_mag = Some(wdet.magnitude);
    det.wind_conf = wdet.confidence;
    det.wind_arrow_rect = wdet.arrow_rect.map(|(ax1, ay1, ax2, ay2)| {
        (
            (ax1 as f64 * inv_w).round() as usize,
            (ay1 as f64 * inv_w).round() as usize,
            (ax2 as f64 * inv_w).round() as usize,
            (ay2 as f64 * inv_w).round() as usize,
        )
    });

    let sc = opts.scene_cls.clone().unwrap_or_else(|| {
        classify_rois_scene(
            mm_rgb,
            wind_rgb,
            det.box_rect,
            det.minimap_bounds,
            det.bezel_quality,
            det.wind_arrow_rect,
            det.wind_conf,
        )
    });
    det.scene = sc.scene;
    det.scene_confidence = sc.confidence;
    det.scene_cues = sc.cues;
    det
}

/// Populate terrain & ceiling masks on a `FrameDetection` created with `skip_terrain = true`.
pub fn populate_detection_terrain(
    det: &mut FrameDetection,
    mm_rgb: &RgbF32,
    terrain_cache: Option<&MinimapTerrainCache>,
) {
    let Some(b_orig) = det.minimap_bounds else {
        return;
    };
    if det.terrain_mask.is_some() || mm_rgb.height < 40 || mm_rgb.width < 50 {
        return;
    }
    let mm_h = mm_rgb.height;
    let mm_w = mm_rgb.width;
    let (mm_work_owned, mm_scale) = if mm_h.abs_diff(CANON_MM_H) > 12 {
        let ms = CANON_MM_H as f64 / mm_h as f64;
        (
            Some(resize_rgb_aa(
                mm_rgb,
                CANON_MM_H,
                ((mm_w as f64 * ms).round() as usize).max(40),
            )),
            ms,
        )
    } else {
        (None, 1.0)
    };
    let mm_work = mm_work_owned.as_ref().unwrap_or(mm_rgb);
    let b_work = (
        ((b_orig.0 as f64 * mm_scale).round() as usize).min(mm_work.width.saturating_sub(2)),
        ((b_orig.1 as f64 * mm_scale).round() as usize).min(mm_work.height.saturating_sub(2)),
        ((b_orig.2 as f64 * mm_scale).round() as usize)
            .max(1)
            .min(mm_work.width.saturating_sub(1)),
        ((b_orig.3 as f64 * mm_scale).round() as usize)
            .max(1)
            .min(mm_work.height.saturating_sub(1)),
    );
    let box_work = det
        .box_rect
        .map(|b| [b[0] * mm_scale, b[1] * mm_scale, b[2] * mm_scale, b[3] * mm_scale]);
    let blues_w: Vec<DotCandidate> = det
        .blue_dots
        .iter()
        .map(|d| DotCandidate {
            x: d.x * mm_scale,
            y: d.y * mm_scale,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();
    let reds_w: Vec<DotCandidate> = det
        .red_dots
        .iter()
        .map(|d| DotCandidate {
            x: d.x * mm_scale,
            y: d.y * mm_scale,
            score: d.score,
            ring_ratio: d.ring_ratio,
        })
        .collect();
    let (t_mask, c_mask, _, t_src) = if let Some(cache) = terrain_cache {
        cache.get_or_build(mm_work, box_work, &blues_w, &reds_w, b_work)
    } else {
        build_terrain_and_ceiling_masks(mm_work, box_work, &blues_w, &reds_w, Some(b_work), true)
    };
    det.terrain_mask = Some(t_mask);
    det.ceiling_mask = c_mask;
    det.terrain_source = t_src;
    det.terrain_scale = mm_scale;
}

/// Detect whether an in-world character HP bar has been horizontally clamped inward
/// by the game client near the left/right screen boundary so the player can still read it.
pub fn is_hp_bar_edge_clamped(
    bar: &InWorldHpBar,
    det: &FrameDetection,
    existing_dot: Option<&DotCandidate>,
) -> bool {
    if bar.span_ratio < 0.78 || bar.bar_rx <= 0.205 || bar.bar_rx >= 0.795 {
        return true;
    }
    if let (Some([bx1, _, bx2, _]), Some((mm_x1, _, mm_x2, _))) =
        (det.box_rect, det.minimap_bounds)
    {
        let bw = (bx2 - bx1).max(1.0);
        let left_clamped = (bx1 - mm_x1 as f64) <= (bw * 0.08).max(4.0);
        let right_clamped = (mm_x2 as f64 - bx2) <= (bw * 0.08).max(4.0);
        if (left_clamped && bar.bar_rx < 0.245) || (right_clamped && bar.bar_rx > 0.755) {
            return true;
        }
        if let Some(d) = existing_dot {
            let u = (d.x - bx1) / bw;
            if !(0.19..=0.81).contains(&u) {
                let proj_rx = 0.03 + 0.94 * u.clamp(0.0, 1.0);
                if (bar.body_rx - proj_rx).abs() >= 0.030 {
                    return true;
                }
            }
        }
    }
    false
}

/// Fuse detected in-world segmented HP bars with an existing `FrameDetection`.
pub fn apply_inworld_hp_fusion(
    det: &mut FrameDetection,
    mut inworld_blue: Option<&InWorldHpBar>,
    mut inworld_red: Option<&InWorldHpBar>,
    self_team: &str,
    enemy_index: usize,
    units_per_screen: f64,
    alive_counts: Option<(usize, usize)>,
) {
    if inworld_blue.is_none() && inworld_red.is_none() {
        return;
    }
    if let (Some(b), Some(r)) = (inworld_blue, inworld_red) {
        if (b.body_rx - r.body_rx).hypot(b.body_ry - r.body_ry) < 0.055 {
            if b.score >= r.score {
                inworld_red = None;
            } else {
                inworld_blue = None;
            }
        }
    }

    let mut blues = det.blue_dots.clone();
    let mut reds = det.red_dots.clone();
    let iw_enemy_raw = if self_team == "blue" {
        inworld_red
    } else {
        inworld_blue
    };

    if let Some([bx1_o, by1_o, bx2_o, by2_o]) = det.box_rect {
        let bw_o = (bx2_o - bx1_o).max(1.0);
        let bh_o = (by2_o - by1_o).max(1.0);
        let box_ar = bw_o / bh_o;
        let box_aspect_valid = (1.22..=2.15).contains(&box_ar);
        let anchor_rad = (bw_o * 0.14).max(14.0);

        for (iw_bar, team_dots) in [(inworld_blue, &mut blues), (inworld_red, &mut reds)] {
            let Some(bar) = iw_bar else {
                continue;
            };
            let is_enemy = iw_enemy_raw.is_some_and(|e| std::ptr::eq(e, bar));
            let min_synth = if is_enemy { 3.35 } else { 3.20 };
            let bar_edge_clamped = is_hp_bar_edge_clamped(bar, det, team_dots.first());
            let proj_x = bx1_o + bar.body_rx * bw_o;
            let proj_y = by1_o + (bar.body_ry + 0.055).min(1.0) * bh_o;
            if !team_dots.is_empty() {
                let eff_rad = if bar_edge_clamped {
                    anchor_rad * 1.45
                } else {
                    anchor_rad
                };
                if let Some((near_idx, near_dist)) = team_dots
                    .iter()
                    .enumerate()
                    .map(|(i, d)| (i, (d.x - proj_x).hypot(d.y - proj_y)))
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                {
                    if near_dist <= eff_rad {
                        let ap = (team_dots[near_idx].x, team_dots[near_idx].y);
                        team_dots.sort_by(|a, b| {
                            let sa = a.score + if (a.x, a.y) == ap { 3.0 } else { 0.0 };
                            let sb = b.score + if (b.x, b.y) == ap { 3.0 } else { 0.0 };
                            sb.total_cmp(&sa)
                        });
                        if det.inworld_fusion_source.is_empty() {
                            det.inworld_fusion_source = "inworld_anchor".to_string();
                        }
                    } else if bar.score >= min_synth && box_aspect_valid && !bar_edge_clamped {
                        let top_d = &team_dots[0];
                        let top_in_box = (bx1_o - 8.0) <= top_d.x
                            && top_d.x <= (bx2_o + 8.0)
                            && (by1_o - 8.0) <= top_d.y
                            && top_d.y <= (by2_o + 8.0);
                        let top_strong = (top_in_box && top_d.score >= 6.5 && top_d.ring_ratio >= 0.60)
                            || (top_d.score >= 7.8 && top_d.ring_ratio >= 0.85);
                        if !top_strong {
                            team_dots.insert(
                                0,
                                DotCandidate {
                                    x: proj_x,
                                    y: proj_y,
                                    score: 9.5,
                                    ring_ratio: 0.75,
                                },
                            );
                            if det.inworld_fusion_source.is_empty() {
                                det.inworld_fusion_source = "inworld_anchor".to_string();
                            }
                        }
                    }
                }
            } else if box_aspect_valid && (!is_enemy || bar.score >= min_synth) {
                team_dots.push(DotCandidate {
                    x: proj_x,
                    y: proj_y,
                    score: 6.4,
                    ring_ratio: 0.75,
                });
                if det.inworld_fusion_source.is_empty() {
                    det.inworld_fusion_source = "inworld_anchor".to_string();
                }
            }
        }
    }

    if let Some((ab, ar)) = alive_counts {
        if ab >= 1 && blues.len() > ab {
            blues.truncate(ab);
        }
        if ar >= 1 && reds.len() > ar {
            reds.truncate(ar);
        }
    }

    det.blue_dots = blues;
    det.red_dots = reds;
    let (self_list, enemy_list) = if self_team == "blue" {
        (&det.blue_dots, &det.red_dots)
    } else {
        (&det.red_dots, &det.blue_dots)
    };
    det.enemy_count = enemy_list.len();
    det.self_dot = self_list.first().cloned();
    if !enemy_list.is_empty() {
        let idx = enemy_index % enemy_list.len();
        det.enemy_index = idx;
        det.enemy_dot = Some(enemy_list[idx].clone());
    } else {
        det.enemy_index = 0;
        det.enemy_dot = None;
    }

    recompute_geometry_from_dots(det, units_per_screen);

    let iw_self = if self_team == "blue" {
        inworld_blue
    } else {
        inworld_red
    };
    let mut iw_enemy = if self_team == "blue" {
        inworld_red
    } else {
        inworld_blue
    };

    let enemy_offscreen = det.enemy_dot.as_ref().zip(det.box_rect).is_some_and(|(ed, bo)| {
        let bw_c = (bo[2] - bo[0]).max(1.0);
        ed.ring_ratio >= 0.75
            && ed.score >= 7.5
            && (ed.x < bo[0] - 0.22 * bw_c || ed.x > bo[2] + 0.22 * bw_c)
    });
    if enemy_offscreen
        || iw_enemy.is_some_and(|e| e.score < 3.35 && det.dx.is_none_or(|d| d >= 4.5))
    {
        iw_enemy = None;
    }

    det.inworld_self_norm = iw_self.map(|b| (b.body_rx, b.body_ry));
    det.inworld_enemy_norm = iw_enemy.map(|b| (b.body_rx, b.body_ry));
    if let (Some(is), Some(ie)) = (iw_self, iw_enemy) {
        let va = det
            .viewport_aspect
            .filter(|v| (1.1..=2.6).contains(v))
            .unwrap_or(16.0 / 9.0);
        let dx_iw = (ie.body_rx - is.body_rx).abs() * units_per_screen.max(1.0);
        let dy_iw = (is.body_ry - ie.body_ry) * (units_per_screen.max(1.0) / va);
        let facing_iw = if ie.body_rx >= is.body_rx { 1 } else { -1 };
        let hud_clipped = is.span_ratio < 0.72 || ie.span_ratio < 0.72;
        let edge_clamped = is_hp_bar_edge_clamped(is, det, det.self_dot.as_ref())
            || is_hp_bar_edge_clamped(ie, det, det.enemy_dot.as_ref());
        let strong_mm_far = det.dx.is_some_and(|d| d >= 5.5)
            && det
                .enemy_dot
                .as_ref()
                .is_some_and(|e| e.ring_ratio >= 0.75 && e.score >= 7.5)
            && dx_iw < 3.0
            && (is.score < 3.5 || ie.score < 3.5);
        if dx_iw >= 0.15 && !strong_mm_far {
            if edge_clamped && det.dx.is_some() {
                if det.dy.is_none_or(|d_mm| (dy_iw - d_mm).abs() <= 1.8) {
                    det.dy = Some(dy_iw);
                }
                det.inworld_fusion_source = "inworld_edge_guarded".to_string();
            } else if hud_clipped && det.dx.is_some_and(|d| (dx_iw - d).abs() > 0.45) {
                det.dy = Some(dy_iw);
                det.inworld_fusion_source = "inworld_hybrid".to_string();
            } else {
                det.dx = Some(dx_iw);
                det.dy = Some(dy_iw);
                det.facing = Some(facing_iw);
                det.inworld_fusion_source = "inworld_both".to_string();
            }
        }
    }
}

/// Re-bind `self_dot`, `enemy_dot`, `facing`, `dx`, `dy` when team auto-flips.
pub fn reassign_team_on_detection(
    det: &mut FrameDetection,
    self_team: &str,
    enemy_index: usize,
    units_per_screen: f64,
) {
    let self_list = if self_team == "blue" {
        det.blue_dots.clone()
    } else {
        det.red_dots.clone()
    };
    let mut enemy_sorted = if self_team == "blue" {
        det.red_dots.clone()
    } else {
        det.blue_dots.clone()
    };
    enemy_sorted.sort_by(|a, b| b.score.total_cmp(&a.score));
    det.enemy_count = enemy_sorted.len();
    det.self_dot = self_list.first().cloned();
    if !enemy_sorted.is_empty() {
        let idx = enemy_index % enemy_sorted.len();
        det.enemy_index = idx;
        det.enemy_dot = Some(enemy_sorted[idx].clone());
    } else {
        det.enemy_index = 0;
        det.enemy_dot = None;
    }
    recompute_geometry_from_dots(det, units_per_screen);
}

/// Analyze a full game viewport RGB float32 `[0, 1]` image with full-screen scene gating
/// and conditional tall-minimap fallback.
pub fn analyze_battle_frame(
    game_rgb: &RgbF32,
    units_per_screen: f64,
    self_team: &str,
    enemy_index: usize,
    fallback_box_w: Option<f64>,
    enforce_scene_gate: bool,
) -> (FrameDetection, RgbF32, RgbF32) {
    let h = game_rgb.height;
    let w = game_rgb.width;
    let mut mm_rgb = game_rgb.crop(
        (w as f64 * MINIMAP_ROI[0]) as usize,
        (h as f64 * MINIMAP_ROI[1]) as usize,
        (w as f64 * MINIMAP_ROI[2]) as usize,
        (h as f64 * MINIMAP_ROI[3]) as usize,
    );
    let wind_rgb = game_rgb.crop(
        (w as f64 * WIND_ROI[0]) as usize,
        (h as f64 * WIND_ROI[1]) as usize,
        (w as f64 * WIND_ROI[2]) as usize,
        (h as f64 * WIND_ROI[3]) as usize,
    );
    let pass_rgb = game_rgb.crop(
        (w as f64 * PASS_ROI[0]) as usize,
        (h as f64 * PASS_ROI[1]) as usize,
        (w as f64 * PASS_ROI[2]) as usize,
        (h as f64 * PASS_ROI[3]) as usize,
    );

    let scene_cls = classify_game_scene(
        game_rgb,
        Some(&mm_rgb),
        Some(&wind_rgb),
        None,
        None,
        None,
        None,
        0.0,
    );
    let va = w as f64 / (h.max(1) as f64);
    if enforce_scene_gate && scene_cls.scene != SCENE_BATTLE {
        let det = FrameDetection {
            viewport_aspect: Some(va),
            scene: scene_cls.scene,
            scene_confidence: scene_cls.confidence,
            scene_cues: scene_cls.cues,
            ..Default::default()
        };
        return (det, mm_rgb, wind_rgb);
    }

    let mut det = analyze_rois(
        &mm_rgb,
        &wind_rgb,
        &AnalyzeRoisOptions {
            units_per_screen,
            self_team,
            enemy_index,
            fallback_box_w,
            viewport_aspect: Some(va),
            pass_rgb: Some(&pass_rgb),
            scene_cls: Some(scene_cls.clone()),
            roi_h_frac: MINIMAP_ROI[3] - MINIMAP_ROI[1],
            ..Default::default()
        },
    );

    let mm_h_std = mm_rgb.height;
    let bottom_flush = det.minimap_bounds.is_none_or(|b| b.3 + 10 >= mm_h_std);
    let weak_or_missing = det.self_dot.is_none()
        || det.enemy_dot.is_none()
        || det.self_dot.as_ref().is_some_and(|d| d.ring_ratio < 0.65 || d.score < 7.0)
        || det.enemy_dot.as_ref().is_some_and(|d| d.ring_ratio < 0.65 || d.score < 7.0)
        || (det.dx.is_some_and(|d| d < 2.2) && det.inworld_fusion_source != "inworld_both");
    if det.box_rect.is_none() || (bottom_flush && weak_or_missing) {
        let mm_tall = game_rgb.crop(
            (w as f64 * TALL_MINIMAP_ROI[0]) as usize,
            (h as f64 * TALL_MINIMAP_ROI[1]) as usize,
            (w as f64 * TALL_MINIMAP_ROI[2]) as usize,
            (h as f64 * TALL_MINIMAP_ROI[3]) as usize,
        );
        let mut det_tall = analyze_rois(
            &mm_tall,
            &wind_rgb,
            &AnalyzeRoisOptions {
                units_per_screen,
                self_team,
                enemy_index,
                fallback_box_w,
                viewport_aspect: Some(va),
                pass_rgb: Some(&pass_rgb),
                scene_cls: Some(scene_cls),
                roi_h_frac: TALL_MINIMAP_ROI[3] - TALL_MINIMAP_ROI[1],
                ..Default::default()
            },
        );
        let dot_q = |d: Option<&DotCandidate>| -> f64 {
            match d {
                None => 0.0,
                Some(c) => 1.0 + 0.6 * c.ring_ratio + 0.05 * c.score.min(12.0),
            }
        };
        let std_sc = (if det.box_rect.is_some() { 2.0 } else { 0.0 })
            + dot_q(det.self_dot.as_ref())
            + dot_q(det.enemy_dot.as_ref());
        let tall_bezel = if det_tall
            .minimap_bounds
            .is_some_and(|b| b.3 + 6 < mm_tall.height)
        {
            0.35
        } else {
            0.0
        };
        let tall_sc = (if det_tall.box_rect.is_some() { 2.0 } else { 0.0 })
            + dot_q(det_tall.self_dot.as_ref())
            + dot_q(det_tall.enemy_dot.as_ref())
            + tall_bezel;
        if tall_sc > std_sc + 0.15 {
            det_tall.used_tall_minimap = true;
            det = det_tall;
            mm_rgb = mm_tall;
        }
    }

    (det, mm_rgb, wind_rgb)
}

#[derive(Debug, Default)]
struct DotTrackState {
    last_dot: Option<DotCandidate>,
    peak_score: f64,
    miss: usize,
    jump_cand: Option<DotCandidate>,
    jump_streak: usize,
}

/// Stabilizes live detections against single-frame animations, dot pulses, and shimmer flicker.
#[derive(Debug)]
pub struct TemporalSmoother {
    pub last_box_w: Option<f64>,
    pub last_box_h: Option<f64>,
    zoom_shrink_streak: usize,
    box_expand_streak: usize,
    box_stable_frames: usize,
    self_track: DotTrackState,
    enemy_track: DotTrackState,
    wind_hist: VecDeque<(i32, i32)>, // (dir, tenths)
    pub stable_wind: Option<(i32, f64)>,
    dx_hist: VecDeque<f64>,
    dy_hist: VecDeque<f64>,
    terrain_hist: VecDeque<Mask2D>,
}

impl Default for TemporalSmoother {
    fn default() -> Self {
        Self::new()
    }
}

impl TemporalSmoother {
    pub const DOT_HOLD_FRAMES: usize = 14;
    pub const DOT_NEAR_PX: f64 = 28.0;
    pub const DOT_TELEPORT_PX: f64 = 34.0;
    pub const DOT_TELEPORT_CONFIRM: usize = 5;

    pub fn new() -> Self {
        Self {
            last_box_w: None,
            last_box_h: None,
            zoom_shrink_streak: 0,
            box_expand_streak: 0,
            box_stable_frames: 0,
            self_track: DotTrackState::default(),
            enemy_track: DotTrackState::default(),
            wind_hist: VecDeque::with_capacity(6),
            stable_wind: None,
            dx_hist: VecDeque::with_capacity(3),
            dy_hist: VecDeque::with_capacity(3),
            terrain_hist: VecDeque::with_capacity(3),
        }
    }

    pub fn reset_dots(&mut self) {
        self.self_track = DotTrackState::default();
        self.enemy_track = DotTrackState::default();
        self.dx_hist.clear();
        self.dy_hist.clear();
    }

    pub fn reset(&mut self) {
        self.last_box_w = None;
        self.last_box_h = None;
        self.zoom_shrink_streak = 0;
        self.box_expand_streak = 0;
        self.box_stable_frames = 0;
        self.reset_dots();
        self.wind_hist.clear();
        self.stable_wind = None;
        self.terrain_hist.clear();
    }

    fn track_dot(
        state: &mut DotTrackState,
        cur_dot: Option<DotCandidate>,
        all_cands: &[DotCandidate],
        battle_cue: bool,
    ) -> (Option<DotCandidate>, bool) {
        if let Some(ref prev) = state.last_dot {
            if !all_cands.is_empty() {
                if let Some(best_near) = all_cands
                    .iter()
                    .filter(|c| (c.x - prev.x).hypot(c.y - prev.y) <= Self::DOT_NEAR_PX)
                    .max_by(|a, b| {
                        let sa = a.score - 0.04 * (a.x - prev.x).hypot(a.y - prev.y);
                        let sb = b.score - 0.04 * (b.x - prev.x).hypot(b.y - prev.y);
                        sa.total_cmp(&sb)
                    })
                {
                    let changed = cur_dot.as_ref().is_none_or(|c| {
                        (best_near.x - c.x).abs() > 0.5 || (best_near.y - c.y).abs() > 0.5
                    });
                    state.peak_score = best_near.score.max(state.peak_score * 0.94);
                    state.last_dot = Some(best_near.clone());
                    state.miss = 0;
                    state.jump_cand = None;
                    state.jump_streak = 0;
                    return (Some(best_near.clone()), changed);
                }
            }
        }

        let eff_prev_score = state
            .last_dot
            .as_ref()
            .map(|p| p.score.max(state.peak_score * 0.88))
            .unwrap_or(0.0);

        if let Some(cur) = cur_dot {
            if let Some(ref prev) = state.last_dot {
                if eff_prev_score >= 5.0
                    && (cur.x - prev.x).hypot(cur.y - prev.y) > Self::DOT_TELEPORT_PX
                {
                    if eff_prev_score >= 6.2
                        && cur.score < 5.6
                        && battle_cue
                        && state.miss < Self::DOT_HOLD_FRAMES
                    {
                        state.miss += 1;
                        state.jump_cand = None;
                        state.jump_streak = 0;
                        return (Some(prev.clone()), true);
                    }
                    if state
                        .jump_cand
                        .as_ref()
                        .is_some_and(|jc| (cur.x - jc.x).hypot(cur.y - jc.y) <= 16.0)
                    {
                        state.jump_streak += 1;
                        state.jump_cand = Some(cur.clone());
                    } else {
                        state.jump_cand = Some(cur.clone());
                        state.jump_streak = 1;
                    }
                    if state.jump_streak >= Self::DOT_TELEPORT_CONFIRM {
                        state.peak_score = cur.score;
                        state.last_dot = Some(cur.clone());
                        state.miss = 0;
                        state.jump_cand = None;
                        state.jump_streak = 0;
                        return (Some(cur), false);
                    }
                    if battle_cue && state.miss < Self::DOT_HOLD_FRAMES {
                        state.miss += 1;
                        return (Some(prev.clone()), true);
                    }
                }
            }
            state.peak_score = cur.score;
            state.last_dot = Some(cur.clone());
            state.miss = 0;
            state.jump_cand = None;
            state.jump_streak = 0;
            return (Some(cur), false);
        }

        if battle_cue && state.last_dot.is_some() && state.miss < Self::DOT_HOLD_FRAMES {
            state.miss += 1;
            return (state.last_dot.clone(), true);
        }
        state.miss += 1;
        if state.miss >= Self::DOT_HOLD_FRAMES {
            state.last_dot = None;
            state.peak_score = 0.0;
        }
        state.jump_cand = None;
        state.jump_streak = 0;
        (None, false)
    }

    pub fn update(&mut self, mut det: FrameDetection, units_per_screen: f64) -> FrameDetection {
        let mut geom_dirty = false;

        if det.box_rect.is_some() {
            if let Some(bw) = det.box_width {
                let is_zoomed_shrink = self.last_box_w.is_some_and(|lbw| {
                    (det.box_color.as_deref() == Some("orange") && bw < lbw * 0.90)
                        || bw < lbw * 0.85
                });
                let is_rogue_expand = self.last_box_w.is_some_and(|lbw| {
                    self.box_stable_frames >= 2 && bw > lbw * 1.18
                });
                if is_zoomed_shrink && self.zoom_shrink_streak < 20 {
                    self.zoom_shrink_streak += 1;
                    self.box_expand_streak = 0;
                    det.box_width = self.last_box_w;
                    if self.last_box_h.is_some() {
                        det.box_height = self.last_box_h;
                    }
                    geom_dirty = true;
                } else if is_rogue_expand && self.box_expand_streak < 5 {
                    self.box_expand_streak += 1;
                    self.zoom_shrink_streak = 0;
                    det.box_width = self.last_box_w;
                    if self.last_box_h.is_some() {
                        det.box_height = self.last_box_h;
                    }
                    geom_dirty = true;
                } else {
                    self.zoom_shrink_streak = 0;
                    self.box_expand_streak = 0;
                    if self
                        .last_box_w
                        .is_none_or(|lbw| (bw - lbw).abs() > lbw * 0.12)
                    {
                        self.last_box_w = Some(bw);
                        self.last_box_h = det.box_height;
                        self.box_stable_frames = 1;
                        self.dx_hist.clear();
                        self.dy_hist.clear();
                    } else {
                        self.box_stable_frames += 1;
                        let lbw = self.last_box_w.unwrap();
                        self.last_box_w = Some(0.65 * lbw + 0.35 * bw);
                        if let Some(bh) = det.box_height {
                            self.last_box_h = Some(match self.last_box_h {
                                None => bh,
                                Some(lbh) => 0.65 * lbh + 0.35 * bh,
                            });
                        }
                    }
                    det.box_width = self.last_box_w;
                    if self.last_box_h.is_some() {
                        det.box_height = self.last_box_h;
                    }
                }
            }
        } else if det.box_width.is_some() && det.box_height.is_none() && self.last_box_h.is_some() {
            det.box_height = self.last_box_h;
        }

        // 2-of-3 temporal majority vote for terrain mask
        if let Some(ref tm) = det.terrain_mask {
            if self
                .terrain_hist
                .back()
                .is_some_and(|prev| prev.height != tm.height || prev.width != tm.width)
            {
                self.terrain_hist.clear();
            }
            if self.terrain_hist.len() == 3 {
                self.terrain_hist.pop_front();
            }
            self.terrain_hist.push_back(tm.clone());
            if self.terrain_hist.len() == 3 {
                let h = tm.height;
                let w = tm.width;
                let mut out = vec![0u8; h * w];
                let d0 = &self.terrain_hist[0].data;
                let d1 = &self.terrain_hist[1].data;
                let d2 = &self.terrain_hist[2].data;
                for i in 0..out.len() {
                    out[i] = u8::from((d0[i] + d1[i] + d2[i]) >= 2);
                }
                det.terrain_mask = Some(Mask2D {
                    height: h,
                    width: w,
                    data: out,
                });
            }
        }

        let (self_pool, enemy_pool): (Vec<DotCandidate>, Vec<DotCandidate>) =
            if det.self_dot.as_ref().is_some_and(|s| det.blue_dots.contains(s))
                || det.enemy_dot.as_ref().is_some_and(|e| det.red_dots.contains(e))
            {
                (det.blue_dots.clone(), det.red_dots.clone())
            } else if det.self_dot.as_ref().is_some_and(|s| det.red_dots.contains(s))
                || det.enemy_dot.as_ref().is_some_and(|e| det.blue_dots.contains(e))
            {
                (det.red_dots.clone(), det.blue_dots.clone())
            } else {
                (Vec::new(), Vec::new())
            };

        let battle_cue =
            det.box_rect.is_some() || det.self_dot.is_some() || det.enemy_dot.is_some();
        let (new_self, ch_s) =
            Self::track_dot(&mut self.self_track, det.self_dot.take(), &self_pool, battle_cue);
        let (new_enemy, ch_e) = Self::track_dot(
            &mut self.enemy_track,
            det.enemy_dot.take(),
            &enemy_pool,
            battle_cue,
        );
        det.self_dot = new_self;
        det.enemy_dot = new_enemy;

        if (geom_dirty || ch_s || ch_e || det.dx.is_none())
            && det.inworld_fusion_source != "inworld_both"
        {
            recompute_geometry_from_dots(&mut det, units_per_screen);
        }

        if let (Some(dx), Some(dy)) = (det.dx, det.dy) {
            if self
                .dx_hist
                .back()
                .zip(self.dy_hist.back())
                .is_some_and(|(&ldx, &ldy)| (dx - ldx).abs() > 0.6 || (dy - ldy).abs() > 0.6)
            {
                self.dx_hist.clear();
                self.dy_hist.clear();
            }
            if self.dx_hist.len() == 3 {
                self.dx_hist.pop_front();
                self.dy_hist.pop_front();
            }
            self.dx_hist.push_back(dx);
            self.dy_hist.push_back(dy);
            let dxs: Vec<f64> = self.dx_hist.iter().copied().collect();
            let dys: Vec<f64> = self.dy_hist.iter().copied().collect();
            det.dx = Some(median_f64(&dxs));
            det.dy = Some(median_f64(&dys));
        }

        let in_battle_frame =
            det.box_rect.is_some() || (det.self_dot.is_some() && det.enemy_dot.is_some());
        if let (Some(wdir), Some(wmag)) = (det.wind_dir, det.wind_mag) {
            let valid_dir = wdir != 0 || wmag < 0.05;
            if in_battle_frame && valid_dir && (det.wind_conf >= 0.25 || wdir == 0) {
                let cur_tenths = (wmag * 10.0).round() as i32;
                let cur_key = (wdir, cur_tenths);
                let cur_val = (wdir, cur_tenths as f64 / 10.0);
                if self.wind_hist.len() == 6 {
                    self.wind_hist.pop_front();
                }
                self.wind_hist.push_back(cur_key);
                match self.stable_wind {
                    None => self.stable_wind = Some(cur_val),
                    Some((sw_dir, sw_mag)) => {
                        let sw_tenths = (sw_mag * 10.0).round() as i32;
                        if (sw_dir, sw_tenths) != cur_key {
                            let need = if wdir == 0 && sw_dir != 0 {
                                4
                            } else if wdir != sw_dir {
                                2
                            } else {
                                let s_old = format!("{sw_mag:.1}");
                                let s_new = format!("{:.1}", cur_val.1);
                                let is_shimmer = s_old.len() == s_new.len()
                                    && s_old.chars().zip(s_new.chars()).all(|(a, b)| {
                                        a == b
                                            || matches!(
                                                (a, b),
                                                ('0', '8')
                                                    | ('8', '0')
                                                    | ('0', '9')
                                                    | ('9', '0')
                                                    | ('2', '3')
                                                    | ('3', '2')
                                                    | ('3', '9')
                                                    | ('9', '3')
                                                    | ('5', '6')
                                                    | ('6', '5')
                                                    | ('8', '9')
                                                    | ('9', '8')
                                            )
                                    });
                                if is_shimmer { 4 } else { 3 }
                            };
                            let agrees = self.wind_hist.iter().filter(|&&x| x == cur_key).count();
                            if agrees >= need {
                                self.stable_wind = Some(cur_val);
                            }
                        }
                    }
                }
            }
        }
        if let Some((wdir, wmag)) = self.stable_wind {
            det.wind_dir = Some(wdir);
            det.wind_mag = Some(wmag);
        }
        det
    }
}
