//! Real-time pure-Rust computer vision, FFT template NCC, full-screen HUD detectors,
//! and ONNX Runtime minimap terrain & overhead-ceiling segmentation (`TNTMinimapSegNet`).

pub mod city_tools;
pub mod hud;
pub mod image_ops;
pub mod loadout;
pub mod minimap;
pub mod minimap_seg;
pub mod pipeline;
pub mod scene;
pub mod templates;
pub mod wind;
pub mod world_terrain;

pub use city_tools::{
    detect_center_modal_close_x, detect_lucky_popup, detect_lucky_popup_with_open_hint,
    detect_lucky_start_button, detect_lucky_star_open, detect_pack_open_modal,
    detect_pack_reward_popup, find_city_lucky_star_button, find_treasure_pack_cells,
    read_hud_white_integer, read_lucky_star_remaining, verify_pack_tooltip_and_use_button,
    LuckyPopupState, PackOpenModalState, TreasurePackCellMatch, TreasurePackKind,
    TreasurePackTarget, CITY_LUCKY_STAR_BTN_FALLBACK_XY, LUCKY_CONGRATS_CLOSE_X_XY,
    LUCKY_CONGRATS_RETRY_FALLBACK_XY, LUCKY_STAR_CLOSE_X_XY, LUCKY_STAR_START_FALLBACK_XY,
    PACK_MODAL_CLOSE_X_XY, PACK_MODAL_COUNT_ROI, PACK_MODAL_OPEN_FALLBACK_XY,
    PACK_REWARD_CLOSE_X_XY, PACK_REWARD_CONFIRM_FALLBACK_XY,
};
pub use hud::{
    clamp_safe_target_xy, detect_active_stage_x_norm, detect_active_turn_team_from_top_bar,
    detect_angle_dial_facing, detect_battle_chat_open, detect_battle_info_rows,
    detect_inworld_character_hp_bar, detect_inworld_character_hp_bar_raw,
    detect_inworld_hp_bars_both, detect_room_matching_countdown, detect_server_disconnected_banner,
    detect_settlement_or_popup, detect_start_game_button, detect_turn_countdown,
    summarize_battle_info_alive_counts, BattleInfoRow, InWorldHpBar, CARD_REWARD_TAP,
    TALL_MINIMAP_ROI,
};
pub use image_ops::{
    connected_components, dilate_sep, erode_sep, horizontal_shear_bilinear, max3, median_f32,
    median_f64, min3, percentile_f32, resize_grid_bilinear, resize_rgb_aa, resize_rgb_bilinear,
    rgb_to_hsv, rgb_to_sv, strip_large_blobs, Component, GridF32, Mask2D, RgbF32,
};
pub use loadout::{
    bag_grid_unchanged, detect_login_or_splash_screen, detect_startup_crash_report_screen,
    find_dock_bag_button, is_bag_content_ready, is_bag_open, is_cell_occupied,
    is_paperdoll_slot_occupied, is_room_or_hall_dock_screen, paperdoll_slots_changed,
};
pub use minimap::{
    analyze_terrain_foundation, build_terrain_and_ceiling_masks, build_terrain_mask,
    check_trajectory_obstruction, detect_border_merged_dot, detect_minimap_bounds,
    detect_minimap_bounds_ex, detect_minimap_dots, detect_overhead_ceiling, detect_viewport_box,
    recommend_tiered_shots, DotCandidate, MinimapTerrainCache, ObstructionResult,
    TerrainFoundationAnalysis, TierRecommendation, CANON_MM_H,
};
pub use minimap_seg::{
    build_6ch_input_f32, build_6ch_input_f32_sized, configure_onnx_concurrency,
    get_onnx_concurrency_config, get_onnx_seg_status, is_onnx_seg_available, predict_minimap_probs,
    reset_session_for_tests, resolve_model_path, resolve_ort_dylib_path, MODEL_H, MODEL_W,
};
pub use pipeline::{
    analyze_battle_frame, analyze_rois, apply_inworld_hp_fusion, is_hp_bar_edge_clamped,
    populate_detection_terrain, reassign_team_on_detection, AnalyzeRoisOptions, FrameDetection,
    TemporalSmoother,
};
pub use scene::{
    classify_game_scene, classify_rois_scene, detect_pass_button, infer_self_team, scene_label,
    SceneClassification, SceneTracker, SCENE_BATTLE, SCENE_LOADING, SCENE_LOBBY, SCENE_ROOM,
    SCENE_UNKNOWN,
};
pub use templates::{
    load_template_arc, load_template_rgb, match_template_ncc, resolve_asset_path,
    WIND_DIGIT_BITMAPS,
};
pub use wind::{detect_wind, WindDetection};
pub use world_terrain::{
    build_minimap_prior_world_grid, build_world_hud_occlusion_mask,
    check_world_flight_takeoff_clearance, crop_world_roi_rgb_f32, detect_yellow_turn_arrow_norm,
    estimate_foot_norm_from_hp_bar, estimate_world_camera_scroll_norm_x,
    extract_world_surface_profile, get_world_terrain_onnx_status, is_camera_clamped_at_edge,
    is_world_terrain_onnx_available, predict_world_terrain_probs, reset_world_session_for_tests,
    resolve_unclamped_self_foot_norm, resolve_world_model_path, screen_norm_to_world_grid,
    should_tap_own_name_to_center, world_grid_to_screen_norm, WorldFlightClearance,
    WorldFlightTakeoffContext, WorldSurfacePoint, WorldSurfaceProfile,
    FLIGHT_LAUNCH_Y_OFFSET_FROM_FOOT, FOOT_Y_OFFSET_FROM_BAR, WORLD_MODEL_H, WORLD_MODEL_W,
    WORLD_ROI,
};

/// Normalized ROI bounds inside the game battle viewport (resolution-independent).
pub const MINIMAP_ROI: [f64; 4] = [0.00, 0.00, 0.28, 0.31];
pub const WIND_ROI: [f64; 4] = [0.43, 0.00, 0.57, 0.14];
pub const PASS_ROI: [f64; 4] = [0.44, 0.19, 0.56, 0.32];
