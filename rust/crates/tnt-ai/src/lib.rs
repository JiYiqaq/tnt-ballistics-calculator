//! True Ballistic AI combat engine, angle dial OCR, power-bar charge calibrator,
//! online battle learning, indestructible-obstacle memory, and safe TNT flight escape.

pub mod dial_ocr;
pub mod executor;
pub mod hud_battle;
pub mod memory;
pub mod pit_strategy;
pub mod planner;
pub mod power_bar;
pub mod world_walk;

pub use dial_ocr::{read_angle_dial_state, read_dial_center_number, AngleDialState};
pub use executor::{BallisticShotReport, BallisticTurnExecutor, BattleDevice};
pub use hud_battle::{
    classify_skill_bar_slots, detect_flight_skill_ready, detect_self_debuffs,
    detect_ultimate_ready, find_tracking_prop_slot, read_inworld_stamina_ratio, SelfDebuffState,
    SkillSlotState,
};
pub use memory::{
    compute_minimap_fingerprint, evaluate_previous_shot, fingerprint_hamming,
    get_flight_physics_params, measure_solid_ratio_at_norm, minimap_point_to_norm,
    plan_flight_escape, plan_flight_escape_with_modes, plan_flight_escape_with_world,
    plan_flight_escape_with_world_capped, read_battle_info_enemy_hp, read_enemy_hp_ratio,
    read_enemy_hp_ratio_with_source, read_top_hud_hp_ratios, trace_contiguous_floor_span_norm,
    BattleMemoryStore, BlockedAngleBand, FailedFlight, FlightEscapePlan, FlightTakeoffMode,
    IndestructibleZone, MatchMemory, ShotEvaluationResult, ShotOutcomeSnapshot, FLIGHT_DRAG_BASE,
    FLIGHT_REF_UNITS_PER_SCREEN, FLIGHT_V_SCALE_BASE,
};
pub use pit_strategy::{
    assess_self_void_danger, estimate_shells_fired, evaluate_tactical_attack_decision,
    evaluate_tactical_attack_decision_with_buffs, is_floor_indestructible_at_norm,
    measure_crater_between_masks, PitDropTier, SelfVoidDanger, TacticalAttackDecision,
    WeaponCraterProfile,
};
pub use planner::{
    best_range_angle_in_sector, estimate_slope_reposition_direction, has_thick_ground_under_self,
    is_direction_walk_safe, is_forward_sector_past_vertical, plan_ballistic_turn,
    plan_over_vertical_wind_shot, plan_reverse_ballistic_turn, resolve_allowed_angle_bounds,
    resolve_forward_angle_bounds, resolve_raw_sector_bounds, resolve_reverse_world_angle_bounds,
    BallisticShotPlan, BallisticTurnConfig, PlanOptions,
};
pub use power_bar::{
    detect_power_bar_cap, estimate_power_bar_state, estimate_power_bar_state_ex,
    PowerChargeCalibrator, POWER_BAR_ROI, REAL_POWER_BAR_ROI,
};
pub use world_walk::{plan_world_slope_walk, WorldWalkInput, WorldWalkPlan};

// ---- 1920x1080 Calibrated Pure-Touch Battle HUD Coordinates ----
pub const DIAL_CENTER_XY: (f64, f64) = (0.1453, 0.7963);
pub const BTN_ANGLE_UP: (f64, f64) = (0.1453, 0.6606);
pub const BTN_ANGLE_DOWN: (f64, f64) = (0.1454, 0.9320);
pub const BTN_FACE_LEFT: (f64, f64) = (0.0690, 0.7959);
pub const BTN_FACE_RIGHT: (f64, f64) = (0.2216, 0.7965);

pub const SKILL_SLOT_XYS: [(f64, f64); 6] = [
    (0.3188, 0.7900),
    (0.3883, 0.7900),
    (0.4576, 0.7900),
    (0.5270, 0.7900),
    (0.5964, 0.7900),
    (0.6657, 0.7900),
];

pub const BTN_ULTIMATE_RAGE: (f64, f64) = (0.7850, 0.7850);
pub const BTN_FLIGHT_SKILL: (f64, f64) = (0.7850, 0.9050);
pub const BTN_FIRE: (f64, f64) = (0.8910, 0.8620);
pub const BTN_PASS_TURN: (f64, f64) = (0.5020, 0.2400);
pub const BTN_CHAT_TOGGLE: (f64, f64) = (0.0470, 0.5600);
pub const BTN_BATTLE_INFO_TOGGLE: (f64, f64) = (0.8490, 0.0500);
