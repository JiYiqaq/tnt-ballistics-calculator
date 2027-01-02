//! Full-lifecycle pure-touch automation: disk-budgeted match/session recorder,
//! two-stage daily sign-in inspector, pre-battle bag loadout inspector, Sniper/Ballistic AI
//! auto-farmer, and multi-instance self-healing orchestrator.

pub mod auto_farm;
pub mod city_tools_flow;
pub mod daily_rewards;
pub mod loadout_flow;
pub mod orchestrator;
pub mod recorder;

pub use auto_farm::{
    choose_self_move_direction, detect_center_loading_spinner, detect_enemy_highlight,
    detect_sniper_active_badge, detect_sniper_scope, detect_sniper_skill_ready,
    project_enemy_from_minimap, AutoFarmConfig, AutoFarmStats, SniperAutoFarmer,
};
pub use city_tools_flow::{
    LuckyStarConfig, LuckyStarReport, LuckyStarRunner, TreasurePackConfig, TreasurePackReport,
    TreasurePackRunner,
};
pub use daily_rewards::{
    detect_reward_confirm_button, detect_signin_book_open, find_city_signin_button,
    inspect_signin_claim_button, SignInBookInspector, SignInCheckReport, CITY_SIGNIN_BTN_FALLBACK_XY,
    SIGNIN_CLAIM_BTN_XY, SIGNIN_CLOSE_X_XY,
};
pub use loadout_flow::{LoadoutCheckItemResult, LoadoutInspectionReport, LoadoutInspector};
pub use orchestrator::{
    detect_lifecycle_screen, AutomationJob, AutomationPipelineConfig, OrchestratorHooks,
    TaskOrchestrator,
};
pub use recorder::{
    enforce_logs_disk_budget, pack_raw_rois_png, prune_unified_matches, record_prebattle_event,
    save_full_screen_jpg, trim_log_file_if_needed, AutoBattleMatchRecorder, LiveAssistRecorder,
    ARCHIVE_SCREEN_JPG_QUALITY, ARCHIVE_SCREEN_MAX_HEIGHT, ARCHIVE_SCREEN_MAX_WIDTH,
    DEFAULT_MAX_FRAMES_PER_AUTO_MATCH, DEFAULT_MAX_TOTAL_LOG_MB, DEFAULT_UNIFIED_MAX_MATCHES,
};
