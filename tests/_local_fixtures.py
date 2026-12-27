# -*- coding: utf-8 -*-
"""Portable paths for optional local regression fixtures (no hardcoded drive/user paths)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LOCAL_BATTLE_LOGS = REPO_ROOT / "dist" / "battle_logs"
LOCAL_AUTO_FARM_DIR = LOCAL_BATTLE_LOGS / "auto_farm"
LOCAL_SESSIONS_DIR = LOCAL_BATTLE_LOGS / "sessions"


def local_sample_path(filename: str) -> Path:
    """Resolve an optional local sample image via `TNT_LOCAL_SAMPLE_DIR` env var (skips cleanly if unset)."""
    sample_dir = os.environ.get("TNT_LOCAL_SAMPLE_DIR", "").strip()
    if sample_dir:
        return Path(sample_dir) / filename
    return REPO_ROOT / ".local_samples" / filename
