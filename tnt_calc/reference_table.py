# -*- coding: utf-8 -*-
"""Verified 300-point zero-wind TNT force reference table (10°–85°, 1–38 屏距)."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

TABLE_ANGLES: Tuple[int, ...] = (10, 20, 37, 45, 50, 55, 60, 65, 70, 75, 80, 85)

# Mapping: distance (屏距) -> list of forces matching TABLE_ANGLES (None = exceeds table range)
REFERENCE_FORCE_TABLE: Dict[int, Tuple[Optional[float], ...]] = {
    1:  (17.6, 12.7, 10.4, 10.2, 10.3, 10.7, 11.2, 12.0, 13.3, 15.4, 19.1, 28.2),
    2:  (28.2, 20.6, 17.0, 16.8, 17.0, 17.5, 18.4, 19.8, 22.0, 25.5, 31.9, 47.9),
    3:  (36.0, 26.4, 21.9, 21.7, 22.0, 22.7, 24.0, 25.8, 28.7, 33.4, 42.0, 63.9),
    4:  (42.5, 31.3, 26.1, 25.9, 26.3, 27.2, 28.7, 31.0, 34.5, 40.2, 50.8, 78.3),
    5:  (48.2, 35.6, 29.8, 29.6, 30.1, 31.2, 32.9, 35.6, 39.7, 46.4, 59.0, 91.7),
    6:  (53.4, 39.6, 33.2, 33.0, 33.6, 34.9, 36.9, 39.9, 44.6, 52.3, 66.6, 104.4),
    7:  (58.2, 43.2, 36.4, 36.2, 36.9, 38.3, 40.5, 43.9, 49.2, 57.8, 73.9, None),
    8:  (62.7, 46.6, 39.3, 39.2, 40.0, 41.6, 44.0, 47.8, 53.6, 63.0, 80.9, None),
    9:  (66.9, 49.9, 42.2, 42.1, 43.0, 44.7, 47.4, 51.5, 57.8, 68.1, 87.6, None),
    10: (70.9, 53.0, 44.9, 44.9, 45.8, 47.7, 50.6, 55.0, 61.8, 73.0, 94.2, None),
    11: (74.8, 55.9, 47.5, 47.5, 48.6, 50.5, 53.7, 58.4, 65.7, 77.8, 100.6, None),
    12: (78.5, 58.7, 50.0, 50.1, 51.2, 53.3, 56.7, 61.7, 69.6, 82.5, None, None),
    13: (82.0, 61.5, 52.4, 52.6, 53.8, 56.0, 59.6, 65.0, 73.7, 87.0, None, None),
    14: (85.4, 64.2, 54.8, 55.0, 56.3, 58.7, 62.5, 68.2, 77.0, 91.5, None, None),
    15: (88.8, 66.7, 57.1, 57.3, 58.7, 61.3, 65.3, 71.3, 80.6, 95.9, None, None),
    16: (92.0, 69.2, 59.4, 59.6, 61.1, 63.8, 68.0, 74.3, 84.1, 100.2, None, None),
    17: (95.2, 71.7, 61.6, 61.9, 63.5, 66.3, 70.7, 77.3, 87.6, None, None, None),
    18: (98.2, 74.1, 63.7, 64.1, 65.8, 68.7, 73.3, 80.3, 91.0, None, None, None),
    19: (101.2, 76.4, 65.8, 66.3, 68.0, 71.1, 75.9, 83.2, 94.4, None, None, None),
    20: (None, 78.7, 67.9, 68.4, 70.2, 73.5, 78.5, 86.1, 97.7, None, None, None),
    21: (None, 81.0, 69.9, 70.5, 72.4, 75.8, 81.0, 88.9, 101.0, None, None, None),
    22: (None, 83.2, 71.9, 72.6, 74.6, 78.1, 83.5, 91.7, None, None, None, None),
    23: (None, 85.4, 73.9, 74.6, 76.7, 80.4, 86.0, 94.5, None, None, None, None),
    24: (None, 87.5, 75.9, 76.6, 78.8, 82.6, 88.4, 97.2, None, None, None, None),
    25: (None, 89.6, 77.8, 78.6, 80.9, 84.8, 90.8, 99.9, None, None, None, None),
    26: (None, 91.7, 79.7, 80.6, 82.9, 87.0, 93.2, None, None, None, None, None),
    27: (None, 93.7, 81.5, 82.5, 85.0, 89.2, 95.6, None, None, None, None, None),
    28: (None, 95.7, 83.4, 84.4, 87.0, 91.3, 97.9, None, None, None, None, None),
    29: (None, 97.7, 85.2, 86.3, 89.0, 93.4, 100.2, None, None, None, None, None),
    30: (None, 99.7, 87.0, 88.2, 90.9, 95.6, None, None, None, None, None, None),
    31: (None, None, 88.8, 90.1, 92.9, 97.6, None, None, None, None, None, None),
    32: (None, None, 90.6, 91.9, 94.8, 99.7, None, None, None, None, None, None),
    33: (None, None, 92.4, 93.7, 96.8, 101.8, None, None, None, None, None, None),
    34: (None, None, 94.1, 95.6, 98.7, None, None, None, None, None, None, None),
    35: (None, None, 95.8, 97.4, 100.6, None, None, None, None, None, None, None),
    36: (None, None, 97.5, 99.1, None, None, None, None, None, None, None, None),
    37: (None, None, 99.2, 101.0, None, None, None, None, None, None, None, None),
    38: (None, None, 101.0, None, None, None, None, None, None, None, None, None),
}


def iter_reference_points() -> List[Tuple[float, float, float]]:
    """Return list of (distance, angle_deg, force) tuples for all 300 entries."""
    out: List[Tuple[float, float, float]] = []
    for dist in sorted(REFERENCE_FORCE_TABLE):
        row = REFERENCE_FORCE_TABLE[dist]
        for ang, force in zip(TABLE_ANGLES, row):
            if force is not None:
                out.append((float(dist), float(ang), float(force)))
    return out
