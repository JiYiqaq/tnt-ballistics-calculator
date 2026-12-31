//! Verified 300-point zero-wind TNT force reference table (10°–85°, 1–38 屏距).

/// Twelve fixed launch angles matching each row of [`REFERENCE_FORCE_TABLE`].
pub const TABLE_ANGLES: [u16; 12] = [10, 20, 37, 45, 50, 55, 60, 65, 70, 75, 80, 85];

/// One verified reference entry: `(distance_units, angle_deg, expected_force)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReferencePoint {
    pub distance: f64,
    pub angle_deg: f64,
    pub force: f64,
}

/// Mapping from integer distance (1..=38) to 12 angle force entries (`None` = exceeds table range).
pub const REFERENCE_FORCE_TABLE: [(u16, [Option<f64>; 12]); 38] = [
    (1,  [Some(17.6), Some(12.7), Some(10.4), Some(10.2), Some(10.3), Some(10.7), Some(11.2), Some(12.0), Some(13.3), Some(15.4), Some(19.1), Some(28.2)]),
    (2,  [Some(28.2), Some(20.6), Some(17.0), Some(16.8), Some(17.0), Some(17.5), Some(18.4), Some(19.8), Some(22.0), Some(25.5), Some(31.9), Some(47.9)]),
    (3,  [Some(36.0), Some(26.4), Some(21.9), Some(21.7), Some(22.0), Some(22.7), Some(24.0), Some(25.8), Some(28.7), Some(33.4), Some(42.0), Some(63.9)]),
    (4,  [Some(42.5), Some(31.3), Some(26.1), Some(25.9), Some(26.3), Some(27.2), Some(28.7), Some(31.0), Some(34.5), Some(40.2), Some(50.8), Some(78.3)]),
    (5,  [Some(48.2), Some(35.6), Some(29.8), Some(29.6), Some(30.1), Some(31.2), Some(32.9), Some(35.6), Some(39.7), Some(46.4), Some(59.0), Some(91.7)]),
    (6,  [Some(53.4), Some(39.6), Some(33.2), Some(33.0), Some(33.6), Some(34.9), Some(36.9), Some(39.9), Some(44.6), Some(52.3), Some(66.6), Some(104.4)]),
    (7,  [Some(58.2), Some(43.2), Some(36.4), Some(36.2), Some(36.9), Some(38.3), Some(40.5), Some(43.9), Some(49.2), Some(57.8), Some(73.9), None]),
    (8,  [Some(62.7), Some(46.6), Some(39.3), Some(39.2), Some(40.0), Some(41.6), Some(44.0), Some(47.8), Some(53.6), Some(63.0), Some(80.9), None]),
    (9,  [Some(66.9), Some(49.9), Some(42.2), Some(42.1), Some(43.0), Some(44.7), Some(47.4), Some(51.5), Some(57.8), Some(68.1), Some(87.6), None]),
    (10, [Some(70.9), Some(53.0), Some(44.9), Some(44.9), Some(45.8), Some(47.7), Some(50.6), Some(55.0), Some(61.8), Some(73.0), Some(94.2), None]),
    (11, [Some(74.8), Some(55.9), Some(47.5), Some(47.5), Some(48.6), Some(50.5), Some(53.7), Some(58.4), Some(65.7), Some(77.8), Some(100.6), None]),
    (12, [Some(78.5), Some(58.7), Some(50.0), Some(50.1), Some(51.2), Some(53.3), Some(56.7), Some(61.7), Some(69.6), Some(82.5), None, None]),
    (13, [Some(82.0), Some(61.5), Some(52.4), Some(52.6), Some(53.8), Some(56.0), Some(59.6), Some(65.0), Some(73.7), Some(87.0), None, None]),
    (14, [Some(85.4), Some(64.2), Some(54.8), Some(55.0), Some(56.3), Some(58.7), Some(62.5), Some(68.2), Some(77.0), Some(91.5), None, None]),
    (15, [Some(88.8), Some(66.7), Some(57.1), Some(57.3), Some(58.7), Some(61.3), Some(65.3), Some(71.3), Some(80.6), Some(95.9), None, None]),
    (16, [Some(92.0), Some(69.2), Some(59.4), Some(59.6), Some(61.1), Some(63.8), Some(68.0), Some(74.3), Some(84.1), Some(100.2), None, None]),
    (17, [Some(95.2), Some(71.7), Some(61.6), Some(61.9), Some(63.5), Some(66.3), Some(70.7), Some(77.3), Some(87.6), None, None, None]),
    (18, [Some(98.2), Some(74.1), Some(63.7), Some(64.1), Some(65.8), Some(68.7), Some(73.3), Some(80.3), Some(91.0), None, None, None]),
    (19, [Some(101.2), Some(76.4), Some(65.8), Some(66.3), Some(68.0), Some(71.1), Some(75.9), Some(83.2), Some(94.4), None, None, None]),
    (20, [None, Some(78.7), Some(67.9), Some(68.4), Some(70.2), Some(73.5), Some(78.5), Some(86.1), Some(97.7), None, None, None]),
    (21, [None, Some(81.0), Some(69.9), Some(70.5), Some(72.4), Some(75.8), Some(81.0), Some(88.9), Some(101.0), None, None, None]),
    (22, [None, Some(83.2), Some(71.9), Some(72.6), Some(74.6), Some(78.1), Some(83.5), Some(91.7), None, None, None, None]),
    (23, [None, Some(85.4), Some(73.9), Some(74.6), Some(76.7), Some(80.4), Some(86.0), Some(94.5), None, None, None, None]),
    (24, [None, Some(87.5), Some(75.9), Some(76.6), Some(78.8), Some(82.6), Some(88.4), Some(97.2), None, None, None, None]),
    (25, [None, Some(89.6), Some(77.8), Some(78.6), Some(80.9), Some(84.8), Some(90.8), Some(99.9), None, None, None, None]),
    (26, [None, Some(91.7), Some(79.7), Some(80.6), Some(82.9), Some(87.0), Some(93.2), None, None, None, None, None]),
    (27, [None, Some(93.7), Some(81.5), Some(82.5), Some(85.0), Some(89.2), Some(95.6), None, None, None, None, None]),
    (28, [None, Some(95.7), Some(83.4), Some(84.4), Some(87.0), Some(91.3), Some(97.9), None, None, None, None, None]),
    (29, [None, Some(97.7), Some(85.2), Some(86.3), Some(89.0), Some(93.4), Some(100.2), None, None, None, None, None]),
    (30, [None, Some(99.7), Some(87.0), Some(88.2), Some(90.9), Some(95.6), None, None, None, None, None, None]),
    (31, [None, None, Some(88.8), Some(90.1), Some(92.9), Some(97.6), None, None, None, None, None, None]),
    (32, [None, None, Some(90.6), Some(91.9), Some(94.8), Some(99.7), None, None, None, None, None, None]),
    (33, [None, None, Some(92.4), Some(93.7), Some(96.8), Some(101.8), None, None, None, None, None, None]),
    (34, [None, None, Some(94.1), Some(95.6), Some(98.7), None, None, None, None, None, None, None]),
    (35, [None, None, Some(95.8), Some(97.4), Some(100.6), None, None, None, None, None, None, None]),
    (36, [None, None, Some(97.5), Some(99.1), None, None, None, None, None, None, None, None]),
    (37, [None, None, Some(99.2), Some(101.0), None, None, None, None, None, None, None, None]),
    (38, [None, None, Some(101.0), None, None, None, None, None, None, None, None, None]),
];

/// Return all 300 verified `(distance, angle_deg, force)` entries in distance/angle order.
pub fn iter_reference_points() -> Vec<ReferencePoint> {
    let mut out = Vec::with_capacity(300);
    for (dist, row) in REFERENCE_FORCE_TABLE {
        for (ang, maybe_force) in TABLE_ANGLES.into_iter().zip(row) {
            if let Some(force) = maybe_force {
                out.push(ReferencePoint {
                    distance: f64::from(dist),
                    angle_deg: f64::from(ang),
                    force,
                });
            }
        }
    }
    out
}

/// Look up a single reference force entry by integer distance and angle.
pub fn lookup_reference_force(distance: u16, angle_deg: u16) -> Option<f64> {
    let col = TABLE_ANGLES.iter().position(|&a| a == angle_deg)?;
    let (_, row) = REFERENCE_FORCE_TABLE.iter().find(|(d, _)| *d == distance)?;
    row[col]
}
