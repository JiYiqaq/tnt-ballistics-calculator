//! Pure-Rust contiguous image buffers, color conversions, separable morphology,
//! bilinear resizing, shear warping, and fast 8-connected components.

use tnt_platform::frame::RgbFrame;

/// Contiguous RGB float32 image in `[0.0, 1.0]`, row-major `(h, w, 3)`.
#[derive(Debug, Clone)]
pub struct RgbF32 {
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

/// Contiguous 2D boolean mask (`0` = false, `1` = true), row-major `(h, w)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mask2D {
    pub height: usize,
    pub width: usize,
    pub data: Vec<u8>,
}

/// Contiguous 2D float32 grid, row-major `(h, w)`.
#[derive(Debug, Clone)]
pub struct GridF32 {
    pub height: usize,
    pub width: usize,
    pub data: Vec<f32>,
}

/// One 8-connected component `(x1, y1, x2, y2, xs, ys)`.
#[derive(Debug, Clone)]
pub struct Component {
    pub x1: usize,
    pub y1: usize,
    pub x2: usize,
    pub y2: usize,
    pub xs: Vec<usize>,
    pub ys: Vec<usize>,
}

impl Component {
    #[inline]
    pub fn len(&self) -> usize {
        self.xs.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.xs.is_empty()
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.x2 - self.x1 + 1
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.y2 - self.y1 + 1
    }
}

impl RgbF32 {
    pub fn new(height: usize, width: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), height * width * 3);
        Self {
            height,
            width,
            data,
        }
    }

    pub fn zeros(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            data: vec![0.0; height * width * 3],
        }
    }

    pub fn filled(height: usize, width: usize, rgb: [f32; 3]) -> Self {
        let mut data = Vec::with_capacity(height * width * 3);
        for _ in 0..(height * width) {
            data.extend_from_slice(&rgb);
        }
        Self {
            height,
            width,
            data,
        }
    }

    /// Convert an `RgbFrame` (`u8`) to normalized `[0.0, 1.0]` `RgbF32`.
    pub fn from_u8_frame(frame: &RgbFrame) -> Self {
        let inv = 1.0f32 / 255.0f32;
        let data: Vec<f32> = frame.data.iter().map(|&b| (b as f32) * inv).collect();
        Self {
            height: frame.height as usize,
            width: frame.width as usize,
            data,
        }
    }

    /// Crop `[y1..y2, x1..x2]` directly from an `RgbFrame` (`u8`) into normalized `RgbF32`.
    pub fn crop_from_u8_frame(
        frame: &RgbFrame,
        x1: usize,
        y1: usize,
        x2: usize,
        y2: usize,
    ) -> Self {
        let fw = frame.width as usize;
        let fh = frame.height as usize;
        let x1 = x1.min(fw);
        let x2 = x2.min(fw).max(x1);
        let y1 = y1.min(fh);
        let y2 = y2.min(fh).max(y1);
        let w = x2 - x1;
        let h = y2 - y1;
        let inv = 1.0f32 / 255.0f32;
        let mut data = Vec::with_capacity(h * w * 3);
        for y in y1..y2 {
            let row_start = (y * fw + x1) * 3;
            let row_end = row_start + w * 3;
            for &b in &frame.data[row_start..row_end] {
                data.push((b as f32) * inv);
            }
        }
        Self {
            height: h,
            width: w,
            data,
        }
    }

    /// Crop `[y1..y2, x1..x2]` into a new contiguous `RgbF32`.
    pub fn crop(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> Self {
        let x1 = x1.min(self.width);
        let x2 = x2.min(self.width).max(x1);
        let y1 = y1.min(self.height);
        let y2 = y2.min(self.height).max(y1);
        let w = x2 - x1;
        let h = y2 - y1;
        let mut data = Vec::with_capacity(h * w * 3);
        for y in y1..y2 {
            let start = (y * self.width + x1) * 3;
            data.extend_from_slice(&self.data[start..start + w * 3]);
        }
        Self {
            height: h,
            width: w,
            data,
        }
    }

    /// Strided downsample `self[::step_y, ::step_x]`.
    pub fn downsample_step(&self, step_y: usize, step_x: usize) -> Self {
        let sy = step_y.max(1);
        let sx = step_x.max(1);
        let out_h = self.height.div_ceil(sy);
        let out_w = self.width.div_ceil(sx);
        let mut data = Vec::with_capacity(out_h * out_w * 3);
        let mut y = 0;
        while y < self.height {
            let mut x = 0;
            while x < self.width {
                let i = (y * self.width + x) * 3;
                data.push(self.data[i]);
                data.push(self.data[i + 1]);
                data.push(self.data[i + 2]);
                x += sx;
            }
            y += sy;
        }
        Self {
            height: out_h,
            width: out_w,
            data,
        }
    }

    #[inline]
    pub fn pixel(&self, y: usize, x: usize) -> [f32; 3] {
        let i = (y * self.width + x) * 3;
        [self.data[i], self.data[i + 1], self.data[i + 2]]
    }

    #[inline]
    pub fn set_pixel(&mut self, y: usize, x: usize, rgb: [f32; 3]) {
        let i = (y * self.width + x) * 3;
        self.data[i] = rgb[0];
        self.data[i + 1] = rgb[1];
        self.data[i + 2] = rgb[2];
    }

    pub fn is_empty(&self) -> bool {
        self.height == 0 || self.width == 0
    }

    /// Convert to `RgbFrame` (`u8`) with rounding & clamping.
    pub fn to_u8_frame(&self) -> RgbFrame {
        let data: Vec<u8> = self
            .data
            .iter()
            .map(|&v| (v.clamp(0.0, 1.0) * 255.0).round() as u8)
            .collect();
        RgbFrame {
            width: self.width as u32,
            height: self.height as u32,
            data,
        }
    }
}

impl Mask2D {
    pub fn zeros(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            data: vec![0; height * width],
        }
    }

    pub fn ones(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            data: vec![1; height * width],
        }
    }

    #[inline]
    pub fn get(&self, y: usize, x: usize) -> bool {
        self.data[y * self.width + x] != 0
    }

    #[inline]
    pub fn set(&mut self, y: usize, x: usize, val: bool) {
        self.data[y * self.width + x] = u8::from(val);
    }

    pub fn count(&self) -> usize {
        self.data.iter().filter(|&&b| b != 0).count()
    }

    pub fn any(&self) -> bool {
        self.data.iter().any(|&b| b != 0)
    }

    pub fn mean(&self) -> f64 {
        if self.data.is_empty() {
            0.0
        } else {
            self.count() as f64 / self.data.len() as f64
        }
    }

    pub fn invert(&self) -> Self {
        Self {
            height: self.height,
            width: self.width,
            data: self.data.iter().map(|&b| u8::from(b == 0)).collect(),
        }
    }

    pub fn bitand(&self, other: &Self) -> Self {
        debug_assert_eq!(self.height, other.height);
        debug_assert_eq!(self.width, other.width);
        Self {
            height: self.height,
            width: self.width,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| u8::from(a != 0 && b != 0))
                .collect(),
        }
    }

    pub fn bitor(&self, other: &Self) -> Self {
        debug_assert_eq!(self.height, other.height);
        debug_assert_eq!(self.width, other.width);
        Self {
            height: self.height,
            width: self.width,
            data: self
                .data
                .iter()
                .zip(&other.data)
                .map(|(&a, &b)| u8::from(a != 0 || b != 0))
                .collect(),
        }
    }
}

impl GridF32 {
    pub fn zeros(height: usize, width: usize) -> Self {
        Self {
            height,
            width,
            data: vec![0.0; height * width],
        }
    }

    pub fn new(height: usize, width: usize, data: Vec<f32>) -> Self {
        debug_assert_eq!(data.len(), height * width);
        Self {
            height,
            width,
            data,
        }
    }

    #[inline]
    pub fn get(&self, y: usize, x: usize) -> f32 {
        self.data[y * self.width + x]
    }

    #[inline]
    pub fn set(&mut self, y: usize, x: usize, v: f32) {
        self.data[y * self.width + x] = v;
    }

    pub fn crop(&self, x1: usize, y1: usize, x2: usize, y2: usize) -> Self {
        let x1 = x1.min(self.width);
        let x2 = x2.min(self.width).max(x1);
        let y1 = y1.min(self.height);
        let y2 = y2.min(self.height).max(y1);
        let w = x2 - x1;
        let h = y2 - y1;
        let mut data = Vec::with_capacity(h * w);
        for y in y1..y2 {
            let start = y * self.width + x1;
            data.extend_from_slice(&self.data[start..start + w]);
        }
        Self {
            height: h,
            width: w,
            data,
        }
    }
}

/// Elementwise max across RGB channels -> `GridF32`.
pub fn max3(rgb: &RgbF32) -> GridF32 {
    let n = rgb.height * rgb.width;
    let mut out = Vec::with_capacity(n);
    for px in rgb.data.as_chunks::<3>().0 {
        out.push(px[0].max(px[1]).max(px[2]));
    }
    GridF32::new(rgb.height, rgb.width, out)
}

/// Elementwise min across RGB channels -> `GridF32`.
pub fn min3(rgb: &RgbF32) -> GridF32 {
    let n = rgb.height * rgb.width;
    let mut out = Vec::with_capacity(n);
    for px in rgb.data.as_chunks::<3>().0 {
        out.push(px[0].min(px[1]).min(px[2]));
    }
    GridF32::new(rgb.height, rgb.width, out)
}

/// Convert float32 RGB `[0, 1]` -> `(S, V)`.
pub fn rgb_to_sv(rgb: &RgbF32) -> (GridF32, GridF32) {
    let n = rgb.height * rgb.width;
    let mut s = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let eps = 1e-6f32;
    for px in rgb.data.as_chunks::<3>().0 {
        let mx = px[0].max(px[1]).max(px[2]);
        let mn = px[0].min(px[1]).min(px[2]);
        s.push(if mx > eps { (mx - mn) / mx } else { 0.0 });
        v.push(mx);
    }
    (
        GridF32::new(rgb.height, rgb.width, s),
        GridF32::new(rgb.height, rgb.width, v),
    )
}

/// Branchless float32 RGB `[0, 1]` -> `(H [0, 360), S [0, 1], V [0, 1])`.
pub fn rgb_to_hsv(rgb: &RgbF32) -> (GridF32, GridF32, GridF32) {
    let n = rgb.height * rgb.width;
    let mut h = Vec::with_capacity(n);
    let mut s = Vec::with_capacity(n);
    let mut v = Vec::with_capacity(n);
    let eps = 1e-6f32;
    for px in rgb.data.as_chunks::<3>().0 {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        let mx = r.max(g).max(b);
        let mn = r.min(g).min(b);
        let df = mx - mn;
        let hv = if df > eps {
            let inv_df = 60.0f32 / df;
            if mx == r {
                let mut hr = (g - b) * inv_df;
                if hr < 0.0 {
                    hr += 360.0;
                }
                hr
            } else if mx == g {
                (b - r) * inv_df + 120.0
            } else {
                (r - g) * inv_df + 240.0
            }
        } else {
            0.0
        };
        let sv = if mx > eps { df / mx } else { 0.0 };
        h.push(hv);
        s.push(sv);
        v.push(mx);
    }
    (
        GridF32::new(rgb.height, rgb.width, h),
        GridF32::new(rgb.height, rgb.width, s),
        GridF32::new(rgb.height, rgb.width, v),
    )
}

fn bilinear_axis_params(in_len: usize, out_len: usize) -> Vec<(usize, usize, f32)> {
    let mut out = Vec::with_capacity(out_len);
    if out_len == 0 || in_len == 0 {
        return out;
    }
    let max_coord = (in_len as f32 - 1.0).max(0.0);
    for i in 0..out_len {
        let x = if out_len == 1 {
            0.0
        } else {
            max_coord * (i as f32) / ((out_len - 1) as f32)
        };
        let i0 = (x.floor() as usize).min(in_len - 1);
        let i1 = (i0 + 1).min(in_len - 1);
        let w = x - (i0 as f32);
        out.push((i0, i1, w));
    }
    out
}

/// Separable bilinear resize for 2D float32 grids (matches NumPy `linspace(0, in_len-1, out_len)`).
pub fn resize_grid_bilinear(grid: &GridF32, out_h: usize, out_w: usize) -> GridF32 {
    if grid.height == out_h && grid.width == out_w {
        return grid.clone();
    }
    if grid.height == 0 || grid.width == 0 || out_h == 0 || out_w == 0 {
        return GridF32::zeros(out_h, out_w);
    }
    let y_params = bilinear_axis_params(grid.height, out_h);
    let x_params = bilinear_axis_params(grid.width, out_w);

    // Vertical pass
    let mut row_interp = vec![0.0f32; out_h * grid.width];
    for (oy, &(y0, y1, wy)) in y_params.iter().enumerate() {
        let r0 = &grid.data[y0 * grid.width..(y0 + 1) * grid.width];
        let r1 = &grid.data[y1 * grid.width..(y1 + 1) * grid.width];
        let dst = &mut row_interp[oy * grid.width..(oy + 1) * grid.width];
        for x in 0..grid.width {
            dst[x] = r0[x] + (r1[x] - r0[x]) * wy;
        }
    }

    // Horizontal pass
    let mut out = vec![0.0f32; out_h * out_w];
    for oy in 0..out_h {
        let src = &row_interp[oy * grid.width..(oy + 1) * grid.width];
        let dst = &mut out[oy * out_w..(oy + 1) * out_w];
        for (ox, &(x0, x1, wx)) in x_params.iter().enumerate() {
            dst[ox] = src[x0] + (src[x1] - src[x0]) * wx;
        }
    }
    GridF32::new(out_h, out_w, out)
}

/// Separable bilinear resize for `(H, W, 3)` float32 RGB arrays.
pub fn resize_rgb_bilinear(rgb: &RgbF32, out_h: usize, out_w: usize) -> RgbF32 {
    if rgb.height == out_h && rgb.width == out_w {
        return rgb.clone();
    }
    if rgb.height == 0 || rgb.width == 0 || out_h == 0 || out_w == 0 {
        return RgbF32::zeros(out_h, out_w);
    }
    let y_params = bilinear_axis_params(rgb.height, out_h);
    let x_params = bilinear_axis_params(rgb.width, out_w);

    let in_row_len = rgb.width * 3;
    let mut row_interp = vec![0.0f32; out_h * in_row_len];
    for (oy, &(y0, y1, wy)) in y_params.iter().enumerate() {
        let r0 = &rgb.data[y0 * in_row_len..(y0 + 1) * in_row_len];
        let r1 = &rgb.data[y1 * in_row_len..(y1 + 1) * in_row_len];
        let dst = &mut row_interp[oy * in_row_len..(oy + 1) * in_row_len];
        for k in 0..in_row_len {
            dst[k] = r0[k] + (r1[k] - r0[k]) * wy;
        }
    }

    let mut out = vec![0.0f32; out_h * out_w * 3];
    for oy in 0..out_h {
        let src = &row_interp[oy * in_row_len..(oy + 1) * in_row_len];
        let dst = &mut out[oy * out_w * 3..(oy + 1) * out_w * 3];
        for (ox, &(x0, x1, wx)) in x_params.iter().enumerate() {
            let s0 = x0 * 3;
            let s1 = x1 * 3;
            let d = ox * 3;
            dst[d] = src[s0] + (src[s1] - src[s0]) * wx;
            dst[d + 1] = src[s0 + 1] + (src[s1 + 1] - src[s0 + 1]) * wx;
            dst[d + 2] = src[s0 + 2] + (src[s1 + 2] - src[s0 + 2]) * wx;
        }
    }
    RgbF32::new(out_h, out_w, out)
}

/// Anti-aliased RGB resize: 2x2 box decimation while `>= 2x` target, then separable bilinear.
pub fn resize_rgb_aa(rgb: &RgbF32, out_h: usize, out_w: usize) -> RgbF32 {
    if out_h == 0 || out_w == 0 {
        return RgbF32::zeros(out_h, out_w);
    }
    let mut cur = rgb.clone();
    while cur.height >= out_h * 2 && cur.width >= out_w * 2 {
        let nh = cur.height / 2;
        let nw = cur.width / 2;
        let mut next = vec![0.0f32; nh * nw * 3];
        for y in 0..nh {
            let y0 = 2 * y;
            let y1 = y0 + 1;
            for x in 0..nw {
                let x0 = 2 * x;
                let x1 = x0 + 1;
                let i00 = (y0 * cur.width + x0) * 3;
                let i10 = (y1 * cur.width + x0) * 3;
                let i01 = (y0 * cur.width + x1) * 3;
                let i11 = (y1 * cur.width + x1) * 3;
                let d = (y * nw + x) * 3;
                for c in 0..3 {
                    next[d + c] = 0.25
                        * (cur.data[i00 + c]
                            + cur.data[i10 + c]
                            + cur.data[i01 + c]
                            + cur.data[i11 + c]);
                }
            }
        }
        cur = RgbF32::new(nh, nw, next);
    }
    resize_rgb_bilinear(&cur, out_h, out_w)
}

/// Pure-Rust horizontal de-shear: `x_src = x_dst - shear_k * (y - cy)`.
pub fn horizontal_shear_bilinear(grid: &GridF32, shear_k: f32) -> GridF32 {
    let h = grid.height;
    let w = grid.width;
    let cy = 0.5 * (h as f32 - 1.0);
    let mut out = vec![0.0f32; h * w];
    for y in 0..h {
        let shift = shear_k * (y as f32 - cy);
        let row_src = &grid.data[y * w..(y + 1) * w];
        let row_dst = &mut out[y * w..(y + 1) * w];
        for (x, dst_cell) in row_dst.iter_mut().enumerate() {
            let x_src = (x as f32) - shift;
            let x0 = x_src.floor() as isize;
            let x1 = x0 + 1;
            let wx = x_src - (x0 as f32);
            let v0 = if x0 >= 0 && (x0 as usize) < w {
                row_src[x0 as usize]
            } else {
                0.0
            };
            let v1 = if x1 >= 0 && (x1 as usize) < w {
                row_src[x1 as usize]
            } else {
                0.0
            };
            *dst_cell = v0 * (1.0 - wx) + v1 * wx;
        }
    }
    GridF32::new(h, w, out)
}

/// 3x3 binomial blur (`[1,2,1; 2,4,2; 1,2,1]/16`) with zero padding.
pub fn blur3(grid: &GridF32) -> GridF32 {
    const K: [[f32; 3]; 3] = [
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
        [2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0],
        [1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0],
    ];
    let h = grid.height;
    let w = grid.width;
    let mut out = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (ky, krow) in K.iter().enumerate() {
                let sy = y as isize + ky as isize - 1;
                if sy < 0 || sy >= h as isize {
                    continue;
                }
                let syu = sy as usize;
                for (kx, &kv) in krow.iter().enumerate() {
                    let sx = x as isize + kx as isize - 1;
                    if sx < 0 || sx >= w as isize {
                        continue;
                    }
                    acc += kv * grid.data[syu * w + sx as usize];
                }
            }
            out[y * w + x] = acc;
        }
    }
    GridF32::new(h, w, out)
}

/// Separable 1D box dilation of radius `r`.
pub fn dilate_sep(mask: &Mask2D, r: usize) -> Mask2D {
    if r == 0 || mask.height == 0 || mask.width == 0 {
        return mask.clone();
    }
    let h = mask.height;
    let w = mask.width;
    let mut tmp = vec![0u8; h * w];
    // Horizontal pass via sliding count
    for y in 0..h {
        let row = &mask.data[y * w..(y + 1) * w];
        let dst = &mut tmp[y * w..(y + 1) * w];
        let mut cnt: usize = 0;
        let init_end = r.min(w - 1);
        for &cell in &row[..=init_end] {
            cnt += usize::from(cell != 0);
        }
        for x in 0..w {
            dst[x] = u8::from(cnt > 0);
            if x >= r {
                cnt -= usize::from(row[x - r] != 0);
            }
            if x + r + 1 < w {
                cnt += usize::from(row[x + r + 1] != 0);
            }
        }
    }
    // Vertical pass
    let mut out = vec![0u8; h * w];
    for x in 0..w {
        let mut cnt: usize = 0;
        let init_end = r.min(h - 1);
        for y in 0..=init_end {
            cnt += usize::from(tmp[y * w + x] != 0);
        }
        for y in 0..h {
            out[y * w + x] = u8::from(cnt > 0);
            if y >= r {
                cnt -= usize::from(tmp[(y - r) * w + x] != 0);
            }
            if y + r + 1 < h {
                cnt += usize::from(tmp[(y + r + 1) * w + x] != 0);
            }
        }
    }
    Mask2D {
        height: h,
        width: w,
        data: out,
    }
}

/// Separable 1D box erosion of radius `r` (`~dilate_sep(~mask, r)` matching Python zero-pad boundary!).
pub fn erode_sep(mask: &Mask2D, r: usize) -> Mask2D {
    if r == 0 || mask.height == 0 || mask.width == 0 {
        return mask.clone();
    }
    // Note: Python `_erode_sep` calls `~_dilate_sep(~mask, r)` where `_dilate_sep` pads with False.
    // Inverting mask first makes outside-border False -> after invert it's NOT dilated from outside.
    // Matching Python exact semantics:
    dilate_sep(&mask.invert(), r).invert()
}

/// Fast 8-connected components via sentinelled 1-px padded DFS.
pub fn connected_components(mask: &Mask2D) -> Vec<Component> {
    let h = mask.height;
    let w = mask.width;
    if h == 0 || w == 0 {
        return Vec::new();
    }

    // Find tight active bbox
    let mut y0 = h;
    let mut y1 = 0usize;
    let mut x0 = w;
    let mut x1 = 0usize;
    let mut any = false;
    for y in 0..h {
        let row = &mask.data[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v != 0 {
                any = true;
                y0 = y0.min(y);
                y1 = y1.max(y);
                x0 = x0.min(x);
                x1 = x1.max(x);
            }
        }
    }
    if !any {
        return Vec::new();
    }

    let sh = y1 - y0 + 1;
    let sw = x1 - x0 + 1;
    let stride = sw + 2;
    let mut flat = vec![0u8; (sh + 2) * stride];
    for ry in 0..sh {
        let src_start = (y0 + ry) * w + x0;
        let dst_start = (ry + 1) * stride + 1;
        flat[dst_start..dst_start + sw].copy_from_slice(&mask.data[src_start..src_start + sw]);
    }

    let offsets: [isize; 8] = [
        -(stride as isize) - 1,
        -(stride as isize),
        -(stride as isize) + 1,
        -1,
        1,
        (stride as isize) - 1,
        stride as isize,
        (stride as isize) + 1,
    ];

    let mut comps = Vec::new();
    let mut stack = Vec::with_capacity(64);
    for ry in 1..=sh {
        let row_base = ry * stride;
        for rx in 1..=sw {
            let idx0 = row_base + rx;
            if flat[idx0] == 0 {
                continue;
            }
            flat[idx0] = 0;
            stack.clear();
            stack.push(idx0);
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            let mut bx1 = usize::MAX;
            let mut by1 = usize::MAX;
            let mut bx2 = 0usize;
            let mut by2 = 0usize;

            while let Some(idx) = stack.pop() {
                let cy = idx / stride - 1 + y0;
                let cx = idx % stride - 1 + x0;
                xs.push(cx);
                ys.push(cy);
                bx1 = bx1.min(cx);
                by1 = by1.min(cy);
                bx2 = bx2.max(cx);
                by2 = by2.max(cy);

                for &off in &offsets {
                    let ni = (idx as isize + off) as usize;
                    if flat[ni] != 0 {
                        flat[ni] = 0;
                        stack.push(ni);
                    }
                }
            }
            comps.push(Component {
                x1: bx1,
                y1: by1,
                x2: bx2,
                y2: by2,
                xs,
                ys,
            });
        }
    }
    comps
}

/// Edge-barrier geodesic pre-filter stripping giant sky/lava blobs without touching ringed dots.
pub fn strip_large_blobs(
    mask: &Mask2D,
    core_radius: usize,
    smooth_mask: Option<&Mask2D>,
) -> Mask2D {
    if !mask.any() {
        return mask.clone();
    }
    let mut giant = erode_sep(mask, core_radius);
    if !giant.any() {
        return mask.clone();
    }
    let grow_domain = match smooth_mask {
        Some(sm) => mask.bitand(sm),
        None => mask.clone(),
    };
    for _ in 0..(core_radius + 3) {
        let dil = dilate_sep(&giant, 1);
        let mut changed = false;
        for i in 0..giant.data.len() {
            let nxt = u8::from(giant.data[i] != 0 || (grow_domain.data[i] != 0 && dil.data[i] != 0));
            if nxt != giant.data[i] {
                giant.data[i] = nxt;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut out = mask.clone();
    for i in 0..out.data.len() {
        if giant.data[i] != 0 {
            out.data[i] = 0;
        }
    }
    out
}

/// Linear-interpolation percentile matching `numpy.percentile(..., q)` for `q in [0, 100]`.
pub fn percentile_f32(vals: &[f32], q: f64) -> f32 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    if n == 1 {
        return sorted[0];
    }
    let pos = (q.clamp(0.0, 100.0) / 100.0) * ((n - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let frac = (pos - lo as f64) as f32;
    sorted[lo] + (sorted[hi] - sorted[lo]) * frac
}

/// Median of a non-empty float32 slice.
pub fn median_f32(vals: &[f32]) -> f32 {
    percentile_f32(vals, 50.0)
}

/// Median of a non-empty float64 slice.
pub fn median_f64(vals: &[f64]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}
