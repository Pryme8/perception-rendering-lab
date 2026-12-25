// Standalone #![no_std] WebAssembly core for RSI5 Canonical Tangent-Frame Surface Subdivision Codec.
// Bit-exact identical to thread/packet_carc.mjs (encodePacketsSubdivCARC / decodePacketsSubdivCARC).
// Build (zero crates, zero external deps):
//   rustc --target wasm32-unknown-unknown --crate-type=cdylib -C opt-level=3 -C lto=fat -C codegen-units=1 -C panic=abort -C strip=symbols -C target-feature=+simd128 -o thread/rsi5_wasm.wasm thread/rsi5_wasm.rs
#![no_std]
#![allow(clippy::too_many_arguments)]

use core::arch::wasm32;
use core::panic::PanicInfo;
use core::slice;

#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    wasm32::unreachable()
}

// ============================================================ Minimal linear-memory bump allocator
extern "C" {
    static __heap_base: u8;
}
static mut HEAP_PTR: usize = 0;

#[inline(always)]
unsafe fn ensure_heap_init() {
    if HEAP_PTR == 0 {
        HEAP_PTR = (&__heap_base as *const u8 as usize + 15) & !15;
    }
}

#[no_mangle]
pub unsafe extern "C" fn wasm_mark() -> usize {
    ensure_heap_init();
    HEAP_PTR
}

#[no_mangle]
pub unsafe extern "C" fn wasm_reset(mark: usize) {
    HEAP_PTR = mark;
}

#[no_mangle]
pub unsafe extern "C" fn wasm_alloc(size: usize) -> *mut u8 {
    ensure_heap_init();
    let ptr = (HEAP_PTR + 15) & !15;
    let end = ptr + size;
    let cur_bytes = wasm32::memory_size(0) * 65536;
    if end > cur_bytes {
        let need_pages = (end - cur_bytes + 65535) / 65536;
        let prev = wasm32::memory_grow(0, need_pages);
        if prev == usize::MAX {
            wasm32::unreachable();
        }
    }
    HEAP_PTR = end;
    ptr as *mut u8
}

#[link(wasm_import_module = "env")]
extern "C" {
    fn js_snap(
        ax: i32, b_ax: i32, c_ax: i32,
        b_val: i32, c_val: i32, pred_ax: i32, max_delta: f64,
        nx: f64, ny: f64, nz: f64,
        out6: *mut i32,
    ) -> i32;
}

// ============================================================ Exact IEEE-754 JS-matched math (native 1-instruction WASM f64.sqrt & f64.floor)
const AC_TOP: u64 = 0x4000_0000;
const AC_HALF: u64 = 0x2000_0000;
const AC_Q1: u64 = 0x1000_0000;
const AC_Q3: u64 = 0x3000_0000;
const P14_MAX: u64 = 16384;
const P14_HALF: u16 = 8192;
const S45: f64 = core::f64::consts::FRAC_1_SQRT_2;
const DIRS_0: [[f64; 2]; 4] = [[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.0, -1.0]];
const DIRS_45: [[f64; 2]; 4] = [[S45, S45], [-S45, S45], [-S45, -S45], [S45, -S45]];

#[inline(always)]
fn f_floor(x: f64) -> f64 {
    wasm32::f64x2_extract_lane::<0>(wasm32::f64x2_floor(wasm32::f64x2_splat(x)))
}

#[inline(always)]
fn f_sqrt(x: f64) -> f64 {
    wasm32::f64x2_extract_lane::<0>(wasm32::f64x2_sqrt(wasm32::f64x2_splat(x)))
}

#[inline(always)]
fn js_round(x: f64) -> i32 {
    f_floor(x + 0.5) as i32
}

#[inline(always)]
fn wrap_sub(a: i32, b: i32, bits: u32) -> i32 {
    let m = 1i32 << bits;
    let h = m >> 1;
    let mut d = (a - b) % m;
    if d >= h { d -= m; }
    if d < -h { d += m; }
    d
}

#[inline(always)]
fn wrap_add(b: i32, d: i32, bits: u32, signed: bool) -> i32 {
    let m = 1i32 << bits;
    let mut v = ((b + d) % m + m) % m;
    if signed && v >= (m >> 1) { v -= m; }
    v
}

#[inline(always)]
fn oct_enc_i16(nx: f64, ny: f64, nz: f64) -> (i32, i32) {
    let mut s = nx.abs() + ny.abs() + nz.abs();
    if s == 0.0 { s = 1.0; }
    let mut u = nx / s;
    let mut v = ny / s;
    if nz < 0.0 {
        let a = u;
        let su = if a < 0.0 { -1.0 } else { 1.0 };
        let sv = if v < 0.0 { -1.0 } else { 1.0 };
        u = (1.0 - v.abs()) * su;
        v = (1.0 - a.abs()) * sv;
    }
    let cu = if u < -1.0 { -1.0 } else if u > 1.0 { 1.0 } else { u };
    let cv = if v < -1.0 { -1.0 } else if v > 1.0 { 1.0 } else { v };
    (js_round(cu * 32767.0), js_round(cv * 32767.0))
}

#[inline(always)]
fn oct_dec_i16(qu: i32, qv: i32) -> (f64, f64, f64) {
    let u = qu as f64 / 32767.0;
    let v = qv as f64 / 32767.0;
    let nz = 1.0 - u.abs() - v.abs();
    let nx = if nz < 0.0 { (1.0 - v.abs()) * (if u < 0.0 { -1.0 } else { 1.0 }) } else { u };
    let ny = if nz < 0.0 { (1.0 - u.abs()) * (if v < 0.0 { -1.0 } else { 1.0 }) } else { v };
    let mut l = f_sqrt(nx * nx + ny * ny + nz * nz);
    if l == 0.0 { l = 1.0; }
    (nx / l, ny / l, nz / l)
}

#[inline(always)]
fn tangent_frame(nx: f64, ny: f64, nz: f64) -> (f64, f64, f64, f64, f64, f64) {
    let (mut t1x, mut t1y, mut t1z) = if nx.abs() < 0.8 { (0.0, -nz, ny) } else { (-nz, 0.0, nx) };
    let mut l = f_sqrt(t1x * t1x + t1y * t1y + t1z * t1z);
    if l == 0.0 { l = 1.0; }
    t1x /= l; t1y /= l; t1z /= l;
    let t2x = ny * t1z - nz * t1y;
    let t2y = nz * t1x - nx * t1z;
    let t2z = nx * t1y - ny * t1x;
    (t1x, t1y, t1z, t2x, t2y, t2z)
}

// ============================================================ 14-bit Adaptive Binary Range Coder (Witten-Neal-Cleary 30-bit)
const S_CTX: usize = 64;
const N_LV_CTX: usize = 11;
const TOTAL_CTX: usize = 78 * S_CTX;

struct RangeEnc<'a> {
    buf: &'a mut [u8],
    len: usize,
    cur: u8,
    bits: u8,
    low: u64,
    high: u64,
    pending: u32,
    p: &'a mut [u16],
}

impl<'a> RangeEnc<'a> {
    fn new(buf: &'a mut [u8], p: &'a mut [u16]) -> Self {
        for v in p.iter_mut() { *v = P14_HALF; }
        Self { buf, len: 0, cur: 0, bits: 0, low: 0, high: AC_TOP - 1, pending: 0, p }
    }
    #[inline(always)]
    fn copy_ctx(&mut self, dst: usize, src: usize, len: usize) {
        for i in 0..len { self.p[dst + i] = self.p[src + i]; }
    }
    #[inline(always)]
    fn write_bit(&mut self, b: u8) {
        self.cur = (self.cur << 1) | b;
        self.bits += 1;
        if self.bits == 8 {
            if self.len < self.buf.len() { unsafe { *self.buf.get_unchecked_mut(self.len) = self.cur; } }
            self.len += 1;
            self.cur = 0;
            self.bits = 0;
        }
    }
    #[inline(always)]
    fn emit(&mut self, b: u8) {
        self.write_bit(b);
        let inv = b ^ 1;
        while self.pending > 0 {
            self.write_bit(inv);
            self.pending -= 1;
        }
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize, b: u8) {
        let p0 = unsafe { *self.p.get_unchecked(ctx) } as u64;
        let range = self.high - self.low + 1;
        let mid = self.low + ((range * p0) >> 14) - 1;
        if b == 0 { self.high = mid; } else { self.low = mid + 1; }
        loop {
            if self.high < AC_HALF {
                self.emit(0);
            } else if self.low >= AC_HALF {
                self.emit(1);
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_Q1 && self.high < AC_Q3 {
                self.pending += 1;
                self.low -= AC_Q1;
                self.high -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
        let np = if b == 0 { p0 + ((P14_MAX - p0) >> 5) } else { p0 - (p0 >> 5) };
        let cl = if np < 4 { 4 } else if np > P14_MAX - 4 { (P14_MAX - 4) as u16 } else { np as u16 };
        unsafe { *self.p.get_unchecked_mut(ctx) = cl; }
    }
    #[inline(always)]
    fn bypass(&mut self, b: u8) {
        let range = self.high - self.low + 1;
        let mid = self.low + (range >> 1) - 1;
        if b == 0 { self.high = mid; } else { self.low = mid + 1; }
        loop {
            if self.high < AC_HALF {
                self.emit(0);
            } else if self.low >= AC_HALF {
                self.emit(1);
                self.low -= AC_HALF;
                self.high -= AC_HALF;
            } else if self.low >= AC_Q1 && self.high < AC_Q3 {
                self.pending += 1;
                self.low -= AC_Q1;
                self.high -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
        }
    }
    #[inline(always)]
    fn signed(&mut self, base: usize, val: i32) {
        if val == 0 { self.bit(base, 0); return; }
        self.bit(base, 1);
        self.bit(base + 1, if val < 0 { 1 } else { 0 });
        let mag = val.unsigned_abs();
        let k = (31 - mag.leading_zeros()) as usize;
        for i in 0..k { self.bit(base + 2 + i, 1); }
        if k < 16 { self.bit(base + 2 + k, 0); }
        let rem = mag - (1u32 << k);
        let mut b = k as i32 - 1;
        while b >= 0 {
            let bit = ((rem >> (b as u32)) & 1) as u8;
            let top_idx = (k as i32 - 1 - b) as usize;
            if top_idx < 2 { self.bit(base + 19 + k * 2 + top_idx, bit); }
            else { self.bypass(bit); }
            b -= 1;
        }
    }
    fn finish(&mut self) -> usize {
        self.pending += 1;
        if self.low < AC_Q1 { self.emit(0); } else { self.emit(1); }
        if self.bits > 0 {
            if self.len < self.buf.len() { self.buf[self.len] = self.cur << (8 - self.bits); }
            self.len += 1;
        }
        self.len
    }
    #[inline(always)]
    fn cur_bits(&self) -> u64 {
        (self.len as u64) * 8 + (self.bits as u64) + (self.pending as u64)
    }
}

struct RangeDec<'a> {
    buf: &'a [u8],
    pos: usize,
    cur: u8,
    bits: u8,
    low: u64,
    high: u64,
    code: u64,
    p: &'a mut [u16],
}

impl<'a> RangeDec<'a> {
    fn new(buf: &'a [u8], offset: usize, p: &'a mut [u16]) -> Self {
        for v in p.iter_mut() { *v = P14_HALF; }
        let mut d = Self { buf, pos: offset, cur: 0, bits: 0, low: 0, high: AC_TOP - 1, code: 0, p };
        for _ in 0..30 { d.code = (d.code << 1) | (d.read_bit() as u64); }
        d
    }
    #[inline(always)]
    fn copy_ctx(&mut self, dst: usize, src: usize, len: usize) {
        for i in 0..len { self.p[dst + i] = self.p[src + i]; }
    }
    #[inline(always)]
    fn read_bit(&mut self) -> u8 {
        if self.bits == 0 {
            self.cur = if self.pos < self.buf.len() { let b = unsafe { *self.buf.get_unchecked(self.pos) }; self.pos += 1; b } else { 0 };
            self.bits = 8;
        }
        self.bits -= 1;
        (self.cur >> self.bits) & 1
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize) -> u8 {
        let p0 = unsafe { *self.p.get_unchecked(ctx) } as u64;
        let range = self.high - self.low + 1;
        let mid = self.low + ((range * p0) >> 14) - 1;
        let b = if self.code <= mid { self.high = mid; 0 } else { self.low = mid + 1; 1 };
        loop {
            if self.high < AC_HALF {
            } else if self.low >= AC_HALF {
                self.low -= AC_HALF; self.high -= AC_HALF; self.code -= AC_HALF;
            } else if self.low >= AC_Q1 && self.high < AC_Q3 {
                self.low -= AC_Q1; self.high -= AC_Q1; self.code -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | (self.read_bit() as u64);
        }
        let np = if b == 0 { p0 + ((P14_MAX - p0) >> 5) } else { p0 - (p0 >> 5) };
        let cl = if np < 4 { 4 } else if np > P14_MAX - 4 { (P14_MAX - 4) as u16 } else { np as u16 };
        unsafe { *self.p.get_unchecked_mut(ctx) = cl; }
        b
    }
    #[inline(always)]
    fn bypass(&mut self) -> u8 {
        let range = self.high - self.low + 1;
        let mid = self.low + (range >> 1) - 1;
        let b = if self.code <= mid { self.high = mid; 0 } else { self.low = mid + 1; 1 };
        loop {
            if self.high < AC_HALF {
            } else if self.low >= AC_HALF {
                self.low -= AC_HALF; self.high -= AC_HALF; self.code -= AC_HALF;
            } else if self.low >= AC_Q1 && self.high < AC_Q3 {
                self.low -= AC_Q1; self.high -= AC_Q1; self.code -= AC_Q1;
            } else {
                break;
            }
            self.low <<= 1;
            self.high = (self.high << 1) | 1;
            self.code = (self.code << 1) | (self.read_bit() as u64);
        }
        b
    }
    #[inline(always)]
    fn signed(&mut self, base: usize) -> i32 {
        if self.bit(base) == 0 { return 0; }
        let neg = self.bit(base + 1) != 0;
        let mut k = 0usize;
        while k < 16 && self.bit(base + 2 + k) == 1 { k += 1; }
        let mut rem = 0u32;
        let mut b = k as i32 - 1;
        while b >= 0 {
            let top_idx = (k as i32 - 1 - b) as usize;
            let bit = if top_idx < 2 { self.bit(base + 19 + k * 2 + top_idx) } else { self.bypass() };
            rem = (rem << 1) | (bit as u32);
            b -= 1;
        }
        let mag = ((1u32 << k) + rem) as i32;
        if neg { -mag } else { mag }
    }
}

// ============================================================ Fast Open-Addressed Spatial Hash (packed [x,y,z,next] + AABB cell-distance pruning + i64 dist2!)
struct SpatialHash<'a> {
    cell: f64,
    inv: f64,
    mask: u32,
    head: &'a mut [i32],
    pnext: &'a mut [i32], // 4 i32s per point: [x, y, z, next] -> 16B single cache line!
}

const OFF27: [[i32; 3]; 27] = [
    [0,0,0],
    [1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1],
    [1,1,0],[1,-1,0],[-1,1,0],[-1,-1,0],[1,0,1],[1,0,-1],[-1,0,1],[-1,0,-1],[0,1,1],[0,1,-1],[0,-1,1],[0,-1,-1],
    [1,1,1],[1,1,-1],[1,-1,1],[1,-1,-1],[-1,1,1],[-1,1,-1],[-1,-1,1],[-1,-1,-1],
];

impl<'a> SpatialHash<'a> {
    #[inline(always)]
    fn slot(&self, cx: i32, cy: i32, cz: i32) -> usize {
        let h = (cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32;
        (h & self.mask) as usize
    }
    #[inline(always)]
    fn insert(&mut self, idx: usize, x: i32, y: i32, z: i32) {
        let s = self.slot(f_floor(x as f64 * self.inv) as i32, f_floor(y as f64 * self.inv) as i32, f_floor(z as f64 * self.inv) as i32);
        let p = idx * 4;
        unsafe {
            *self.pnext.get_unchecked_mut(p) = x;
            *self.pnext.get_unchecked_mut(p + 1) = y;
            *self.pnext.get_unchecked_mut(p + 2) = z;
            *self.pnext.get_unchecked_mut(p + 3) = *self.head.get_unchecked(s);
            *self.head.get_unchecked_mut(s) = idx as i32;
        }
    }
    fn rebuild(&mut self, out: &[i32], count: usize, new_cell: f64) {
        let c = if new_cell < 1.0 { 1.0 } else { new_cell };
        self.cell = c;
        self.inv = 1.0 / c;
        for v in self.head.iter_mut() { *v = -1; }
        let inv = self.inv;
        let mask = self.mask;
        for i in 0..count {
            let o = i * 8; let p = i * 4;
            unsafe {
                let x = *out.get_unchecked(o);
                let y = *out.get_unchecked(o + 1);
                let z = *out.get_unchecked(o + 2);
                let cx = f_floor(x as f64 * inv) as i32;
                let cy = f_floor(y as f64 * inv) as i32;
                let cz = f_floor(z as f64 * inv) as i32;
                let s = (((cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32) & mask) as usize;
                *self.pnext.get_unchecked_mut(p) = x;
                *self.pnext.get_unchecked_mut(p + 1) = y;
                *self.pnext.get_unchecked_mut(p + 2) = z;
                *self.pnext.get_unchecked_mut(p + 3) = *self.head.get_unchecked(s);
                *self.head.get_unchecked_mut(s) = i as i32;
            }
        }
    }
    // Center-first exact AABB-pruned nearest squared distance with i64 inner loop!
    #[inline]
    fn nearest_d2_early(&self, x: i32, y: i32, z: i32, cutoff2: f64, max_d2: f64) -> f64 {
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = f_floor(xf * self.inv) as i32;
        let cy = f_floor(yf * self.inv) as i32;
        let cz = f_floor(zf * self.inv) as i32;
        let cell = self.cell;
        let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
        let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
        let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
        let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
        let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
        let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
        let ex2 = [dxn * dxn, 0.0, dxp * dxp];
        let ey2 = [dyn_ * dyn_, 0.0, dyp * dyp];
        let ez2 = [dzn * dzn, 0.0, dzp * dzp];
        let cutoff_i = cutoff2;
        let mut best_i = (max_d2 + 1.0) as i64;
        let mut best_f = max_d2;
        let mask = self.mask;
        for off in &OFF27 {
            let min_d2 = ex2[(off[0] + 1) as usize] + ey2[(off[1] + 1) as usize] + ez2[(off[2] + 1) as usize];
            if min_d2 >= best_f { continue; }
            let s = (((cx.wrapping_add(off[0]).wrapping_mul(73856093)
                ^ cy.wrapping_add(off[1]).wrapping_mul(19349663)
                ^ cz.wrapping_add(off[2]).wrapping_mul(83492791)) as u32) & mask) as usize;
            let mut j = unsafe { *self.head.get_unchecked(s) };
            while j >= 0 {
                let p = (j as usize) * 4;
                unsafe {
                    let d0 = (*self.pnext.get_unchecked(p) - x) as i64;
                    let d1 = (*self.pnext.get_unchecked(p + 1) - y) as i64;
                    let d2 = (*self.pnext.get_unchecked(p + 2) - z) as i64;
                    let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                    if dist2 < best_i {
                        let df = dist2 as f64;
                        if df < best_f {
                            if df < cutoff_i { return df; }
                            best_f = df;
                            best_i = dist2;
                        }
                    }
                    j = *self.pnext.get_unchecked(p + 3);
                }
            }
        }
        best_f
    }
    #[inline]
    fn knn(&self, x: i32, y: i32, z: i32, k: usize, radius: i32, bi: &mut [usize; 20], bd: &mut [f64; 20]) -> usize {
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = f_floor(xf * self.inv) as i32;
        let cy = f_floor(yf * self.inv) as i32;
        let cz = f_floor(zf * self.inv) as i32;
        let mask = self.mask;
        let mut len = 0usize;
        let mut worst_i: i64 = i64::MAX;
        let mut worst_f = 1e30f64;
        if radius == 1 {
            let cell = self.cell;
            let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
            let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
            let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
            let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
            let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
            let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
            let ex2 = [dxn * dxn, 0.0, dxp * dxp];
            let ey2 = [dyn_ * dyn_, 0.0, dyp * dyp];
            let ez2 = [dzn * dzn, 0.0, dzp * dzp];
            for off in &OFF27 {
                if len == k {
                    let min_d2 = ex2[(off[0] + 1) as usize] + ey2[(off[1] + 1) as usize] + ez2[(off[2] + 1) as usize];
                    if min_d2 > worst_f { continue; }
                }
                let s = (((cx.wrapping_add(off[0]).wrapping_mul(73856093)
                    ^ cy.wrapping_add(off[1]).wrapping_mul(19349663)
                    ^ cz.wrapping_add(off[2]).wrapping_mul(83492791)) as u32) & mask) as usize;
                let mut j = unsafe { *self.head.get_unchecked(s) };
                while j >= 0 {
                    let ju = j as usize;
                    let p = ju * 4;
                    unsafe {
                        let d0 = (*self.pnext.get_unchecked(p) - x) as i64;
                        let d1 = (*self.pnext.get_unchecked(p + 1) - y) as i64;
                        let d2 = (*self.pnext.get_unchecked(p + 2) - z) as i64;
                        let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                        if len < k {
                            let dist2 = dist2_i as f64;
                            let mut pos = len; len += 1;
                            *bi.get_unchecked_mut(pos) = ju; *bd.get_unchecked_mut(pos) = dist2;
                            while pos > 0 && *bd.get_unchecked(pos) < *bd.get_unchecked(pos - 1) {
                                bd.swap(pos, pos - 1); bi.swap(pos, pos - 1); pos -= 1;
                            }
                            if len == k { worst_f = *bd.get_unchecked(k - 1); worst_i = worst_f as i64; }
                        } else if dist2_i < worst_i {
                            let dist2 = dist2_i as f64;
                            let mut pos = k - 1;
                            *bi.get_unchecked_mut(pos) = ju; *bd.get_unchecked_mut(pos) = dist2;
                            while pos > 0 && *bd.get_unchecked(pos) < *bd.get_unchecked(pos - 1) {
                                bd.swap(pos, pos - 1); bi.swap(pos, pos - 1); pos -= 1;
                            }
                            worst_f = *bd.get_unchecked(k - 1); worst_i = worst_f as i64;
                        }
                        j = *self.pnext.get_unchecked(p + 3);
                    }
                }
            }
            return len;
        }
        for dz in -radius..=radius {
            let hz = cz.wrapping_add(dz).wrapping_mul(83492791);
            for dy in -radius..=radius {
                let hyz = cy.wrapping_add(dy).wrapping_mul(19349663) ^ hz;
                for dx in -radius..=radius {
                    let s = (((cx.wrapping_add(dx).wrapping_mul(73856093) ^ hyz) as u32) & mask) as usize;
                    let mut j = unsafe { *self.head.get_unchecked(s) };
                    while j >= 0 {
                        let ju = j as usize;
                        let p = ju * 4;
                        unsafe {
                            let d0 = (*self.pnext.get_unchecked(p) - x) as i64;
                            let d1 = (*self.pnext.get_unchecked(p + 1) - y) as i64;
                            let d2 = (*self.pnext.get_unchecked(p + 2) - z) as i64;
                            let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                            if len < k {
                                let dist2 = dist2_i as f64;
                                let mut pos = len; len += 1;
                                *bi.get_unchecked_mut(pos) = ju; *bd.get_unchecked_mut(pos) = dist2;
                                while pos > 0 && *bd.get_unchecked(pos) < *bd.get_unchecked(pos - 1) {
                                    bd.swap(pos, pos - 1); bi.swap(pos, pos - 1); pos -= 1;
                                }
                                if len == k { worst_f = *bd.get_unchecked(k - 1); worst_i = worst_f as i64; }
                            } else if dist2_i < worst_i {
                                let dist2 = dist2_i as f64;
                                let mut pos = k - 1;
                                *bi.get_unchecked_mut(pos) = ju; *bd.get_unchecked_mut(pos) = dist2;
                                while pos > 0 && *bd.get_unchecked(pos) < *bd.get_unchecked(pos - 1) {
                                    bd.swap(pos, pos - 1); bi.swap(pos, pos - 1); pos -= 1;
                                }
                                worst_f = *bd.get_unchecked(k - 1); worst_i = worst_f as i64;
                            }
                            j = *self.pnext.get_unchecked(p + 3);
                        }
                    }
                }
            }
        }
        len
    }
}

// ============================================================ Const-Generic SIMD128 Cholesky SPD Solver (L L^T = M, upper triangle input, 0 pivots, 100% JS-bit-exact!)
#[inline(always)]
fn solve_spd<const N: usize, const RHS: usize>(m: &mut [f64], b: &mut [f64], sol: &mut [f64]) -> bool {
    let mut inv_d = [0.0f64; N];
    unsafe {
        let m_ptr = m.as_mut_ptr();
        let b_ptr = b.as_mut_ptr();
        let s_ptr = sol.as_mut_ptr();
        // Factor M = L L^T storing L in lower triangle (row i has L[i, 0..=i]) from upper triangle M[i, j] (j >= i)
        for i in 0..N {
            let mut s = *m_ptr.add(i * N + i);
            let ri = i * N;
            for k in 0..i {
                let lik = *m_ptr.add(ri + k);
                s -= lik * lik;
            }
            if s <= 1e-12 { return false; }
            let lii = f_sqrt(s);
            let id = 1.0 / lii;
            *m_ptr.add(ri + i) = lii;
            *inv_d.get_unchecked_mut(i) = id;
            for j in (i + 1)..N {
                let rj = j * N;
                let mut t = *m_ptr.add(ri + j); // read upper triangle M[i, j]
                for k in 0..i {
                    t -= *m_ptr.add(ri + k) * *m_ptr.add(rj + k);
                }
                *m_ptr.add(rj + i) = t * id; // write lower triangle L[j, i]
            }
        }
        // Forward substitution: L y = b (overwrite b with y; RHS lanes vectorized with f64x2 -> exact same IEEE-754 order!)
        for i in 0..N {
            let ri = i * N;
            let bi = i * RHS;
            let id = *inv_d.get_unchecked(i);
            let mut k = 0;
            while k + 2 <= RHS {
                let mut acc = wasm32::v128_load(b_ptr.add(bi + k) as *const wasm32::v128);
                for c in 0..i {
                    let vc = wasm32::f64x2_splat(*m_ptr.add(ri + c));
                    let yc = wasm32::v128_load(b_ptr.add(c * RHS + k) as *const wasm32::v128);
                    acc = wasm32::f64x2_sub(acc, wasm32::f64x2_mul(vc, yc));
                }
                wasm32::v128_store(b_ptr.add(bi + k) as *mut wasm32::v128, wasm32::f64x2_mul(acc, wasm32::f64x2_splat(id)));
                k += 2;
            }
            if k < RHS {
                let mut acc = *b_ptr.add(bi + k);
                for c in 0..i { acc -= *m_ptr.add(ri + c) * *b_ptr.add(c * RHS + k); }
                *b_ptr.add(bi + k) = acc * id;
            }
        }
        // Back substitution: L^T sol = y
        let mut r = N as i32 - 1;
        while r >= 0 {
            let i = r as usize;
            let bi = i * RHS;
            let id = *inv_d.get_unchecked(i);
            let mut k = 0;
            while k + 2 <= RHS {
                let mut acc = wasm32::v128_load(b_ptr.add(bi + k) as *const wasm32::v128);
                for j in (i + 1)..N {
                    let vji = wasm32::f64x2_splat(*m_ptr.add(j * N + i));
                    let sj = wasm32::v128_load(s_ptr.add(j * RHS + k) as *const wasm32::v128);
                    acc = wasm32::f64x2_sub(acc, wasm32::f64x2_mul(vji, sj));
                }
                wasm32::v128_store(s_ptr.add(bi + k) as *mut wasm32::v128, wasm32::f64x2_mul(acc, wasm32::f64x2_splat(id)));
                k += 2;
            }
            if k < RHS {
                let mut acc = *b_ptr.add(bi + k);
                for j in (i + 1)..N { acc -= *m_ptr.add(j * N + i) * *s_ptr.add(j * RHS + k); }
                *s_ptr.add(bi + k) = acc * id;
            }
            r -= 1;
        }
    }
    true
}

struct Curv {
    t1: [f64; 3],
    t2: [f64; 3],
    k11: f64,
    k12: f64,
    k22: f64,
}

fn fit_curvature(j0: usize, len: usize, bi: &[usize; 20], out: &[i32], nor_c: &[f64]) -> Option<Curv> {
    if len < 3 { return None; }
    let o0 = j0 * 8; let n0o = j0 * 3;
    let base_nu = out[o0 + 3]; let base_nv = out[o0 + 4];
    let (n0x, n0y, n0z) = (nor_c[n0o], nor_c[n0o + 1], nor_c[n0o + 2]);
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(n0x, n0y, n0z);
    let p0x = out[o0] as f64; let p0y = out[o0 + 1] as f64; let p0z = out[o0 + 2] as f64;
    let (mut suu, mut suv, mut svv, mut ru1, mut rv1, mut ru2, mut rv2) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut cnt = 0usize;
    let mut any_diff = false;
    for m in 0..len {
        let j = bi[m];
        if j == j0 { continue; }
        let oj = j * 8;
        if out[oj + 3] == base_nu && out[oj + 4] == base_nv { cnt += 1; continue; }
        let njo = j * 3;
        let (njx, njy, njz) = (nor_c[njo], nor_c[njo + 1], nor_c[njo + 2]);
        if njx * n0x + njy * n0y + njz * n0z < 0.8 { continue; }
        any_diff = true;
        let dx = out[oj] as f64 - p0x; let dy = out[oj + 1] as f64 - p0y; let dz = out[oj + 2] as f64 - p0z;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let r2 = u * u + v * v;
        if r2 < 1.0 { continue; }
        let w = 1.0 / (r2 + 64.0);
        suu += w * u * u; suv += w * u * v; svv += w * v * v;
        let dn1 = njx * t1x + njy * t1y + njz * t1z;
        let dn2 = njx * t2x + njy * t2y + njz * t2z;
        ru1 += w * u * dn1; rv1 += w * v * dn1; ru2 += w * u * dn2; rv2 += w * v * dn2;
        cnt += 1;
    }
    if !any_diff || cnt < 2 { return None; }
    let reg = 1e-4 * (suu + svv + 1.0);
    let a = suu + reg; let b = suv; let c = svv + reg;
    let det = a * c - b * b;
    if det <= 1e-12 { return None; }
    let inv_d = 1.0 / det;
    let k11 = (c * ru1 - b * rv1) * inv_d;
    let k12 = (a * rv1 - b * ru1) * inv_d;
    let k21 = (c * ru2 - b * rv2) * inv_d;
    let k22 = (a * rv2 - b * ru2) * inv_d;
    Some(Curv { t1: [t1x, t1y, t1z], t2: [t2x, t2y, t2z], k11, k12: 0.5 * (k12 + k21), k22 })
}

fn predict_height_tangent_hermite(
    ax: usize, b_ax: usize,
    b_val: i32, c_val: i32, pred_ax0: i32,
    par_nu: i32, par_nv: i32, par_n: [f64; 3],
    len: usize, bi: &[usize; 20], bd: &[f64; 20], out: &[i32], nor_c: &[f64], step: f64,
    fast_mode: bool,
) -> i32 {
    if len < 5 { return pred_ax0; }
    let mut any_curved = false;
    for m in 0..len {
        let o = bi[m] * 8;
        if out[o + 3] != par_nu || out[o + 4] != par_nv { any_curved = true; break; }
    }
    if !any_curved { return pred_ax0; }

    let p0x = if ax == 0 { pred_ax0 } else if b_ax == 0 { b_val } else { c_val } as f64;
    let p0y = if ax == 1 { pred_ax0 } else if b_ax == 1 { b_val } else { c_val } as f64;
    let p0z = if ax == 2 { pred_ax0 } else if b_ax == 2 { b_val } else { c_val } as f64;
    let scale = if step < 1.0 { 1.0 } else { step };
    let inv_scale2 = 1.0 / (scale * scale);

    let (mut rx, mut ry, mut rz) = (par_n[0], par_n[1], par_n[2]);
    let lim6 = if len < 6 { len } else { 6 };
    for m in 0..lim6 {
        let no = bi[m] * 3;
        let (njx, njy, njz) = (nor_c[no], nor_c[no + 1], nor_c[no + 2]);
        if njx * par_n[0] + njy * par_n[1] + njz * par_n[2] < 0.5 { continue; }
        let w = 1.0 / (bd[m] * inv_scale2 + 0.15);
        rx += w * njx; ry += w * njy; rz += w * njz;
    }
    let mut rl = f_sqrt(rx * rx + ry * ry + rz * rz);
    if rl == 0.0 { rl = 1.0; }
    rx /= rl; ry /= rl; rz /= rl;
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);

    if fast_mode {
        // 6-term Quadratic Hermite height patch (4.6x fewer Cholesky FLOPs, 3x fewer outer-product FLOPs)
        let mut m6 = [0.0f64; 36];
        let mut b6 = [0.0f64; 6];
        let mut cnt = 0usize;
        for m in 0..len {
            let j = bi[m]; let o = j * 8; let no = j * 3;
            let (njx, njy, njz) = (nor_c[no], nor_c[no + 1], nor_c[no + 2]);
            let nw = njx * rx + njy * ry + njz * rz;
            if nw < 0.35 { continue; }
            let dx = (out[o] as f64 - p0x) / scale;
            let dy = (out[o + 1] as f64 - p0y) / scale;
            let dz = (out[o + 2] as f64 - p0z) / scale;
            let u = dx * t1x + dy * t1y + dz * t1z;
            let v = dx * t2x + dy * t2y + dz * t2z;
            let h = dx * rx + dy * ry + dz * rz;
            let r2 = u * u + v * v + h * h;
            if r2 > 9.0 { continue; }
            let w = 1.0 / (r2 * r2 + 0.03);
            let phi = [1.0, u, v, u * u, u * v, v * v];
            for r in 0..6 {
                let wr = w * phi[r]; let r6 = r * 6;
                for c in r..6 { m6[r6 + c] += wr * phi[c]; }
                b6[r] += wr * h;
            }
            let gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
            let gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
            let ws = w * 0.55;
            const UI: [usize; 3] = [1, 3, 4];
            const VI: [usize; 3] = [2, 4, 5];
            let uv_v = [1.0, 2.0 * u, v];
            let vv_v = [1.0, u, 2.0 * v];
            for i in 0..3 {
                let r = UI[i]; let wru = ws * uv_v[i]; let r6 = r * 6;
                for j in i..3 { m6[r6 + UI[j]] += wru * uv_v[j]; }
                b6[r] += wru * gu;
            }
            for i in 0..3 {
                let r = VI[i]; let wrv = ws * vv_v[i]; let r6 = r * 6;
                for j in i..3 { m6[r6 + VI[j]] += wrv * vv_v[j]; }
                b6[r] += wrv * gv;
            }
            cnt += 1;
        }
        if cnt < 4 { return pred_ax0; }
        let tr = m6[0] + 1.0;
        for d in 1..6 { m6[d * 6 + d] += (if d < 3 { 1e-6 } else { 1e-5 }) * tr; }
        let mut c = [0.0f64; 6];
        if !solve_spd::<6, 1>(&mut m6, &mut b6, &mut c) { return pred_ax0; }
        let e_u = if ax == 0 { t1x } else if ax == 1 { t1y } else { t1z };
        let e_v = if ax == 0 { t2x } else if ax == 1 { t2y } else { t2z };
        let e_h = if ax == 0 { rx } else if ax == 1 { ry } else { rz };
        if e_h.abs() < 0.25 { return pred_ax0; }
        let mut s = c[0] / e_h;
        for _ in 0..3 {
            let u = s * e_u; let v = s * e_v;
            let val = c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v;
            let du = c[1] + 2.0 * c[3] * u + c[4] * v;
            let dv = c[2] + c[4] * u + 2.0 * c[5] * v;
            let f = s * e_h - val;
            let df = e_h - du * e_u - dv * e_v;
            if df.abs() < 0.15 { break; }
            s -= f / df;
        }
        let delta = s * scale;
        if !delta.is_finite() || delta.abs() > step * 1.5 { return pred_ax0; }
        let v = js_round(pred_ax0 as f64 + delta);
        return if v < 0 { 0 } else if v > 65535 { 65535 } else { v };
    }

    let mut m_mat = [0.0f64; 100];
    let mut b_vec = [0.0f64; 10];
    let mut cnt = 0usize;
    for m in 0..len {
        let j = bi[m];
        let o = j * 8; let no = j * 3;
        let (njx, njy, njz) = (nor_c[no], nor_c[no + 1], nor_c[no + 2]);
        let nw = njx * rx + njy * ry + njz * rz;
        if nw < 0.35 { continue; }
        let dx = (out[o] as f64 - p0x) / scale;
        let dy = (out[o + 1] as f64 - p0y) / scale;
        let dz = (out[o + 2] as f64 - p0z) / scale;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let h = dx * rx + dy * ry + dz * rz;
        let r2 = u * u + v * v + h * h;
        if r2 > 9.0 { continue; }
        let w = 1.0 / (r2 * r2 + 0.03);
        let u2 = u * u; let uv = u * v; let v2 = v * v;
        let phi = [1.0, u, v, u2, uv, v2, u2 * u, u2 * v, u * v2, v2 * v];
        for r in 0..10 {
            let wr = w * phi[r]; let r10 = r * 10;
            for c in r..10 { m_mat[r10 + c] += wr * phi[c]; }
            b_vec[r] += wr * h;
        }
        let gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
        let gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
        let ws = w * 0.55;
        // Sparse nonzero Hermite slope basis (6 nonzeros each vs 10 -> 62% fewer FLOPs, bit-exact sums!)
        const UI: [usize; 6] = [1, 3, 4, 6, 7, 8];
        const VI: [usize; 6] = [2, 4, 5, 7, 8, 9];
        let uv_vals = [1.0, 2.0 * u, v, 3.0 * u2, 2.0 * uv, v2];
        let vv_vals = [1.0, u, 2.0 * v, u2, 2.0 * uv, 3.0 * v2];
        for i in 0..6 {
            let r = UI[i]; let wru = ws * uv_vals[i]; let r10 = r * 10;
            for j in i..6 { m_mat[r10 + UI[j]] += wru * uv_vals[j]; }
            b_vec[r] += wru * gu;
        }
        for i in 0..6 {
            let r = VI[i]; let wrv = ws * vv_vals[i]; let r10 = r * 10;
            for j in i..6 { m_mat[r10 + VI[j]] += wrv * vv_vals[j]; }
            b_vec[r] += wrv * gv;
        }
        cnt += 1;
    }
    if cnt < 5 { return pred_ax0; }
    let tr = m_mat[0] + 1.0;
    for d in 1..10 {
        let reg = if d < 3 { 1e-6 } else if d < 6 { 1e-5 } else { 5e-5 };
        m_mat[d * 10 + d] += reg * tr;
    }
    let mut c = [0.0f64; 10];
    if !solve_spd::<10, 1>(&mut m_mat, &mut b_vec, &mut c) { return pred_ax0; }
    let e_u = if ax == 0 { t1x } else if ax == 1 { t1y } else { t1z };
    let e_v = if ax == 0 { t2x } else if ax == 1 { t2y } else { t2z };
    let e_h = if ax == 0 { rx } else if ax == 1 { ry } else { rz };
    if e_h.abs() < 0.25 { return pred_ax0; }
    let mut s = c[0] / e_h;
    for _ in 0..3 {
        let u = s * e_u; let v = s * e_v; let u2 = u * u; let uv = u * v; let v2 = v * v;
        let val = c[0] + c[1] * u + c[2] * v + c[3] * u2 + c[4] * uv + c[5] * v2
            + c[6] * u2 * u + c[7] * u2 * v + c[8] * u * v2 + c[9] * v2 * v;
        let du = c[1] + 2.0 * c[3] * u + c[4] * v + 3.0 * c[6] * u2 + 2.0 * c[7] * uv + c[8] * v2;
        let dv = c[2] + c[4] * u + 2.0 * c[5] * v + c[7] * u2 + 2.0 * c[8] * uv + 3.0 * c[9] * v2;
        let f = s * e_h - val;
        let df = e_h - du * e_u - dv * e_v;
        if df.abs() < 0.15 { break; }
        s -= f / df;
    }
    let delta = s * scale;
    if !delta.is_finite() || delta.abs() > step * 1.5 { return pred_ax0; }
    let v = js_round(pred_ax0 as f64 + delta);
    if v < 0 { 0 } else if v > 65535 { 65535 } else { v }
}

#[inline(always)]
fn clamp_f(v: f64, lim: f64) -> f64 {
    if v < -lim { -lim } else if v > lim { lim } else { v }
}
#[inline(always)]
fn clamp_u8(v: i32) -> i32 {
    if v < 0 { 0 } else if v > 255 { 255 } else { v }
}

fn predict_attrs_subdiv(
    x: i32, y: i32, z: i32,
    len: usize, bi: &[usize; 20], bd: &[f64; 20],
    out: &[i32], nor_c: &[f64], fallback_idx: usize, anchor_parent: bool,
    fast_mode: bool,
) -> [i32; 5] {
    if len == 0 {
        let o = fallback_idx * 8;
        return [out[o + 3], out[o + 4], out[o + 5], out[o + 6], out[o + 7]];
    }
    let no_par = fallback_idx * 3;
    let (pn0x, pn0y, pn0z) = (nor_c[no_par], nor_c[no_par + 1], nor_c[no_par + 2]);
    let mut j0 = fallback_idx;
    let mut d0 = f_sqrt(bd[0]);
    if anchor_parent {
        for m in 0..len {
            let no = bi[m] * 3;
            if nor_c[no] * pn0x + nor_c[no + 1] * pn0y + nor_c[no + 2] * pn0z >= 0.55 {
                j0 = bi[m]; d0 = f_sqrt(bd[m]); break;
            }
        }
    } else {
        j0 = bi[0];
    }
    let o0 = j0 * 8; let n0o = j0 * 3;
    let base_nu = out[o0 + 3]; let base_nv = out[o0 + 4];
    let base_r = out[o0 + 5]; let base_g = out[o0 + 6]; let base_b = out[o0 + 7];
    let (n0x, n0y, n0z) = (nor_c[n0o], nor_c[n0o + 1], nor_c[n0o + 2]);
    let d_scale = if d0 < 1.0 { 1.0 } else { d0 };
    let inv_d2 = 1.0 / (d_scale * d_scale);
    let (mut rx, mut ry, mut rz) = (n0x, n0y, n0z);
    let lim6 = if len < 6 { len } else { 6 };
    for m in 0..lim6 {
        let j = bi[m];
        if j == j0 { continue; }
        let no = j * 3;
        let (njx, njy, njz) = (nor_c[no], nor_c[no + 1], nor_c[no + 2]);
        if njx * n0x + njy * n0y + njz * n0z < 0.55 { continue; }
        let w = 1.0 / (bd[m] * inv_d2 + 0.25);
        rx += w * njx; ry += w * njy; rz += w * njz;
    }
    let mut rl = f_sqrt(rx * rx + ry * ry + rz * rz);
    if rl == 0.0 { rl = 1.0; }
    rx /= rl; ry /= rl; rz /= rl;
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);

    let (mut pu, mut pv, mut ph, mut pw) = ([0.0; 18], [0.0; 18], [0.0; 18], [0.0; 18]);
    let (mut pnx_a, mut pny_a, mut pnz_a) = ([0.0; 18], [0.0; 18], [0.0; 18]);
    let (mut pr_a, mut pg_a, mut pb_a) = ([0.0; 18], [0.0; 18], [0.0; 18]);
    let mut cnt = 0usize;
    let mut flat_nor = true;
    let mut flat_col = true;
    let xf = x as f64; let yf = y as f64; let zf = z as f64;
    for m in 0..len {
        if cnt >= 18 { break; }
        let j = bi[m]; let oj = j * 8; let no = j * 3;
        let (njx, njy, njz) = (nor_c[no], nor_c[no + 1], nor_c[no + 2]);
        if njx * rx + njy * ry + njz * rz < 0.45 { continue; }
        let dx = (out[oj] as f64 - xf) / d_scale;
        let dy = (out[oj + 1] as f64 - yf) / d_scale;
        let dz = (out[oj + 2] as f64 - zf) / d_scale;
        let dist2 = dx * dx + dy * dy + dz * dz;
        pu[cnt] = dx * t1x + dy * t1y + dz * t1z;
        pv[cnt] = dx * t2x + dy * t2y + dz * t2z;
        ph[cnt] = dx * rx + dy * ry + dz * rz;
        pw[cnt] = 1.0 / (dist2 * dist2 + 0.03);
        pnx_a[cnt] = njx; pny_a[cnt] = njy; pnz_a[cnt] = njz;
        pr_a[cnt] = out[oj + 5] as f64; pg_a[cnt] = out[oj + 6] as f64; pb_a[cnt] = out[oj + 7] as f64;
        if out[oj + 3] != base_nu || out[oj + 4] != base_nv { flat_nor = false; }
        if out[oj + 5] != base_r || out[oj + 6] != base_g || out[oj + 7] != base_b { flat_col = false; }
        cnt += 1;
    }
    if cnt > 0 && flat_nor && flat_col {
        return [base_nu, base_nv, base_r, base_g, base_b];
    }

    let (mut pnx, mut pny, mut pnz) = (rx, ry, rz);
    let (mut pr, mut pg, mut pb) = (base_r, base_g, base_b);
    let brf = base_r as f64; let bgf = base_g as f64; let bbf = base_b as f64;
    let dim = if fast_mode { if cnt >= 7 { 6 } else { 0 } } else if cnt >= 14 { 11 } else if cnt >= 12 { 10 } else if cnt >= 7 { 6 } else { 0 };
    if dim > 0 {
        let mut m_mat = [0.0f64; 121];
        let mut phi = [0.0f64; 11];
        if flat_col || flat_nor {
            // Fast 3-RHS solve when either normals or colors are locally constant!
            let mut b3 = [0.0f64; 33];
            for i in 0..cnt {
                let u = pu[i]; let v = pv[i]; let h = ph[i]; let w = pw[i];
                phi[0] = 1.0; phi[1] = u; phi[2] = v; phi[3] = u * u; phi[4] = u * v; phi[5] = v * v;
                if dim >= 10 {
                    let u2 = u * u; let v2 = v * v;
                    phi[6] = u2 * u; phi[7] = u2 * v; phi[8] = u * v2; phi[9] = v2 * v;
                    if dim == 11 { phi[10] = h; }
                }
                let (d0, d1, d2) = if flat_col {
                    (pnx_a[i] - rx, pny_a[i] - ry, pnz_a[i] - rz)
                } else {
                    (pr_a[i] - brf, pg_a[i] - bgf, pb_a[i] - bbf)
                };
                for r in 0..dim {
                    let wr = w * phi[r]; let rd = r * dim; let r3 = r * 3;
                    for c in r..dim { m_mat[rd + c] += wr * phi[c]; }
                    b3[r3] += wr * d0; b3[r3 + 1] += wr * d1; b3[r3 + 2] += wr * d2;
                }
            }
            let tr = m_mat[dim + 1] + m_mat[2 * dim + 2] + 1.0;
            for d in 1..dim {
                let reg = if d < 3 { 1e-6 } else if d < 6 { 1e-5 } else { 5e-5 };
                m_mat[d * dim + d] += reg * tr;
            }
            let mut sol = [0.0f64; 33];
            let solved = match dim {
                11 => solve_spd::<11, 3>(&mut m_mat[..121], &mut b3[..33], &mut sol[..33]),
                10 => solve_spd::<10, 3>(&mut m_mat[..100], &mut b3[..30], &mut sol[..30]),
                _  => solve_spd::<6, 3>(&mut m_mat[..36], &mut b3[..18], &mut sol[..18]),
            };
            if solved {
                if flat_col {
                    pnx += clamp_f(sol[0], 0.7); pny += clamp_f(sol[1], 0.7); pnz += clamp_f(sol[2], 0.7);
                } else {
                    pr = clamp_u8(js_round(brf + clamp_f(sol[0], 80.0)));
                    pg = clamp_u8(js_round(bgf + clamp_f(sol[1], 80.0)));
                    pb = clamp_u8(js_round(bbf + clamp_f(sol[2], 80.0)));
                }
            }
        } else {
            let mut b_mat = [0.0f64; 66];
            for i in 0..cnt {
                let u = pu[i]; let v = pv[i]; let h = ph[i]; let w = pw[i];
                phi[0] = 1.0; phi[1] = u; phi[2] = v; phi[3] = u * u; phi[4] = u * v; phi[5] = v * v;
                if dim >= 10 {
                    let u2 = u * u; let v2 = v * v;
                    phi[6] = u2 * u; phi[7] = u2 * v; phi[8] = u * v2; phi[9] = v2 * v;
                    if dim == 11 { phi[10] = h; }
                }
                let dnx = pnx_a[i] - rx; let dny = pny_a[i] - ry; let dnz = pnz_a[i] - rz;
                let dr = pr_a[i] - brf; let dg = pg_a[i] - bgf; let db = pb_a[i] - bbf;
                for r in 0..dim {
                    let wr = w * phi[r]; let rd = r * dim; let r6 = r * 6;
                    for c in r..dim { m_mat[rd + c] += wr * phi[c]; }
                    b_mat[r6] += wr * dnx; b_mat[r6 + 1] += wr * dny; b_mat[r6 + 2] += wr * dnz;
                    b_mat[r6 + 3] += wr * dr; b_mat[r6 + 4] += wr * dg; b_mat[r6 + 5] += wr * db;
                }
            }
            let tr = m_mat[dim + 1] + m_mat[2 * dim + 2] + 1.0;
            for d in 1..dim {
                let reg = if d < 3 { 1e-6 } else if d < 6 { 1e-5 } else { 5e-5 };
                m_mat[d * dim + d] += reg * tr;
            }
            let mut sol = [0.0f64; 66];
            let solved = match dim {
                11 => solve_spd::<11, 6>(&mut m_mat[..121], &mut b_mat[..66], &mut sol[..66]),
                10 => solve_spd::<10, 6>(&mut m_mat[..100], &mut b_mat[..60], &mut sol[..60]),
                _  => solve_spd::<6, 6>(&mut m_mat[..36], &mut b_mat[..36], &mut sol[..36]),
            };
            if solved {
                pnx += clamp_f(sol[0], 0.7); pny += clamp_f(sol[1], 0.7); pnz += clamp_f(sol[2], 0.7);
                pr = clamp_u8(js_round(brf + clamp_f(sol[3], 80.0)));
                pg = clamp_u8(js_round(bgf + clamp_f(sol[4], 80.0)));
                pb = clamp_u8(js_round(bbf + clamp_f(sol[5], 80.0)));
            }
        }
    } else if cnt >= 3 {
        let (mut s00, mut s01, mut s02, mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut r0, mut r1, mut r2) = ([0.0; 6], [0.0; 6], [0.0; 6]);
        for i in 0..cnt {
            let u = pu[i]; let v = pv[i]; let w = pw[i];
            s00 += w; s01 += w * u; s02 += w * v; s11 += w * u * u; s12 += w * u * v; s22 += w * v * v;
            let da = [pnx_a[i] - rx, pny_a[i] - ry, pnz_a[i] - rz, pr_a[i] - brf, pg_a[i] - bgf, pb_a[i] - bbf];
            for k in 0..6 { r0[k] += w * da[k]; r1[k] += w * u * da[k]; r2[k] += w * v * da[k]; }
        }
        let reg = 1e-3 * (s11 + s22 + 1.0);
        let a11 = s11 + reg; let a22 = s22 + reg;
        let c0 = a11 * a22 - s12 * s12; let c1 = s02 * s12 - s01 * a22; let c2 = s01 * s12 - s02 * a11;
        let det = s00 * c0 + s01 * c1 + s02 * c2;
        if det > 1e-6 {
            let inv_d = 1.0 / det;
            if !flat_nor {
                pnx += clamp_f((c0 * r0[0] + c1 * r1[0] + c2 * r2[0]) * inv_d, 0.7);
                pny += clamp_f((c0 * r0[1] + c1 * r1[1] + c2 * r2[1]) * inv_d, 0.7);
                pnz += clamp_f((c0 * r0[2] + c1 * r1[2] + c2 * r2[2]) * inv_d, 0.7);
            }
            if !flat_col {
                pr = clamp_u8(js_round(brf + clamp_f((c0 * r0[3] + c1 * r1[3] + c2 * r2[3]) * inv_d, 80.0)));
                pg = clamp_u8(js_round(bgf + clamp_f((c0 * r0[4] + c1 * r1[4] + c2 * r2[4]) * inv_d, 80.0)));
                pb = clamp_u8(js_round(bbf + clamp_f((c0 * r0[5] + c1 * r1[5] + c2 * r2[5]) * inv_d, 80.0)));
            }
        }
    }
    if flat_nor { return [base_nu, base_nv, pr, pg, pb]; }
    let mut nl = f_sqrt(pnx * pnx + pny * pny + pnz * pnz);
    if nl == 0.0 { nl = 1.0; }
    let (pnu, pnv) = oct_enc_i16(pnx / nl, pny / nl, pnz / nl);
    [pnu, pnv, pr, pg, pb]
}

#[inline(always)]
fn calc_pred_da(curv: &Option<Curv>, n_arr: [f64; 3], ax: usize, b_ax: usize, c_ax: usize, db_val: i32, dc_val: i32, step: f64) -> i32 {
    let da_tan = -(n_arr[b_ax] * db_val as f64 + n_arr[c_ax] * dc_val as f64) / n_arr[ax];
    let Some(cv) = curv else { return js_round(da_tan); };
    let mut dt = [0.0f64; 3];
    dt[b_ax] = db_val as f64; dt[c_ax] = dc_val as f64; dt[ax] = da_tan;
    let u = dt[0] * cv.t1[0] + dt[1] * cv.t1[1] + dt[2] * cv.t1[2];
    let v = dt[0] * cv.t2[0] + dt[1] * cv.t2[1] + dt[2] * cv.t2[2];
    if u * u + v * v > (step * 4.0) * (step * 4.0) { return js_round(da_tan); }
    let sag = -0.5 * (cv.k11 * u * u + 2.0 * cv.k12 * u * v + cv.k22 * v * v);
    let ds = sag / n_arr[ax];
    let lim = step * 2.0;
    let ds_cl = if ds < -lim { -lim } else if ds > lim { lim } else { ds };
    js_round(da_tan + ds_cl)
}

#[inline(always)]
fn read_u16_le(buf: &[u8], off: usize) -> u16 { (buf[off] as u16) | ((buf[off + 1] as u16) << 8) }
#[inline(always)]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    (buf[off] as u32) | ((buf[off + 1] as u32) << 8) | ((buf[off + 2] as u32) << 16) | ((buf[off + 3] as u32) << 24)
}
#[inline(always)]
fn write_u16_le(buf: &mut [u8], off: usize, v: u16) { buf[off] = (v & 0xff) as u8; buf[off + 1] = (v >> 8) as u8; }
#[inline(always)]
fn write_u32_le(buf: &mut [u8], off: usize, v: u32) {
    buf[off] = (v & 0xff) as u8; buf[off + 1] = ((v >> 8) & 0xff) as u8;
    buf[off + 2] = ((v >> 16) & 0xff) as u8; buf[off + 3] = (v >> 24) as u8;
}

#[inline(always)]
fn q_pos(v: i32, pos_shift: u32, p_half: i32, p_max: i32) -> i32 {
    if pos_shift == 0 { return v; }
    ((v + p_half) >> pos_shift).clamp(0, p_max)
}
#[inline(always)]
fn dq_pos(q: i32, pos_shift: u32) -> i32 {
    if pos_shift == 0 { return q; }
    (q << pos_shift).min(65535)
}
#[inline(always)]
fn q_nor(v: i32, nor_shift: u32, n_half: i32, n_max: i32) -> i32 {
    if nor_shift == 0 { return v; }
    ((v + n_half) >> nor_shift).clamp(-n_max, n_max)
}
#[inline(always)]
fn dq_nor(q: i32, nor_shift: u32) -> i32 {
    if nor_shift == 0 { return q; }
    (q << nor_shift).clamp(-32767, 32767)
}

// ============================================================ Exported WASM Decoder (ZERO JS calls!)
#[no_mangle]
pub unsafe extern "C" fn decode_rsi5(
    in_ptr: *const u8,
    in_len: usize,
    out_recs_ptr: *mut i32,
    out_lv_ends_ptr: *mut i32,
) -> i32 {
    let bytes = slice::from_raw_parts(in_ptr, in_len);
    let hdr0 = read_u16_le(bytes, 0) as usize;
    let n_lv = hdr0 & 31;
    let pos_shift = ((hdr0 >> 5) & 15) as u32;
    let nor_shift = ((hdr0 >> 9) & 15) as u32;
    let chroma_adapt = (hdr0 & 0x2000) != 0;
    let fast_mode = (hdr0 & 0x4000) != 0;
    let eff_pos_bits = 16 - pos_shift;
    let eff_nor_bits = 16 - nor_shift;
    let p_max = (65535u32 >> pos_shift) as i32;
    let p_half = if pos_shift > 0 { 1i32 << (pos_shift - 1) } else { 0 };
    let n_max = (1i32 << (eff_nor_bits - 1)) - 1;
    let n_half = if nor_shift > 0 { 1i32 << (nor_shift - 1) } else { 0 };
    let lv0_len = read_u16_le(bytes, 2) as usize;
    let n_total = read_u32_le(bytes, 4) as usize;
    let eff_min_sep_mul = read_u16_le(bytes, 8) as f64 / 1000.0;
    let mut lv_steps = [0u16; 32];
    for li in 0..n_lv { lv_steps[li] = read_u16_le(bytes, 10 + li * 2); }
    let hdr_len = 10 + n_lv * 2;

    let out = slice::from_raw_parts_mut(out_recs_ptr, n_total * 8);
    let lv_ends = slice::from_raw_parts_mut(out_lv_ends_ptr, n_lv);

    let mark = wasm_mark();
    let mut h_sz = 1024usize;
    while h_sz < n_total * 2 { h_sz *= 2; }
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let pnext = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1024) * 4 * 4) as *mut i32, n_total.max(1024) * 4);
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1) * 3 * 8) as *mut f64, n_total.max(1) * 3);
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(TOTAL_CTX * 2) as *mut u16, TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    let cell0 = (lv_steps[0] as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, head, pnext };

    let mut dec = RangeDec::new(bytes, hdr_len, p_buf);
    let mut bi = [0usize; 20];
    let mut bd = [0.0f64; 20];
    let mut written = 0usize;
    let p_init = q_pos(32768, pos_shift, p_half, p_max);
    let (mut p0, mut p1, mut p2) = (p_init, p_init, p_init);
    let mut prev_idx: i32 = -1;

    for _ in 0..lv0_len {
        if written >= n_total { break; }
        let idx = written; let o = idx * 8; let no = idx * 3;
        let xq = wrap_add(p0, dec.signed(0 * S_CTX), eff_pos_bits, false);
        let yq = wrap_add(p1, dec.signed(1 * S_CTX), eff_pos_bits, false);
        let zq = wrap_add(p2, dec.signed(2 * S_CTX), eff_pos_bits, false);
        let x = dq_pos(xq, pos_shift); let y = dq_pos(yq, pos_shift); let z = dq_pos(zq, pos_shift);
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        let pred = if prev_idx >= 0 {
            let klen = h.knn(x, y, z, 12, 2, &mut bi, &mut bd);
            predict_attrs_subdiv(x, y, z, klen, &bi, &bd, out, nor_c, prev_idx as usize, false, false)
        } else { [0; 5] };
        let qnu = dq_nor(wrap_add(q_nor(pred[0], nor_shift, n_half, n_max), dec.signed(3 * S_CTX), eff_nor_bits, true), nor_shift);
        let qnv = dq_nor(wrap_add(q_nor(pred[1], nor_shift, n_half, n_max), dec.signed(4 * S_CTX), eff_nor_bits, true), nor_shift);
        out[o + 3] = qnu; out[o + 4] = qnv;
        out[o + 5] = wrap_add(pred[2], dec.signed(5 * S_CTX), 8, false);
        out[o + 6] = wrap_add(pred[3], dec.signed(6 * S_CTX), 8, false);
        out[o + 7] = wrap_add(pred[4], dec.signed(7 * S_CTX), 8, false);
        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
        h.insert(idx, x, y, z);
        p0 = xq; p1 = yq; p2 = zq; prev_idx = idx as i32; written += 1;
    }
    lv_ends[0] = written as i32;
    let (mut s_gg, mut s_rg, mut s_bg) = (64i32, 0i32, 0i32);

    for li in 1..n_lv {
        if written >= n_total { break; }
        let parent_count = written;
        let step = lv_steps[li] as f64;
        let dead_sep = step * eff_min_sep_mul * 0.65;
        let dead_sep2 = dead_sep * dead_sep;
        let cell = (js_round(step * if fast_mode { 1.55 } else { 2.1 }) as f64).max(24.0);
        h.rebuild(out, parent_count, cell);
        let dirs = if (li & 1) != 0 { &DIRS_45 } else { &DIRS_0 };
        let ctx_lv = (li - 1).min(N_LV_CTX - 1);
        let lv_base = (8 + ctx_lv * 6) * S_CTX;
        let occ_lv_off = 74 * S_CTX + ctx_lv * 16;
        if li >= 2 && ctx_lv > 0 && li - 1 < N_LV_CTX {
            dec.copy_ctx(lv_base, (8 + (ctx_lv - 1) * 6) * S_CTX, 6 * S_CTX);
            dec.copy_ctx(occ_lv_off, 74 * S_CTX + (ctx_lv - 1) * 16, 16);
        }

        for c in 0..parent_count {
            if written >= n_total { break; }
            let co = c * 8; let cno = c * 3;
            let cx = out[co]; let cy = out[co + 1]; let cz = out[co + 2];
            let par_nu = out[co + 3]; let par_nv = out[co + 4];
            let (nx, ny, nz) = (nor_c[cno], nor_c[cno + 1], nor_c[cno + 2]);
            let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(nx, ny, nz);
            let ax = if nx.abs() >= ny.abs() && nx.abs() >= nz.abs() { 0 } else if ny.abs() >= nz.abs() { 1 } else { 2 };
            let b_ax = (ax + 1) % 3; let c_ax = (ax + 2) % 3;
            let n_arr = [nx, ny, nz];
            let par_p = [cx, cy, cz];
            let curv = if fast_mode && li >= 3 {
                None
            } else {
                let klen_c = h.knn(cx, cy, cz, 8, 1, &mut bi, &mut bd);
                fit_curvature(c, klen_c, &bi, out, nor_c)
            };

            for s in 0..4 {
                if written >= n_total { break; }
                let du = step * dirs[s][0]; let dv = step * dirs[s][1];
                let sag0 = if let Some(ref cv) = curv {
                    let sg = -0.5 * (cv.k11 * du * du + 2.0 * cv.k12 * du * dv + cv.k22 * dv * dv);
                    clamp_f(sg, step * 1.5)
                } else { 0.0 };
                let q_pred = [
                    cx as f64 + du * t1x + dv * t2x + sag0 * nx,
                    cy as f64 + du * t1y + dv * t2y + sag0 * ny,
                    cz as f64 + du * t1z + dv * t2z + sag0 * nz,
                ];
                let b_val = js_round(q_pred[b_ax]).clamp(0, 65535);
                let c_val = js_round(q_pred[c_ax]).clamp(0, 65535);
                let db = wrap_sub(b_val, par_p[b_ax], 16);
                let dc = wrap_sub(c_val, par_p[c_ax], 16);
                let pred_ax0 = (par_p[ax] + calc_pred_da(&curv, n_arr, ax, b_ax, c_ax, db, dc, step)).clamp(0, 65535);
                let mut cand = [0i32; 3];
                cand[b_ax] = b_val; cand[c_ax] = c_val; cand[ax] = pred_ax0;
                let max_bkt2 = (step * 1.16) * (step * 1.16);
                let d_near2 = h.nearest_d2_early(cand[0], cand[1], cand[2], dead_sep2, max_bkt2);
                if d_near2 < dead_sep2 { continue; }

                let d_near = f_sqrt(d_near2);
                let dist_bkt = if d_near < step * 0.72 { 0 } else if d_near < step * 0.92 { 1 } else if d_near < step * 1.15 { 2 } else { 3 };
                let occ_ctx = occ_lv_off + dist_bkt * 4 + s;
                if dec.bit(occ_ctx) == 0 { continue; }

                let klen_h = h.knn(cand[0], cand[1], cand[2], if fast_mode { 10 } else { 18 }, 1, &mut bi, &mut bd);
                let pred_ax = predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h.min(if fast_mode { 9 } else { 14 }), &bi, &bd, out, nor_c, step, fast_mode);
                let ax_q = dq_pos(wrap_add(q_pos(pred_ax, pos_shift, p_half, p_max), dec.signed(lv_base), eff_pos_bits, false), pos_shift);
                let mut cur_p = [0i32; 3];
                cur_p[b_ax] = b_val; cur_p[c_ax] = c_val; cur_p[ax] = ax_q;
                let idx = written; let o = idx * 8; let no = idx * 3;
                out[o] = cur_p[0]; out[o + 1] = cur_p[1]; out[o + 2] = cur_p[2];

                let pred = predict_attrs_subdiv(cur_p[0], cur_p[1], cur_p[2], klen_h, &bi, &bd, out, nor_c, c, true, fast_mode);
                let qnu = dq_nor(wrap_add(q_nor(pred[0], nor_shift, n_half, n_max), dec.signed(lv_base + 1 * S_CTX), eff_nor_bits, true), nor_shift);
                let qnv = dq_nor(wrap_add(q_nor(pred[1], nor_shift, n_half, n_max), dec.signed(lv_base + 2 * S_CTX), eff_nor_bits, true), nor_shift);
                out[o + 3] = qnu; out[o + 4] = qnv;
                if chroma_adapt {
                    let a_rg = ((s_rg * 16) / s_gg).clamp(-16, 16);
                    let a_bg = ((s_bg * 16) / s_gg).clamp(-16, 16);
                    let dg = dec.signed(lv_base + 4 * S_CTX);
                    let cg = wrap_add(pred[3], dg, 8, false);
                    let pr_adj = clamp_u8(pred[2] + ((a_rg * dg + 8) >> 4));
                    let pb_adj = clamp_u8(pred[4] + ((a_bg * dg + 8) >> 4));
                    let cr = wrap_add(pr_adj, dec.signed(lv_base + 3 * S_CTX), 8, false);
                    let cb = wrap_add(pb_adj, dec.signed(lv_base + 5 * S_CTX), 8, false);
                    out[o + 5] = cr; out[o + 6] = cg; out[o + 7] = cb;
                    if dg != 0 {
                        let dr_raw = wrap_sub(cr, pred[2], 8);
                        let db_raw = wrap_sub(cb, pred[4], 8);
                        s_gg += dg * dg; s_rg += dr_raw * dg; s_bg += db_raw * dg;
                        while s_gg > 4096 { s_gg >>= 1; s_rg >>= 1; s_bg >>= 1; }
                    }
                } else {
                    out[o + 5] = wrap_add(pred[2], dec.signed(lv_base + 3 * S_CTX), 8, false);
                    out[o + 6] = wrap_add(pred[3], dec.signed(lv_base + 4 * S_CTX), 8, false);
                    out[o + 7] = wrap_add(pred[4], dec.signed(lv_base + 5 * S_CTX), 8, false);
                }
                let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                h.insert(idx, cur_p[0], cur_p[1], cur_p[2]);
                written += 1;
            }
        }
        lv_ends[li] = written as i32;
    }

    wasm_reset(mark);
    written as i32
}

// ============================================================ Exported WASM Encoder
#[no_mangle]
pub unsafe extern "C" fn encode_rsi5(
    lv0_ptr: *const i32,
    lv0_len: usize,
    target: usize,
    n_levels_packed: usize,
    min_sep_q: u16,
    step0: u16,
    out_bytes_ptr: *mut u8,
    out_cap: usize,
    out_recs_ptr: *mut i32,
    out_lv_ends_ptr: *mut i32,
    out_meta_ptr: *mut u32,
) -> usize {
    let n_levels = n_levels_packed & 31;
    let pos_shift = ((n_levels_packed >> 5) & 15) as u32;
    let nor_shift = ((n_levels_packed >> 9) & 15) as u32;
    let fast_mode = (n_levels_packed & 0x4000) != 0;
    let eff_pos_bits = 16 - pos_shift;
    let eff_nor_bits = 16 - nor_shift;
    let p_max = (65535u32 >> pos_shift) as i32;
    let p_half = if pos_shift > 0 { 1i32 << (pos_shift - 1) } else { 0 };
    let n_max = (1i32 << (eff_nor_bits - 1)) - 1;
    let n_half = if nor_shift > 0 { 1i32 << (nor_shift - 1) } else { 0 };

    let lv0_recs = slice::from_raw_parts(lv0_ptr, lv0_len * 8);
    let out = slice::from_raw_parts_mut(out_recs_ptr, target * 8);
    let lv_ends = slice::from_raw_parts_mut(out_lv_ends_ptr, n_levels);
    let meta = slice::from_raw_parts_mut(out_meta_ptr, 7);
    let eff_min_sep_mul = (min_sep_q as f64) / 1000.0;

    let mut lv_steps = [0u16; 32];
    lv_steps[0] = step0;
    let mut denom = 1.0f64;
    for li in 1..n_levels {
        denom *= core::f64::consts::SQRT_2;
        lv_steps[li] = js_round(step0 as f64 / denom).clamp(16, 65535) as u16;
    }

    let mark = wasm_mark();
    let mut h_sz = 1024usize;
    while h_sz < target * 2 { h_sz *= 2; }
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let pnext = slice::from_raw_parts_mut(wasm_alloc(target.max(1024) * 4 * 4) as *mut i32, target.max(1024) * 4);
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 3 * 8) as *mut f64, target.max(1) * 3);
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(TOTAL_CTX * 2) as *mut u16, TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    let cell0 = (step0 as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, head, pnext };

    let body_buf = slice::from_raw_parts_mut(wasm_alloc(out_cap), out_cap);
    let mut enc = RangeEnc::new(body_buf, p_buf);
    let mut bi = [0usize; 20];
    let mut bd = [0.0f64; 20];
    let mut snap6 = [0i32; 6];
    let (mut b_occ, mut b_sag, mut b_nor, mut b_col) = (0u64, 0u64, 0u64, 0u64);
    let mut written = 0usize;
    let p_init = q_pos(32768, pos_shift, p_half, p_max);
    let (mut p0, mut p1, mut p2) = (p_init, p_init, p_init);
    let mut prev_idx: i32 = -1;

    let bs0 = enc.cur_bits();
    for k in 0..lv0_len {
        if written >= target { break; }
        let src_o = k * 8; let idx = written; let o = idx * 8; let no = idx * 3;
        let xq = q_pos(lv0_recs[src_o], pos_shift, p_half, p_max);
        let yq = q_pos(lv0_recs[src_o + 1], pos_shift, p_half, p_max);
        let zq = q_pos(lv0_recs[src_o + 2], pos_shift, p_half, p_max);
        enc.signed(0 * S_CTX, wrap_sub(xq, p0, eff_pos_bits));
        enc.signed(1 * S_CTX, wrap_sub(yq, p1, eff_pos_bits));
        enc.signed(2 * S_CTX, wrap_sub(zq, p2, eff_pos_bits));
        let x = dq_pos(xq, pos_shift); let y = dq_pos(yq, pos_shift); let z = dq_pos(zq, pos_shift);
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        let pred = if prev_idx >= 0 {
            let klen = h.knn(x, y, z, 12, 2, &mut bi, &mut bd);
            predict_attrs_subdiv(x, y, z, klen, &bi, &bd, out, nor_c, prev_idx as usize, false, false)
        } else { [0; 5] };
        let qnu_q = q_nor(lv0_recs[src_o + 3], nor_shift, n_half, n_max);
        let qnv_q = q_nor(lv0_recs[src_o + 4], nor_shift, n_half, n_max);
        enc.signed(3 * S_CTX, wrap_sub(qnu_q, q_nor(pred[0], nor_shift, n_half, n_max), eff_nor_bits));
        enc.signed(4 * S_CTX, wrap_sub(qnv_q, q_nor(pred[1], nor_shift, n_half, n_max), eff_nor_bits));
        enc.signed(5 * S_CTX, wrap_sub(lv0_recs[src_o + 5], pred[2], 8));
        enc.signed(6 * S_CTX, wrap_sub(lv0_recs[src_o + 6], pred[3], 8));
        enc.signed(7 * S_CTX, wrap_sub(lv0_recs[src_o + 7], pred[4], 8));
        let qnu = dq_nor(qnu_q, nor_shift); let qnv = dq_nor(qnv_q, nor_shift);
        out[o + 3] = qnu; out[o + 4] = qnv;
        out[o + 5] = lv0_recs[src_o + 5]; out[o + 6] = lv0_recs[src_o + 6]; out[o + 7] = lv0_recs[src_o + 7];
        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
        h.insert(idx, x, y, z);
        p0 = xq; p1 = yq; p2 = zq; prev_idx = idx as i32; written += 1;
    }
    let b_lv0 = enc.cur_bits() - bs0;
    lv_ends[0] = written as i32;

    let mut used_levels = 1usize;
    let (mut s_gg, mut s_rg, mut s_bg) = (64i32, 0i32, 0i32);
    for li in 1..n_levels {
        if written >= target { break; }
        let parent_count = written;
        let step = lv_steps[li] as f64;
        let min_sep = step * eff_min_sep_mul;
        let min_sep2 = min_sep * min_sep;
        let dead_sep = min_sep * 0.65;
        let dead_sep2 = dead_sep * dead_sep;
        let cell = (js_round(step * if fast_mode { 1.55 } else { 2.1 }) as f64).max(24.0);
        h.rebuild(out, parent_count, cell);
        let dirs = if (li & 1) != 0 { &DIRS_45 } else { &DIRS_0 };
        let ctx_lv = (li - 1).min(N_LV_CTX - 1);
        let lv_base = (8 + ctx_lv * 6) * S_CTX;
        let occ_lv_off = 74 * S_CTX + ctx_lv * 16;
        if li >= 2 && ctx_lv > 0 && li - 1 < N_LV_CTX {
            enc.copy_ctx(lv_base, (8 + (ctx_lv - 1) * 6) * S_CTX, 6 * S_CTX);
            enc.copy_ctx(occ_lv_off, 74 * S_CTX + (ctx_lv - 1) * 16, 16);
        }

        for c in 0..parent_count {
            if written >= target { break; }
            let co = c * 8; let cno = c * 3;
            let cx = out[co]; let cy = out[co + 1]; let cz = out[co + 2];
            let par_nu = out[co + 3]; let par_nv = out[co + 4];
            let (nx, ny, nz) = (nor_c[cno], nor_c[cno + 1], nor_c[cno + 2]);
            let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(nx, ny, nz);
            let ax = if nx.abs() >= ny.abs() && nx.abs() >= nz.abs() { 0 } else if ny.abs() >= nz.abs() { 1 } else { 2 };
            let b_ax = (ax + 1) % 3; let c_ax = (ax + 2) % 3;
            let n_arr = [nx, ny, nz];
            let par_p = [cx, cy, cz];
            let curv = if fast_mode && li >= 3 {
                None
            } else {
                let klen_c = h.knn(cx, cy, cz, 8, 1, &mut bi, &mut bd);
                fit_curvature(c, klen_c, &bi, out, nor_c)
            };

            for s in 0..4 {
                if written >= target { break; }
                let du = step * dirs[s][0]; let dv = step * dirs[s][1];
                let sag0 = if let Some(ref cv) = curv {
                    let sg = -0.5 * (cv.k11 * du * du + 2.0 * cv.k12 * du * dv + cv.k22 * dv * dv);
                    clamp_f(sg, step * 1.5)
                } else { 0.0 };
                let q_pred = [
                    cx as f64 + du * t1x + dv * t2x + sag0 * nx,
                    cy as f64 + du * t1y + dv * t2y + sag0 * ny,
                    cz as f64 + du * t1z + dv * t2z + sag0 * nz,
                ];
                let b_val = js_round(q_pred[b_ax]).clamp(0, 65535);
                let c_val = js_round(q_pred[c_ax]).clamp(0, 65535);
                let db = wrap_sub(b_val, par_p[b_ax], 16);
                let dc = wrap_sub(c_val, par_p[c_ax], 16);
                let pred_ax0 = (par_p[ax] + calc_pred_da(&curv, n_arr, ax, b_ax, c_ax, db, dc, step)).clamp(0, 65535);
                let mut cand = [0i32; 3];
                cand[b_ax] = b_val; cand[c_ax] = c_val; cand[ax] = pred_ax0;
                let max_bkt2 = (step * 1.16) * (step * 1.16);
                let d_near2 = h.nearest_d2_early(cand[0], cand[1], cand[2], dead_sep2, max_bkt2);
                if d_near2 < dead_sep2 { continue; }

                let d_near = f_sqrt(d_near2);
                let dist_bkt = if d_near < step * 0.72 { 0 } else if d_near < step * 0.92 { 1 } else if d_near < step * 1.15 { 2 } else { 3 };
                let occ_ctx = occ_lv_off + dist_bkt * 4 + s;

                let mut ok = js_snap(ax as i32, b_ax as i32, c_ax as i32, b_val, c_val, pred_ax0, step * 0.75, nx, ny, nz, snap6.as_mut_ptr()) != 0;
                if ok {
                    let mut p_test = [0i32; 3];
                    p_test[b_ax] = b_val; p_test[c_ax] = c_val; p_test[ax] = snap6[0];
                    if h.nearest_d2_early(p_test[0], p_test[1], p_test[2], min_sep2, min_sep2 + 1.0) < min_sep2 { ok = false; }
                }
                let t_occ = enc.cur_bits();
                if !ok {
                    enc.bit(occ_ctx, 0);
                    b_occ += enc.cur_bits() - t_occ;
                    continue;
                }
                enc.bit(occ_ctx, 1);
                b_occ += enc.cur_bits() - t_occ;

                let klen_h = h.knn(cand[0], cand[1], cand[2], if fast_mode { 10 } else { 18 }, 1, &mut bi, &mut bd);
                let pred_ax = predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h.min(if fast_mode { 9 } else { 14 }), &bi, &bd, out, nor_c, step, fast_mode);

                let t_sag = enc.cur_bits();
                let ax_qq = q_pos(snap6[0], pos_shift, p_half, p_max);
                let pred_ax_q = q_pos(pred_ax, pos_shift, p_half, p_max);
                enc.signed(lv_base, wrap_sub(ax_qq, pred_ax_q, eff_pos_bits));
                b_sag += enc.cur_bits() - t_sag;

                let mut cur_p = [0i32; 3];
                cur_p[b_ax] = b_val; cur_p[c_ax] = c_val; cur_p[ax] = dq_pos(ax_qq, pos_shift);
                let idx = written; let o = idx * 8; let no = idx * 3;
                out[o] = cur_p[0]; out[o + 1] = cur_p[1]; out[o + 2] = cur_p[2];

                let pred = predict_attrs_subdiv(cur_p[0], cur_p[1], cur_p[2], klen_h, &bi, &bd, out, nor_c, c, true, fast_mode);
                let qnu_q = q_nor(snap6[1], nor_shift, n_half, n_max);
                let qnv_q = q_nor(snap6[2], nor_shift, n_half, n_max);
                let t_nor = enc.cur_bits();
                enc.signed(lv_base + 1 * S_CTX, wrap_sub(qnu_q, q_nor(pred[0], nor_shift, n_half, n_max), eff_nor_bits));
                enc.signed(lv_base + 2 * S_CTX, wrap_sub(qnv_q, q_nor(pred[1], nor_shift, n_half, n_max), eff_nor_bits));
                b_nor += enc.cur_bits() - t_nor;
                let t_col = enc.cur_bits();
                let a_rg = ((s_rg * 16) / s_gg).clamp(-16, 16);
                let a_bg = ((s_bg * 16) / s_gg).clamp(-16, 16);
                let dg = wrap_sub(snap6[4], pred[3], 8);
                enc.signed(lv_base + 4 * S_CTX, dg);
                let pr_adj = clamp_u8(pred[2] + ((a_rg * dg + 8) >> 4));
                let pb_adj = clamp_u8(pred[4] + ((a_bg * dg + 8) >> 4));
                enc.signed(lv_base + 3 * S_CTX, wrap_sub(snap6[3], pr_adj, 8));
                enc.signed(lv_base + 5 * S_CTX, wrap_sub(snap6[5], pb_adj, 8));
                b_col += enc.cur_bits() - t_col;
                if dg != 0 {
                    let dr_raw = wrap_sub(snap6[3], pred[2], 8);
                    let db_raw = wrap_sub(snap6[5], pred[4], 8);
                    s_gg += dg * dg; s_rg += dr_raw * dg; s_bg += db_raw * dg;
                    while s_gg > 4096 { s_gg >>= 1; s_rg >>= 1; s_bg >>= 1; }
                }

                let qnu = dq_nor(qnu_q, nor_shift); let qnv = dq_nor(qnv_q, nor_shift);
                out[o + 3] = qnu; out[o + 4] = qnv;
                out[o + 5] = snap6[3]; out[o + 6] = snap6[4]; out[o + 7] = snap6[5];
                let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                h.insert(idx, cur_p[0], cur_p[1], cur_p[2]);
                written += 1;
            }
        }
        lv_ends[used_levels] = written as i32;
        used_levels += 1;
    }

    let body_len = enc.finish();
    let hdr_len = 10 + used_levels * 2;
    let out_bytes = slice::from_raw_parts_mut(out_bytes_ptr, hdr_len + body_len);
    write_u16_le(out_bytes, 0, ((used_levels & 31) | (((pos_shift as usize) & 15) << 5) | (((nor_shift as usize) & 15) << 9) | 0x2000 | if fast_mode { 0x4000 } else { 0 }) as u16);
    write_u16_le(out_bytes, 2, lv0_len.min(written) as u16);
    write_u32_le(out_bytes, 4, written as u32);
    write_u16_le(out_bytes, 8, min_sep_q);
    for li in 0..used_levels { write_u16_le(out_bytes, 10 + li * 2, lv_steps[li]); }
    out_bytes[hdr_len..hdr_len + body_len].copy_from_slice(&body_buf[..body_len]);

    meta[0] = written as u32; meta[1] = used_levels as u32;
    meta[2] = b_lv0 as u32; meta[3] = b_occ as u32; meta[4] = b_sag as u32; meta[5] = b_nor as u32; meta[6] = b_col as u32;
    wasm_reset(mark);
    hdr_len + body_len
}
