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
    #[inline(never)]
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

const AC_TOP_U32: u32 = 0x4000_0000;
const AC_HALF_U32: u32 = 0x2000_0000;
const AC_Q1_U32: u32 = 0x1000_0000;
const AC_Q3_U32: u32 = 0x3000_0000;

struct RangeDec<'a> {
    buf: &'a [u8],
    pos: usize,
    bitbuf: u64,
    nbits: u32,
    low: u32,
    high: u32,
    code: u32,
    p: &'a mut [u16],
}

impl<'a> RangeDec<'a> {
    fn new(buf: &'a [u8], offset: usize, p: &'a mut [u16]) -> Self {
        p.fill(P14_HALF);
        let mut d = Self { buf, pos: offset, bitbuf: 0, nbits: 0, low: 0, high: AC_TOP_U32 - 1, code: 0, p };
        d.refill();
        d.code = (d.bitbuf >> 34) as u32;
        d.bitbuf <<= 30;
        d.nbits -= 30;
        d
    }
    #[inline(always)]
    fn copy_ctx(&mut self, dst: usize, src: usize, len: usize) {
        unsafe {
            core::ptr::copy_nonoverlapping(self.p.as_ptr().add(src), self.p.as_mut_ptr().add(dst), len);
        }
    }
    #[inline(always)]
    fn refill(&mut self) {
        let len = self.buf.len();
        if self.pos + 4 <= len {
            let v = unsafe {
                let ptr = self.buf.as_ptr().add(self.pos);
                ((*ptr as u32) << 24)
                    | ((*ptr.add(1) as u32) << 16)
                    | ((*ptr.add(2) as u32) << 8)
                    | (*ptr.add(3) as u32)
            };
            self.pos += 4;
            self.bitbuf |= (v as u64) << (32 - self.nbits);
            self.nbits += 32;
        } else {
            while self.nbits <= 56 {
                let b = if self.pos < len {
                    let v = unsafe { *self.buf.get_unchecked(self.pos) };
                    self.pos += 1;
                    v
                } else { 0 };
                self.bitbuf |= (b as u64) << (56 - self.nbits);
                self.nbits += 8;
            }
        }
    }
    #[inline(always)]
    fn renorm(&mut self) {
        if self.nbits < 32 { self.refill(); }
        loop {
            let diff = self.low ^ self.high;
            if diff < AC_HALF_U32 {
                let s = diff.leading_zeros() - 2; // 1..=30
                self.low = (self.low << s) & 0x3FFF_FFFF;
                self.high = ((self.high << s) | ((1u32 << s) - 1)) & 0x3FFF_FFFF;
                let bits = (self.bitbuf >> (64 - s)) as u32;
                self.bitbuf <<= s;
                self.nbits -= s;
                self.code = ((self.code << s) | bits) & 0x3FFF_FFFF;
                if self.nbits < 32 { self.refill(); }
            } else if self.low >= AC_Q1_U32 && self.high < AC_Q3_U32 {
                self.low = (self.low - AC_Q1_U32) << 1;
                self.high = ((self.high - AC_Q1_U32) << 1) | 1;
                let b = (self.bitbuf >> 63) as u32;
                self.bitbuf <<= 1;
                self.nbits -= 1;
                self.code = ((self.code - AC_Q1_U32) << 1) | b;
                if self.nbits == 0 { self.refill(); }
            } else {
                break;
            }
        }
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize) -> u8 {
        let p0 = unsafe { *self.p.get_unchecked(ctx) } as u32;
        let range = (self.high - self.low + 1) as u64;
        let mid = self.low + (((range * p0 as u64) >> 14) as u32) - 1;
        let b = if self.code <= mid {
            self.high = mid;
            let np = p0 + ((16384 - p0) >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np > 16380 { 16380 } else { np as u16 }; }
            0u8
        } else {
            self.low = mid + 1;
            let np = p0 - (p0 >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np < 4 { 4 } else { np as u16 }; }
            1u8
        };
        if ((self.low ^ self.high) < AC_HALF_U32) || (self.low >= AC_Q1_U32 && self.high < AC_Q3_U32) {
            self.renorm();
        }
        b
    }
    #[inline(never)]
    fn signed(&mut self, base: usize) -> i32 {
        // Keep range-coder state in registers across the entire signed symbol decode!
        let mut low = self.low;
        let mut high = self.high;
        let mut code = self.code;
        let mut bitbuf = self.bitbuf;
        let mut nbits = self.nbits;
        let mut pos = self.pos;
        let buf_ptr = self.buf.as_ptr();
        let buf_len = self.buf.len();
        let p_ptr = self.p.as_mut_ptr();

        macro_rules! refill_loc {
            () => {
                if pos + 4 <= buf_len {
                    let v = unsafe {
                        let ptr = buf_ptr.add(pos);
                        ((*ptr as u32) << 24)
                            | ((*ptr.add(1) as u32) << 16)
                            | ((*ptr.add(2) as u32) << 8)
                            | (*ptr.add(3) as u32)
                    };
                    pos += 4;
                    bitbuf |= (v as u64) << (32 - nbits);
                    nbits += 32;
                } else {
                    while nbits <= 56 {
                        let bv = if pos < buf_len {
                            let v = unsafe { *buf_ptr.add(pos) };
                            pos += 1;
                            v
                        } else { 0 };
                        bitbuf |= (bv as u64) << (56 - nbits);
                        nbits += 8;
                    }
                }
            };
        }

        macro_rules! renorm_loc {
            () => {
                if ((low ^ high) < AC_HALF_U32) || (low >= AC_Q1_U32 && high < AC_Q3_U32) {
                    if nbits < 32 { refill_loc!(); }
                    loop {
                        let diff = low ^ high;
                        if diff < AC_HALF_U32 {
                            let s = diff.leading_zeros() - 2;
                            low = (low << s) & 0x3FFF_FFFF;
                            high = ((high << s) | ((1u32 << s) - 1)) & 0x3FFF_FFFF;
                            let bits = (bitbuf >> (64 - s)) as u32;
                            bitbuf <<= s;
                            nbits -= s;
                            code = ((code << s) | bits) & 0x3FFF_FFFF;
                            if nbits < 32 { refill_loc!(); }
                        } else if low >= AC_Q1_U32 && high < AC_Q3_U32 {
                            low = (low - AC_Q1_U32) << 1;
                            high = ((high - AC_Q1_U32) << 1) | 1;
                            let b = (bitbuf >> 63) as u32;
                            bitbuf <<= 1;
                            nbits -= 1;
                            code = ((code - AC_Q1_U32) << 1) | b;
                            if nbits == 0 { refill_loc!(); }
                        } else {
                            break;
                        }
                    }
                }
            };
        }

        macro_rules! dec_bit_loc {
            ($ctx:expr) => {{
                let ctx = $ctx;
                let p0 = unsafe { *p_ptr.add(ctx) } as u32;
                let range = (high - low + 1) as u64;
                let mid = low + (((range * p0 as u64) >> 14) as u32) - 1;
                let b = if code <= mid {
                    high = mid;
                    let np = p0 + ((16384 - p0) >> 5);
                    unsafe { *p_ptr.add(ctx) = if np > 16380 { 16380 } else { np as u16 }; }
                    0u8
                } else {
                    low = mid + 1;
                    let np = p0 - (p0 >> 5);
                    unsafe { *p_ptr.add(ctx) = if np < 4 { 4 } else { np as u16 }; }
                    1u8
                };
                renorm_loc!();
                b
            }};
        }

        let res = if dec_bit_loc!(base) == 0 {
            0i32
        } else {
            let neg = dec_bit_loc!(base + 1) != 0;
            let mut k = 0usize;
            while k < 16 && dec_bit_loc!(base + 2 + k) == 1 { k += 1; }
            let mut rem = 0u32;
            if k > 0 {
                let top = k.min(2);
                for t in 0..top {
                    rem = (rem << 1) | (dec_bit_loc!(base + 19 + k * 2 + t) as u32);
                }
                for _ in top..k {
                    let range = high - low + 1;
                    let mid = low + (range >> 1) - 1;
                    let b = if code <= mid { high = mid; 0u32 } else { low = mid + 1; 1u32 };
                    renorm_loc!();
                    rem = (rem << 1) | b;
                }
            }
            let mag = ((1u32 << k) + rem) as i32;
            if neg { -mag } else { mag }
        };

        self.low = low;
        self.high = high;
        self.code = code;
        self.bitbuf = bitbuf;
        self.nbits = nbits;
        self.pos = pos;
        res
    }
}

// ============================================================ V2 32-bit Byte-Renorm Adaptive Binary Range Coder (LZMA-style, ~4x faster!)
const V2_S_CTX: usize = 48;
const V2_TOTAL_CTX: usize = 4096;

struct RangeEncV2<'a> {
    buf: &'a mut [u8],
    len: usize,
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    p: &'a mut [u16],
}

impl<'a> RangeEncV2<'a> {
    fn new(buf: &'a mut [u8], p: &'a mut [u16]) -> Self {
        for v in p.iter_mut() { *v = P14_HALF; }
        Self { buf, len: 0, low: 0, range: 0xFFFF_FFFF, cache: 0, cache_size: 1, p }
    }
    #[inline(always)]
    fn copy_ctx(&mut self, dst: usize, src: usize, len: usize) {
        for i in 0..len { self.p[dst + i] = self.p[src + i]; }
    }
    #[inline(always)]
    fn shift_low(&mut self) {
        if self.low < 0xFF00_0000 || self.low > 0xFFFF_FFFF {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                if self.len < self.buf.len() { unsafe { *self.buf.get_unchecked_mut(self.len) = temp.wrapping_add(carry); } }
                self.len += 1;
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 { break; }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = (self.low & 0x00FF_FFFF) << 8;
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize, b: u8) {
        let p0 = unsafe { *self.p.get_unchecked(ctx) } as u32;
        let bound = (self.range >> 14) * p0;
        if b == 0 {
            self.range = bound;
            let np = p0 + ((16384 - p0) >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np > 16380 { 16380 } else { np as u16 }; }
        } else {
            self.low += bound as u64;
            self.range -= bound;
            let np = p0 - (p0 >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np < 4 { 4 } else { np as u16 }; }
        }
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline(always)]
    fn bypass(&mut self, b: u8) {
        let bound = self.range >> 1;
        if b == 0 {
            self.range = bound;
        } else {
            self.low += bound as u64;
            self.range -= bound;
        }
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            self.shift_low();
        }
    }
    #[inline(never)]
    fn signed(&mut self, base: usize, val: i32) {
        if val == 0 { self.bit(base, 0); return; }
        self.bit(base, 1);
        self.bit(base + 1, if val < 0 { 1 } else { 0 });
        let mag = val.unsigned_abs();
        let k = (31 - mag.leading_zeros()) as usize;
        for i in 0..k { self.bit(base + 2 + i, 1); }
        if k < 15 { self.bit(base + 2 + k, 0); }
        let rem = mag - (1u32 << k);
        let mut b = k as i32 - 1;
        while b >= 0 {
            let bit = ((rem >> (b as u32)) & 1) as u8;
            let top_idx = (k as i32 - 1 - b) as usize;
            if top_idx < 2 && k < 15 { self.bit(base + 18 + k * 2 + top_idx, bit); }
            else { self.bypass(bit); }
            b -= 1;
        }
    }
    fn finish(&mut self) -> usize {
        for _ in 0..5 { self.shift_low(); }
        self.len
    }
    #[inline(always)]
    fn cur_bits(&self) -> u64 {
        (self.len as u64 + self.cache_size) * 8
    }
}

struct RangeDecV2<'a> {
    buf: &'a [u8],
    pos: usize,
    range: u32,
    code: u32,
    p: &'a mut [u16],
}

impl<'a> RangeDecV2<'a> {
    fn new(buf: &'a [u8], offset: usize, p: &'a mut [u16]) -> Self {
        for v in p.iter_mut() { *v = P14_HALF; }
        let mut pos = offset + 1; // skip initial dummy cache byte
        let mut code = 0u32;
        for _ in 0..4 {
            let b = if pos < buf.len() { let v = unsafe { *buf.get_unchecked(pos) }; pos += 1; v } else { 0 };
            code = (code << 8) | (b as u32);
        }
        Self { buf, pos, range: 0xFFFF_FFFF, code, p }
    }
    #[inline(always)]
    fn copy_ctx(&mut self, dst: usize, src: usize, len: usize) {
        for i in 0..len { self.p[dst + i] = self.p[src + i]; }
    }
    #[inline(always)]
    fn bit(&mut self, ctx: usize) -> u8 {
        let p0 = unsafe { *self.p.get_unchecked(ctx) } as u32;
        let bound = (self.range >> 14) * p0;
        let b = if self.code < bound {
            self.range = bound;
            let np = p0 + ((16384 - p0) >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np > 16380 { 16380 } else { np as u16 }; }
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            let np = p0 - (p0 >> 5);
            unsafe { *self.p.get_unchecked_mut(ctx) = if np < 4 { 4 } else { np as u16 }; }
            1
        };
        while self.range < 0x0100_0000 {
            self.range <<= 8;
            let nb = if self.pos < self.buf.len() { let v = unsafe { *self.buf.get_unchecked(self.pos) }; self.pos += 1; v } else { 0 };
            self.code = (self.code << 8) | (nb as u32);
        }
        b
    }
    #[inline(always)]
    fn bypass(&mut self) -> u8 {
        let bound = self.range >> 1;
        let b = if self.code < bound {
            self.range = bound;
            0
        } else {
            self.code -= bound;
            self.range -= bound;
            1
        };
        if self.range < 0x0100_0000 {
            self.range <<= 8;
            let nb = if self.pos < self.buf.len() { let v = unsafe { *self.buf.get_unchecked(self.pos) }; self.pos += 1; v } else { 0 };
            self.code = (self.code << 8) | (nb as u32);
        }
        b
    }
    #[inline(never)]
    fn signed(&mut self, base: usize) -> i32 {
        if self.bit(base) == 0 { return 0; }
        let neg = self.bit(base + 1) != 0;
        let mut k = 0usize;
        while k < 15 && self.bit(base + 2 + k) == 1 { k += 1; }
        let mut rem = 0u32;
        let mut b = k as i32 - 1;
        while b >= 0 {
            let top_idx = (k as i32 - 1 - b) as usize;
            let bit = if top_idx < 2 && k < 15 { self.bit(base + 18 + k * 2 + top_idx) } else { self.bypass() };
            rem = (rem << 1) | (bit as u32);
            b -= 1;
        }
        let mag = ((1u32 << k) + rem) as i32;
        if neg { -mag } else { mag }
    }
}

#[inline(always)]
fn act_bkt(prev_abs: i32) -> usize {
    if prev_abs <= 0 { return 0; }
    let l = (32 - (prev_abs as u32).leading_zeros()) as usize;
    ((l + 1) >> 1).min(3)
}

// ============================================================ Single-Indirection SIMD128 4-Point SoA Chunked Spatial Hash
// head[s] = -1 (empty) or ((ci << 3) | ((clen - 1) << 1) | has_next)
// -> Zero next_chunk reads for single-chunk buckets (~85% of buckets), zero clen reads in nearest_d2_early!
struct SpatialHash<'a> {
    cell: f64,
    inv: f64,
    mask: u32,
    n_chunks: usize,
    head: &'a mut [i32],
    chunks: &'a mut [i32],     // 16 i32s (64B) per chunk: [x0..3, y0..3, z0..3, id0..3]
    next_chunk: &'a mut [i32], // 1 i32 per chunk: next chunk index or -1
    bits: &'a mut [u64],       // 1 bit per bucket -> <=8KB L1-resident!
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
        let s = self.slot((x as f64 * self.inv) as i32, (y as f64 * self.inv) as i32, (z as f64 * self.inv) as i32);
        unsafe {
            let hval = *self.head.get_unchecked(s);
            if hval >= 0 {
                let len = (((hval >> 1) & 3) + 1) as usize;
                if len < 4 {
                    let ci = (hval >> 3) as usize;
                    let cp = self.chunks.as_mut_ptr().add(ci * 16);
                    *cp.add(len) = x;
                    *cp.add(4 + len) = y;
                    *cp.add(8 + len) = z;
                    *cp.add(12 + len) = idx as i32;
                    *self.head.get_unchecked_mut(s) = hval + 2;
                    return;
                }
            }
            let nci = self.n_chunks;
            self.n_chunks = nci + 1;
            let cp = self.chunks.as_mut_ptr().add(nci * 16);
            wasm32::v128_store(cp as *mut wasm32::v128, wasm32::i32x4_splat(x));
            wasm32::v128_store(cp.add(4) as *mut wasm32::v128, wasm32::i32x4_splat(y));
            wasm32::v128_store(cp.add(8) as *mut wasm32::v128, wasm32::i32x4_splat(z));
            *cp.add(12) = idx as i32;
            let (prev_ci, has_next) = if hval >= 0 { (hval >> 3, 1i32) } else { (-1i32, 0i32) };
            *self.next_chunk.get_unchecked_mut(nci) = prev_ci;
            *self.head.get_unchecked_mut(s) = ((nci as i32) << 3) | has_next;
            *self.bits.get_unchecked_mut(s >> 6) |= 1u64 << (s & 63);
        }
    }
    fn rebuild(&mut self, out: &[i32], count: usize, new_cell: f64) {
        let c = if new_cell < 1.0 { 1.0 } else { new_cell };
        self.cell = c;
        self.inv = 1.0 / c;
        self.n_chunks = 0;
        self.head.fill(-1);
        self.bits.fill(0);
        let inv = self.inv;
        let mask = self.mask;
        let out_ptr = out.as_ptr();
        let ch_ptr = self.chunks.as_mut_ptr();
        let nx_ptr = self.next_chunk.as_mut_ptr();
        let hd_ptr = self.head.as_mut_ptr();
        let bt_ptr = self.bits.as_mut_ptr();
        let mut n_chunks = 0usize;
        for i in 0..count {
            let o = i * 8;
            unsafe {
                let x = *out_ptr.add(o);
                let y = *out_ptr.add(o + 1);
                let z = *out_ptr.add(o + 2);
                let cx = (x as f64 * inv) as i32;
                let cy = (y as f64 * inv) as i32;
                let cz = (z as f64 * inv) as i32;
                let s = (((cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32) & mask) as usize;
                let hval = *hd_ptr.add(s);
                if hval >= 0 {
                    let len = (((hval >> 1) & 3) + 1) as usize;
                    if len < 4 {
                        let ci = (hval >> 3) as usize;
                        let cp = ch_ptr.add(ci * 16);
                        *cp.add(len) = x;
                        *cp.add(4 + len) = y;
                        *cp.add(8 + len) = z;
                        *cp.add(12 + len) = i as i32;
                        *hd_ptr.add(s) = hval + 2;
                        continue;
                    }
                }
                let cp = ch_ptr.add(n_chunks * 16);
                wasm32::v128_store(cp as *mut wasm32::v128, wasm32::i32x4_splat(x));
                wasm32::v128_store(cp.add(4) as *mut wasm32::v128, wasm32::i32x4_splat(y));
                wasm32::v128_store(cp.add(8) as *mut wasm32::v128, wasm32::i32x4_splat(z));
                *cp.add(12) = i as i32;
                let (prev_ci, has_next) = if hval >= 0 { (hval >> 3, 1i32) } else { (-1i32, 0i32) };
                *nx_ptr.add(n_chunks) = prev_ci;
                *hd_ptr.add(s) = ((n_chunks as i32) << 3) | has_next;
                *bt_ptr.add(s >> 6) |= 1u64 << (s & 63);
                n_chunks += 1;
            }
        }
        self.n_chunks = n_chunks;
    }
    // Branchless horizontal-min SIMD128 nearest squared distance (zero cmeta, zero stack stores!)
    #[inline(never)]
    fn nearest_d2_early(&self, x: i32, y: i32, z: i32, cutoff2: f64, max_d2: f64) -> f64 {
        use core::arch::wasm32::*;
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = (xf * self.inv) as i32;
        let cy = (yf * self.inv) as i32;
        let cz = (zf * self.inv) as i32;
        let cf_fl = f_floor(cutoff2);
        let cutoff_i = cf_fl as i64 + if cutoff2 > cf_fl { 1 } else { 0 };
        let md_fl = f_floor(max_d2);
        let mut best_i = md_fl as i64 + if max_d2 > md_fl { 1 } else { 0 };
        let mut found_better = false;
        let mask = self.mask;
        let ch_ptr = self.chunks.as_ptr();
        let nx_ptr = self.next_chunk.as_ptr();
        let hd_ptr = self.head.as_ptr();
        let bt_ptr = self.bits.as_ptr();
        let vx = i32x4_splat(x); let vy = i32x4_splat(y); let vz = i32x4_splat(z);
        let v16k = i32x4_splat(16384);
        let v_oob = i32x4_splat(!32767i32);
        let mut v_best = i32x4_splat(best_i.min(i32::MAX as i64) as i32);

        macro_rules! scan_bucket_near {
            ($s:expr) => {
                if unsafe { (*bt_ptr.add($s >> 6) >> ($s & 63)) & 1 } != 0 {
                    unsafe {
                        let hval = *hd_ptr.add($s);
                        let mut ci = hval >> 3;
                        let more = (hval & 1) != 0;
                        loop {
                            let cp = ch_ptr.add((ci as usize) * 16);
                            let dx = i32x4_sub(v128_load(cp as *const v128), vx);
                            let dy = i32x4_sub(v128_load(cp.add(4) as *const v128), vy);
                            let dz = i32x4_sub(v128_load(cp.add(8) as *const v128), vz);
                            let oob = v128_and(v128_or(v128_or(i32x4_add(dx, v16k), i32x4_add(dy, v16k)), i32x4_add(dz, v16k)), v_oob);
                            if !v128_any_true(oob) {
                                let d2 = i32x4_add(i32x4_add(i32x4_mul(dx, dx), i32x4_mul(dy, dy)), i32x4_mul(dz, dz));
                                if v128_any_true(i32x4_lt(d2, v_best)) {
                                    let m2 = i32x4_min(d2, i32x4_shuffle::<2, 3, 0, 1>(d2, d2));
                                    let m1 = i32x4_min(m2, i32x4_shuffle::<1, 0, 3, 2>(m2, m2));
                                    let dist2 = i32x4_extract_lane::<0>(m1) as i64;
                                    if dist2 < cutoff_i { return dist2 as f64; }
                                    best_i = dist2;
                                    found_better = true;
                                    v_best = i32x4_splat(best_i as i32);
                                }
                            } else {
                                for lane in 0..4usize {
                                    let d0 = (*cp.add(lane) - x) as i64;
                                    let d1 = (*cp.add(4 + lane) - y) as i64;
                                    let d2 = (*cp.add(8 + lane) - z) as i64;
                                    let dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                                    if dist2 < best_i {
                                        if dist2 < cutoff_i { return dist2 as f64; }
                                        best_i = dist2;
                                        found_better = true;
                                        v_best = i32x4_splat(best_i.min(i32::MAX as i64) as i32);
                                    }
                                }
                            }
                            if !more { break; }
                            ci = *nx_ptr.add(ci as usize);
                            if ci < 0 { break; }
                        }
                    }
                }
            };
        }

        let s0 = (((cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32) & mask) as usize;
        scan_bucket_near!(s0);

        let cell = self.cell;
        let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
        let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
        let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
        let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
        let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
        let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
        let (ox1, ex1, ox2, ex2) = if dxn <= dxp { (-1, (dxn * dxn) as i64, 1, (dxp * dxp) as i64) } else { (1, (dxp * dxp) as i64, -1, (dxn * dxn) as i64) };
        let (oy1, ey1, oy2, ey2) = if dyn_ <= dyp { (-1, (dyn_ * dyn_) as i64, 1, (dyp * dyp) as i64) } else { (1, (dyp * dyp) as i64, -1, (dyn_ * dyn_) as i64) };
        let (oz1, ez1, oz2, ez2) = if dzn <= dzp { (-1, (dzn * dzn) as i64, 1, (dzp * dzp) as i64) } else { (1, (dzp * dzp) as i64, -1, (dzn * dzn) as i64) };
        let ex = [0i64, ex1, ex2];
        let ey = [0i64, ey1, ey2];
        let ez = [0i64, ez1, ez2];
        let hx = [cx.wrapping_mul(73856093), cx.wrapping_add(ox1).wrapping_mul(73856093), cx.wrapping_add(ox2).wrapping_mul(73856093)];
        let hy = [cy.wrapping_mul(19349663), cy.wrapping_add(oy1).wrapping_mul(19349663), cy.wrapping_add(oy2).wrapping_mul(19349663)];
        let hz = [cz.wrapping_mul(83492791), cz.wrapping_add(oz1).wrapping_mul(83492791), cz.wrapping_add(oz2).wrapping_mul(83492791)];
        for iz in 0..3 {
            let dz2 = ez[iz];
            if dz2 >= best_i { break; }
            let hzv = hz[iz];
            for iy in 0..3 {
                let dyz2 = dz2 + ey[iy];
                if dyz2 >= best_i { break; }
                let hyz = hy[iy] ^ hzv;
                for ix in 0..3 {
                    if (iz | iy | ix) == 0 { continue; }
                    if dyz2 + ex[ix] >= best_i { break; }
                    let s = (((hx[ix] ^ hyz) as u32) & mask) as usize;
                    scan_bucket_near!(s);
                }
            }
        }
        if found_better { best_i as f64 } else { max_d2 }
    }
    // Exact OFF27+LIFO k-NN with single-array packed u64 heap & single-indirection Chunk4 (100% JS/HEAD-bit-exact!)
    #[inline(never)]
    fn knn(&self, x: i32, y: i32, z: i32, k: usize, radius: i32, bi: &mut [usize; 20], bd: &mut [f64; 20]) -> usize {
        use core::arch::wasm32::*;
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = (xf * self.inv) as i32;
        let cy = (yf * self.inv) as i32;
        let cz = (zf * self.inv) as i32;
        let mask = self.mask;
        let ch_ptr = self.chunks.as_ptr();
        let nx_ptr = self.next_chunk.as_ptr();
        let hd_ptr = self.head.as_ptr();
        let bt_ptr = self.bits.as_ptr();
        let vx = i32x4_splat(x); let vy = i32x4_splat(y); let vz = i32x4_splat(z);
        let v16k = i32x4_splat(16384);
        let v_oob = i32x4_splat(!32767i32);
        let mut len = 0usize;
        let mut bk = [u64::MAX; 20]; // packed (dist2_i << 24) | ju -> single-array shift, 100% tie-exact!
        let mut worst_i: i64 = i64::MAX;
        let mut v_worst = i32x4_splat(i32::MAX);

        macro_rules! insert_pt {
            ($dist2_i:expr, $ju:expr) => {{
                let d2u = $dist2_i as u64;
                let cmp = (d2u << 24) | 0xFF_FFFFu64;
                if len < k {
                    let key = (d2u << 24) | ($ju as u64);
                    let mut pos = len; len += 1;
                    while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                        *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                        pos -= 1;
                    }
                    *bk.get_unchecked_mut(pos) = key;
                    if len == k {
                        worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                        v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                    }
                } else if $dist2_i < worst_i {
                    let key = (d2u << 24) | ($ju as u64);
                    let mut pos = k - 1;
                    while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                        *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                        pos -= 1;
                    }
                    *bk.get_unchecked_mut(pos) = key;
                    worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                    v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                }
            }};
        }

        macro_rules! scan_bucket_knn {
            ($s:expr) => {
                if unsafe { (*bt_ptr.add($s >> 6) >> ($s & 63)) & 1 } != 0 {
                    unsafe {
                        let hval = *hd_ptr.add($s);
                        let mut ci = hval >> 3;
                        let mut clen = (((hval >> 1) & 3) + 1) as u32;
                        let more = (hval & 1) != 0;
                        loop {
                            let cp = ch_ptr.add((ci as usize) * 16);
                            let dx = i32x4_sub(v128_load(cp as *const v128), vx);
                            let dy = i32x4_sub(v128_load(cp.add(4) as *const v128), vy);
                            let dz = i32x4_sub(v128_load(cp.add(8) as *const v128), vz);
                            let valid = (1u32 << clen) - 1;
                            let oob = v128_and(v128_or(v128_or(i32x4_add(dx, v16k), i32x4_add(dy, v16k)), i32x4_add(dz, v16k)), v_oob);
                            if !v128_any_true(oob) {
                                let d2 = i32x4_add(i32x4_add(i32x4_mul(dx, dx), i32x4_mul(dy, dy)), i32x4_mul(dz, dz));
                                let mut hm = if len < k { valid } else { (i32x4_bitmask(i32x4_lt(d2, v_worst)) as u32) & valid };
                                if hm != 0 {
                                    let mut d2a = [0i32; 4];
                                    v128_store(d2a.as_mut_ptr() as *mut v128, d2);
                                    while hm != 0 {
                                        let lane = (31 - hm.leading_zeros()) as usize;
                                        hm ^= 1u32 << lane;
                                        let dist2_i = *d2a.get_unchecked(lane) as i64;
                                        let ju = *cp.add(12 + lane) as usize;
                                        insert_pt!(dist2_i, ju);
                                    }
                                }
                            } else {
                                let mut lane = clen as usize;
                                while lane > 0 {
                                    lane -= 1;
                                    let d0 = (*cp.add(lane) - x) as i64;
                                    let d1 = (*cp.add(4 + lane) - y) as i64;
                                    let d2 = (*cp.add(8 + lane) - z) as i64;
                                    let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                                    let ju = *cp.add(12 + lane) as usize;
                                    insert_pt!(dist2_i, ju);
                                }
                            }
                            if !more { break; }
                            ci = *nx_ptr.add(ci as usize);
                            if ci < 0 { break; }
                            clen = 4;
                        }
                    }
                }
            };
        }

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
            let hx = [cx.wrapping_sub(1).wrapping_mul(73856093), cx.wrapping_mul(73856093), cx.wrapping_add(1).wrapping_mul(73856093)];
            let hy = [cy.wrapping_sub(1).wrapping_mul(19349663), cy.wrapping_mul(19349663), cy.wrapping_add(1).wrapping_mul(19349663)];
            let hz = [cz.wrapping_sub(1).wrapping_mul(83492791), cz.wrapping_mul(83492791), cz.wrapping_add(1).wrapping_mul(83492791)];
            let mut worst_f = f64::INFINITY;
            for off in &OFF27 {
                let ix = (off[0] + 1) as usize;
                let iy = (off[1] + 1) as usize;
                let iz = (off[2] + 1) as usize;
                if len == k {
                    let min_d2 = unsafe { *ex2.get_unchecked(ix) + *ey2.get_unchecked(iy) + *ez2.get_unchecked(iz) };
                    if min_d2 > worst_f { continue; }
                }
                let s = unsafe { (((*hx.get_unchecked(ix) ^ *hy.get_unchecked(iy) ^ *hz.get_unchecked(iz)) as u32) & mask) as usize };
                let prev_w = worst_i;
                scan_bucket_knn!(s);
                if worst_i != prev_w { worst_f = worst_i as f64; }
            }
            for m in 0..len {
                unsafe {
                    let kv = *bk.get_unchecked(m);
                    *bi.get_unchecked_mut(m) = (kv & 0xFF_FFFFu64) as usize;
                    *bd.get_unchecked_mut(m) = (kv >> 24) as f64;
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
                    scan_bucket_knn!(s);
                }
            }
        }
        for m in 0..len {
            unsafe {
                let kv = *bk.get_unchecked(m);
                *bi.get_unchecked_mut(m) = (kv & 0xFF_FFFFu64) as usize;
                *bd.get_unchecked_mut(m) = (kv >> 24) as f64;
            }
        }
        len
    }
    // Octant-first (2x2x2 fast path, optional 3x3x3 fallback) k-NN with packed u64 heap & single-indirection chunks!
    #[inline(never)]
    fn knn_oct(&self, x: i32, y: i32, z: i32, k: usize, oct_only: bool, bi: &mut [usize; 20], bd: &mut [f64; 20]) -> usize {
        use core::arch::wasm32::*;
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = (xf * self.inv) as i32;
        let cy = (yf * self.inv) as i32;
        let cz = (zf * self.inv) as i32;
        let cell = self.cell;
        let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
        let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
        let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
        let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
        let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
        let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
        let (ox1, ex1, ox2, ex2) = if dxn <= dxp { (-1, (dxn * dxn) as i64, 1, (dxp * dxp) as i64) } else { (1, (dxp * dxp) as i64, -1, (dxn * dxn) as i64) };
        let (oy1, ey1, oy2, ey2) = if dyn_ <= dyp { (-1, (dyn_ * dyn_) as i64, 1, (dyp * dyp) as i64) } else { (1, (dyp * dyp) as i64, -1, (dyn_ * dyn_) as i64) };
        let (oz1, ez1, oz2, ez2) = if dzn <= dzp { (-1, (dzn * dzn) as i64, 1, (dzp * dzp) as i64) } else { (1, (dzp * dzp) as i64, -1, (dzn * dzn) as i64) };
        let ox = [0i32, ox1, ox2]; let ex = [0i64, ex1, ex2];
        let oy = [0i32, oy1, oy2]; let ey = [0i64, ey1, ey2];
        let oz = [0i32, oz1, oz2]; let ez = [0i64, ez1, ez2];
        let mask = self.mask;
        let ch_ptr = self.chunks.as_ptr();
        let nx_ptr = self.next_chunk.as_ptr();
        let hd_ptr = self.head.as_ptr();
        let bt_ptr = self.bits.as_ptr();
        let vx = i32x4_splat(x); let vy = i32x4_splat(y); let vz = i32x4_splat(z);
        let v16k = i32x4_splat(16384);
        let v_oob = i32x4_splat(!32767i32);
        let lim = if oct_only { 2 } else { 3 };
        let mut len = 0usize;
        let mut bk = [u64::MAX; 20];
        let mut worst_i: i64 = i64::MAX;
        let mut v_worst = i32x4_splat(i32::MAX);
        for iz in 0..lim {
            let dz2 = ez[iz];
            if dz2 > worst_i { break; }
            let hz = cz.wrapping_add(oz[iz]).wrapping_mul(83492791);
            for iy in 0..lim {
                let dyz2 = dz2 + ey[iy];
                if dyz2 > worst_i { break; }
                let hyz = cy.wrapping_add(oy[iy]).wrapping_mul(19349663) ^ hz;
                for ix in 0..lim {
                    if dyz2 + ex[ix] > worst_i { break; }
                    let s = (((cx.wrapping_add(ox[ix]).wrapping_mul(73856093) ^ hyz) as u32) & mask) as usize;
                    if unsafe { (*bt_ptr.add(s >> 6) >> (s & 63)) & 1 } == 0 { continue; }
                    unsafe {
                        let hval = *hd_ptr.add(s);
                        let mut ci = hval >> 3;
                        let mut clen = (((hval >> 1) & 3) + 1) as u32;
                        let more = (hval & 1) != 0;
                        loop {
                            let cp = ch_ptr.add((ci as usize) * 16);
                            let dx = i32x4_sub(v128_load(cp as *const v128), vx);
                            let dy = i32x4_sub(v128_load(cp.add(4) as *const v128), vy);
                            let dz = i32x4_sub(v128_load(cp.add(8) as *const v128), vz);
                            let valid = (1u32 << clen) - 1;
                            let oob = v128_and(v128_or(v128_or(i32x4_add(dx, v16k), i32x4_add(dy, v16k)), i32x4_add(dz, v16k)), v_oob);
                            if !v128_any_true(oob) {
                                let d2 = i32x4_add(i32x4_add(i32x4_mul(dx, dx), i32x4_mul(dy, dy)), i32x4_mul(dz, dz));
                                let mut hm = if len < k { valid } else { (i32x4_bitmask(i32x4_lt(d2, v_worst)) as u32) & valid };
                                if hm != 0 {
                                    let mut d2a = [0i32; 4];
                                    v128_store(d2a.as_mut_ptr() as *mut v128, d2);
                                    while hm != 0 {
                                        let lane = (31 - hm.leading_zeros()) as usize;
                                        hm ^= 1u32 << lane;
                                        let dist2_i = *d2a.get_unchecked(lane) as i64;
                                        let ju = *cp.add(12 + lane) as usize;
                                        let d2u = dist2_i as u64;
                                        let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                        let key = (d2u << 24) | (ju as u64);
                                        if len < k {
                                            let mut pos = len; len += 1;
                                            while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                                *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                                pos -= 1;
                                            }
                                            *bk.get_unchecked_mut(pos) = key;
                                            if len == k { worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64; v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32); }
                                        } else if dist2_i < worst_i {
                                            let mut pos = k - 1;
                                            while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                                *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                                pos -= 1;
                                            }
                                            *bk.get_unchecked_mut(pos) = key;
                                            worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                                            v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                                        }
                                    }
                                }
                            } else {
                                let mut lane = clen as usize;
                                while lane > 0 {
                                    lane -= 1;
                                    let d0 = (*cp.add(lane) - x) as i64;
                                    let d1 = (*cp.add(4 + lane) - y) as i64;
                                    let d2 = (*cp.add(8 + lane) - z) as i64;
                                    let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                                    let ju = *cp.add(12 + lane) as usize;
                                    let d2u = dist2_i as u64;
                                    let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                    let key = (d2u << 24) | (ju as u64);
                                    if len < k {
                                        let mut pos = len; len += 1;
                                        while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                            *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                            pos -= 1;
                                        }
                                        *bk.get_unchecked_mut(pos) = key;
                                        if len == k { worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64; v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32); }
                                    } else if dist2_i < worst_i {
                                        let mut pos = k - 1;
                                        while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                            *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                            pos -= 1;
                                        }
                                        *bk.get_unchecked_mut(pos) = key;
                                        worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                                        v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                                    }
                                }
                            }
                            if !more { break; }
                            ci = *nx_ptr.add(ci as usize);
                            if ci < 0 { break; }
                            clen = 4;
                        }
                    }
                }
            }
        }
        for m in 0..len {
            unsafe {
                let kv = *bk.get_unchecked(m);
                *bi.get_unchecked_mut(m) = (kv & 0xFF_FFFFu64) as usize;
                *bd.get_unchecked_mut(m) = (kv >> 24) as f64;
            }
        }
        len
    }
    // Single-pass octant-first probe + k-NN (for V2 geometry) with packed u64 heap & single-indirection chunks!
    #[inline(never)]
    fn probe_and_knn(&self, x: i32, y: i32, z: i32, cutoff2: f64, k: usize, bi: &mut [usize; 20], bd: &mut [f64; 20]) -> (f64, usize) {
        use core::arch::wasm32::*;
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = (xf * self.inv) as i32;
        let cy = (yf * self.inv) as i32;
        let cz = (zf * self.inv) as i32;
        let cell = self.cell;
        let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
        let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
        let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
        let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
        let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
        let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
        let (ox1, ex1, ox2, ex2) = if dxn <= dxp { (-1, (dxn * dxn) as i64, 1, (dxp * dxp) as i64) } else { (1, (dxp * dxp) as i64, -1, (dxn * dxn) as i64) };
        let (oy1, ey1, oy2, ey2) = if dyn_ <= dyp { (-1, (dyn_ * dyn_) as i64, 1, (dyp * dyp) as i64) } else { (1, (dyp * dyp) as i64, -1, (dyn_ * dyn_) as i64) };
        let (oz1, ez1, oz2, ez2) = if dzn <= dzp { (-1, (dzn * dzn) as i64, 1, (dzp * dzp) as i64) } else { (1, (dzp * dzp) as i64, -1, (dzn * dzn) as i64) };
        let ox = [0i32, ox1, ox2]; let ex = [0i64, ex1, ex2];
        let oy = [0i32, oy1, oy2]; let ey = [0i64, ey1, ey2];
        let oz = [0i32, oz1, oz2]; let ez = [0i64, ez1, ez2];
        let cf_fl = f_floor(cutoff2);
        let cutoff_i = cf_fl as i64 + if cutoff2 > cf_fl { 1 } else { 0 };
        let mask = self.mask;
        let ch_ptr = self.chunks.as_ptr();
        let nx_ptr = self.next_chunk.as_ptr();
        let hd_ptr = self.head.as_ptr();
        let bt_ptr = self.bits.as_ptr();
        let vx = i32x4_splat(x); let vy = i32x4_splat(y); let vz = i32x4_splat(z);
        let v16k = i32x4_splat(16384);
        let v_oob = i32x4_splat(!32767i32);
        let v_cut = i32x4_splat(cutoff_i.min(i32::MAX as i64) as i32);
        let mut len = 0usize;
        let mut bk = [u64::MAX; 20];
        let mut worst_i: i64 = i64::MAX;
        let mut v_worst = i32x4_splat(i32::MAX);
        for iz in 0..3 {
            let dz2 = ez[iz];
            if dz2 > worst_i { break; }
            let hz = cz.wrapping_add(oz[iz]).wrapping_mul(83492791);
            for iy in 0..3 {
                let dyz2 = dz2 + ey[iy];
                if dyz2 > worst_i { break; }
                let hyz = cy.wrapping_add(oy[iy]).wrapping_mul(19349663) ^ hz;
                for ix in 0..3 {
                    if dyz2 + ex[ix] > worst_i { break; }
                    let s = (((cx.wrapping_add(ox[ix]).wrapping_mul(73856093) ^ hyz) as u32) & mask) as usize;
                    if unsafe { (*bt_ptr.add(s >> 6) >> (s & 63)) & 1 } == 0 { continue; }
                    unsafe {
                        let hval = *hd_ptr.add(s);
                        let mut ci = hval >> 3;
                        let mut clen = (((hval >> 1) & 3) + 1) as u32;
                        let more = (hval & 1) != 0;
                        loop {
                            let cp = ch_ptr.add((ci as usize) * 16);
                            let dx = i32x4_sub(v128_load(cp as *const v128), vx);
                            let dy = i32x4_sub(v128_load(cp.add(4) as *const v128), vy);
                            let dz = i32x4_sub(v128_load(cp.add(8) as *const v128), vz);
                            let valid = (1u32 << clen) - 1;
                            let oob = v128_and(v128_or(v128_or(i32x4_add(dx, v16k), i32x4_add(dy, v16k)), i32x4_add(dz, v16k)), v_oob);
                            if !v128_any_true(oob) {
                                let d2 = i32x4_add(i32x4_add(i32x4_mul(dx, dx), i32x4_mul(dy, dy)), i32x4_mul(dz, dz));
                                if v128_any_true(i32x4_lt(d2, v_cut)) {
                                    let m2 = i32x4_min(d2, i32x4_shuffle::<2, 3, 0, 1>(d2, d2));
                                    let m1 = i32x4_min(m2, i32x4_shuffle::<1, 0, 3, 2>(m2, m2));
                                    return (i32x4_extract_lane::<0>(m1) as f64, 0);
                                }
                                let mut hm = if len < k { valid } else { (i32x4_bitmask(i32x4_lt(d2, v_worst)) as u32) & valid };
                                if hm != 0 {
                                    let mut d2a = [0i32; 4];
                                    v128_store(d2a.as_mut_ptr() as *mut v128, d2);
                                    while hm != 0 {
                                        let lane = (31 - hm.leading_zeros()) as usize;
                                        hm ^= 1u32 << lane;
                                        let dist2_i = *d2a.get_unchecked(lane) as i64;
                                        let ju = *cp.add(12 + lane) as usize;
                                        let d2u = dist2_i as u64;
                                        let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                        let key = (d2u << 24) | (ju as u64);
                                        if len < k {
                                            let mut pos = len; len += 1;
                                            while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                                *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                                pos -= 1;
                                            }
                                            *bk.get_unchecked_mut(pos) = key;
                                            if len == k { worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64; v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32); }
                                        } else if dist2_i < worst_i {
                                            let mut pos = k - 1;
                                            while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                                *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                                pos -= 1;
                                            }
                                            *bk.get_unchecked_mut(pos) = key;
                                            worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                                            v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                                        }
                                    }
                                }
                            } else {
                                let mut lane = clen as usize;
                                while lane > 0 {
                                    lane -= 1;
                                    let d0 = (*cp.add(lane) - x) as i64;
                                    let d1 = (*cp.add(4 + lane) - y) as i64;
                                    let d2 = (*cp.add(8 + lane) - z) as i64;
                                    let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                                    if dist2_i < cutoff_i { return (dist2_i as f64, 0); }
                                    let ju = *cp.add(12 + lane) as usize;
                                    let d2u = dist2_i as u64;
                                    let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                    let key = (d2u << 24) | (ju as u64);
                                    if len < k {
                                        let mut pos = len; len += 1;
                                        while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                            *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                            pos -= 1;
                                        }
                                        *bk.get_unchecked_mut(pos) = key;
                                        if len == k { worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64; v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32); }
                                    } else if dist2_i < worst_i {
                                        let mut pos = k - 1;
                                        while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                            *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                            pos -= 1;
                                        }
                                        *bk.get_unchecked_mut(pos) = key;
                                        worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                                        v_worst = i32x4_splat(worst_i.min(i32::MAX as i64) as i32);
                                    }
                                }
                            }
                            if !more { break; }
                            ci = *nx_ptr.add(ci as usize);
                            if ci < 0 { break; }
                            clen = 4;
                        }
                    }
                }
            }
        }
        if len == 0 { return (1e30, 0); }
        let d0f = (bk[0] >> 24) as f64;
        for m in 0..len {
            unsafe {
                let kv = *bk.get_unchecked(m);
                *bi.get_unchecked_mut(m) = (kv & 0xFF_FFFFu64) as usize;
                *bd.get_unchecked_mut(m) = (kv >> 24) as f64;
            }
        }
        (d0f, len)
    }
}

// Static Contiguous CSR Packed Spatial Grid with 8KB L1 non_empty bitset (zero pointer chasing, skips ~85% empty probes!)
struct CsrGrid<'a> {
    cell: f64,
    inv: f64,
    mask: u32,
    off: &'a mut [u32],  // len = h_sz + 1
    pts: &'a mut [i32],  // 4 i32s per entry: [x, y, z, orig_idx] contiguous per bucket!
    bits: &'a mut [u64], // 1 bit per bucket -> <=8KB L1-resident!
}

impl<'a> CsrGrid<'a> {
    fn build(out: &[i32], count: usize, cell: f64, off: &'a mut [u32], pts: &'a mut [i32], bits: &'a mut [u64]) -> Self {
        let c = cell.max(1.0);
        let inv = 1.0 / c;
        let h_sz = off.len() - 1;
        let mask = (h_sz - 1) as u32;
        off.fill(0);
        bits.fill(0);
        let out_ptr = out.as_ptr();
        for i in 0..count {
            let o = i * 8;
            unsafe {
                let cx = (*out_ptr.add(o) as f64 * inv) as i32;
                let cy = (*out_ptr.add(o + 1) as f64 * inv) as i32;
                let cz = (*out_ptr.add(o + 2) as f64 * inv) as i32;
                let s = (((cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32) & mask) as usize;
                *off.get_unchecked_mut(s + 1) += 1;
                *bits.get_unchecked_mut(s >> 6) |= 1u64 << (s & 63);
            }
        }
        for s in 1..=h_sz { off[s] += off[s - 1]; }
        let pts_ptr = pts.as_mut_ptr();
        for i in 0..count {
            let o = i * 8;
            unsafe {
                let x = *out_ptr.add(o);
                let y = *out_ptr.add(o + 1);
                let z = *out_ptr.add(o + 2);
                let cx = (x as f64 * inv) as i32;
                let cy = (y as f64 * inv) as i32;
                let cz = (z as f64 * inv) as i32;
                let s = (((cx.wrapping_mul(73856093) ^ cy.wrapping_mul(19349663) ^ cz.wrapping_mul(83492791)) as u32) & mask) as usize;
                let dst = (*off.get_unchecked(s) as usize) * 4;
                *off.get_unchecked_mut(s) += 1;
                let dp = pts_ptr.add(dst);
                *dp = x;
                *dp.add(1) = y;
                *dp.add(2) = z;
                *dp.add(3) = i as i32;
            }
        }
        let mut s = h_sz;
        while s > 0 { off[s] = off[s - 1]; s -= 1; }
        off[0] = 0;
        Self { cell: c, inv, mask, off, pts, bits }
    }
    #[inline(never)]
    fn knn_excl(&self, excl: i32, x: i32, y: i32, z: i32, k: usize, oct_only: bool, bi: &mut [usize; 20], bd: &mut [f64; 20]) -> usize {
        let xf = x as f64; let yf = y as f64; let zf = z as f64;
        let cx = (xf * self.inv) as i32;
        let cy = (yf * self.inv) as i32;
        let cz = (zf * self.inv) as i32;
        let cell = self.cell;
        let dxn = (xf - cx as f64 * cell - 1.0).max(0.0);
        let dxp = ((cx + 1) as f64 * cell - xf - 1.0).max(0.0);
        let dyn_ = (yf - cy as f64 * cell - 1.0).max(0.0);
        let dyp = ((cy + 1) as f64 * cell - yf - 1.0).max(0.0);
        let dzn = (zf - cz as f64 * cell - 1.0).max(0.0);
        let dzp = ((cz + 1) as f64 * cell - zf - 1.0).max(0.0);
        let (ox1, ex1, ox2, ex2) = if dxn <= dxp { (-1, (dxn * dxn) as i64, 1, (dxp * dxp) as i64) } else { (1, (dxp * dxp) as i64, -1, (dxn * dxn) as i64) };
        let (oy1, ey1, oy2, ey2) = if dyn_ <= dyp { (-1, (dyn_ * dyn_) as i64, 1, (dyp * dyp) as i64) } else { (1, (dyp * dyp) as i64, -1, (dyn_ * dyn_) as i64) };
        let (oz1, ez1, oz2, ez2) = if dzn <= dzp { (-1, (dzn * dzn) as i64, 1, (dzp * dzp) as i64) } else { (1, (dzp * dzp) as i64, -1, (dzn * dzn) as i64) };
        let ox = [0i32, ox1, ox2]; let ex = [0i64, ex1, ex2];
        let oy = [0i32, oy1, oy2]; let ey = [0i64, ey1, ey2];
        let oz = [0i32, oz1, oz2]; let ez = [0i64, ez1, ez2];
        let mask = self.mask;
        let pts_ptr = self.pts.as_ptr();
        let off_ptr = self.off.as_ptr();
        let bt_ptr = self.bits.as_ptr();
        let lim = if oct_only { 2 } else { 3 };
        let mut len = 0usize;
        let mut bk = [u64::MAX; 20];
        let mut worst_i: i64 = i64::MAX;
        for iz in 0..lim {
            let dz2 = ez[iz];
            if dz2 > worst_i { break; }
            let hz = cz.wrapping_add(oz[iz]).wrapping_mul(83492791);
            for iy in 0..lim {
                let dyz2 = dz2 + ey[iy];
                if dyz2 > worst_i { break; }
                let hyz = cy.wrapping_add(oy[iy]).wrapping_mul(19349663) ^ hz;
                for ix in 0..lim {
                    if dyz2 + ex[ix] > worst_i { break; }
                    let s = (((cx.wrapping_add(ox[ix]).wrapping_mul(73856093) ^ hyz) as u32) & mask) as usize;
                    if unsafe { (*bt_ptr.add(s >> 6) >> (s & 63)) & 1 } == 0 { continue; }
                    unsafe {
                        let a = *off_ptr.add(s) as usize;
                        let b = *off_ptr.add(s + 1) as usize;
                        for q in a..b {
                            let qp = pts_ptr.add(q * 4);
                            let j = *qp.add(3);
                            if j == excl { continue; }
                            let d0 = (*qp - x) as i64;
                            let d1 = (*qp.add(1) - y) as i64;
                            let d2 = (*qp.add(2) - z) as i64;
                            let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                            if len < k {
                                let d2u = dist2_i as u64;
                                let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                let key = (d2u << 24) | (j as u64);
                                let mut pos = len; len += 1;
                                while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                    *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                    pos -= 1;
                                }
                                *bk.get_unchecked_mut(pos) = key;
                                if len == k { worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64; }
                            } else if dist2_i < worst_i {
                                let d2u = dist2_i as u64;
                                let cmp = (d2u << 24) | 0xFF_FFFFu64;
                                let key = (d2u << 24) | (j as u64);
                                let mut pos = k - 1;
                                while pos > 0 && cmp < *bk.get_unchecked(pos - 1) {
                                    *bk.get_unchecked_mut(pos) = *bk.get_unchecked(pos - 1);
                                    pos -= 1;
                                }
                                *bk.get_unchecked_mut(pos) = key;
                                worst_i = (*bk.get_unchecked(k - 1) >> 24) as i64;
                            }
                        }
                    }
                }
            }
        }
        for m in 0..len {
            unsafe {
                let kv = *bk.get_unchecked(m);
                *bi.get_unchecked_mut(m) = (kv & 0xFF_FFFFu64) as usize;
                *bd.get_unchecked_mut(m) = (kv >> 24) as f64;
            }
        }
        len
    }
}

// ============================================================ Const-Generic SIMD128 Column-Major BLAS-2 Cholesky SPD Solver (0 ULP, 100% JS-bit-exact!)
#[inline(never)]
fn solve_spd_strided<const N: usize, const STRIDE: usize, const RHS: usize>(m: &[f64], b: &mut [f64], sol: &mut [f64]) -> bool {
    let mut inv_d = core::mem::MaybeUninit::<[f64; N]>::uninit();
    // Column-major L with padded even column height P = (N + 1) & !1 (max N=11 -> P=12 -> 144 f64s on stack)
    let p_col: usize = (N + 1) & !1;
    let mut l_col = core::mem::MaybeUninit::<[f64; 144]>::uninit();
    unsafe {
        let m_ptr = m.as_ptr();
        let l_ptr = l_col.as_mut_ptr() as *mut f64;
        let id_ptr = inv_d.as_mut_ptr() as *mut f64;
        let b_ptr = b.as_mut_ptr();
        let s_ptr = sol.as_mut_ptr();
        for i in 0..N {
            let ci = i * p_col;
            // Copy row i upper triangle M[i, i..N] into column i of L (contiguous!)
            let mi = m_ptr.add(i * STRIDE);
            let mut j = i;
            while j + 2 <= N {
                wasm32::v128_store(l_ptr.add(ci + j) as *mut wasm32::v128, wasm32::v128_load(mi.add(j) as *const wasm32::v128));
                j += 2;
            }
            if j < N {
                *l_ptr.add(ci + j) = *mi.add(j);
            }
            // Subtract sum_{k < i} L[i, k] * L[j, k] for j = i..N using f64x2 (0 ULP identical sequential order per j!)
            for k in 0..i {
                let ck = k * p_col;
                let lik = *l_ptr.add(ck + i);
                let vlik = wasm32::f64x2_splat(lik);
                let mut jj = i;
                while jj + 2 <= N {
                    let cur = wasm32::v128_load(l_ptr.add(ci + jj) as *const wasm32::v128);
                    let lk = wasm32::v128_load(l_ptr.add(ck + jj) as *const wasm32::v128);
                    wasm32::v128_store(l_ptr.add(ci + jj) as *mut wasm32::v128, wasm32::f64x2_sub(cur, wasm32::f64x2_mul(vlik, lk)));
                    jj += 2;
                }
                if jj < N {
                    *l_ptr.add(ci + jj) -= lik * *l_ptr.add(ck + jj);
                }
            }
            let diag = *l_ptr.add(ci + i);
            if diag <= 1e-12 { return false; }
            let lii = f_sqrt(diag);
            let id = 1.0 / lii;
            *l_ptr.add(ci + i) = lii;
            *id_ptr.add(i) = id;
            let vid = wasm32::f64x2_splat(id);
            let mut jj = i + 1;
            while jj + 2 <= N {
                let v = wasm32::v128_load(l_ptr.add(ci + jj) as *const wasm32::v128);
                wasm32::v128_store(l_ptr.add(ci + jj) as *mut wasm32::v128, wasm32::f64x2_mul(v, vid));
                jj += 2;
            }
            if jj < N {
                *l_ptr.add(ci + jj) *= id;
            }
        }
        // Forward substitution: L y = b (L[i, c] = l_col[c * p_col + i])
        for i in 0..N {
            let bi = i * RHS;
            let id = *id_ptr.add(i);
            let mut k = 0;
            while k + 2 <= RHS {
                let mut acc = wasm32::v128_load(b_ptr.add(bi + k) as *const wasm32::v128);
                for c in 0..i {
                    let vc = wasm32::f64x2_splat(*l_ptr.add(c * p_col + i));
                    let yc = wasm32::v128_load(b_ptr.add(c * RHS + k) as *const wasm32::v128);
                    acc = wasm32::f64x2_sub(acc, wasm32::f64x2_mul(vc, yc));
                }
                wasm32::v128_store(b_ptr.add(bi + k) as *mut wasm32::v128, wasm32::f64x2_mul(acc, wasm32::f64x2_splat(id)));
                k += 2;
            }
            if k < RHS {
                let mut acc = *b_ptr.add(bi + k);
                for c in 0..i { acc -= *l_ptr.add(c * p_col + i) * *b_ptr.add(c * RHS + k); }
                *b_ptr.add(bi + k) = acc * id;
            }
        }
        // Back substitution: L^T sol = y (L[j, i] = l_col[i * p_col + j])
        let mut r = N as i32 - 1;
        while r >= 0 {
            let i = r as usize;
            let ci = i * p_col;
            let bi = i * RHS;
            let id = *id_ptr.add(i);
            let mut k = 0;
            while k + 2 <= RHS {
                let mut acc = wasm32::v128_load(b_ptr.add(bi + k) as *const wasm32::v128);
                for j in (i + 1)..N {
                    let vji = wasm32::f64x2_splat(*l_ptr.add(ci + j));
                    let sj = wasm32::v128_load(s_ptr.add(j * RHS + k) as *const wasm32::v128);
                    acc = wasm32::f64x2_sub(acc, wasm32::f64x2_mul(vji, sj));
                }
                wasm32::v128_store(s_ptr.add(bi + k) as *mut wasm32::v128, wasm32::f64x2_mul(acc, wasm32::f64x2_splat(id)));
                k += 2;
            }
            if k < RHS {
                let mut acc = *b_ptr.add(bi + k);
                for j in (i + 1)..N { acc -= *l_ptr.add(ci + j) * *s_ptr.add(j * RHS + k); }
                *s_ptr.add(bi + k) = acc * id;
            }
            r -= 1;
        }
    }
    true
}

#[inline(always)]
fn solve_spd<const N: usize, const RHS: usize>(m: &mut [f64], b: &mut [f64], sol: &mut [f64]) -> bool {
    solve_spd_strided::<N, N, RHS>(m, b, sol)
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

// Const-Generic SIMD128 Column-Major BLAS-2 Cholesky 1-RHS solver for v = M^{-1} e_0!
// Since M is SPD, (M^{-1} B)[0, k] = (M^{-1} e_0)^T B[:, k], cutting 6-RHS solves by ~6x!
#[inline(never)]
fn solve_spd_e0<const N: usize, const STRIDE: usize>(m: &[f64], v_out: &mut [f64; N]) -> bool {
    let mut inv_d = core::mem::MaybeUninit::<[f64; N]>::uninit();
    let p_col: usize = (N + 1) & !1;
    let mut l_col = core::mem::MaybeUninit::<[f64; 144]>::uninit();
    unsafe {
        let m_ptr = m.as_ptr();
        let l_ptr = l_col.as_mut_ptr() as *mut f64;
        let id_ptr = inv_d.as_mut_ptr() as *mut f64;
        for i in 0..N {
            let ci = i * p_col;
            let mi = m_ptr.add(i * STRIDE);
            let mut j = i;
            while j + 2 <= N {
                wasm32::v128_store(l_ptr.add(ci + j) as *mut wasm32::v128, wasm32::v128_load(mi.add(j) as *const wasm32::v128));
                j += 2;
            }
            if j < N {
                *l_ptr.add(ci + j) = *mi.add(j);
            }
            for k in 0..i {
                let ck = k * p_col;
                let lik = *l_ptr.add(ck + i);
                let vlik = wasm32::f64x2_splat(lik);
                let mut jj = i;
                while jj + 2 <= N {
                    let cur = wasm32::v128_load(l_ptr.add(ci + jj) as *const wasm32::v128);
                    let lk = wasm32::v128_load(l_ptr.add(ck + jj) as *const wasm32::v128);
                    wasm32::v128_store(l_ptr.add(ci + jj) as *mut wasm32::v128, wasm32::f64x2_sub(cur, wasm32::f64x2_mul(vlik, lk)));
                    jj += 2;
                }
                if jj < N {
                    *l_ptr.add(ci + jj) -= lik * *l_ptr.add(ck + jj);
                }
            }
            let diag = *l_ptr.add(ci + i);
            if diag <= 1e-12 { return false; }
            let lii = f_sqrt(diag);
            let id = 1.0 / lii;
            *l_ptr.add(ci + i) = lii;
            *id_ptr.add(i) = id;
            let vid = wasm32::f64x2_splat(id);
            let mut jj = i + 1;
            while jj + 2 <= N {
                let v = wasm32::v128_load(l_ptr.add(ci + jj) as *const wasm32::v128);
                wasm32::v128_store(l_ptr.add(ci + jj) as *mut wasm32::v128, wasm32::f64x2_mul(v, vid));
                jj += 2;
            }
            if jj < N {
                *l_ptr.add(ci + jj) *= id;
            }
        }
        // Forward substitution: L z = e_0
        let mut z = core::mem::MaybeUninit::<[f64; N]>::uninit();
        let z_ptr = z.as_mut_ptr() as *mut f64;
        *z_ptr = *id_ptr;
        for i in 1..N {
            let mut acc = 0.0f64;
            for c in 0..i {
                acc -= *l_ptr.add(c * p_col + i) * *z_ptr.add(c);
            }
            *z_ptr.add(i) = acc * *id_ptr.add(i);
        }
        // Back substitution: L^T v = z
        let mut r = N as i32 - 1;
        while r >= 0 {
            let i = r as usize;
            let ci = i * p_col;
            let mut acc = *z_ptr.add(i);
            for j in (i + 1)..N {
                acc -= *l_ptr.add(ci + j) * *v_out.get_unchecked(j);
            }
            *v_out.get_unchecked_mut(i) = acc * *id_ptr.add(i);
            r -= 1;
        }
    }
    true
}

#[inline(always)]
unsafe fn add_outer_sym_f64x2<const N: usize, const P: usize>(m_ptr: *mut f64, phi: *const f64, w: f64) {
    for r in 0..N {
        let wr = w * *phi.add(r);
        let vwr = wasm32::f64x2_splat(wr);
        let row = m_ptr.add(r * P);
        let mut c = r & !1;
        while c < P {
            let cur = wasm32::v128_load(row.add(c) as *const wasm32::v128);
            let vp = wasm32::v128_load(phi.add(c) as *const wasm32::v128);
            wasm32::v128_store(row.add(c) as *mut wasm32::v128, wasm32::f64x2_add(cur, wasm32::f64x2_mul(vwr, vp)));
            c += 2;
        }
    }
}

#[inline(always)]
unsafe fn add_rhs1_f64x2<const P: usize>(b_ptr: *mut f64, phi: *const f64, w: f64, h: f64) {
    let vw = wasm32::f64x2_splat(w);
    let vh = wasm32::f64x2_splat(h);
    let mut r = 0;
    while r < P {
        let cur = wasm32::v128_load(b_ptr.add(r) as *const wasm32::v128);
        let vp = wasm32::v128_load(phi.add(r) as *const wasm32::v128);
        let wr = wasm32::f64x2_mul(vw, vp);
        wasm32::v128_store(b_ptr.add(r) as *mut wasm32::v128, wasm32::f64x2_add(cur, wasm32::f64x2_mul(wr, vh)));
        r += 2;
    }
}

#[inline(never)]
fn predict_height_tangent_hermite(
    ax: usize, b_ax: usize,
    b_val: i32, c_val: i32, pred_ax0: i32,
    par_nu: i32, par_nv: i32, par_n: [f64; 3],
    len: usize, bi: &[usize; 20], bd: &[f64; 20], out: &[i32], nor_c: &[f64], step: f64,
    fast_mode: bool, slope_limit: usize,
) -> i32 {
    if len < 5 { return pred_ax0; }
    let out_ptr = out.as_ptr();
    let nor_ptr = nor_c.as_ptr();
    let mut any_curved = false;
    for m in 0..len {
        let o = unsafe { *bi.get_unchecked(m) } * 8;
        if unsafe { *out_ptr.add(o + 3) != par_nu || *out_ptr.add(o + 4) != par_nv } { any_curved = true; break; }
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
        let no = unsafe { *bi.get_unchecked(m) } * 3;
        let (njx, njy, njz) = unsafe { (*nor_ptr.add(no), *nor_ptr.add(no + 1), *nor_ptr.add(no + 2)) };
        if njx * par_n[0] + njy * par_n[1] + njz * par_n[2] < 0.5 { continue; }
        let w = 1.0 / (unsafe { *bd.get_unchecked(m) } * inv_scale2 + 0.15);
        rx += w * njx; ry += w * njy; rz += w * njz;
    }
    let mut rl = f_sqrt(rx * rx + ry * ry + rz * rz);
    if rl == 0.0 { rl = 1.0; }
    rx /= rl; ry /= rl; rz /= rl;
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);

    if fast_mode {
        let mut m6 = [0.0f64; 36];
        let mut b6 = [0.0f64; 6];
        let mut cnt = 0usize;
        for m in 0..len {
            let j = unsafe { *bi.get_unchecked(m) }; let o = j * 8; let no = j * 3;
            let (njx, njy, njz) = unsafe { (*nor_ptr.add(no), *nor_ptr.add(no + 1), *nor_ptr.add(no + 2)) };
            let nw = njx * rx + njy * ry + njz * rz;
            if nw < 0.35 { continue; }
            let dx = (unsafe { *out_ptr.add(o) } as f64 - p0x) / scale;
            let dy = (unsafe { *out_ptr.add(o + 1) } as f64 - p0y) / scale;
            let dz = (unsafe { *out_ptr.add(o + 2) } as f64 - p0z) / scale;
            let u = dx * t1x + dy * t1y + dz * t1z;
            let v = dx * t2x + dy * t2y + dz * t2z;
            let h = dx * rx + dy * ry + dz * rz;
            let r2 = u * u + v * v + h * h;
            if r2 > 9.0 { continue; }
            let w = 1.0 / (r2 * r2 + 0.03);
            let phi = [1.0, u, v, u * u, u * v, v * v];
            unsafe {
                add_outer_sym_f64x2::<6, 6>(m6.as_mut_ptr(), phi.as_ptr(), w);
                add_rhs1_f64x2::<6>(b6.as_mut_ptr(), phi.as_ptr(), w, h);
            }
            if j < slope_limit {
                let gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
                let gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
                let ws = w * 0.55;
                let u1 = 2.0 * u; let v2 = 2.0 * v;
                let w1 = ws * u1; let wv = ws * v;
                m6[7] += ws; m6[9] += ws * u1; m6[10] += ws * v; b6[1] += ws * gu;
                m6[21] += w1 * u1; m6[22] += w1 * v; b6[3] += w1 * gu;
                m6[28] += wv * v; b6[4] += wv * gu;
                let wu = ws * u; let w2 = ws * v2;
                m6[14] += ws; m6[16] += ws * u; m6[17] += ws * v2; b6[2] += ws * gv;
                m6[28] += wu * u; m6[29] += wu * v2; b6[4] += wu * gv;
                m6[35] += w2 * v2; b6[5] += w2 * gv;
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
        let j = unsafe { *bi.get_unchecked(m) };
        let o = j * 8; let no = j * 3;
        let (njx, njy, njz) = unsafe { (*nor_ptr.add(no), *nor_ptr.add(no + 1), *nor_ptr.add(no + 2)) };
        let nw = njx * rx + njy * ry + njz * rz;
        if nw < 0.35 { continue; }
        let dx = (unsafe { *out_ptr.add(o) } as f64 - p0x) / scale;
        let dy = (unsafe { *out_ptr.add(o + 1) } as f64 - p0y) / scale;
        let dz = (unsafe { *out_ptr.add(o + 2) } as f64 - p0z) / scale;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let h = dx * rx + dy * ry + dz * rz;
        let r2 = u * u + v * v + h * h;
        if r2 > 9.0 { continue; }
        let w = 1.0 / (r2 * r2 + 0.03);
        let u2 = u * u; let uv = u * v; let v2 = v * v;
        let phi = [1.0, u, v, u2, uv, v2, u2 * u, u2 * v, u * v2, v2 * v];
        unsafe {
            add_outer_sym_f64x2::<10, 10>(m_mat.as_mut_ptr(), phi.as_ptr(), w);
            add_rhs1_f64x2::<10>(b_vec.as_mut_ptr(), phi.as_ptr(), w, h);
        }
        if j < slope_limit {
            let gu = -(njx * t1x + njy * t1y + njz * t1z) / nw;
            let gv = -(njx * t2x + njy * t2y + njz * t2z) / nw;
            let ws = w * 0.55;
            let mp = m_mat.as_mut_ptr();
            let bp = b_vec.as_mut_ptr();
            unsafe {
                let a1 = 2.0 * u; let a3 = 3.0 * u2; let a4 = 2.0 * uv;
                *mp.add(11) += ws; *mp.add(13) += ws * a1; *mp.add(14) += ws * v; *mp.add(16) += ws * a3; *mp.add(17) += ws * a4; *mp.add(18) += ws * v2; *bp.add(1) += ws * gu;
                let w1 = ws * a1;
                *mp.add(33) += w1 * a1; *mp.add(34) += w1 * v; *mp.add(36) += w1 * a3; *mp.add(37) += w1 * a4; *mp.add(38) += w1 * v2; *bp.add(3) += w1 * gu;
                let w2 = ws * v;
                *mp.add(44) += w2 * v; *mp.add(46) += w2 * a3; *mp.add(47) += w2 * a4; *mp.add(48) += w2 * v2; *bp.add(4) += w2 * gu;
                let w3 = ws * a3;
                *mp.add(66) += w3 * a3; *mp.add(67) += w3 * a4; *mp.add(68) += w3 * v2; *bp.add(6) += w3 * gu;
                let w4 = ws * a4;
                *mp.add(77) += w4 * a4; *mp.add(78) += w4 * v2; *bp.add(7) += w4 * gu;
                let w5 = ws * v2;
                *mp.add(88) += w5 * v2; *bp.add(8) += w5 * gu;

                let c2 = 2.0 * v; let c5 = 3.0 * v2;
                *mp.add(22) += ws; *mp.add(24) += ws * u; *mp.add(25) += ws * c2; *mp.add(27) += ws * u2; *mp.add(28) += ws * a4; *mp.add(29) += ws * c5; *bp.add(2) += ws * gv;
                let q1 = ws * u;
                *mp.add(44) += q1 * u; *mp.add(45) += q1 * c2; *mp.add(47) += q1 * u2; *mp.add(48) += q1 * a4; *mp.add(49) += q1 * c5; *bp.add(4) += q1 * gv;
                let q2 = ws * c2;
                *mp.add(55) += q2 * c2; *mp.add(57) += q2 * u2; *mp.add(58) += q2 * a4; *mp.add(59) += q2 * c5; *bp.add(5) += q2 * gv;
                let q3 = ws * u2;
                *mp.add(77) += q3 * u2; *mp.add(78) += q3 * a4; *mp.add(79) += q3 * c5; *bp.add(7) += q3 * gv;
                let q4 = ws * a4;
                *mp.add(88) += q4 * a4; *mp.add(89) += q4 * c5; *bp.add(8) += q4 * gv;
                let q5 = ws * c5;
                *mp.add(99) += q5 * c5; *bp.add(9) += q5 * gv;
            }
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

// Register-resident monomial MLS assembler + 1-RHS v = M^{-1} e_0 solver for 3-RHS attributes!
#[inline(never)]
fn solve_mls_rhs3<const DIM: usize, const P: usize>(
    cnt: usize,
    pu: &[f64; 18], pv: &[f64; 18], ph: &[f64; 18], pw: &[f64; 18],
    d0a: &[f64; 18], d1a: &[f64; 18], d2a: &[f64; 18],
    base0: f64, base1: f64, base2: f64,
) -> Option<[f64; 3]> {
    let (mut s00, mut s10, mut s01) = (0.0, 0.0, 0.0);
    let (mut s20, mut s11, mut s02) = (0.0, 0.0, 0.0);
    let (mut s30, mut s21, mut s12, mut s03) = (0.0, 0.0, 0.0, 0.0);
    let (mut s40, mut s31, mut s22, mut s13, mut s04) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s50, mut s41, mut s32, mut s23, mut s14, mut s05) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s60, mut s51, mut s42, mut s33, mut s24, mut s15, mut s06) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sh00, mut sh10, mut sh01, mut sh20, mut sh11, mut sh02) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sh30, mut sh21, mut sh12, mut sh03, mut shh) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut b3 = [0.0f64; 36];
    let mut phi = [0.0f64; 12];
    unsafe {
        let bp = b3.as_mut_ptr();
        let pp = phi.as_mut_ptr();
        for i in 0..cnt {
            let u = *pu.get_unchecked(i); let v = *pv.get_unchecked(i); let w = *pw.get_unchecked(i);
            let u2 = u * u; let uv = u * v; let v2 = v * v;
            let wu = w * u; let wv = w * v;
            let wu2 = wu * u; let wuv = wu * v; let wv2 = wv * v;
            let wu3 = wu2 * u; let wu2v = wu2 * v; let wuv2 = wuv * v; let wv3 = wv2 * v;
            s00 += w; s10 += wu; s01 += wv;
            s20 += wu2; s11 += wuv; s02 += wv2;
            s30 += wu3; s21 += wu2v; s12 += wuv2; s03 += wv3;
            s40 += wu3 * u; s31 += wu3 * v; s22 += wu2v * v; s13 += wuv2 * v; s04 += wv3 * v;
            *pp = w; *pp.add(1) = wu; *pp.add(2) = wv; *pp.add(3) = wu2; *pp.add(4) = wuv; *pp.add(5) = wv2;
            if DIM >= 10 {
                let u3 = u2 * u; let u2v = u2 * v; let uv2 = uv * v; let v3 = v2 * v;
                s50 += wu3 * u2; s41 += wu3 * uv; s32 += wu3 * v2; s23 += wu2v * v2; s14 += wuv2 * v2; s05 += wv3 * v2;
                s60 += wu3 * u3; s51 += wu3 * u2v; s42 += wu3 * uv2; s33 += wu3 * v3; s24 += wu2v * v3; s15 += wuv2 * v3; s06 += wv3 * v3;
                *pp.add(6) = wu3; *pp.add(7) = wu2v; *pp.add(8) = wuv2; *pp.add(9) = wv3;
                if DIM == 11 {
                    let h = *ph.get_unchecked(i);
                    let wh = w * h;
                    sh00 += wh; sh10 += wh * u; sh01 += wh * v;
                    sh20 += wh * u2; sh11 += wh * uv; sh02 += wh * v2;
                    sh30 += wh * u3; sh21 += wh * u2v; sh12 += wh * uv2; sh03 += wh * v3;
                    shh += wh * h;
                    *pp.add(10) = wh;
                }
            }
            let d0 = *d0a.get_unchecked(i) - base0;
            let d1 = *d1a.get_unchecked(i) - base1;
            let d2 = *d2a.get_unchecked(i) - base2;
            let vd01 = wasm32::f64x2(d0, d1);
            for r in 0..DIM {
                let wr = *pp.add(r);
                let br = bp.add(r * 3);
                let b01 = wasm32::v128_load(br as *const wasm32::v128);
                wasm32::v128_store(br as *mut wasm32::v128, wasm32::f64x2_add(b01, wasm32::f64x2_mul(wasm32::f64x2_splat(wr), vd01)));
                *br.add(2) += wr * d2;
            }
        }
        let mut m_pad = [0.0f64; 144];
        let mp = m_pad.as_mut_ptr();
        let tr = s20 + s02 + 1.0;
        let r1 = 1e-6 * tr; let r2 = 1e-5 * tr; let r3 = 5e-5 * tr;
        *mp = s00; *mp.add(1) = s10; *mp.add(2) = s01; *mp.add(3) = s20; *mp.add(4) = s11; *mp.add(5) = s02;
        *mp.add(P + 1) = s20 + r1; *mp.add(P + 2) = s11; *mp.add(P + 3) = s30; *mp.add(P + 4) = s21; *mp.add(P + 5) = s12;
        *mp.add(2 * P + 2) = s02 + r1; *mp.add(2 * P + 3) = s21; *mp.add(2 * P + 4) = s12; *mp.add(2 * P + 5) = s03;
        *mp.add(3 * P + 3) = s40 + r2; *mp.add(3 * P + 4) = s31; *mp.add(3 * P + 5) = s22;
        *mp.add(4 * P + 4) = s22 + r2; *mp.add(4 * P + 5) = s13;
        *mp.add(5 * P + 5) = s04 + r2;
        if DIM >= 10 {
            *mp.add(6) = s30; *mp.add(7) = s21; *mp.add(8) = s12; *mp.add(9) = s03;
            *mp.add(P + 6) = s40; *mp.add(P + 7) = s31; *mp.add(P + 8) = s22; *mp.add(P + 9) = s13;
            *mp.add(2 * P + 6) = s31; *mp.add(2 * P + 7) = s22; *mp.add(2 * P + 8) = s13; *mp.add(2 * P + 9) = s04;
            *mp.add(3 * P + 6) = s50; *mp.add(3 * P + 7) = s41; *mp.add(3 * P + 8) = s32; *mp.add(3 * P + 9) = s23;
            *mp.add(4 * P + 6) = s41; *mp.add(4 * P + 7) = s32; *mp.add(4 * P + 8) = s23; *mp.add(4 * P + 9) = s14;
            *mp.add(5 * P + 6) = s32; *mp.add(5 * P + 7) = s23; *mp.add(5 * P + 8) = s14; *mp.add(5 * P + 9) = s05;
            *mp.add(6 * P + 6) = s60 + r3; *mp.add(6 * P + 7) = s51; *mp.add(6 * P + 8) = s42; *mp.add(6 * P + 9) = s33;
            *mp.add(7 * P + 7) = s42 + r3; *mp.add(7 * P + 8) = s33; *mp.add(7 * P + 9) = s24;
            *mp.add(8 * P + 8) = s24 + r3; *mp.add(8 * P + 9) = s15;
            *mp.add(9 * P + 9) = s06 + r3;
            if DIM == 11 {
                *mp.add(10) = sh00; *mp.add(P + 10) = sh10; *mp.add(2 * P + 10) = sh01;
                *mp.add(3 * P + 10) = sh20; *mp.add(4 * P + 10) = sh11; *mp.add(5 * P + 10) = sh02;
                *mp.add(6 * P + 10) = sh30; *mp.add(7 * P + 10) = sh21; *mp.add(8 * P + 10) = sh12;
                *mp.add(9 * P + 10) = sh03; *mp.add(10 * P + 10) = shh + r3;
            }
        }
        let mut v = [0.0f64; DIM];
        if !solve_spd_e0::<DIM, P>(&m_pad, &mut v) { return None; }
        let mut a01 = wasm32::f64x2_splat(0.0);
        let mut a2 = 0.0f64;
        for r in 0..DIM {
            let vr = *v.get_unchecked(r);
            let br = bp.add(r * 3);
            a01 = wasm32::f64x2_add(a01, wasm32::f64x2_mul(wasm32::f64x2_splat(vr), wasm32::v128_load(br as *const wasm32::v128)));
            a2 += vr * *br.add(2);
        }
        Some([wasm32::f64x2_extract_lane::<0>(a01), wasm32::f64x2_extract_lane::<1>(a01), a2])
    }
}

// Register-resident monomial MLS assembler + 1-RHS v = M^{-1} e_0 solver for 6-RHS attributes!
#[inline(never)]
fn solve_mls_rhs6<const DIM: usize, const P: usize>(
    cnt: usize,
    pu: &[f64; 18], pv: &[f64; 18], ph: &[f64; 18], pw: &[f64; 18],
    pnx_a: &[f64; 18], pny_a: &[f64; 18], pnz_a: &[f64; 18],
    pr_a: &[f64; 18], pg_a: &[f64; 18], pb_a: &[f64; 18],
    rx: f64, ry: f64, rz: f64, brf: f64, bgf: f64, bbf: f64,
) -> Option<[f64; 6]> {
    let (mut s00, mut s10, mut s01) = (0.0, 0.0, 0.0);
    let (mut s20, mut s11, mut s02) = (0.0, 0.0, 0.0);
    let (mut s30, mut s21, mut s12, mut s03) = (0.0, 0.0, 0.0, 0.0);
    let (mut s40, mut s31, mut s22, mut s13, mut s04) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s50, mut s41, mut s32, mut s23, mut s14, mut s05) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut s60, mut s51, mut s42, mut s33, mut s24, mut s15, mut s06) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sh00, mut sh10, mut sh01, mut sh20, mut sh11, mut sh02) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut sh30, mut sh21, mut sh12, mut sh03, mut shh) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut b6 = [0.0f64; 66];
    let mut phi = [0.0f64; 12];
    unsafe {
        let bp = b6.as_mut_ptr();
        let pp = phi.as_mut_ptr();
        for i in 0..cnt {
            let u = *pu.get_unchecked(i); let v = *pv.get_unchecked(i); let w = *pw.get_unchecked(i);
            let u2 = u * u; let uv = u * v; let v2 = v * v;
            let wu = w * u; let wv = w * v;
            let wu2 = wu * u; let wuv = wu * v; let wv2 = wv * v;
            let wu3 = wu2 * u; let wu2v = wu2 * v; let wuv2 = wuv * v; let wv3 = wv2 * v;
            s00 += w; s10 += wu; s01 += wv;
            s20 += wu2; s11 += wuv; s02 += wv2;
            s30 += wu3; s21 += wu2v; s12 += wuv2; s03 += wv3;
            s40 += wu3 * u; s31 += wu3 * v; s22 += wu2v * v; s13 += wuv2 * v; s04 += wv3 * v;
            *pp = w; *pp.add(1) = wu; *pp.add(2) = wv; *pp.add(3) = wu2; *pp.add(4) = wuv; *pp.add(5) = wv2;
            if DIM >= 10 {
                let u3 = u2 * u; let u2v = u2 * v; let uv2 = uv * v; let v3 = v2 * v;
                s50 += wu3 * u2; s41 += wu3 * uv; s32 += wu3 * v2; s23 += wu2v * v2; s14 += wuv2 * v2; s05 += wv3 * v2;
                s60 += wu3 * u3; s51 += wu3 * u2v; s42 += wu3 * uv2; s33 += wu3 * v3; s24 += wu2v * v3; s15 += wuv2 * v3; s06 += wv3 * v3;
                *pp.add(6) = wu3; *pp.add(7) = wu2v; *pp.add(8) = wuv2; *pp.add(9) = wv3;
                if DIM == 11 {
                    let h = *ph.get_unchecked(i);
                    let wh = w * h;
                    sh00 += wh; sh10 += wh * u; sh01 += wh * v;
                    sh20 += wh * u2; sh11 += wh * uv; sh02 += wh * v2;
                    sh30 += wh * u3; sh21 += wh * u2v; sh12 += wh * uv2; sh03 += wh * v3;
                    shh += wh * h;
                    *pp.add(10) = wh;
                }
            }
            let v01 = wasm32::f64x2(*pnx_a.get_unchecked(i) - rx, *pny_a.get_unchecked(i) - ry);
            let v23 = wasm32::f64x2(*pnz_a.get_unchecked(i) - rz, *pr_a.get_unchecked(i) - brf);
            let v45 = wasm32::f64x2(*pg_a.get_unchecked(i) - bgf, *pb_a.get_unchecked(i) - bbf);
            for r in 0..DIM {
                let vwr = wasm32::f64x2_splat(*pp.add(r));
                let br = bp.add(r * 6);
                wasm32::v128_store(br as *mut wasm32::v128, wasm32::f64x2_add(wasm32::v128_load(br as *const wasm32::v128), wasm32::f64x2_mul(vwr, v01)));
                wasm32::v128_store(br.add(2) as *mut wasm32::v128, wasm32::f64x2_add(wasm32::v128_load(br.add(2) as *const wasm32::v128), wasm32::f64x2_mul(vwr, v23)));
                wasm32::v128_store(br.add(4) as *mut wasm32::v128, wasm32::f64x2_add(wasm32::v128_load(br.add(4) as *const wasm32::v128), wasm32::f64x2_mul(vwr, v45)));
            }
        }
        let mut m_pad = [0.0f64; 144];
        let mp = m_pad.as_mut_ptr();
        let tr = s20 + s02 + 1.0;
        let r1 = 1e-6 * tr; let r2 = 1e-5 * tr; let r3 = 5e-5 * tr;
        *mp = s00; *mp.add(1) = s10; *mp.add(2) = s01; *mp.add(3) = s20; *mp.add(4) = s11; *mp.add(5) = s02;
        *mp.add(P + 1) = s20 + r1; *mp.add(P + 2) = s11; *mp.add(P + 3) = s30; *mp.add(P + 4) = s21; *mp.add(P + 5) = s12;
        *mp.add(2 * P + 2) = s02 + r1; *mp.add(2 * P + 3) = s21; *mp.add(2 * P + 4) = s12; *mp.add(2 * P + 5) = s03;
        *mp.add(3 * P + 3) = s40 + r2; *mp.add(3 * P + 4) = s31; *mp.add(3 * P + 5) = s22;
        *mp.add(4 * P + 4) = s22 + r2; *mp.add(4 * P + 5) = s13;
        *mp.add(5 * P + 5) = s04 + r2;
        if DIM >= 10 {
            *mp.add(6) = s30; *mp.add(7) = s21; *mp.add(8) = s12; *mp.add(9) = s03;
            *mp.add(P + 6) = s40; *mp.add(P + 7) = s31; *mp.add(P + 8) = s22; *mp.add(P + 9) = s13;
            *mp.add(2 * P + 6) = s31; *mp.add(2 * P + 7) = s22; *mp.add(2 * P + 8) = s13; *mp.add(2 * P + 9) = s04;
            *mp.add(3 * P + 6) = s50; *mp.add(3 * P + 7) = s41; *mp.add(3 * P + 8) = s32; *mp.add(3 * P + 9) = s23;
            *mp.add(4 * P + 6) = s41; *mp.add(4 * P + 7) = s32; *mp.add(4 * P + 8) = s23; *mp.add(4 * P + 9) = s14;
            *mp.add(5 * P + 6) = s32; *mp.add(5 * P + 7) = s23; *mp.add(5 * P + 8) = s14; *mp.add(5 * P + 9) = s05;
            *mp.add(6 * P + 6) = s60 + r3; *mp.add(6 * P + 7) = s51; *mp.add(6 * P + 8) = s42; *mp.add(6 * P + 9) = s33;
            *mp.add(7 * P + 7) = s42 + r3; *mp.add(7 * P + 8) = s33; *mp.add(7 * P + 9) = s24;
            *mp.add(8 * P + 8) = s24 + r3; *mp.add(8 * P + 9) = s15;
            *mp.add(9 * P + 9) = s06 + r3;
            if DIM == 11 {
                *mp.add(10) = sh00; *mp.add(P + 10) = sh10; *mp.add(2 * P + 10) = sh01;
                *mp.add(3 * P + 10) = sh20; *mp.add(4 * P + 10) = sh11; *mp.add(5 * P + 10) = sh02;
                *mp.add(6 * P + 10) = sh30; *mp.add(7 * P + 10) = sh21; *mp.add(8 * P + 10) = sh12;
                *mp.add(9 * P + 10) = sh03; *mp.add(10 * P + 10) = shh + r3;
            }
        }
        let mut v = [0.0f64; DIM];
        if !solve_spd_e0::<DIM, P>(&m_pad, &mut v) { return None; }
        let mut a01 = wasm32::f64x2_splat(0.0);
        let mut a23 = wasm32::f64x2_splat(0.0);
        let mut a45 = wasm32::f64x2_splat(0.0);
        for r in 0..DIM {
            let vvr = wasm32::f64x2_splat(*v.get_unchecked(r));
            let br = bp.add(r * 6);
            a01 = wasm32::f64x2_add(a01, wasm32::f64x2_mul(vvr, wasm32::v128_load(br as *const wasm32::v128)));
            a23 = wasm32::f64x2_add(a23, wasm32::f64x2_mul(vvr, wasm32::v128_load(br.add(2) as *const wasm32::v128)));
            a45 = wasm32::f64x2_add(a45, wasm32::f64x2_mul(vvr, wasm32::v128_load(br.add(4) as *const wasm32::v128)));
        }
        Some([
            wasm32::f64x2_extract_lane::<0>(a01), wasm32::f64x2_extract_lane::<1>(a01),
            wasm32::f64x2_extract_lane::<0>(a23), wasm32::f64x2_extract_lane::<1>(a23),
            wasm32::f64x2_extract_lane::<0>(a45), wasm32::f64x2_extract_lane::<1>(a45),
        ])
    }
}

#[inline(never)]
fn predict_attrs_subdiv(
    x: i32, y: i32, z: i32,
    len: usize, bi: &[usize; 20], bd: &[f64; 20],
    out: &[i32], nor_c: &[f64], fallback_idx: usize, anchor_parent: bool,
    fast_mode: bool,
) -> [i32; 5] {
    let out_ptr = out.as_ptr();
    let nor_ptr = nor_c.as_ptr();
    if len == 0 {
        let o = fallback_idx * 8;
        return unsafe { [*out_ptr.add(o + 3), *out_ptr.add(o + 4), *out_ptr.add(o + 5), *out_ptr.add(o + 6), *out_ptr.add(o + 7)] };
    }
    let no_par = fallback_idx * 3;
    let (pn0x, pn0y, pn0z) = unsafe { (*nor_ptr.add(no_par), *nor_ptr.add(no_par + 1), *nor_ptr.add(no_par + 2)) };
    let mut j0 = fallback_idx;
    let mut d0 = f_sqrt(bd[0]);
    if anchor_parent {
        for m in 0..len {
            let j = unsafe { *bi.get_unchecked(m) };
            let no = j * 3;
            if unsafe { *nor_ptr.add(no) * pn0x + *nor_ptr.add(no + 1) * pn0y + *nor_ptr.add(no + 2) * pn0z } >= 0.55 {
                j0 = j; d0 = f_sqrt(unsafe { *bd.get_unchecked(m) }); break;
            }
        }
    } else {
        j0 = bi[0];
    }
    let o0 = j0 * 8; let n0o = j0 * 3;
    let (base_nu, base_nv, base_r, base_g, base_b) = unsafe {
        (*out_ptr.add(o0 + 3), *out_ptr.add(o0 + 4), *out_ptr.add(o0 + 5), *out_ptr.add(o0 + 6), *out_ptr.add(o0 + 7))
    };
    // Ultra-fast flat-region early exit: avoids 54 divisions + tangent_frame when all neighbors share normal & color!
    {
        let chk = if len < 18 { len } else { 18 };
        let mut all_same = true;
        for m in 0..chk {
            let oj = unsafe { *bi.get_unchecked(m) } * 8;
            if unsafe {
                *out_ptr.add(oj + 3) != base_nu
                    || *out_ptr.add(oj + 4) != base_nv
                    || *out_ptr.add(oj + 5) != base_r
                    || *out_ptr.add(oj + 6) != base_g
                    || *out_ptr.add(oj + 7) != base_b
            } {
                all_same = false;
                break;
            }
        }
        if all_same {
            return [base_nu, base_nv, base_r, base_g, base_b];
        }
    }
    let (n0x, n0y, n0z) = unsafe { (*nor_ptr.add(n0o), *nor_ptr.add(n0o + 1), *nor_ptr.add(n0o + 2)) };
    let d_scale = if d0 < 1.0 { 1.0 } else { d0 };
    let inv_d2 = 1.0 / (d_scale * d_scale);
    let (mut rx, mut ry, mut rz) = (n0x, n0y, n0z);
    let lim6 = if len < 6 { len } else { 6 };
    for m in 0..lim6 {
        let j = unsafe { *bi.get_unchecked(m) };
        if j == j0 { continue; }
        let no = j * 3;
        let (njx, njy, njz) = unsafe { (*nor_ptr.add(no), *nor_ptr.add(no + 1), *nor_ptr.add(no + 2)) };
        if njx * n0x + njy * n0y + njz * n0z < 0.55 { continue; }
        let w = 1.0 / (unsafe { *bd.get_unchecked(m) } * inv_d2 + 0.25);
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
        let j = unsafe { *bi.get_unchecked(m) }; let oj = j * 8; let no = j * 3;
        let (njx, njy, njz) = unsafe { (*nor_ptr.add(no), *nor_ptr.add(no + 1), *nor_ptr.add(no + 2)) };
        if njx * rx + njy * ry + njz * rz < 0.45 { continue; }
        unsafe {
            let dx = (*out_ptr.add(oj) as f64 - xf) / d_scale;
            let dy = (*out_ptr.add(oj + 1) as f64 - yf) / d_scale;
            let dz = (*out_ptr.add(oj + 2) as f64 - zf) / d_scale;
            let dist2 = dx * dx + dy * dy + dz * dz;
            *pu.get_unchecked_mut(cnt) = dx * t1x + dy * t1y + dz * t1z;
            *pv.get_unchecked_mut(cnt) = dx * t2x + dy * t2y + dz * t2z;
            *ph.get_unchecked_mut(cnt) = dx * rx + dy * ry + dz * rz;
            *pw.get_unchecked_mut(cnt) = 1.0 / (dist2 * dist2 + 0.03);
            *pnx_a.get_unchecked_mut(cnt) = njx; *pny_a.get_unchecked_mut(cnt) = njy; *pnz_a.get_unchecked_mut(cnt) = njz;
            let cr = *out_ptr.add(oj + 5); let cg = *out_ptr.add(oj + 6); let cb = *out_ptr.add(oj + 7);
            *pr_a.get_unchecked_mut(cnt) = cr as f64; *pg_a.get_unchecked_mut(cnt) = cg as f64; *pb_a.get_unchecked_mut(cnt) = cb as f64;
            if *out_ptr.add(oj + 3) != base_nu || *out_ptr.add(oj + 4) != base_nv { flat_nor = false; }
            if cr != base_r || cg != base_g || cb != base_b { flat_col = false; }
        }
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
        if flat_col {
            let res = match dim {
                11 => solve_mls_rhs3::<11, 12>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, rx, ry, rz),
                10 => solve_mls_rhs3::<10, 10>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, rx, ry, rz),
                _  => solve_mls_rhs3::<6, 6>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, rx, ry, rz),
            };
            if let Some(s) = res {
                pnx += clamp_f(s[0], 0.7); pny += clamp_f(s[1], 0.7); pnz += clamp_f(s[2], 0.7);
            }
        } else if flat_nor {
            let res = match dim {
                11 => solve_mls_rhs3::<11, 12>(cnt, &pu, &pv, &ph, &pw, &pr_a, &pg_a, &pb_a, brf, bgf, bbf),
                10 => solve_mls_rhs3::<10, 10>(cnt, &pu, &pv, &ph, &pw, &pr_a, &pg_a, &pb_a, brf, bgf, bbf),
                _  => solve_mls_rhs3::<6, 6>(cnt, &pu, &pv, &ph, &pw, &pr_a, &pg_a, &pb_a, brf, bgf, bbf),
            };
            if let Some(s) = res {
                pr = clamp_u8(js_round(brf + clamp_f(s[0], 80.0)));
                pg = clamp_u8(js_round(bgf + clamp_f(s[1], 80.0)));
                pb = clamp_u8(js_round(bbf + clamp_f(s[2], 80.0)));
            }
        } else {
            let res = match dim {
                11 => solve_mls_rhs6::<11, 12>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, &pr_a, &pg_a, &pb_a, rx, ry, rz, brf, bgf, bbf),
                10 => solve_mls_rhs6::<10, 10>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, &pr_a, &pg_a, &pb_a, rx, ry, rz, brf, bgf, bbf),
                _  => solve_mls_rhs6::<6, 6>(cnt, &pu, &pv, &ph, &pw, &pnx_a, &pny_a, &pnz_a, &pr_a, &pg_a, &pb_a, rx, ry, rz, brf, bgf, bbf),
            };
            if let Some(s) = res {
                pnx += clamp_f(s[0], 0.7); pny += clamp_f(s[1], 0.7); pnz += clamp_f(s[2], 0.7);
                pr = clamp_u8(js_round(brf + clamp_f(s[3], 80.0)));
                pg = clamp_u8(js_round(bgf + clamp_f(s[4], 80.0)));
                pb = clamp_u8(js_round(bbf + clamp_f(s[5], 80.0)));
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

// V2 Fast Position-Only 6-term Quadratic Height + Free Local Normal Predictor (eliminates inter-level geo pass!)
// Returns (pred_ax, gnx, gny, gnz) from ONE 6x6 solve over decoded 3D positions (zero slope loops, zero stale-normal poisoning!)
#[inline]
fn predict_height_quad6_and_nor(
    ax: usize, b_ax: usize,
    b_val: i32, c_val: i32, pred_ax0: i32,
    par_nu: i32, par_nv: i32, par_n: [f64; 3],
    len: usize, bi: &[usize; 20], out: &[i32], nor_c: &[f64], step: f64,
) -> (i32, f64, f64, f64) {
    let (rx, ry, rz) = (par_n[0], par_n[1], par_n[2]);
    if len < 5 { return (pred_ax0, rx, ry, rz); }
    let mut any_curved = false;
    for m in 0..len {
        let o = bi[m] * 8;
        if out[o + 3] != par_nu || out[o + 4] != par_nv { any_curved = true; break; }
    }
    if !any_curved { return (pred_ax0, rx, ry, rz); }

    let p0x = if ax == 0 { pred_ax0 } else if b_ax == 0 { b_val } else { c_val } as f64;
    let p0y = if ax == 1 { pred_ax0 } else if b_ax == 1 { b_val } else { c_val } as f64;
    let p0z = if ax == 2 { pred_ax0 } else if b_ax == 2 { b_val } else { c_val } as f64;
    let scale = if step < 1.0 { 1.0 } else { step };
    let inv_s = 1.0 / scale;
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);

    let (mut s00, mut s10, mut s01) = (0.0, 0.0, 0.0);
    let (mut s20, mut s11, mut s02) = (0.0, 0.0, 0.0);
    let (mut s30, mut s21, mut s12, mut s03) = (0.0, 0.0, 0.0, 0.0);
    let (mut s40, mut s31, mut s22, mut s13, mut s04) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    let mut cnt = 0usize;
    let out_ptr = out.as_ptr();
    let nor_ptr = nor_c.as_ptr();
    for m in 0..len {
        let j = unsafe { *bi.get_unchecked(m) }; let o = j * 8; let no = j * 3;
        if unsafe { *nor_ptr.add(no) * rx + *nor_ptr.add(no + 1) * ry + *nor_ptr.add(no + 2) * rz } < 0.35 { continue; }
        let dx = (unsafe { *out_ptr.add(o) } as f64 - p0x) * inv_s;
        let dy = (unsafe { *out_ptr.add(o + 1) } as f64 - p0y) * inv_s;
        let dz = (unsafe { *out_ptr.add(o + 2) } as f64 - p0z) * inv_s;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let h = dx * rx + dy * ry + dz * rz;
        let r2 = u * u + v * v + h * h;
        if r2 > 9.0 { continue; }
        let w = 1.0 / (r2 * r2 + 0.03);
        let u2 = u * u; let uv = u * v; let v2 = v * v;
        let wu = w * u; let wv = w * v; let wu2 = wu * u; let wuv = wu * v; let wv2 = wv * v;
        s00 += w; s10 += wu; s01 += wv;
        s20 += wu2; s11 += wuv; s02 += wv2;
        s30 += wu2 * u; s21 += wu2 * v; s12 += wuv * v; s03 += wv2 * v;
        s40 += wu2 * u2; s31 += wu2 * uv; s22 += wu2 * v2; s13 += wuv * v2; s04 += wv2 * v2;
        let wh = w * h;
        b0 += wh; b1 += wh * u; b2 += wh * v; b3 += wh * u2; b4 += wh * uv; b5 += wh * v2;
        cnt += 1;
    }
    if cnt < 6 { return (pred_ax0, rx, ry, rz); }
    let tr = s00 + 1.0;
    let r1 = 1e-5 * tr; let r2 = 1e-4 * tr;
    let mut m6 = [
        s00, s10, s01, s20, s11, s02,
        0.0, s20 + r1, s11, s30, s21, s12,
        0.0, 0.0, s02 + r1, s21, s12, s03,
        0.0, 0.0, 0.0, s40 + r2, s31, s22,
        0.0, 0.0, 0.0, 0.0, s22 + r2, s13,
        0.0, 0.0, 0.0, 0.0, 0.0, s04 + r2,
    ];
    let mut b6 = [b0, b1, b2, b3, b4, b5];
    let mut c = [0.0f64; 6];
    if !solve_spd::<6, 1>(&mut m6, &mut b6, &mut c) { return (pred_ax0, rx, ry, rz); }

    let e_u = if ax == 0 { t1x } else if ax == 1 { t1y } else { t1z };
    let e_v = if ax == 0 { t2x } else if ax == 1 { t2y } else { t2z };
    let e_h = if ax == 0 { rx } else if ax == 1 { ry } else { rz };
    let mut pred = pred_ax0;
    let mut su = 0.0f64; let mut sv = 0.0f64;
    if e_h.abs() >= 0.25 {
        let mut s = c[0] / e_h;
        for _ in 0..2 {
            let u = s * e_u; let v = s * e_v;
            let val = c[0] + c[1] * u + c[2] * v + c[3] * u * u + c[4] * u * v + c[5] * v * v;
            let du = c[1] + 2.0 * c[3] * u + c[4] * v;
            let dv = c[2] + c[4] * u + 2.0 * c[5] * v;
            let df = e_h - du * e_u - dv * e_v;
            if df.abs() < 0.15 { break; }
            s -= (s * e_h - val) / df;
        }
        let delta = s * scale;
        if delta.is_finite() && delta.abs() <= step * 1.5 {
            pred = js_round(pred_ax0 as f64 + delta).clamp(0, 65535);
            su = s * e_u; sv = s * e_v;
        }
    }
    // Free local geometric normal from gradient of fitted quadratic surface!
    let du = clamp_f(c[1] + 2.0 * c[3] * su + c[4] * sv, 0.85);
    let dv = clamp_f(c[2] + c[4] * su + 2.0 * c[5] * sv, 0.85);
    let gnx = rx - du * t1x - dv * t2x;
    let gny = ry - du * t1y - dv * t2y;
    let gnz = rz - du * t1z - dv * t2z;
    let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
    if gl > 1e-6 { (pred, gnx / gl, gny / gl, gnz / gl) } else { (pred, rx, ry, rz) }
}

// ============================================================ V2 Geometry-Derived Normal & Causal 3x3 Color Predictors
#[inline]
fn fit_geo_normal_with_err(
    x: i32, y: i32, z: i32,
    rx: f64, ry: f64, rz: f64,
    len: usize, bi: &[usize; 20], bd: &[f64; 20],
    out: &[i32], nor_c: &[f64],
    q_step: f64, use_quad: bool, check_sheet_nor: bool, max_slope: f64, free_intercept: bool,
) -> (f64, f64, f64, f64) {
    if len < 3 { return (rx, ry, rz, 0.0); }
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);
    let mut d_scale = f_sqrt(bd[0]);
    if d_scale < 1.0 { d_scale = 1.0; }
    let inv_s = 1.0 / d_scale;
    let xf = x as f64; let yf = y as f64; let zf = z as f64;

    if use_quad && len >= 6 {
        if free_intercept {
            let h_bw = (d_scale * 1.30).max(q_step * 22.0);
            let inv_h2 = 1.0 / (h_bw * h_bw);
            let mut pu = [0.0f64; 20];
            let mut pv = [0.0f64; 20];
            let mut ph = [0.0f64; 20];
            let mut pw = [0.0f64; 20];
            let (mut s00, mut s10, mut s01) = (1.0, 0.0, 0.0);
            let (mut s20, mut s11, mut s02) = (0.0, 0.0, 0.0);
            let (mut s30, mut s21, mut s12, mut s03) = (0.0, 0.0, 0.0, 0.0);
            let (mut s40, mut s31, mut s22, mut s13, mut s04) = (0.0, 0.0, 0.0, 0.0, 0.0);
            let (mut b0, mut b1, mut b2, mut b3, mut b4, mut b5) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            let mut used = 0usize;
            let mut max_h = 0.0f64;
            let out_ptr = out.as_ptr();
            let nor_ptr = nor_c.as_ptr();
            let n_pass = if check_sheet_nor { 2 } else { 1 };
            for pass in 0..n_pass {
                let min_dot = if !check_sheet_nor { -2.0 } else if pass == 0 { 0.40 } else { 0.0 };
                if pass == 1 && used >= 6 { break; }
                s00 = 1.0; s10 = 0.0; s01 = 0.0; s20 = 0.0; s11 = 0.0; s02 = 0.0;
                s30 = 0.0; s21 = 0.0; s12 = 0.0; s03 = 0.0;
                s40 = 0.0; s31 = 0.0; s22 = 0.0; s13 = 0.0; s04 = 0.0;
                b0 = 0.0; b1 = 0.0; b2 = 0.0; b3 = 0.0; b4 = 0.0; b5 = 0.0;
                used = 0; max_h = 0.0;
                for m in 0..len {
                    let j = unsafe { *bi.get_unchecked(m) };
                    if check_sheet_nor {
                        let no = j * 3;
                        if unsafe { *nor_ptr.add(no) * rx + *nor_ptr.add(no + 1) * ry + *nor_ptr.add(no + 2) * rz } < min_dot { continue; }
                    }
                    let jo = j * 8;
                    let ddx = unsafe { *out_ptr.add(jo) } as f64 - xf;
                    let ddy = unsafe { *out_ptr.add(jo + 1) } as f64 - yf;
                    let ddz = unsafe { *out_ptr.add(jo + 2) } as f64 - zf;
                    let dx = ddx * inv_s; let dy = ddy * inv_s; let dz = ddz * inv_s;
                    let u = dx * t1x + dy * t1y + dz * t1z;
                    let v = dx * t2x + dy * t2y + dz * t2z;
                    let h = dx * rx + dy * ry + dz * rz;
                    let uv2 = u * u + v * v;
                    let ah = h.abs();
                    if check_sheet_nor && ah * ah > uv2 * 2.25 + 0.5 { continue; }
                    if ah > max_h { max_h = ah; }
                    let dist2_q = ddx * ddx + ddy * ddy + ddz * ddz;
                    let rn2 = dist2_q * inv_h2;
                    let w = 1.0 / (0.50 + rn2 * rn2);
                    let u2 = u * u; let uv = u * v; let v2 = v * v;
                    let wu = w * u; let wv = w * v; let wu2 = wu * u; let wuv = wu * v; let wv2 = wv * v;
                    s00 += w; s10 += wu; s01 += wv;
                    s20 += wu2; s11 += wuv; s02 += wv2;
                    s30 += wu2 * u; s21 += wu2 * v; s12 += wuv * v; s03 += wv2 * v;
                    s40 += wu2 * u2; s31 += wu2 * uv; s22 += wu2 * v2; s13 += wuv * v2; s04 += wv2 * v2;
                    let wh = w * h;
                    b0 += wh; b1 += wh * u; b2 += wh * v; b3 += wh * u2; b4 += wh * uv; b5 += wh * v2;
                    unsafe {
                        *pu.get_unchecked_mut(used) = u; *pv.get_unchecked_mut(used) = v;
                        *ph.get_unchecked_mut(used) = h; *pw.get_unchecked_mut(used) = w;
                    }
                    used += 1;
                }
            }
            if used >= 6 {
                if max_h < 1e-6 { return (rx, ry, rz, 0.0); }
                let tr = s00 + 1.0;
                let r1 = 1e-5 * tr; let r2 = 1e-4 * tr;
                let mut a = [
                    s00, s10, s01, s20, s11, s02,
                    0.0, s20 + r1, s11, s30, s21, s12,
                    0.0, 0.0, s02 + r1, s21, s12, s03,
                    0.0, 0.0, 0.0, s40 + r2, s31, s22,
                    0.0, 0.0, 0.0, 0.0, s22 + r2, s13,
                    0.0, 0.0, 0.0, 0.0, 0.0, s04 + r2,
                ];
                let mut b = [b0, b1, b2, b3, b4, b5];
                let mut sol = [0.0f64; 6];
                if solve_spd::<6, 1>(&mut a, &mut b, &mut sol) {
                    let mut e2 = sol[0] * sol[0]; let mut ws = 1.0;
                    for m in 0..used {
                        let u = pu[m]; let v = pv[m];
                        let hp = sol[0] + sol[1] * u + sol[2] * v + sol[3] * u * u + sol[4] * u * v + sol[5] * v * v;
                        let dh = ph[m] - hp;
                        e2 += pw[m] * dh * dh; ws += pw[m];
                    }
                    let rms_q = f_sqrt(e2 / ws) * d_scale;
                    let du = clamp_f(sol[1], max_slope);
                    let dv = clamp_f(sol[2], max_slope);
                    let gnx = rx - du * t1x - dv * t2x;
                    let gny = ry - du * t1y - dv * t2y;
                    let gnz = rz - du * t1z - dv * t2z;
                    let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
                    if gl > 1e-6 { return (gnx / gl, gny / gl, gnz / gl, rms_q); }
                }
            }
        } else {
            let q_rat = q_step * inv_s;
            let mut a = [0.0f64; 25];
            let mut b = [0.0f64; 5];
            let mut used = 0usize;
            let mut max_h = 0.0f64;
            for m in 0..len {
                let j = bi[m];
                if check_sheet_nor {
                    let no = j * 3;
                    if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz < 0.40 { continue; }
                }
                let jo = j * 8;
                let dx = (out[jo] as f64 - xf) * inv_s;
                let dy = (out[jo + 1] as f64 - yf) * inv_s;
                let dz = (out[jo + 2] as f64 - zf) * inv_s;
                let u = dx * t1x + dy * t1y + dz * t1z;
                let v = dx * t2x + dy * t2y + dz * t2z;
                let h = dx * rx + dy * ry + dz * rz;
                let uv2 = u * u + v * v;
                let ah = h.abs();
                if ah * ah > uv2 * 2.25 + 0.5 { continue; }
                if ah > max_h { max_h = ah; }
                let r2 = uv2 + h * h;
                let w = 1.0 / (r2 * r2 + 0.05);
                let phi = [u, v, u * u, u * v, v * v];
                for r in 0..5 {
                    let wr = w * phi[r]; let r5 = r * 5;
                    for c in r..5 { a[r5 + c] += wr * phi[c]; }
                    b[r] += wr * h;
                }
                used += 1;
            }
            if used >= 6 {
                if max_h < 1e-6 { return (rx, ry, rz, 0.0); }
                let q_reg = q_rat * q_rat * 0.15;
                let tr = a[0] + a[6] + 1.0;
                a[0] += (1e-5 + q_reg) * tr;
                a[6] += (1e-5 + q_reg) * tr;
                a[12] += (1e-4 + q_reg * 2.0) * tr;
                a[18] += (1e-4 + q_reg * 2.0) * tr;
                a[24] += (1e-4 + q_reg * 2.0) * tr;
                let mut sol = [0.0f64; 5];
                if solve_spd::<5, 1>(&mut a, &mut b, &mut sol) {
                    let gnx = rx - clamp_f(sol[0], max_slope) * t1x - clamp_f(sol[1], max_slope) * t2x;
                    let gny = ry - clamp_f(sol[0], max_slope) * t1y - clamp_f(sol[1], max_slope) * t2y;
                    let gnz = rz - clamp_f(sol[0], max_slope) * t1z - clamp_f(sol[1], max_slope) * t2z;
                    let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
                    if gl > 1e-6 { return (gnx / gl, gny / gl, gnz / gl, 0.0); }
                }
            }
        }
    }

    // Fast 2x2 closed-form weighted linear tangent plane fit
    let (mut s11, mut s12, mut s22, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut used = 0usize;
    let mut max_h = 0.0f64;
    let lim = len.min(8);
    for m in 0..lim {
        let j = bi[m];
        if check_sheet_nor {
            let no = j * 3;
            if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz < 0.40 { continue; }
        }
        let jo = j * 8;
        let dx = (out[jo] as f64 - xf) * inv_s;
        let dy = (out[jo + 1] as f64 - yf) * inv_s;
        let dz = (out[jo + 2] as f64 - zf) * inv_s;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let h = dx * rx + dy * ry + dz * rz;
        let uv2 = u * u + v * v;
        let ah = h.abs();
        if ah * ah > uv2 * 2.25 + 0.5 { continue; }
        if ah > max_h { max_h = ah; }
        let dist2 = uv2 + h * h;
        let w = 1.0 / (dist2 * dist2 + 0.05);
        s11 += w * u * u; s12 += w * u * v; s22 += w * v * v;
        r1 += w * u * h; r2 += w * v * h;
        used += 1;
    }
    if used < 3 || max_h < 1e-6 { return (rx, ry, rz, max_h * d_scale); }
    let q_rat = q_step * inv_s;
    let reg = (1e-4 + q_rat * q_rat * 0.25) * (s11 + s22 + 1.0);
    let a11 = s11 + reg; let a22 = s22 + reg;
    let det = a11 * a22 - s12 * s12;
    if det <= 1e-10 { return (rx, ry, rz, max_h * d_scale); }
    let inv_d = 1.0 / det;
    let a1 = clamp_f((a22 * r1 - s12 * r2) * inv_d, max_slope);
    let a2 = clamp_f((a11 * r2 - s12 * r1) * inv_d, max_slope);
    let gnx = rx - a1 * t1x - a2 * t2x;
    let gny = ry - a1 * t1y - a2 * t2y;
    let gnz = rz - a1 * t1z - a2 * t2z;
    let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
    if gl > 1e-6 { (gnx / gl, gny / gl, gnz / gl, max_h * d_scale) } else { (rx, ry, rz, max_h * d_scale) }
}

#[inline]
fn fit_geo_normal(
    x: i32, y: i32, z: i32,
    rx: f64, ry: f64, rz: f64,
    len: usize, bi: &[usize; 20], bd: &[f64; 20],
    out: &[i32], nor_c: &[f64],
    q_step: f64, use_quad: bool, check_sheet_nor: bool,
) -> (f64, f64, f64) {
    let (nx, ny, nz, _) = fit_geo_normal_with_err(x, y, z, rx, ry, rz, len, bi, bd, out, nor_c, q_step, use_quad, check_sheet_nor, 0.55, false);
    (nx, ny, nz)
}

// Fast causal MLS color predictor (6-term quad in fast_mode, 11-term 3D-cubic in full; flat fast-path!)
#[inline]
fn predict_col_causal(
    cur_idx: usize, x: i32, y: i32, z: i32,
    rx: f64, ry: f64, rz: f64,
    len: usize, bi: &[usize; 20], bd: &[f64; 20],
    out: &[i32], nor_c: &[f64], par_idx: usize,
    fast_mode: bool,
) -> [i32; 3] {
    let po = par_idx * 8;
    let mut base_j = par_idx;
    let mut d0 = 1.0f64;
    for m in 0..len {
        let j = bi[m];
        if j < cur_idx {
            let no = j * 3;
            if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz >= 0.45 {
                base_j = j; d0 = f_sqrt(bd[m]).max(1.0); break;
            }
        }
    }
    let o0 = base_j * 8;
    let br = out[o0 + 5]; let bg = out[o0 + 6]; let bb = out[o0 + 7];
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);
    let inv_s = 1.0 / d0;
    let xf = x as f64; let yf = y as f64; let zf = z as f64;
    let brf = br as f64; let bgf = bg as f64; let bbf = bb as f64;
    let (mut pu, mut pv, mut ph, mut pw) = ([0.0f64; 18], [0.0f64; 18], [0.0f64; 18], [0.0f64; 18]);
    let (mut pdr, mut pdg, mut pdb) = ([0.0f64; 18], [0.0f64; 18], [0.0f64; 18]);
    let mut cnt = 0usize;
    let mut flat = true;
    for m in 0..len {
        if cnt >= 18 { break; }
        let j = bi[m];
        if j >= cur_idx { continue; }
        let no = j * 3;
        if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz < 0.45 { continue; }
        let oj = j * 8;
        let cr = out[oj + 5]; let cg = out[oj + 6]; let cb = out[oj + 7];
        if cr != br || cg != bg || cb != bb { flat = false; }
        let dx = (out[oj] as f64 - xf) * inv_s;
        let dy = (out[oj + 1] as f64 - yf) * inv_s;
        let dz = (out[oj + 2] as f64 - zf) * inv_s;
        pu[cnt] = dx * t1x + dy * t1y + dz * t1z;
        pv[cnt] = dx * t2x + dy * t2y + dz * t2z;
        ph[cnt] = dx * rx + dy * ry + dz * rz;
        let r2s = dx * dx + dy * dy + dz * dz;
        pw[cnt] = 1.0 / (r2s * r2s + 0.03);
        pdr[cnt] = cr as f64 - brf; pdg[cnt] = cg as f64 - bgf; pdb[cnt] = cb as f64 - bbf;
        cnt += 1;
    }
    if flat || cnt == 0 { return [br, bg, bb]; }
    let dim = if fast_mode { if cnt >= 7 { 6 } else { 0 } } else if cnt >= 14 { 11 } else if cnt >= 12 { 10 } else if cnt >= 7 { 6 } else { 0 };
    if dim > 0 {
        let res = match dim {
            11 => solve_mls_rhs3::<11, 12>(cnt, &pu, &pv, &ph, &pw, &pdr, &pdg, &pdb, 0.0, 0.0, 0.0),
            10 => solve_mls_rhs3::<10, 10>(cnt, &pu, &pv, &ph, &pw, &pdr, &pdg, &pdb, 0.0, 0.0, 0.0),
            _  => solve_mls_rhs3::<6, 6>(cnt, &pu, &pv, &ph, &pw, &pdr, &pdg, &pdb, 0.0, 0.0, 0.0),
        };
        if let Some(s) = res {
            return [
                clamp_u8(js_round(brf + clamp_f(s[0], 80.0))),
                clamp_u8(js_round(bgf + clamp_f(s[1], 80.0))),
                clamp_u8(js_round(bbf + clamp_f(s[2], 80.0))),
            ];
        }
    }
    if cnt >= 3 {
        let (mut s00, mut s01, mut s02, mut s11, mut s12, mut s22) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let (mut r0, mut r1, mut r2) = ([0.0f64; 3], [0.0f64; 3], [0.0f64; 3]);
        for i in 0..cnt {
            let u = pu[i]; let v = pv[i]; let w = pw[i];
            s00 += w; s01 += w * u; s02 += w * v; s11 += w * u * u; s12 += w * u * v; s22 += w * v * v;
            r0[0] += w * pdr[i]; r0[1] += w * pdg[i]; r0[2] += w * pdb[i];
            r1[0] += w * u * pdr[i]; r1[1] += w * u * pdg[i]; r1[2] += w * u * pdb[i];
            r2[0] += w * v * pdr[i]; r2[1] += w * v * pdg[i]; r2[2] += w * v * pdb[i];
        }
        let reg = 1e-3 * (s11 + s22 + 1.0);
        let a11 = s11 + reg; let a22 = s22 + reg;
        let c0 = a11 * a22 - s12 * s12; let c1 = s02 * s12 - s01 * a22; let c2 = s01 * s12 - s02 * a11;
        let det = s00 * c0 + s01 * c1 + s02 * c2;
        if det > 1e-6 {
            let inv_d = 1.0 / det;
            return [
                clamp_u8(js_round(brf + clamp_f((c0 * r0[0] + c1 * r1[0] + c2 * r2[0]) * inv_d, 80.0))),
                clamp_u8(js_round(bgf + clamp_f((c0 * r0[1] + c1 * r1[1] + c2 * r2[1]) * inv_d, 80.0))),
                clamp_u8(js_round(bbf + clamp_f((c0 * r0[2] + c1 * r1[2] + c2 * r2[2]) * inv_d, 80.0))),
            ];
        }
    }
    [out[po + 5], out[po + 6], out[po + 7]]
}

// L1-direct variant of fit_geo_normal: takes neighbor coordinates directly from L1 SoA arrays (zero random out[] gathers, 100% IEEE-754 identical!)
#[inline]
fn fit_geo_normal_pts(
    x: i32, y: i32, z: i32,
    rx: f64, ry: f64, rz: f64,
    len: usize, bi: &[usize; 20], bx: &[i32; 20], by: &[i32; 20], bz: &[i32; 20], bd: &[f64; 20],
    nor_c: &[f64], q_step: f64,
) -> (f64, f64, f64) {
    if len < 3 { return (rx, ry, rz); }
    let (t1x, t1y, t1z, t2x, t2y, t2z) = tangent_frame(rx, ry, rz);
    let mut d_scale = f_sqrt(bd[0]);
    if d_scale < 1.0 { d_scale = 1.0; }
    let inv_s = 1.0 / d_scale;
    let xf = x as f64; let yf = y as f64; let zf = z as f64;

    if len >= 6 {
        let h_bw = (d_scale * 1.30).max(q_step * 22.0);
        let inv_h2 = 1.0 / (h_bw * h_bw);
        let mut a = [0.0f64; 36];
        let mut b = [0.0f64; 6];
        let mut used = 0usize;
        let mut max_h = 0.0f64;
        for pass in 0..2 {
            let min_dot = if pass == 0 { 0.40 } else { 0.0 };
            if pass == 1 && used >= 6 { break; }
            a = [0.0f64; 36]; b = [0.0f64; 6]; a[0] = 1.0; used = 0; max_h = 0.0;
            for m in 0..len {
                let no = bi[m] * 3;
                if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz < min_dot { continue; }
                let ddx = bx[m] as f64 - xf;
                let ddy = by[m] as f64 - yf;
                let ddz = bz[m] as f64 - zf;
                let dx = ddx * inv_s; let dy = ddy * inv_s; let dz = ddz * inv_s;
                let u = dx * t1x + dy * t1y + dz * t1z;
                let v = dx * t2x + dy * t2y + dz * t2z;
                let h = dx * rx + dy * ry + dz * rz;
                let uv2 = u * u + v * v;
                let ah = h.abs();
                if ah * ah > uv2 * 2.25 + 0.5 { continue; }
                if ah > max_h { max_h = ah; }
                let dist2_q = ddx * ddx + ddy * ddy + ddz * ddz;
                let rn2 = dist2_q * inv_h2;
                let w = 1.0 / (0.50 + rn2 * rn2);
                let u2 = u * u; let uv = u * v; let v2 = v * v;
                let wu = w * u; let wv = w * v; let wu2 = w * u2; let wuv = w * uv; let wv2 = w * v2;
                a[0] += w; a[1] += wu; a[2] += wv; a[3] += wu2; a[4] += wuv; a[5] += wv2; b[0] += w * h;
                a[7] += wu * u; a[8] += wu * v; a[9] += wu * u2; a[10] += wu * uv; a[11] += wu * v2; b[1] += wu * h;
                a[14] += wv * v; a[15] += wv * u2; a[16] += wv * uv; a[17] += wv * v2; b[2] += wv * h;
                a[21] += wu2 * u2; a[22] += wu2 * uv; a[23] += wu2 * v2; b[3] += wu2 * h;
                a[28] += wuv * uv; a[29] += wuv * v2; b[4] += wuv * h;
                a[35] += wv2 * v2; b[5] += wv2 * h;
                used += 1;
            }
        }
        if used >= 6 {
            if max_h < 1e-6 { return (rx, ry, rz); }
            let tr = a[0] + 1.0;
            a[7] += 1e-5 * tr; a[14] += 1e-5 * tr;
            a[21] += 1e-4 * tr; a[28] += 1e-4 * tr; a[35] += 1e-4 * tr;
            let mut sol = [0.0f64; 6];
            if solve_spd::<6, 1>(&mut a, &mut b, &mut sol) {
                let gnx = rx - clamp_f(sol[1], 1.5) * t1x - clamp_f(sol[2], 1.5) * t2x;
                let gny = ry - clamp_f(sol[1], 1.5) * t1y - clamp_f(sol[2], 1.5) * t2y;
                let gnz = rz - clamp_f(sol[1], 1.5) * t1z - clamp_f(sol[2], 1.5) * t2z;
                let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
                if gl > 1e-6 { return (gnx / gl, gny / gl, gnz / gl); }
            }
        }
    }
    let (mut s11, mut s12, mut s22, mut r1, mut r2) = (0.0, 0.0, 0.0, 0.0, 0.0);
    let mut used = 0usize;
    let mut max_h = 0.0f64;
    let lim = len.min(8);
    for m in 0..lim {
        let no = bi[m] * 3;
        if nor_c[no] * rx + nor_c[no + 1] * ry + nor_c[no + 2] * rz < 0.40 { continue; }
        let dx = (bx[m] as f64 - xf) * inv_s;
        let dy = (by[m] as f64 - yf) * inv_s;
        let dz = (bz[m] as f64 - zf) * inv_s;
        let u = dx * t1x + dy * t1y + dz * t1z;
        let v = dx * t2x + dy * t2y + dz * t2z;
        let h = dx * rx + dy * ry + dz * rz;
        let uv2 = u * u + v * v;
        let ah = h.abs();
        if ah * ah > uv2 * 2.25 + 0.5 { continue; }
        if ah > max_h { max_h = ah; }
        let dist2 = uv2 + h * h;
        let w = 1.0 / (dist2 * dist2 + 0.05);
        s11 += w * u * u; s12 += w * u * v; s22 += w * v * v;
        r1 += w * u * h; r2 += w * v * h;
        used += 1;
    }
    if used < 3 || max_h < 1e-6 { return (rx, ry, rz); }
    let q_rat = q_step * inv_s;
    let reg = (1e-4 + q_rat * q_rat * 0.25) * (s11 + s22 + 1.0);
    let a11 = s11 + reg; let a22 = s22 + reg;
    let det = a11 * a22 - s12 * s12;
    if det <= 1e-10 { return (rx, ry, rz); }
    let inv_d = 1.0 / det;
    let a1 = clamp_f((a22 * r1 - s12 * r2) * inv_d, 2.0);
    let a2 = clamp_f((a11 * r2 - s12 * r1) * inv_d, 2.0);
    let gnx = rx - a1 * t1x - a2 * t2x;
    let gny = ry - a1 * t1y - a2 * t2y;
    let gnz = rz - a1 * t1z - a2 * t2z;
    let gl = f_sqrt(gnx * gnx + gny * gny + gnz * gnz);
    if gl > 1e-6 { (gnx / gl, gny / gl, gnz / gl) } else { (rx, ry, rz) }
}

// Bucket-batched L1-cached geometric normal prediction for V2-Fast (gathers 3x3x3 neighborhood ONCE per occupied cell,
// uses SIMD128 i32x4 distances in L1 cache and feeds coordinates directly to fit_geo_normal_pts — zero random out[] gathers!)
fn compute_v2_geo_normals_fast(
    csr: &CsrGrid,
    lv0_len: usize,
    out: &mut [i32],
    nor_c: &[f64],
    parent_of: &[u32],
    q_step: f64,
    k_nor: usize,
) {
    let h_sz = csr.off.len() - 1;
    let mask = csr.mask;
    let inv = csr.inv;
    let use_i32 = csr.cell <= 10000.0;
    let mut nb_x = [0i32; 256];
    let mut nb_y = [0i32; 256];
    let mut nb_z = [0i32; 256];
    let mut nb_id = [0i32; 256];
    let mut d_arr = [0i32; 256];
    let mut bi = [0usize; 20];
    let mut bx = [0i32; 20];
    let mut by = [0i32; 20];
    let mut bz = [0i32; 20];
    let mut bd = [0.0f64; 20];

    for w in 0..csr.bits.len() {
        let mut bm = unsafe { *csr.bits.get_unchecked(w) };
        while bm != 0 {
            let tz = bm.trailing_zeros() as usize;
            bm &= bm - 1;
            let s = (w << 6) | tz;
            if s >= h_sz { break; }
            let a0 = unsafe { *csr.off.get_unchecked(s) as usize };
            let b0 = unsafe { *csr.off.get_unchecked(s + 1) as usize };
            if a0 >= b0 { continue; }

            let p_first = a0 * 4;
            let cx0 = f_floor(unsafe { *csr.pts.get_unchecked(p_first) } as f64 * inv) as i32;
            let cy0 = f_floor(unsafe { *csr.pts.get_unchecked(p_first + 1) } as f64 * inv) as i32;
            let cz0 = f_floor(unsafe { *csr.pts.get_unchecked(p_first + 2) } as f64 * inv) as i32;
            let mut single_cell = true;
            let mut has_target = false;
            for q in a0..b0 {
                let p = q * 4;
                let id = unsafe { *csr.pts.get_unchecked(p + 3) as usize };
                if id >= lv0_len { has_target = true; }
                if q > a0 {
                    let cx = f_floor(unsafe { *csr.pts.get_unchecked(p) } as f64 * inv) as i32;
                    let cy = f_floor(unsafe { *csr.pts.get_unchecked(p + 1) } as f64 * inv) as i32;
                    let cz = f_floor(unsafe { *csr.pts.get_unchecked(p + 2) } as f64 * inv) as i32;
                    if cx != cx0 || cy != cy0 || cz != cz0 { single_cell = false; break; }
                }
            }
            if !has_target { continue; }

            let mut nb_cnt = 0usize;
            let mut overflow = !single_cell;
            if single_cell {
                'gather: for dz in -1..=1 {
                    let hz = cz0.wrapping_add(dz).wrapping_mul(83492791);
                    for dy in -1..=1 {
                        let hyz = cy0.wrapping_add(dy).wrapping_mul(19349663) ^ hz;
                        for dx in -1..=1 {
                            let ns = (((cx0.wrapping_add(dx).wrapping_mul(73856093) ^ hyz) as u32) & mask) as usize;
                            if unsafe { (*csr.bits.get_unchecked(ns >> 6) >> (ns & 63)) & 1 } == 0 { continue; }
                            let na = unsafe { *csr.off.get_unchecked(ns) as usize };
                            let nb = unsafe { *csr.off.get_unchecked(ns + 1) as usize };
                            if nb_cnt + (nb - na) > 256 { overflow = true; break 'gather; }
                            for nq in na..nb {
                                let np = nq * 4;
                                unsafe {
                                    let px = *csr.pts.get_unchecked(np);
                                    let py = *csr.pts.get_unchecked(np + 1);
                                    let pz = *csr.pts.get_unchecked(np + 2);
                                    if use_i32 {
                                        let ncx = f_floor(px as f64 * inv) as i32;
                                        let ncy = f_floor(py as f64 * inv) as i32;
                                        let ncz = f_floor(pz as f64 * inv) as i32;
                                        if (ncx - cx0).abs() > 1 || (ncy - cy0).abs() > 1 || (ncz - cz0).abs() > 1 { continue; }
                                    }
                                    *nb_x.get_unchecked_mut(nb_cnt) = px;
                                    *nb_y.get_unchecked_mut(nb_cnt) = py;
                                    *nb_z.get_unchecked_mut(nb_cnt) = pz;
                                    *nb_id.get_unchecked_mut(nb_cnt) = *csr.pts.get_unchecked(np + 3);
                                }
                                nb_cnt += 1;
                            }
                        }
                    }
                }
            }

            if !overflow {
                let mut bd_i = [i64::MAX; 20];
                for q in a0..b0 {
                    let p = q * 4;
                    let i = unsafe { *csr.pts.get_unchecked(p + 3) as usize };
                    if i < lv0_len { continue; }
                    let x = unsafe { *csr.pts.get_unchecked(p) };
                    let y = unsafe { *csr.pts.get_unchecked(p + 1) };
                    let z = unsafe { *csr.pts.get_unchecked(p + 2) };
                    let mut len = 0usize;
                    let excl = i as i32;
                    if use_i32 {
                        #[cfg(target_arch = "wasm32")]
                        {
                            use core::arch::wasm32::*;
                            let vx = i32x4_splat(x);
                            let vy = i32x4_splat(y);
                            let vz = i32x4_splat(z);
                            let mut m = 0usize;
                            while m + 4 <= nb_cnt {
                                unsafe {
                                    let dx = i32x4_sub(v128_load(nb_x.as_ptr().add(m) as *const v128), vx);
                                    let dy = i32x4_sub(v128_load(nb_y.as_ptr().add(m) as *const v128), vy);
                                    let dz = i32x4_sub(v128_load(nb_z.as_ptr().add(m) as *const v128), vz);
                                    let d2 = i32x4_add(i32x4_add(i32x4_mul(dx, dx), i32x4_mul(dy, dy)), i32x4_mul(dz, dz));
                                    v128_store(d_arr.as_mut_ptr().add(m) as *mut v128, d2);
                                }
                                m += 4;
                            }
                            while m < nb_cnt {
                                unsafe {
                                    let d0 = *nb_x.get_unchecked(m) - x;
                                    let d1 = *nb_y.get_unchecked(m) - y;
                                    let d2 = *nb_z.get_unchecked(m) - z;
                                    *d_arr.get_unchecked_mut(m) = d0 * d0 + d1 * d1 + d2 * d2;
                                }
                                m += 1;
                            }
                        }
                        #[cfg(not(target_arch = "wasm32"))]
                        {
                            for m in 0..nb_cnt {
                                let d0 = nb_x[m] - x; let d1 = nb_y[m] - y; let d2 = nb_z[m] - z;
                                d_arr[m] = d0 * d0 + d1 * d1 + d2 * d2;
                            }
                        }
                        let mut worst32 = i32::MAX;
                        for m in 0..nb_cnt {
                            let j = unsafe { *nb_id.get_unchecked(m) };
                            if j == excl { continue; }
                            let dist2 = unsafe { *d_arr.get_unchecked(m) };
                            if len < k_nor {
                                let mut pos = len; len += 1;
                                unsafe {
                                    *bi.get_unchecked_mut(pos) = j as usize;
                                    *bx.get_unchecked_mut(pos) = *nb_x.get_unchecked(m);
                                    *by.get_unchecked_mut(pos) = *nb_y.get_unchecked(m);
                                    *bz.get_unchecked_mut(pos) = *nb_z.get_unchecked(m);
                                    *bd_i.get_unchecked_mut(pos) = dist2 as i64;
                                }
                                while pos > 0 && unsafe { *bd_i.get_unchecked(pos) < *bd_i.get_unchecked(pos - 1) } {
                                    bd_i.swap(pos, pos - 1); bi.swap(pos, pos - 1); bx.swap(pos, pos - 1); by.swap(pos, pos - 1); bz.swap(pos, pos - 1); pos -= 1;
                                }
                                if len == k_nor { worst32 = unsafe { *bd_i.get_unchecked(k_nor - 1) as i32 }; }
                            } else if dist2 < worst32 {
                                let mut pos = k_nor - 1;
                                unsafe {
                                    *bi.get_unchecked_mut(pos) = j as usize;
                                    *bx.get_unchecked_mut(pos) = *nb_x.get_unchecked(m);
                                    *by.get_unchecked_mut(pos) = *nb_y.get_unchecked(m);
                                    *bz.get_unchecked_mut(pos) = *nb_z.get_unchecked(m);
                                    *bd_i.get_unchecked_mut(pos) = dist2 as i64;
                                }
                                while pos > 0 && unsafe { *bd_i.get_unchecked(pos) < *bd_i.get_unchecked(pos - 1) } {
                                    bd_i.swap(pos, pos - 1); bi.swap(pos, pos - 1); bx.swap(pos, pos - 1); by.swap(pos, pos - 1); bz.swap(pos, pos - 1); pos -= 1;
                                }
                                worst32 = unsafe { *bd_i.get_unchecked(k_nor - 1) as i32 };
                            }
                        }
                    } else {
                        let mut worst_i: i64 = i64::MAX;
                        for m in 0..nb_cnt {
                            let j = unsafe { *nb_id.get_unchecked(m) };
                            if j == excl { continue; }
                            let d0 = (unsafe { *nb_x.get_unchecked(m) } - x) as i64;
                            let d1 = (unsafe { *nb_y.get_unchecked(m) } - y) as i64;
                            let d2 = (unsafe { *nb_z.get_unchecked(m) } - z) as i64;
                            let dist2_i = d0 * d0 + d1 * d1 + d2 * d2;
                            if len < k_nor {
                                let mut pos = len; len += 1;
                                unsafe {
                                    *bi.get_unchecked_mut(pos) = j as usize;
                                    *bx.get_unchecked_mut(pos) = *nb_x.get_unchecked(m);
                                    *by.get_unchecked_mut(pos) = *nb_y.get_unchecked(m);
                                    *bz.get_unchecked_mut(pos) = *nb_z.get_unchecked(m);
                                    *bd_i.get_unchecked_mut(pos) = dist2_i;
                                }
                                while pos > 0 && unsafe { *bd_i.get_unchecked(pos) < *bd_i.get_unchecked(pos - 1) } {
                                    bd_i.swap(pos, pos - 1); bi.swap(pos, pos - 1); bx.swap(pos, pos - 1); by.swap(pos, pos - 1); bz.swap(pos, pos - 1); pos -= 1;
                                }
                                if len == k_nor { worst_i = unsafe { *bd_i.get_unchecked(k_nor - 1) }; }
                            } else if dist2_i < worst_i {
                                let mut pos = k_nor - 1;
                                unsafe {
                                    *bi.get_unchecked_mut(pos) = j as usize;
                                    *bx.get_unchecked_mut(pos) = *nb_x.get_unchecked(m);
                                    *by.get_unchecked_mut(pos) = *nb_y.get_unchecked(m);
                                    *bz.get_unchecked_mut(pos) = *nb_z.get_unchecked(m);
                                    *bd_i.get_unchecked_mut(pos) = dist2_i;
                                }
                                while pos > 0 && unsafe { *bd_i.get_unchecked(pos) < *bd_i.get_unchecked(pos - 1) } {
                                    bd_i.swap(pos, pos - 1); bi.swap(pos, pos - 1); bx.swap(pos, pos - 1); by.swap(pos, pos - 1); bz.swap(pos, pos - 1); pos -= 1;
                                }
                                worst_i = unsafe { *bd_i.get_unchecked(k_nor - 1) };
                            }
                        }
                    }
                    for m in 0..len { unsafe { *bd.get_unchecked_mut(m) = *bd_i.get_unchecked(m) as f64; } }
                    let pno = (parent_of[i] as usize) * 3;
                    let (mut rx, mut ry, mut rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                    let (mut sx, mut sy, mut sz) = (rx * 1.5, ry * 1.5, rz * 1.5);
                    let (mut n_pos, mut n_neg) = (0usize, 0usize);
                    let (mut nx_s, mut ny_s, mut nz_s) = (0.0f64, 0.0f64, 0.0f64);
                    let lim_o = len.min(8);
                    for m in 0..lim_o {
                        let jno = bi[m] * 3;
                        let (jx, jy, jz) = (nor_c[jno], nor_c[jno + 1], nor_c[jno + 2]);
                        let d = jx * rx + jy * ry + jz * rz;
                        if d >= 0.35 { if n_pos < 5 { sx += jx; sy += jy; sz += jz; } n_pos += 1; }
                        else if d <= -0.35 { nx_s += jx; ny_s += jy; nz_s += jz; n_neg += 1; }
                    }
                    if n_pos < 2 && n_neg >= 3 { sx = nx_s; sy = ny_s; sz = nz_s; }
                    let sl = f_sqrt(sx * sx + sy * sy + sz * sz);
                    if sl > 1e-6 { rx = sx / sl; ry = sy / sl; rz = sz / sl; }
                    let (gnx, gny, gnz) = fit_geo_normal_pts(x, y, z, rx, ry, rz, len, &bi, &bx, &by, &bz, &bd, nor_c, q_step);
                    let (pnu, pnv) = oct_enc_i16(gnx, gny, gnz);
                    let o = i * 8;
                    out[o + 3] = pnu; out[o + 4] = pnv;
                }
            } else {
                for q in a0..b0 {
                    let p = q * 4;
                    let i = unsafe { *csr.pts.get_unchecked(p + 3) as usize };
                    if i < lv0_len { continue; }
                    let x = unsafe { *csr.pts.get_unchecked(p) };
                    let y = unsafe { *csr.pts.get_unchecked(p + 1) };
                    let z = unsafe { *csr.pts.get_unchecked(p + 2) };
                    let klen = csr.knn_excl(i as i32, x, y, z, k_nor, false, &mut bi, &mut bd);
                    for m in 0..klen {
                        let jo = bi[m] * 8;
                        bx[m] = out[jo]; by[m] = out[jo + 1]; bz[m] = out[jo + 2];
                    }
                    let pno = (parent_of[i] as usize) * 3;
                    let (mut rx, mut ry, mut rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                    let (mut sx, mut sy, mut sz) = (rx * 1.5, ry * 1.5, rz * 1.5);
                    let (mut n_pos, mut n_neg) = (0usize, 0usize);
                    let (mut nx_s, mut ny_s, mut nz_s) = (0.0f64, 0.0f64, 0.0f64);
                    let lim_o = klen.min(8);
                    for m in 0..lim_o {
                        let jno = bi[m] * 3;
                        let (jx, jy, jz) = (nor_c[jno], nor_c[jno + 1], nor_c[jno + 2]);
                        let d = jx * rx + jy * ry + jz * rz;
                        if d >= 0.35 { if n_pos < 5 { sx += jx; sy += jy; sz += jz; } n_pos += 1; }
                        else if d <= -0.35 { nx_s += jx; ny_s += jy; nz_s += jz; n_neg += 1; }
                    }
                    if n_pos < 2 && n_neg >= 3 { sx = nx_s; sy = ny_s; sz = nz_s; }
                    let sl = f_sqrt(sx * sx + sy * sy + sz * sz);
                    if sl > 1e-6 { rx = sx / sl; ry = sy / sl; rz = sz / sl; }
                    let (gnx, gny, gnz) = fit_geo_normal_pts(x, y, z, rx, ry, rz, klen, &bi, &bx, &by, &bz, &bd, nor_c, q_step);
                    let (pnu, pnv) = oct_enc_i16(gnx, gny, gnz);
                    let o = i * 8;
                    out[o + 3] = pnu; out[o + 4] = pnv;
                }
            }
        }
    }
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
    if (hdr0 & 0x8000) != 0 {
        return decode_rsi5_v2(bytes, hdr0, out_recs_ptr, out_lv_ends_ptr);
    }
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
    let cap = n_total.max(1024);
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let chunks = slice::from_raw_parts_mut(wasm_alloc(cap * 16 * 4) as *mut i32, cap * 16);
    let next_chunk = slice::from_raw_parts_mut(wasm_alloc(cap * 4) as *mut i32, cap);
    let h_bits = slice::from_raw_parts_mut(wasm_alloc((h_sz / 64).max(1) * 8) as *mut u64, (h_sz / 64).max(1));
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1) * 3 * 8) as *mut f64, n_total.max(1) * 3);
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(TOTAL_CTX * 2) as *mut u16, TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    for v in h_bits.iter_mut() { *v = 0; }
    let cell0 = (lv_steps[0] as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, n_chunks: 0, head, chunks, next_chunk, bits: h_bits };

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

        let max_bkt2 = (step * 1.16) * (step * 1.16);
        let k_cand = if fast_mode { 10 } else { 18 };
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
                let d_near2 = h.nearest_d2_early(cand[0], cand[1], cand[2], dead_sep2, max_bkt2);
                if d_near2 < dead_sep2 { continue; }

                let d_near = f_sqrt(d_near2);
                let dist_bkt = if d_near < step * 0.72 { 0 } else if d_near < step * 0.92 { 1 } else if d_near < step * 1.15 { 2 } else { 3 };
                let occ_ctx = occ_lv_off + dist_bkt * 4 + s;
                if dec.bit(occ_ctx) == 0 { continue; }

                let klen_h = h.knn(cand[0], cand[1], cand[2], k_cand, 1, &mut bi, &mut bd);
                let pred_ax = predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h.min(if fast_mode { 9 } else { 14 }), &bi, &bd, out, nor_c, step, fast_mode, usize::MAX);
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
    if (n_levels_packed & 0x8000) != 0 {
        return encode_rsi5_v2(lv0_ptr, lv0_len, target, n_levels_packed, min_sep_q, step0, out_bytes_ptr, out_cap, out_recs_ptr, out_lv_ends_ptr, out_meta_ptr);
    }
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
    let cap = target.max(1024);
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let chunks = slice::from_raw_parts_mut(wasm_alloc(cap * 16 * 4) as *mut i32, cap * 16);
    let next_chunk = slice::from_raw_parts_mut(wasm_alloc(cap * 4) as *mut i32, cap);
    let h_bits = slice::from_raw_parts_mut(wasm_alloc((h_sz / 64).max(1) * 8) as *mut u64, (h_sz / 64).max(1));
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 3 * 8) as *mut f64, target.max(1) * 3);
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(TOTAL_CTX * 2) as *mut u16, TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    for v in h_bits.iter_mut() { *v = 0; }
    let cell0 = (step0 as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, n_chunks: 0, head, chunks, next_chunk, bits: h_bits };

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

        let max_bkt2 = (step * 1.16) * (step * 1.16);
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
                let pred_ax = predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h.min(if fast_mode { 9 } else { 14 }), &bi, &bd, out, nor_c, step, fast_mode, usize::MAX);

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

// ============================================================ RSI5 V2: All-Positions-First + Quad5 Geometry Normals + 32-bit Byte-Renorm Range Coder
// Context layout inside V2_TOTAL_CTX (4096 u16s, V2_S_CTX = 48):
//   0..8     : lv0 (pos x,y,z, nor u,v, col r,g,b)  -> 8 * 48 = 384
//   8..52    : sag per level (11 levels * 4 activity buckets = 44 * 48 = 2112) -> ends at 2496
//   52..60   : final nor u,v (2 channels * 4 activity buckets = 8 * 48 = 384)  -> ends at 2880
//   60..72   : final col r,g,b (3 channels * 4 activity buckets = 12 * 48 = 576) -> ends at 3456
//   3456..3632: occ (11 levels * 16 ctx = 176)
//   3632..3640: flags (const_col, etc.)
const V2_SAG_OFF: usize = 8 * V2_S_CTX;
const V2_NOR_OFF: usize = 52 * V2_S_CTX;
const V2_COL_OFF: usize = 60 * V2_S_CTX;
const V2_OCC_OFF: usize = 3456;
const V2_FLG_OFF: usize = 3632;

// Crease-aware deterministic curvature-adaptive parent selector: computes local quadratic MLS
// residual + normal spread (without sheet filtering so sharp 90-deg creases/rims score highest)
// and returns the exact histogram threshold bin keeping the top keep_pct% highest-error parents.
fn compute_adapt_threshold(
    csr: &CsrGrid,
    parent_count: usize,
    out: &[i32],
    nor_c: &[f64],
    q_step: f64,
    keep_pct: usize,
    score_bin: &mut [u16],
) -> u16 {
    let mut bi = [0usize; 20];
    let mut bd = [0.0f64; 20];
    let mut hist = [0u32; 4096];
    for c in 0..parent_count {
        let co = c * 8; let cno = c * 3;
        let klen = csr.knn_excl(c as i32, out[co], out[co + 1], out[co + 2], 14, false, &mut bi, &mut bd);
        let (_, _, _, rms_q) = fit_geo_normal_with_err(
            out[co], out[co + 1], out[co + 2],
            nor_c[cno], nor_c[cno + 1], nor_c[cno + 2],
            klen, &bi, &bd, out, nor_c, q_step, true, false, 0.90, true,
        );
        let mut max_nd = 0.0f64;
        let nx = nor_c[cno]; let ny = nor_c[cno + 1]; let nz = nor_c[cno + 2];
        let lim = klen.min(8);
        for m in 0..lim {
            let no = bi[m] * 3;
            let d = 1.0 - (nx * nor_c[no] + ny * nor_c[no + 1] + nz * nor_c[no + 2]);
            if d > max_nd && d < 1.35 { max_nd = d; }
        }
        let d0 = if klen > 0 { f_sqrt(bd[0]) } else { 0.0 };
        let combined = (rms_q - 0.15 * q_step).max(0.0) + 0.25 * d0 * max_nd;
        let b = (js_round(combined * 32.0).clamp(0, 4095)) as usize;
        score_bin[c] = b as u16;
        hist[b] += 1;
    }
    let want = ((parent_count * keep_pct) / 100).max(1) as u32;
    let mut acc = 0u32;
    for b in (0..4096).rev() {
        acc += hist[b];
        if acc >= want { return b as u16; }
    }
    0
}

unsafe fn decode_rsi5_v2(
    bytes: &[u8],
    hdr0: usize,
    out_recs_ptr: *mut i32,
    out_lv_ends_ptr: *mut i32,
) -> i32 {
    let n_lv = hdr0 & 31;
    let pos_shift = ((hdr0 >> 5) & 15) as u32;
    let nor_shift = ((hdr0 >> 9) & 15) as u32;
    let chroma_adapt = (hdr0 & 0x2000) != 0;
    let fast_mode = (hdr0 & 0x4000) != 0;
    let eff_pos_bits = 16 - pos_shift;
    let nor_geo_only = nor_shift == 15;
    let eff_nor_shift = if nor_geo_only { 6 } else { nor_shift };
    let eff_nor_bits = 16 - eff_nor_shift;
    let p_max = (65535u32 >> pos_shift) as i32;
    let p_half = if pos_shift > 0 { 1i32 << (pos_shift - 1) } else { 0 };
    let n_max = (1i32 << (eff_nor_bits - 1)) - 1;
    let n_half = if eff_nor_shift > 0 { 1i32 << (eff_nor_shift - 1) } else { 0 };
    let q_step = (1u32 << pos_shift) as f64;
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
    while h_sz < n_total * 2 && h_sz < 524288 { h_sz *= 2; }
    let cap = n_total.max(1024);
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let chunks = slice::from_raw_parts_mut(wasm_alloc(cap * 16 * 4) as *mut i32, cap * 16);
    let next_chunk = slice::from_raw_parts_mut(wasm_alloc(cap * 4) as *mut i32, cap);
    let h_bits = slice::from_raw_parts_mut(wasm_alloc((h_sz / 64).max(1) * 8) as *mut u64, (h_sz / 64).max(1));
    let csr_off = slice::from_raw_parts_mut(wasm_alloc((h_sz + 1) * 4) as *mut u32, h_sz + 1);
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1) * 3 * 8) as *mut f64, n_total.max(1) * 3);
    let parent_of = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1) * 4) as *mut u32, n_total.max(1));
    let score_bin = slice::from_raw_parts_mut(wasm_alloc(n_total.max(1) * 2) as *mut u16, n_total.max(1));
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(V2_TOTAL_CTX * 2) as *mut u16, V2_TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    for v in h_bits.iter_mut() { *v = 0; }
    let cell0 = (lv_steps[0] as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, n_chunks: 0, head, chunks, next_chunk, bits: h_bits };

    let mut dec = RangeDecV2::new(bytes, hdr_len, p_buf);
    let mut bi = [0usize; 20];
    let mut bd = [0.0f64; 20];
    let mut written = 0usize;
    let p_init = q_pos(32768, pos_shift, p_half, p_max);
    let (mut p0, mut p1, mut p2) = (p_init, p_init, p_init);
    let mut prev_idx: i32 = -1;

    // 1. Level 0
    for _ in 0..lv0_len {
        if written >= n_total { break; }
        let idx = written; let o = idx * 8; let no = idx * 3;
        let xq = wrap_add(p0, dec.signed(0 * V2_S_CTX), eff_pos_bits, false);
        let yq = wrap_add(p1, dec.signed(1 * V2_S_CTX), eff_pos_bits, false);
        let zq = wrap_add(p2, dec.signed(2 * V2_S_CTX), eff_pos_bits, false);
        let x = dq_pos(xq, pos_shift); let y = dq_pos(yq, pos_shift); let z = dq_pos(zq, pos_shift);
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        parent_of[idx] = if prev_idx >= 0 { prev_idx as u32 } else { 0 };
        let pred = if prev_idx >= 0 {
            let klen = h.knn(x, y, z, 10, 2, &mut bi, &mut bd);
            predict_attrs_subdiv(x, y, z, klen, &bi, &bd, out, nor_c, prev_idx as usize, false, true)
        } else { [0; 5] };
        let qnu = dq_nor(wrap_add(q_nor(pred[0], eff_nor_shift, n_half, n_max), dec.signed(3 * V2_S_CTX), eff_nor_bits, true), eff_nor_shift);
        let qnv = dq_nor(wrap_add(q_nor(pred[1], eff_nor_shift, n_half, n_max), dec.signed(4 * V2_S_CTX), eff_nor_bits, true), eff_nor_shift);
        out[o + 3] = qnu; out[o + 4] = qnv;
        out[o + 5] = wrap_add(pred[2], dec.signed(5 * V2_S_CTX), 8, false);
        out[o + 6] = wrap_add(pred[3], dec.signed(6 * V2_S_CTX), 8, false);
        out[o + 7] = wrap_add(pred[4], dec.signed(7 * V2_S_CTX), 8, false);
        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
        h.insert(idx, x, y, z);
        p0 = xq; p1 = yq; p2 = zq; prev_idx = idx as i32; written += 1;
    }
    lv_ends[0] = written as i32;

    // 2. Geometry Subdivision Phase (single-pass octant-first probe_and_knn + parent-only Hermite slopes!)
    let mut prev_lv_start = 0usize;
    let mut first_adapt_lv = 0usize;
    let k_h = if fast_mode { 9 } else { 14 };
    for li in 1..n_lv {
        if written >= n_total { break; }
        let parent_count = written;
        let step = lv_steps[li] as f64;
        let cell = (js_round(step * if fast_mode { 1.55 } else { 1.80 }) as f64).max(24.0);
        // Update temporary geometry normals for the previous level's points via contiguous CSR grid!
        if !fast_mode && li >= 2 {
            let csr = CsrGrid::build(out, parent_count, cell, csr_off, h.chunks, h.bits);
            let k_inter = 12usize;
            for i in prev_lv_start..parent_count {
                let o = i * 8; let no = i * 3;
                let par = parent_of[i] as usize;
                let pno = par * 3;
                let (rx, ry, rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                let klen = csr.knn_excl(i as i32, out[o], out[o + 1], out[o + 2], k_inter, false, &mut bi, &mut bd);
                let (gnx, gny, gnz) = fit_geo_normal(out[o], out[o + 1], out[o + 2], rx, ry, rz, klen, &bi, &bd, out, nor_c, q_step, true, true);
                nor_c[no] = gnx; nor_c[no + 1] = gny; nor_c[no + 2] = gnz;
                let (gnu, gnv) = oct_enc_i16(gnx, gny, gnz);
                out[o + 3] = gnu; out[o + 4] = gnv;
            }
        }
        let adapt_active = if li >= 2 { dec.bit(V2_FLG_OFF + 1) != 0 } else { false };
        let adapt_thresh = if adapt_active {
            let mut k_pct = 0usize;
            for b in (0..7).rev() { k_pct |= (dec.bypass() as usize) << b; }
            if first_adapt_lv == 0 { first_adapt_lv = li; }
            let base_step = lv_steps[first_adapt_lv - 1] as f64;
            let cell_s = (js_round((step * 2.2).max(base_step * 1.4)) as f64).max(24.0);
            let csr_s = CsrGrid::build(out, parent_count, cell_s, csr_off, h.chunks, h.bits);
            compute_adapt_threshold(&csr_s, parent_count, out, nor_c, q_step, k_pct.max(1), score_bin)
        } else { 0 };
        h.rebuild(out, parent_count, cell);
        prev_lv_start = parent_count;

        let dead_sep = step * eff_min_sep_mul * 0.65;
        let dead_sep2 = dead_sep * dead_sep;
        let dirs = if (li & 1) != 0 { &DIRS_45 } else { &DIRS_0 };
        let ctx_lv = (li - 1).min(N_LV_CTX - 1);
        let sag_lv_off = V2_SAG_OFF + ctx_lv * 4 * V2_S_CTX;
        let occ_lv_off = V2_OCC_OFF + ctx_lv * 16;
        if li >= 2 && ctx_lv > 0 && li - 1 < N_LV_CTX {
            dec.copy_ctx(sag_lv_off, V2_SAG_OFF + (ctx_lv - 1) * 4 * V2_S_CTX, 2 * V2_S_CTX);
            dec.copy_ctx(occ_lv_off, V2_OCC_OFF + (ctx_lv - 1) * 16, 16);
        }
        let mut prev_sag = 0i32;

        let max_bkt2 = (step * 1.16) * (step * 1.16);
        for c in 0..parent_count {
            if written >= n_total { break; }
            if adapt_active && score_bin[c] < adapt_thresh { continue; }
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
                let (d_near2, mut klen_h) = if fast_mode {
                    (h.nearest_d2_early(cand[0], cand[1], cand[2], dead_sep2, max_bkt2), 0usize)
                } else {
                    h.probe_and_knn(cand[0], cand[1], cand[2], dead_sep2, k_h, &mut bi, &mut bd)
                };
                if d_near2 < dead_sep2 { continue; }

                let d_near = f_sqrt(d_near2);
                let dist_bkt = if d_near < step * 0.72 { 0 } else if d_near < step * 0.92 { 1 } else if d_near < step * 1.15 { 2 } else { 3 };
                let occ_ctx = occ_lv_off + dist_bkt * 4 + s;
                if dec.bit(occ_ctx) == 0 { continue; }

                if fast_mode { klen_h = h.knn_oct(cand[0], cand[1], cand[2], k_h, false, &mut bi, &mut bd); }

                let (pred_ax, cnx, cny, cnz) = if fast_mode {
                    predict_height_quad6_and_nor(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h, &bi, out, nor_c, step)
                } else {
                    (predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h, &bi, &bd, out, nor_c, step, false, parent_count), nx, ny, nz)
                };
                let sb = if prev_sag > 3 { 1 } else { 0 };
                let res_sag = dec.signed(sag_lv_off + sb * V2_S_CTX);
                prev_sag = res_sag.abs();
                let ax_q = dq_pos(wrap_add(q_pos(pred_ax, pos_shift, p_half, p_max), res_sag, eff_pos_bits, false), pos_shift);
                let mut cur_p = [0i32; 3];
                cur_p[b_ax] = b_val; cur_p[c_ax] = c_val; cur_p[ax] = ax_q;
                let idx = written; let o = idx * 8; let no = idx * 3;
                out[o] = cur_p[0]; out[o + 1] = cur_p[1]; out[o + 2] = cur_p[2];
                if fast_mode {
                    let (cnu, cnv) = oct_enc_i16(cnx, cny, cnz);
                    out[o + 3] = cnu; out[o + 4] = cnv;
                    nor_c[no] = cnx; nor_c[no + 1] = cny; nor_c[no + 2] = cnz;
                } else {
                    out[o + 3] = par_nu; out[o + 4] = par_nv;
                    nor_c[no] = nx; nor_c[no + 1] = ny; nor_c[no + 2] = nz;
                }
                parent_of[idx] = c as u32;
                h.insert(idx, cur_p[0], cur_p[1], cur_p[2]);
                written += 1;
            }
        }
        lv_ends[li] = written as i32;
    }

    // 3. Final Normal Phase over ALL finest decoded positions via contiguous CSR Grid!
    if written > lv0_len {
        let const_col = dec.bit(V2_FLG_OFF) != 0;
        let base_step = if first_adapt_lv > 0 { lv_steps[first_adapt_lv - 1] as f64 } else { 0.0 };
        let ref_step = (if n_lv >= 2 { lv_steps[n_lv - 2] as f64 } else { lv_steps[0] as f64 }).max(base_step * 0.90);
        let cell_f = (js_round((ref_step * if fast_mode { 1.35 } else { 1.65 }).max(q_step * 24.0)) as f64).max(24.0);
        let csr = CsrGrid::build(out, written, cell_f, csr_off, h.chunks, h.bits);
        let mut prev_nor = 0i32;
        let k_nor = if fast_mode { 12 } else { 18 };

        if fast_mode {
            compute_v2_geo_normals_fast(&csr, lv0_len, out, nor_c, parent_of, q_step, k_nor);
            if !(nor_geo_only && const_col) {
                for i in lv0_len..written {
                    let o = i * 8; let no = i * 3;
                    let pnu = out[o + 3]; let pnv = out[o + 4];
                    if nor_geo_only {
                        let (dnx, dny, dnz) = oct_dec_i16(pnu, pnv);
                        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                    } else {
                        let nb = act_bkt(prev_nor);
                        let dnu = dec.signed(V2_NOR_OFF + nb * V2_S_CTX);
                        let dnv = dec.signed(V2_NOR_OFF + (4 + nb) * V2_S_CTX);
                        prev_nor = dnu.abs() + dnv.abs();
                        let qnu = dq_nor(wrap_add(q_nor(pnu, eff_nor_shift, n_half, n_max), dnu, eff_nor_bits, true), eff_nor_shift);
                        let qnv = dq_nor(wrap_add(q_nor(pnv, eff_nor_shift, n_half, n_max), dnv, eff_nor_bits, true), eff_nor_shift);
                        out[o + 3] = qnu; out[o + 4] = qnv;
                        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                    }
                }
            }
        } else {
            for i in lv0_len..written {
                let o = i * 8; let no = i * 3;
                let x = out[o]; let y = out[o + 1]; let z = out[o + 2];
                let par = parent_of[i] as usize;
                let pno = par * 3;
                let (mut rx, mut ry, mut rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                let klen = csr.knn_excl(i as i32, x, y, z, k_nor, false, &mut bi, &mut bd);
                let (mut sx, mut sy, mut sz) = (rx * 1.5, ry * 1.5, rz * 1.5);
                let (mut n_pos, mut n_neg) = (0usize, 0usize);
                let (mut nx_s, mut ny_s, mut nz_s) = (0.0f64, 0.0f64, 0.0f64);
                let lim_o = klen.min(8);
                for m in 0..lim_o {
                    let jno = bi[m] * 3;
                    let (jx, jy, jz) = (nor_c[jno], nor_c[jno + 1], nor_c[jno + 2]);
                    let d = jx * rx + jy * ry + jz * rz;
                    if d >= 0.35 { if n_pos < 5 { sx += jx; sy += jy; sz += jz; } n_pos += 1; }
                    else if d <= -0.35 { nx_s += jx; ny_s += jy; nz_s += jz; n_neg += 1; }
                }
                if n_pos < 2 && n_neg >= 3 { sx = nx_s; sy = ny_s; sz = nz_s; }
                let sl = f_sqrt(sx * sx + sy * sy + sz * sz);
                if sl > 1e-6 { rx = sx / sl; ry = sy / sl; rz = sz / sl; }
                let (gnx, gny, gnz, _) = fit_geo_normal_with_err(x, y, z, rx, ry, rz, klen, &bi, &bd, out, nor_c, q_step, true, true, 1.50, true);
                let (pnu, pnv) = oct_enc_i16(gnx, gny, gnz);
                if nor_geo_only {
                    out[o + 3] = pnu; out[o + 4] = pnv;
                    let (dnx, dny, dnz) = oct_dec_i16(pnu, pnv);
                    nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                } else {
                    let nb = act_bkt(prev_nor);
                    let dnu = dec.signed(V2_NOR_OFF + nb * V2_S_CTX);
                    let dnv = dec.signed(V2_NOR_OFF + (4 + nb) * V2_S_CTX);
                    prev_nor = dnu.abs() + dnv.abs();
                    let qnu = dq_nor(wrap_add(q_nor(pnu, eff_nor_shift, n_half, n_max), dnu, eff_nor_bits, true), eff_nor_shift);
                    let qnv = dq_nor(wrap_add(q_nor(pnv, eff_nor_shift, n_half, n_max), dnv, eff_nor_bits, true), eff_nor_shift);
                    out[o + 3] = qnu; out[o + 4] = qnv;
                    let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                    nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                }
            }
        }

        // 4. Color Phase: 0 ms/0 bytes if const_col; else level-by-level causal MLS + chroma_adapt!
        if const_col {
            let (cr0, cg0, cb0) = (out[5], out[6], out[7]);
            for i in lv0_len..written {
                let o = i * 8;
                out[o + 5] = cr0; out[o + 6] = cg0; out[o + 7] = cb0;
            }
        } else {
            let (mut s_gg, mut s_rg, mut s_bg) = (64i32, 0i32, 0i32);
            let mut prev_col = 0i32;
            let k_col = if fast_mode { 10 } else { 18 };
            for li in 1..n_lv {
                let st = lv_ends[li - 1] as usize;
                let en = lv_ends[li] as usize;
                if en <= st { continue; }
                let step = lv_steps[li] as f64;
                let cell_c = (js_round(step * if fast_mode { 1.55 } else { 2.00 }) as f64).max(24.0);
                h.rebuild(out, st, cell_c);
                for i in st..en {
                    let o = i * 8; let no = i * 3;
                    let x = out[o]; let y = out[o + 1]; let z = out[o + 2];
                    let par = parent_of[i] as usize;
                    let klen = h.knn(x, y, z, k_col, 1, &mut bi, &mut bd);
                    let pc = predict_col_causal(i, x, y, z, nor_c[no], nor_c[no + 1], nor_c[no + 2], klen, &bi, &bd, out, nor_c, par, fast_mode);
                    let cb_i = if prev_col > 4 { 1 } else { 0 };
                    if chroma_adapt {
                        let a_rg = ((s_rg * 16) / s_gg).clamp(-16, 16);
                        let a_bg = ((s_bg * 16) / s_gg).clamp(-16, 16);
                        let dg = dec.signed(V2_COL_OFF + (4 + cb_i) * V2_S_CTX);
                        let cg = wrap_add(pc[1], dg, 8, false);
                        let pr_adj = clamp_u8(pc[0] + ((a_rg * dg + 8) >> 4));
                        let pb_adj = clamp_u8(pc[2] + ((a_bg * dg + 8) >> 4));
                        let dr = dec.signed(V2_COL_OFF + cb_i * V2_S_CTX);
                        let db = dec.signed(V2_COL_OFF + (8 + cb_i) * V2_S_CTX);
                        let cr = wrap_add(pr_adj, dr, 8, false);
                        let cb = wrap_add(pb_adj, db, 8, false);
                        out[o + 5] = cr; out[o + 6] = cg; out[o + 7] = cb;
                        prev_col = dg.abs() + dr.abs() + db.abs();
                        if dg != 0 {
                            let dr_raw = wrap_sub(cr, pc[0], 8);
                            let db_raw = wrap_sub(cb, pc[2], 8);
                            s_gg += dg * dg; s_rg += dr_raw * dg; s_bg += db_raw * dg;
                            while s_gg > 4096 { s_gg >>= 1; s_rg >>= 1; s_bg >>= 1; }
                        }
                    } else {
                        let dr = dec.signed(V2_COL_OFF + cb_i * V2_S_CTX);
                        let dg = dec.signed(V2_COL_OFF + (4 + cb_i) * V2_S_CTX);
                        let db = dec.signed(V2_COL_OFF + (8 + cb_i) * V2_S_CTX);
                        out[o + 5] = wrap_add(pc[0], dr, 8, false);
                        out[o + 6] = wrap_add(pc[1], dg, 8, false);
                        out[o + 7] = wrap_add(pc[2], db, 8, false);
                        prev_col = dg.abs() + dr.abs() + db.abs();
                    }
                    h.insert(i, x, y, z);
                }
            }
        }
    }

    wasm_reset(mark);
    written as i32
}

unsafe fn encode_rsi5_v2(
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
    let adapt_keep_init = ((n_levels_packed >> 16) & 127).min(95);
    let adapt_base_code = (n_levels_packed >> 23) & 31;
    let adapt_base_is_lv = (n_levels_packed & 0x1000_0000) != 0;
    let adapt_base_pts = if adapt_base_is_lv { 0 } else {
        let pct = if adapt_base_code == 0 { 40 } else { adapt_base_code * 5 };
        (target * pct) / 100
    };
    let eff_pos_bits = 16 - pos_shift;
    let nor_geo_only = nor_shift == 15;
    let eff_nor_shift = if nor_geo_only { 6 } else { nor_shift };
    let eff_nor_bits = 16 - eff_nor_shift;
    let p_max = (65535u32 >> pos_shift) as i32;
    let p_half = if pos_shift > 0 { 1i32 << (pos_shift - 1) } else { 0 };
    let n_max = (1i32 << (eff_nor_bits - 1)) - 1;
    let n_half = if eff_nor_shift > 0 { 1i32 << (eff_nor_shift - 1) } else { 0 };
    let q_step = (1u32 << pos_shift) as f64;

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
    while h_sz < target * 2 && h_sz < 524288 { h_sz *= 2; }
    let cap = target.max(1024);
    let head = slice::from_raw_parts_mut(wasm_alloc(h_sz * 4) as *mut i32, h_sz);
    let chunks = slice::from_raw_parts_mut(wasm_alloc(cap * 16 * 4) as *mut i32, cap * 16);
    let next_chunk = slice::from_raw_parts_mut(wasm_alloc(cap * 4) as *mut i32, cap);
    let h_bits = slice::from_raw_parts_mut(wasm_alloc((h_sz / 64).max(1) * 8) as *mut u64, (h_sz / 64).max(1));
    let csr_off = slice::from_raw_parts_mut(wasm_alloc((h_sz + 1) * 4) as *mut u32, h_sz + 1);
    let nor_c = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 3 * 8) as *mut f64, target.max(1) * 3);
    let parent_of = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 4) as *mut u32, target.max(1));
    let score_bin = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 2) as *mut u16, target.max(1));
    let stash = slice::from_raw_parts_mut(wasm_alloc(target.max(1) * 5 * 4) as *mut i32, target.max(1) * 5);
    let p_buf = slice::from_raw_parts_mut(wasm_alloc(V2_TOTAL_CTX * 2) as *mut u16, V2_TOTAL_CTX);
    for v in head.iter_mut() { *v = -1; }
    for v in h_bits.iter_mut() { *v = 0; }
    let cell0 = (step0 as f64 * 2.5).max(1.0);
    let mut h = SpatialHash { cell: cell0, inv: 1.0 / cell0, mask: (h_sz - 1) as u32, n_chunks: 0, head, chunks, next_chunk, bits: h_bits };

    let body_buf = slice::from_raw_parts_mut(wasm_alloc(out_cap), out_cap);
    let mut enc = RangeEncV2::new(body_buf, p_buf);
    let mut bi = [0usize; 20];
    let mut bd = [0.0f64; 20];
    let mut snap6 = [0i32; 6];
    let (mut b_occ, mut b_sag, mut b_nor, mut b_col) = (0u64, 0u64, 0u64, 0u64);
    let mut written = 0usize;
    let p_init = q_pos(32768, pos_shift, p_half, p_max);
    let (mut p0, mut p1, mut p2) = (p_init, p_init, p_init);
    let mut prev_idx: i32 = -1;

    // 1. Level 0
    let bs0 = enc.cur_bits();
    for k in 0..lv0_len {
        if written >= target { break; }
        let src_o = k * 8; let idx = written; let o = idx * 8; let no = idx * 3;
        let xq = q_pos(lv0_recs[src_o], pos_shift, p_half, p_max);
        let yq = q_pos(lv0_recs[src_o + 1], pos_shift, p_half, p_max);
        let zq = q_pos(lv0_recs[src_o + 2], pos_shift, p_half, p_max);
        enc.signed(0 * V2_S_CTX, wrap_sub(xq, p0, eff_pos_bits));
        enc.signed(1 * V2_S_CTX, wrap_sub(yq, p1, eff_pos_bits));
        enc.signed(2 * V2_S_CTX, wrap_sub(zq, p2, eff_pos_bits));
        let x = dq_pos(xq, pos_shift); let y = dq_pos(yq, pos_shift); let z = dq_pos(zq, pos_shift);
        out[o] = x; out[o + 1] = y; out[o + 2] = z;
        parent_of[idx] = if prev_idx >= 0 { prev_idx as u32 } else { 0 };
        let pred = if prev_idx >= 0 {
            let klen = h.knn(x, y, z, 10, 2, &mut bi, &mut bd);
            predict_attrs_subdiv(x, y, z, klen, &bi, &bd, out, nor_c, prev_idx as usize, false, true)
        } else { [0; 5] };
        let qnu_q = q_nor(lv0_recs[src_o + 3], eff_nor_shift, n_half, n_max);
        let qnv_q = q_nor(lv0_recs[src_o + 4], eff_nor_shift, n_half, n_max);
        enc.signed(3 * V2_S_CTX, wrap_sub(qnu_q, q_nor(pred[0], eff_nor_shift, n_half, n_max), eff_nor_bits));
        enc.signed(4 * V2_S_CTX, wrap_sub(qnv_q, q_nor(pred[1], eff_nor_shift, n_half, n_max), eff_nor_bits));
        enc.signed(5 * V2_S_CTX, wrap_sub(lv0_recs[src_o + 5], pred[2], 8));
        enc.signed(6 * V2_S_CTX, wrap_sub(lv0_recs[src_o + 6], pred[3], 8));
        enc.signed(7 * V2_S_CTX, wrap_sub(lv0_recs[src_o + 7], pred[4], 8));
        let qnu = dq_nor(qnu_q, eff_nor_shift); let qnv = dq_nor(qnv_q, eff_nor_shift);
        out[o + 3] = qnu; out[o + 4] = qnv;
        out[o + 5] = lv0_recs[src_o + 5]; out[o + 6] = lv0_recs[src_o + 6]; out[o + 7] = lv0_recs[src_o + 7];
        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
        h.insert(idx, x, y, z);
        p0 = xq; p1 = yq; p2 = zq; prev_idx = idx as i32; written += 1;
    }
    let b_lv0 = enc.cur_bits() - bs0;
    lv_ends[0] = written as i32;

    // 2. Geometry Subdivision Phase
    let mut used_levels = 1usize;
    let mut prev_lv_start = 0usize;
    let mut first_adapt_lv = 0usize;
    let mut cur_keep_pct = adapt_keep_init;
    let mut all_const_col = true;
    let (cr0, cg0, cb0) = if written > 0 { (out[5], out[6], out[7]) } else { (0, 0, 0) };
    let k_h = if fast_mode { 9 } else { 14 };

    for li in 1..n_levels {
        if written >= target { break; }
        let parent_count = written;
        let step = lv_steps[li] as f64;
        let min_sep = step * eff_min_sep_mul;
        let min_sep2 = min_sep * min_sep;
        let dead_sep = min_sep * 0.65;
        let dead_sep2 = dead_sep * dead_sep;
        let cell = (js_round(step * if fast_mode { 1.55 } else { 1.80 }) as f64).max(24.0);
        if !fast_mode && li >= 2 {
            let csr = CsrGrid::build(out, parent_count, cell, csr_off, h.chunks, h.bits);
            let k_inter = 12usize;
            for i in prev_lv_start..parent_count {
                let o = i * 8; let no = i * 3;
                let par = parent_of[i] as usize;
                let pno = par * 3;
                let (rx, ry, rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                let klen = csr.knn_excl(i as i32, out[o], out[o + 1], out[o + 2], k_inter, false, &mut bi, &mut bd);
                let (gnx, gny, gnz) = fit_geo_normal(out[o], out[o + 1], out[o + 2], rx, ry, rz, klen, &bi, &bd, out, nor_c, q_step, true, true);
                nor_c[no] = gnx; nor_c[no + 1] = gny; nor_c[no + 2] = gnz;
                let (gnu, gnv) = oct_enc_i16(gnx, gny, gnz);
                out[o + 3] = gnu; out[o + 4] = gnv;
            }
        }
        let trigger_adapt = adapt_keep_init > 0 && li >= 2 && (
            if first_adapt_lv > 0 { true }
            else if adapt_base_is_lv { li > adapt_base_code }
            else { parent_count >= adapt_base_pts }
        );
        let adapt_thresh = if li >= 2 {
            let t_occ0 = enc.cur_bits();
            if trigger_adapt {
                enc.bit(V2_FLG_OFF + 1, 1);
                let k_pct = cur_keep_pct.clamp(10, 95);
                for b in (0..7).rev() { enc.bypass(((k_pct >> b) & 1) as u8); }
                b_occ += enc.cur_bits() - t_occ0;
                if first_adapt_lv == 0 { first_adapt_lv = li; }
                cur_keep_pct = ((k_pct * 2) / 3).max(10);
                let base_step = lv_steps[first_adapt_lv - 1] as f64;
                let cell_s = (js_round((step * 2.2).max(base_step * 1.4)) as f64).max(24.0);
                let csr_s = CsrGrid::build(out, parent_count, cell_s, csr_off, h.chunks, h.bits);
                compute_adapt_threshold(&csr_s, parent_count, out, nor_c, q_step, k_pct, score_bin)
            } else {
                enc.bit(V2_FLG_OFF + 1, 0);
                b_occ += enc.cur_bits() - t_occ0;
                0
            }
        } else { 0 };
        h.rebuild(out, parent_count, cell);
        prev_lv_start = parent_count;

        let dirs = if (li & 1) != 0 { &DIRS_45 } else { &DIRS_0 };
        let ctx_lv = (li - 1).min(N_LV_CTX - 1);
        let sag_lv_off = V2_SAG_OFF + ctx_lv * 4 * V2_S_CTX;
        let occ_lv_off = V2_OCC_OFF + ctx_lv * 16;
        if li >= 2 && ctx_lv > 0 && li - 1 < N_LV_CTX {
            enc.copy_ctx(sag_lv_off, V2_SAG_OFF + (ctx_lv - 1) * 4 * V2_S_CTX, 2 * V2_S_CTX);
            enc.copy_ctx(occ_lv_off, V2_OCC_OFF + (ctx_lv - 1) * 16, 16);
        }
        let mut prev_sag = 0i32;

        let max_bkt2 = (step * 1.16) * (step * 1.16);
        for c in 0..parent_count {
            if written >= target { break; }
            if trigger_adapt && score_bin[c] < adapt_thresh { continue; }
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
                let (d_near2, mut klen_h) = if fast_mode {
                    (h.nearest_d2_early(cand[0], cand[1], cand[2], dead_sep2, max_bkt2), 0usize)
                } else {
                    h.probe_and_knn(cand[0], cand[1], cand[2], dead_sep2, k_h, &mut bi, &mut bd)
                };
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

                if fast_mode { klen_h = h.knn_oct(cand[0], cand[1], cand[2], k_h, false, &mut bi, &mut bd); }

                let (pred_ax, cnx, cny, cnz) = if fast_mode {
                    predict_height_quad6_and_nor(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h, &bi, out, nor_c, step)
                } else {
                    (predict_height_tangent_hermite(ax, b_ax, b_val, c_val, pred_ax0, par_nu, par_nv, n_arr, klen_h, &bi, &bd, out, nor_c, step, false, parent_count), nx, ny, nz)
                };
                let ax_qq = q_pos(snap6[0], pos_shift, p_half, p_max);
                let pred_ax_q = q_pos(pred_ax, pos_shift, p_half, p_max);
                let res_sag = wrap_sub(ax_qq, pred_ax_q, eff_pos_bits);
                let sb = if prev_sag > 3 { 1 } else { 0 };
                let t_sag = enc.cur_bits();
                enc.signed(sag_lv_off + sb * V2_S_CTX, res_sag);
                b_sag += enc.cur_bits() - t_sag;
                prev_sag = res_sag.abs();

                let mut cur_p = [0i32; 3];
                cur_p[b_ax] = b_val; cur_p[c_ax] = c_val; cur_p[ax] = dq_pos(ax_qq, pos_shift);
                let idx = written; let o = idx * 8; let no = idx * 3; let so = idx * 5;
                out[o] = cur_p[0]; out[o + 1] = cur_p[1]; out[o + 2] = cur_p[2];
                if fast_mode {
                    let (cnu, cnv) = oct_enc_i16(cnx, cny, cnz);
                    out[o + 3] = cnu; out[o + 4] = cnv;
                    nor_c[no] = cnx; nor_c[no + 1] = cny; nor_c[no + 2] = cnz;
                } else {
                    out[o + 3] = par_nu; out[o + 4] = par_nv;
                    nor_c[no] = nx; nor_c[no + 1] = ny; nor_c[no + 2] = nz;
                }
                parent_of[idx] = c as u32;
                stash[so] = snap6[1]; stash[so + 1] = snap6[2];
                stash[so + 2] = snap6[3]; stash[so + 3] = snap6[4]; stash[so + 4] = snap6[5];
                if snap6[3] != cr0 || snap6[4] != cg0 || snap6[5] != cb0 { all_const_col = false; }
                h.insert(idx, cur_p[0], cur_p[1], cur_p[2]);
                written += 1;
            }
        }
        lv_ends[used_levels] = written as i32;
        used_levels += 1;
    }

    // 3. Final Normal Phase over ALL finest decoded positions via contiguous CSR Grid!
    if written > lv0_len {
        enc.bit(V2_FLG_OFF, if all_const_col { 1 } else { 0 });
        let base_step = if first_adapt_lv > 0 { lv_steps[first_adapt_lv - 1] as f64 } else { 0.0 };
        let ref_step = (if used_levels >= 2 { lv_steps[used_levels - 2] as f64 } else { lv_steps[0] as f64 }).max(base_step * 0.90);
        let cell_f = (js_round((ref_step * if fast_mode { 1.35 } else { 1.65 }).max(q_step * 24.0)) as f64).max(24.0);
        let csr = CsrGrid::build(out, written, cell_f, csr_off, h.chunks, h.bits);
        let mut prev_nor = 0i32;
        let k_nor = if fast_mode { 12 } else { 18 };

        if fast_mode {
            compute_v2_geo_normals_fast(&csr, lv0_len, out, nor_c, parent_of, q_step, k_nor);
            if !(nor_geo_only && all_const_col) {
                for i in lv0_len..written {
                    let o = i * 8; let no = i * 3; let so = i * 5;
                    let pnu = out[o + 3]; let pnv = out[o + 4];
                    if nor_geo_only {
                        let (dnx, dny, dnz) = oct_dec_i16(pnu, pnv);
                        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                    } else {
                        let qnu_q = q_nor(stash[so], eff_nor_shift, n_half, n_max);
                        let qnv_q = q_nor(stash[so + 1], eff_nor_shift, n_half, n_max);
                        let dnu = wrap_sub(qnu_q, q_nor(pnu, eff_nor_shift, n_half, n_max), eff_nor_bits);
                        let dnv = wrap_sub(qnv_q, q_nor(pnv, eff_nor_shift, n_half, n_max), eff_nor_bits);
                        let nb = act_bkt(prev_nor);
                        let t_nor = enc.cur_bits();
                        enc.signed(V2_NOR_OFF + nb * V2_S_CTX, dnu);
                        enc.signed(V2_NOR_OFF + (4 + nb) * V2_S_CTX, dnv);
                        b_nor += enc.cur_bits() - t_nor;
                        prev_nor = dnu.abs() + dnv.abs();
                        let qnu = dq_nor(qnu_q, eff_nor_shift); let qnv = dq_nor(qnv_q, eff_nor_shift);
                        out[o + 3] = qnu; out[o + 4] = qnv;
                        let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                        nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                    }
                }
            }
        } else {
            for i in lv0_len..written {
                let o = i * 8; let no = i * 3; let so = i * 5;
                let x = out[o]; let y = out[o + 1]; let z = out[o + 2];
                let par = parent_of[i] as usize;
                let pno = par * 3;
                let (mut rx, mut ry, mut rz) = (nor_c[pno], nor_c[pno + 1], nor_c[pno + 2]);
                let klen = csr.knn_excl(i as i32, x, y, z, k_nor, false, &mut bi, &mut bd);
                let (mut sx, mut sy, mut sz) = (rx * 1.5, ry * 1.5, rz * 1.5);
                let (mut n_pos, mut n_neg) = (0usize, 0usize);
                let (mut nx_s, mut ny_s, mut nz_s) = (0.0f64, 0.0f64, 0.0f64);
                let lim_o = klen.min(8);
                for m in 0..lim_o {
                    let jno = bi[m] * 3;
                    let (jx, jy, jz) = (nor_c[jno], nor_c[jno + 1], nor_c[jno + 2]);
                    let d = jx * rx + jy * ry + jz * rz;
                    if d >= 0.35 { if n_pos < 5 { sx += jx; sy += jy; sz += jz; } n_pos += 1; }
                    else if d <= -0.35 { nx_s += jx; ny_s += jy; nz_s += jz; n_neg += 1; }
                }
                if n_pos < 2 && n_neg >= 3 { sx = nx_s; sy = ny_s; sz = nz_s; }
                let sl = f_sqrt(sx * sx + sy * sy + sz * sz);
                if sl > 1e-6 { rx = sx / sl; ry = sy / sl; rz = sz / sl; }
                let (gnx, gny, gnz, _) = fit_geo_normal_with_err(x, y, z, rx, ry, rz, klen, &bi, &bd, out, nor_c, q_step, true, true, 1.50, true);
                let (pnu, pnv) = oct_enc_i16(gnx, gny, gnz);
                if nor_geo_only {
                    out[o + 3] = pnu; out[o + 4] = pnv;
                    let (dnx, dny, dnz) = oct_dec_i16(pnu, pnv);
                    nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                } else {
                    let qnu_q = q_nor(stash[so], eff_nor_shift, n_half, n_max);
                    let qnv_q = q_nor(stash[so + 1], eff_nor_shift, n_half, n_max);
                    let dnu = wrap_sub(qnu_q, q_nor(pnu, eff_nor_shift, n_half, n_max), eff_nor_bits);
                    let dnv = wrap_sub(qnv_q, q_nor(pnv, eff_nor_shift, n_half, n_max), eff_nor_bits);
                    let nb = act_bkt(prev_nor);
                    let t_nor = enc.cur_bits();
                    enc.signed(V2_NOR_OFF + nb * V2_S_CTX, dnu);
                    enc.signed(V2_NOR_OFF + (4 + nb) * V2_S_CTX, dnv);
                    b_nor += enc.cur_bits() - t_nor;
                    prev_nor = dnu.abs() + dnv.abs();
                    let qnu = dq_nor(qnu_q, eff_nor_shift); let qnv = dq_nor(qnv_q, eff_nor_shift);
                    out[o + 3] = qnu; out[o + 4] = qnv;
                    let (dnx, dny, dnz) = oct_dec_i16(qnu, qnv);
                    nor_c[no] = dnx; nor_c[no + 1] = dny; nor_c[no + 2] = dnz;
                }
            }
        }

        // 4. Color Phase: 0 ms/0 bytes if all_const_col; else level-by-level causal MLS + chroma_adapt!
        if all_const_col {
            for i in lv0_len..written {
                let o = i * 8;
                out[o + 5] = cr0; out[o + 6] = cg0; out[o + 7] = cb0;
            }
        } else {
            let (mut s_gg, mut s_rg, mut s_bg) = (64i32, 0i32, 0i32);
            let mut prev_col = 0i32;
            let k_col = if fast_mode { 10 } else { 18 };
            for li in 1..used_levels {
                let st = lv_ends[li - 1] as usize;
                let en = lv_ends[li] as usize;
                if en <= st { continue; }
                let step = lv_steps[li] as f64;
                let cell_c = (js_round(step * if fast_mode { 1.55 } else { 2.00 }) as f64).max(24.0);
                h.rebuild(out, st, cell_c);
                for i in st..en {
                    let o = i * 8; let no = i * 3; let so = i * 5;
                    let x = out[o]; let y = out[o + 1]; let z = out[o + 2];
                    let par = parent_of[i] as usize;
                    let klen = h.knn(x, y, z, k_col, 1, &mut bi, &mut bd);
                    let pc = predict_col_causal(i, x, y, z, nor_c[no], nor_c[no + 1], nor_c[no + 2], klen, &bi, &bd, out, nor_c, par, fast_mode);
                    let cb_i = if prev_col > 4 { 1 } else { 0 };
                    let a_rg = ((s_rg * 16) / s_gg).clamp(-16, 16);
                    let a_bg = ((s_bg * 16) / s_gg).clamp(-16, 16);
                    let tr = stash[so + 2]; let tg = stash[so + 3]; let tb = stash[so + 4];
                    let dg = wrap_sub(tg, pc[1], 8);
                    let pr_adj = clamp_u8(pc[0] + ((a_rg * dg + 8) >> 4));
                    let pb_adj = clamp_u8(pc[2] + ((a_bg * dg + 8) >> 4));
                    let dr = wrap_sub(tr, pr_adj, 8);
                    let db = wrap_sub(tb, pb_adj, 8);
                    let t_col = enc.cur_bits();
                    enc.signed(V2_COL_OFF + (4 + cb_i) * V2_S_CTX, dg);
                    enc.signed(V2_COL_OFF + cb_i * V2_S_CTX, dr);
                    enc.signed(V2_COL_OFF + (8 + cb_i) * V2_S_CTX, db);
                    b_col += enc.cur_bits() - t_col;
                    out[o + 5] = tr; out[o + 6] = tg; out[o + 7] = tb;
                    prev_col = dg.abs() + dr.abs() + db.abs();
                    if dg != 0 {
                        let dr_raw = wrap_sub(tr, pc[0], 8);
                        let db_raw = wrap_sub(tb, pc[2], 8);
                        s_gg += dg * dg; s_rg += dr_raw * dg; s_bg += db_raw * dg;
                        while s_gg > 4096 { s_gg >>= 1; s_rg >>= 1; s_bg >>= 1; }
                    }
                    h.insert(i, x, y, z);
                }
            }
        }
    }

    let body_len = enc.finish();
    let hdr_len = 10 + used_levels * 2;
    let out_bytes = slice::from_raw_parts_mut(out_bytes_ptr, hdr_len + body_len);
    write_u16_le(out_bytes, 0, ((used_levels & 31) | (((pos_shift as usize) & 15) << 5) | (((nor_shift as usize) & 15) << 9) | 0x2000 | if fast_mode { 0x4000 } else { 0 } | 0x8000) as u16);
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
