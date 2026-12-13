//! Deterministic test memory profiles, exact CPython MT19937 RNG, CRC-32, SHA-1, SHA-512,
//! matching ps2decomp/testmem.py bit-for-bit.

use crate::emu::{EmuError, Machine, Memory};
use crate::model::{FuncInfo, Layout};

pub const POOL_SIZE: usize = 16;
pub const SMALL_LIMIT: u32 = 16;
pub const NULL_PAGE: u32 = 0x1000;
pub const CALLER_FRAME: usize = 0x400;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Profile {
    Mixed = 0,
    Noise = 1,
    Small = 2,
    Pointers = 3,
    Forward = 4,
    ForwardMixed = 5,
    Zero = 6,
    ZeroSelf = 7,
    SelfAddr = 8,
}

pub const PROFILES: [Profile; 9] = [
    Profile::Mixed,
    Profile::Noise,
    Profile::Small,
    Profile::Pointers,
    Profile::Forward,
    Profile::ForwardMixed,
    Profile::Zero,
    Profile::ZeroSelf,
    Profile::SelfAddr,
];

impl Profile {
    pub fn name(self) -> &'static str {
        match self {
            Profile::Mixed => "mixed",
            Profile::Noise => "noise",
            Profile::Small => "small",
            Profile::Pointers => "pointers",
            Profile::Forward => "forward",
            Profile::ForwardMixed => "forward-mixed",
            Profile::Zero => "zero",
            Profile::ZeroSelf => "zero-self",
            Profile::SelfAddr => "self",
        }
    }
}

/// Standard IEEE CRC-32 matching Python zlib.crc32.
pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

/// Standard SHA-1 matching Python hashlib.sha1.
pub struct Sha1 {
    h: [u32; 5],
    buf: [u8; 64],
    buf_len: usize,
    total_len: u64,
}

impl Sha1 {
    pub fn new() -> Self {
        Sha1 {
            h: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476, 0xC3D2_E1F0],
            buf: [0; 64],
            buf_len: 0,
            total_len: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_len += data.len() as u64;
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 80];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([block[4 * i], block[4 * i + 1], block[4 * i + 2], block[4 * i + 3]]);
        }
        for i in 16..80 {
            w[i] = (w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]).rotate_left(1);
        }
        let [mut a, mut b, mut c, mut d, mut e] = self.h;
        for i in 0..80 {
            let (f, k) = match i {
                0..=19 => ((b & c) | ((!b) & d), 0x5A82_7999u32),
                20..=39 => (b ^ c ^ d, 0x6ED9_EBA1u32),
                40..=59 => ((b & c) | (b & d) | (c & d), 0x8F1B_BCDC),
                _ => (b ^ c ^ d, 0xCA62_C1D6),
            };
            let temp = a.rotate_left(5).wrapping_add(f).wrapping_add(e).wrapping_add(k).wrapping_add(w[i]);
            e = d;
            d = c;
            c = b.rotate_left(30);
            b = a;
            a = temp;
        }
        self.h[0] = self.h[0].wrapping_add(a);
        self.h[1] = self.h[1].wrapping_add(b);
        self.h[2] = self.h[2].wrapping_add(c);
        self.h[3] = self.h[3].wrapping_add(d);
        self.h[4] = self.h[4].wrapping_add(e);
    }

    pub fn finalize(mut self) -> [u8; 20] {
        let bit_len = self.total_len * 8;
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = 64 - self.buf_len;
            self.update(&[0u8; 64][..pad]);
        }
        let pad = 56 - self.buf_len;
        self.update(&[0u8; 56][..pad]);
        self.update(&bit_len.to_be_bytes());
        let mut out = [0u8; 20];
        for i in 0..5 {
            out[4 * i..4 * i + 4].copy_from_slice(&self.h[i].to_be_bytes());
        }
        out
    }
}

/// Standard SHA-512 for CPython 3.x random.Random.seed(str).
fn sha512(data: &[u8]) -> [u8; 64] {
    const K: [u64; 80] = [
        0x428a2f98d728ae22, 0x7137449123ef65cd, 0xb5c0fbcfec4d3b2f, 0xe9b5dba58189dbbc,
        0x3956c25bf348b538, 0x59f111f1b605d019, 0x923f82a4af194f9b, 0xab1c5ed5da6d8118,
        0xd807aa98a3030242, 0x12835b0145706fbe, 0x243185be4ee4b28c, 0x550c7dc3d5ffb4e2,
        0x72be5d74f27b896f, 0x80deb1fe3b1696b1, 0x9bdc06a725c71235, 0xc19bf174cf692694,
        0xe49b69c19ef14ad2, 0xefbe4786384f25e3, 0x0fc19dc68b8cd5b5, 0x240ca1cc77ac9c65,
        0x2de92c6f592b0275, 0x4a7484aa6ea6e483, 0x5cb0a9dcbd41fbd4, 0x76f988da831153b5,
        0x983e5152ee66dfab, 0xa831c66d2db43210, 0xb00327c898fb213f, 0xbf597fc7beef0ee4,
        0xc6e00bf33da88fc2, 0xd5a79147930aa725, 0x06ca6351e003826f, 0x142929670a0e6e70,
        0x27b70a8546d22ffc, 0x2e1b21385c26c926, 0x4d2c6dfc5ac42aed, 0x53380d139d95b3df,
        0x650a73548baf63de, 0x766a0abb3c77b2a8, 0x81c2c92e47edaee6, 0x92722c851482353b,
        0xa2bfe8a14cf10364, 0xa81a664bbc423001, 0xc24b8b70d0f89791, 0xc76c51a30654be30,
        0xd192e819d6ef5218, 0xd69906245565a910, 0xf40e35855771202a, 0x106aa07032bbd1b8,
        0x19a4c116b8d2d0c8, 0x1e376c085141ab53, 0x2748774cdf8eeb99, 0x34b0bcb5e19b48a8,
        0x391c0cb3c5c95a63, 0x4ed8aa4ae3418acb, 0x5b9cca4f7763e373, 0x682e6ff3d6b2b8a3,
        0x748f82ee5defb2fc, 0x78a5636f43172f60, 0x84c87814a1f0ab72, 0x8cc702081a6439ec,
        0x90befffa23631e28, 0xa4506cebde82bde9, 0xbef9a3f7b2c67915, 0xc67178f2e372532b,
        0xca273eceea26619c, 0xd186b8c721c0c207, 0xeada7dd6cde0eb1e, 0xf57d4f7fee6ed178,
        0x06f067aa72176fba, 0x0a637dc5a2c898a6, 0x113f9804bef90dae, 0x1b710b35131c471b,
        0x28db77f523047d84, 0x32caab7b40c72493, 0x3c9ebe0a15c9bebc, 0x431d67c49c100d4c,
        0x4cc5d4becb3e42b6, 0x597f299cfc657e2a, 0x5fcb6fab3ad6faec, 0x6c44198c4a475817,
    ];
    let mut h: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1,
        0x510e527fade682d1, 0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    let mut msg = data.to_vec();
    let bit_len = (data.len() as u128) * 8;
    msg.push(0x80);
    while (msg.len() % 128) != 112 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in msg.chunks_exact(128) {
        let mut w = [0u64; 80];
        for i in 0..16 {
            w[i] = u64::from_be_bytes(chunk[8 * i..8 * i + 8].try_into().unwrap());
        }
        for i in 16..80 {
            let s0 = w[i - 15].rotate_right(1) ^ w[i - 15].rotate_right(8) ^ (w[i - 15] >> 7);
            let s1 = w[i - 2].rotate_right(19) ^ w[i - 2].rotate_right(61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..80 {
            let s1 = e.rotate_right(14) ^ e.rotate_right(18) ^ e.rotate_right(41);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh.wrapping_add(s1).wrapping_add(ch).wrapping_add(K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(28) ^ a.rotate_right(34) ^ a.rotate_right(39);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g; g = f; f = e; e = d.wrapping_add(t1);
            d = c; c = b; b = a; a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a); h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c); h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e); h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g); h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 64];
    for i in 0..8 {
        out[8 * i..8 * i + 8].copy_from_slice(&h[i].to_be_bytes());
    }
    out
}

/// Exact CPython 3.x Mersenne Twister (`random.Random`).
pub struct PyRandom {
    mt: [u32; 624],
    index: usize,
}

impl PyRandom {
    fn init_genrand(s: u32) -> Self {
        let mut mt = [0u32; 624];
        mt[0] = s;
        for mti in 1..624 {
            mt[mti] = 1812433253u32
                .wrapping_mul(mt[mti - 1] ^ (mt[mti - 1] >> 30))
                .wrapping_add(mti as u32);
        }
        PyRandom { mt, index: 624 }
    }

    fn init_by_array(key: &[u32]) -> Self {
        let mut rng = Self::init_genrand(19650218);
        let mut i: usize = 1;
        let mut j: usize = 0;
        let key_len = key.len();
        let mut k = if 624 > key_len { 624 } else { key_len };
        while k > 0 {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1664525)))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= 624 {
                rng.mt[0] = rng.mt[623];
                i = 1;
            }
            if j >= key_len {
                j = 0;
            }
            k -= 1;
        }
        for _ in 0..623 {
            rng.mt[i] = (rng.mt[i]
                ^ ((rng.mt[i - 1] ^ (rng.mt[i - 1] >> 30)).wrapping_mul(1566083941)))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= 624 {
                rng.mt[0] = rng.mt[623];
                i = 1;
            }
        }
        rng.mt[0] = 0x8000_0000;
        rng
    }

    /// Matches Python `random.Random(seed)` for non-negative u64 integer seeds.
    pub fn from_u64(seed: u64) -> Self {
        let lo = seed as u32;
        let hi = (seed >> 32) as u32;
        if hi == 0 {
            Self::init_by_array(&[lo])
        } else {
            Self::init_by_array(&[lo, hi])
        }
    }

    /// Matches Python `random.Random(s)` (version=2) for ASCII/UTF-8 string seeds.
    pub fn from_str(s: &str) -> Self {
        let bytes = s.as_bytes();
        let hash = sha512(bytes);
        let mut combined = Vec::with_capacity(bytes.len() + 64);
        combined.extend_from_slice(bytes);
        combined.extend_from_slice(&hash);
        // Python: a = int.from_bytes(a + sha512(a).digest(), 'big'), then split into LE u32 words
        let mut words = Vec::with_capacity((combined.len() + 3) / 4);
        let mut idx = combined.len();
        while idx > 0 {
            let start = idx.saturating_sub(4);
            let mut w = 0u32;
            for &b in &combined[start..idx] {
                w = (w << 8) | (b as u32);
            }
            words.push(w);
            idx = start;
        }
        while words.len() > 1 && *words.last().unwrap() == 0 {
            words.pop();
        }
        if words.is_empty() {
            words.push(0);
        }
        Self::init_by_array(&words)
    }

    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.index >= 624 {
            const MATRIX_A: u32 = 0x9908_B0DF;
            const UPPER_MASK: u32 = 0x8000_0000;
            const LOWER_MASK: u32 = 0x7FFF_FFFF;
            for kk in 0..227 {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk + 397] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            for kk in 227..623 {
                let y = (self.mt[kk] & UPPER_MASK) | (self.mt[kk + 1] & LOWER_MASK);
                self.mt[kk] = self.mt[kk - 227] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            }
            let y = (self.mt[623] & UPPER_MASK) | (self.mt[0] & LOWER_MASK);
            self.mt[623] = self.mt[396] ^ (y >> 1) ^ if y & 1 != 0 { MATRIX_A } else { 0 };
            self.index = 0;
        }
        let mut y = self.mt[self.index];
        self.index += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9D2C_5680;
        y ^= (y << 15) & 0xEFC6_0000;
        y ^= y >> 18;
        y
    }

    #[inline]
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        debug_assert!(k > 0 && k <= 32);
        self.next_u32() >> (32 - k)
    }

    /// Matches Python `Random._randbelow_with_getrandbits(n)` for n > 0.
    #[inline]
    pub fn randbelow(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let k = 32 - n.leading_zeros();
        loop {
            let r = self.getrandbits(k);
            if r < n {
                return r;
            }
        }
    }

    /// Matches Python `Random.randrange(start, stop, step)`.
    #[inline]
    pub fn randrange_step(&mut self, start: u32, stop: u32, step: u32) -> u32 {
        let width = stop - start;
        let n = (width + step - 1) / step;
        start + step * self.randbelow(n)
    }

    /// Matches Python `Random.random()`.
    #[inline]
    pub fn random(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as u64;
        let b = (self.next_u32() >> 6) as u64;
        ((a * 67108864 + b) as f64) * (1.0 / 9007199254740992.0)
    }

    #[inline]
    pub fn uniform(&mut self, a: f64, b: f64) -> f64 {
        a + (b - a) * self.random()
    }
}

const FLOAT_CASES: [f64; 8] = [0.0, 1.0, -1.0, 0.5, 2.0, -0.25, 100.0, 3.5];

pub fn float_bits(rng: &mut PyRandom) -> u64 {
    let value = if rng.random() < 0.5 {
        FLOAT_CASES[rng.randbelow(FLOAT_CASES.len() as u32) as usize]
    } else {
        rng.uniform(-1000.0, 1000.0)
    };
    (value as f32).to_bits() as u64
}

pub fn arguments(rng: &mut PyRandom, layout: &Layout) -> [u64; 16] {
    let mut out = [0u64; 16];
    let half = layout.scratch_size / 2;
    for i in 0..8 {
        out[i] = (layout.scratch + rng.randrange_step(0, half, 16)) as u64;
    }
    for i in 0..8 {
        out[8 + i] = float_bits(rng);
    }
    out
}

pub fn build_profile(kind: Profile, seed: u64, layout: &Layout) -> Vec<u8> {
    let key_seed = ((crc32(kind.name().as_bytes()) as u64) << 16) ^ seed;
    let mut rng = PyRandom::from_u64(key_seed);
    let scratch = layout.scratch;
    let scratch_size = layout.scratch_size;
    let count = (scratch_size / 4) as usize;
    let mut out = Vec::with_capacity(scratch_size as usize);

    let pointer = |r: &mut PyRandom| -> u32 {
        scratch + r.randrange_step(0, scratch_size - 0x100, 16)
    };

    for i in 0..count {
        let w: u32 = match kind {
            Profile::Noise => rng.getrandbits(32),
            Profile::Small => rng.randbelow(SMALL_LIMIT),
            Profile::Pointers => pointer(&mut rng),
            Profile::Mixed => {
                if i % 2 == 0 { pointer(&mut rng) } else { rng.randbelow(SMALL_LIMIT) }
            }
            Profile::Forward | Profile::ForwardMixed => {
                if kind == Profile::ForwardMixed && i % 2 == 1 {
                    rng.randbelow(SMALL_LIMIT)
                } else {
                    let address = scratch + 4 * (i as u32);
                    if rng.random() < 0.25 || address + 0x200 >= scratch + scratch_size - 0x100 {
                        0
                    } else {
                        (address + rng.randrange_step(16, 0x200, 1)) & !15
                    }
                }
            }
            Profile::Zero => 0,
            Profile::ZeroSelf => if i % 2 == 0 { scratch + 4 * (i as u32) } else { 0 },
            Profile::SelfAddr => scratch + 4 * (i as u32),
        };
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Shared pool of precomputed scratch buffers for all 9 profiles × 16 seeds.
pub struct ProfilePool {
    buffers: [[Vec<u8>; POOL_SIZE]; 9],
}

impl ProfilePool {
    pub fn new(layout: &Layout) -> Self {
        let buffers = std::array::from_fn(|p_idx| {
            let profile = PROFILES[p_idx];
            std::array::from_fn(|seed| build_profile(profile, seed as u64, layout))
        });
        ProfilePool { buffers }
    }

    #[inline]
    pub fn get(&self, profile: Profile, seed: u64) -> &[u8] {
        &self.buffers[profile as usize][(seed as usize) % POOL_SIZE]
    }
}

pub fn page_contents(page: u32, layout: &Layout) -> Vec<u8> {
    let seed = (crc32(&page.to_le_bytes()) ^ 0x9A6E) as u64;
    let mut rng = PyRandom::from_u64(seed);
    let scratch = layout.scratch;
    let size = layout.scratch_size;
    let count = 0x1000 / 4;
    let mut out = Vec::with_capacity(0x1000);
    for i in 0..count {
        let w = if i % 2 == 0 {
            scratch + rng.randrange_step(0, size - 0x100, 16)
        } else {
            rng.randbelow(SMALL_LIMIT)
        };
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

pub fn fill_caller_frame(memory: &mut Memory, layout: &Layout) {
    let words = CALLER_FRAME / 4;
    let mut buf = Vec::with_capacity(CALLER_FRAME);
    for _ in 0..words {
        buf.extend_from_slice(&layout.return_sentinel.to_le_bytes());
    }
    let _ = memory.write(layout.stack_top, &buf);
}

pub fn seed_global_pointers(memory: &mut Memory, addresses: &[u32], layout: &Layout) -> usize {
    let mut sorted = addresses.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut seeded = 0;
    let half = layout.scratch_size / 2;
    for addr in sorted {
        let Ok(v) = memory.read_int(addr, 4, false) else { continue };
        if v != 0 {
            continue;
        }
        let block = addr & !15;
        let offset = (crc32(&block.to_le_bytes()) % half) & !15;
        let _ = memory.write_int(addr, (layout.scratch + offset) as u64, 4);
        seeded += 1;
    }
    seeded
}

pub fn discover_null_pointers(
    machine: &mut Machine,
    functions: &[FuncInfo],
    spans: &[(u32, u32)],
    pool: &ProfilePool,
    base: u32,
    budget: i64,
    attempts: usize,
) -> Vec<u32> {
    let layout = machine.layout;
    let scratch = layout.scratch;
    let scratch_low = scratch;
    let scratch_high = scratch + layout.scratch_size;
    let mem_end = machine.memory.base.wrapping_add(machine.memory.size as u32);

    let is_global = |address: u32| -> bool {
        if !(base <= address && address < mem_end) {
            return false;
        }
        if scratch_low <= address && address < scratch_high {
            return false;
        }
        let idx = spans.partition_point(|&(s, _)| s <= address);
        if idx == 0 {
            return true;
        }
        address >= spans[idx - 1].1
    };

    let mut seeded = Vec::new();
    machine.memory.watch_zero = true;
    for func in functions {
        let mut rng = PyRandom::from_u64(func.addr as u64);
        let args = arguments(&mut rng, &layout);
        for _ in 0..attempts {
            machine.memory.end_journal();
            let _ = machine.memory.write(scratch, pool.get(Profile::Pointers, func.addr as u64));
            machine.memory.begin_journal();
            machine.memory.last_zero_read = None;
            let fault_addr = match machine.call(func.addr, &args, budget, None) {
                Err(EmuError::MemoryFault { addr, .. }) => Some(addr),
                _ => None,
            };
            let source = machine.memory.last_zero_read;
            let sp = machine.get(29) as u32;
            machine.memory.rollback();
            machine.memory.end_journal();
            let Some(faddr) = fault_addr else { break };
            let Some(src) = source else { break };
            if faddr >= NULL_PAGE || src >= sp || !is_global(src) {
                break;
            }
            if seed_global_pointers(&mut machine.memory, &[src], &layout) > 0 {
                seeded.push(src);
            }
        }
    }
    machine.memory.watch_zero = false;
    machine.memory.last_zero_read = None;
    seeded
}
