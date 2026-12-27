//! Pure-Rust, zero-dependency decoder for Tam (`.z3`) compressed embedding lookup tables.
//!
//! Supports all three documented formats from `ngocchau-ai/tam`:
//! - `ZTAB3` (4-state trellis, FP16 scale per block, 64-point Walsh-Hadamard transform)
//! - `ZTAB4` (256-state trellis, 4-bit indexed FP32 scale, 1–2 groups)
//! - `ZTAB5` (256-state trellis, row-normalized integer rows, no transform or scale)
//!
//! Every header check fails cleanly with [`ZError`] instead of panicking or exiting.

#![forbid(unsafe_code)]

use std::fmt;

/// Fixed 128-element sign pattern applied after the Walsh-Hadamard transform (`ZTAB3`/`ZTAB4`).
const SIGN: [f32; 128] = [
    1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0,
    -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, -1.0,
    1.0, -1.0, -1.0, -1.0, 1.0, 1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0,
    -1.0, -1.0, 1.0, -1.0, -1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0,
    1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0, -1.0,
];

/// Four-state trellis transitions for `ZTAB3`.
const NEXT3: [[usize; 2]; 4] = [[0, 2], [2, 0], [1, 3], [3, 1]];

const FREQ_SUM: usize = 16384;
const HEAD3_SIZE: usize = 272;
const HEAD4_SIZE: usize = 440;
const HEAD5_SIZE: usize = 160;
const MAX_GHEAD: u64 = 1 << 20;
const MAX_ROWS: u64 = 1u64 << 40;
const CHECK_CHUNK: usize = 1 << 20;

/// Format version of a `.z3` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Version {
    Ztab3,
    Ztab4,
    Ztab5,
}

/// Errors returned when parsing or reading a `.z3` table.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ZError {
    /// Input does not match a recognized `.z3` magic header or is too short for the header.
    NotATableFile,
    /// Header fields fail validation (frequency sum, bounds, group counts, GGUF magic, scales).
    DamagedHeader(&'static str),
    /// Backing slice length does not match the size advertised by the header.
    IncompleteFile { expected: u64, actual: u64 },
    /// Requested row index is out of bounds.
    RowOutOfRange { row: u64, rows: u64 },
    /// Output slice is shorter than the table row width.
    BufferTooSmall { needed: usize, actual: usize },
}

impl fmt::Display for ZError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotATableFile => write!(f, "not a .z3 table file"),
            Self::DamagedHeader(msg) => write!(f, "damaged table header: {msg}"),
            Self::IncompleteFile { expected, actual } => {
                write!(f, "incomplete table file: expected {expected} bytes, got {actual}")
            }
            Self::RowOutOfRange { row, rows } => {
                write!(f, "row index {row} out of range (table has {rows} rows)")
            }
            Self::BufferTooSmall { needed, actual } => {
                write!(f, "output buffer too small: need {needed}, got {actual}")
            }
        }
    }
}

impl std::error::Error for ZError {}

#[inline]
fn next4(state: usize, bit: usize) -> usize {
    (state >> 1) ^ if (state & 1) != 0 { 0xA6 } else { 0 } ^ if bit != 0 { 0x79 } else { 0 }
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(b, off))
}

#[inline]
fn fp16_to_fp32(h: u16) -> f32 {
    let s = u32::from(h & 0x8000) << 16;
    let mut e = i32::from((h >> 10) & 31);
    let mut m = u32::from(h & 1023);
    let f = if e == 31 {
        s | 0x7F80_0000 | (m << 13)
    } else if e != 0 {
        s | (((e + 112) as u32) << 23) | (m << 13)
    } else if m == 0 {
        s
    } else {
        e = 1;
        while (m & 1024) == 0 {
            m <<= 1;
            e -= 1;
        }
        s | (((e + 112) as u32) << 23) | ((m & 1023) << 13)
    };
    f32::from_bits(f)
}

#[inline]
fn hadamard64(a: &mut [f32]) {
    let mut h = 1usize;
    while h < 64 {
        let step = h << 1;
        let mut i = 0usize;
        while i < 64 {
            for j in i..i + h {
                let u = a[j];
                let v = a[j + h];
                a[j] = u + v;
                a[j + h] = u - v;
            }
            i += step;
        }
        h = step;
    }
    for x in a.iter_mut().take(64) {
        *x *= 0.125;
    }
}

#[inline]
fn fp32_to_bf16_rne(x: f32) -> u16 {
    let u = x.to_bits();
    let rounded = u.wrapping_add(0x7fffu32.wrapping_add((u >> 16) & 1));
    (rounded >> 16) as u16
}

struct Tab3 {
    freq: [[u16; 31]; 4],
    cum: [[u32; 31]; 4],
    look: Box<[[u8; FREQ_SUM]; 4]>,
    block_bytes: usize,
}

impl Tab3 {
    fn from_header(buf: &[u8]) -> Result<Self, ZError> {
        let s = read_u32_le(buf, 8) as usize;
        let mut freq = [[0u16; 31]; 4];
        let mut cum = [[0u32; 31]; 4];
        let mut look = Box::new([[0u8; FREQ_SUM]; 4]);
        let mut off = 24usize;
        for st in 0..4 {
            let mut c = 0u32;
            for y in 0..31 {
                let fv = read_u16_le(buf, off);
                off += 2;
                if fv == 0 {
                    return Err(ZError::DamagedHeader("zero frequency in ZTAB3"));
                }
                freq[st][y] = fv;
                cum[st][y] = c;
                let end = c.checked_add(u32::from(fv)).ok_or(ZError::DamagedHeader("freq overflow"))?;
                if end as usize > FREQ_SUM {
                    return Err(ZError::DamagedHeader("ZTAB3 frequency sum exceeds 16384"));
                }
                for slot in &mut look[st][c as usize..end as usize] {
                    *slot = y as u8;
                }
                c = end;
            }
            if c as usize != FREQ_SUM {
                return Err(ZError::DamagedHeader("ZTAB3 frequency sum != 16384"));
            }
        }
        Ok(Self { freq, cum, look, block_bytes: s })
    }

    fn decode(&self, block: &[u8], y: &mut [f32; 128]) {
        let scale = fp16_to_fp32(read_u16_le(block, 0));
        let q = &block[2..];
        let s = self.block_bytes;
        let mut pos = 0usize;
        let mut next = || {
            let v = if pos < s { u64::from(q[pos]) } else { 0 };
            pos += 1;
            v
        };
        let mut range = u64::MAX;
        let mut code = 0u64;
        for _ in 0..8 {
            code = (code << 8) | next();
        }
        let mut state = 0usize;
        for slot in y.iter_mut() {
            let r = range >> 14;
            let v = (code / r).min((FREQ_SUM - 1) as u64) as usize;
            let i = self.look[state][v] as usize;
            code = code.wrapping_sub(r * self.cum[state][i] as u64);
            range = r * u64::from(self.freq[state][i]);
            while range < (1u64 << 56) {
                code = (code << 8) | next();
                range <<= 8;
            }
            let k = i as i32 - 15;
            let adj = if state >= 2 { k.signum() } else { 0 };
            *slot = (2 * k - adj) as f32;
            state = NEXT3[state][(k & 1) as usize];
        }
        hadamard64(&mut y[..64]);
        hadamard64(&mut y[64..]);
        for j in 0..128 {
            y[j] *= scale * SIGN[j];
        }
    }
}

struct Tab256 {
    freq: [[u16; 32]; 2],
    cum: [[u32; 32]; 2],
    look: Box<[[u8; FREQ_SUM]; 2]>,
    scale: [f32; 16],
    rows: u64,
    block_bytes: usize,
}

impl Tab256 {
    fn from_freq_bytes(buf: &[u8], freq_off: usize, scale: [f32; 16], rows: u64, block_bytes: usize) -> Result<Self, ZError> {
        let mut freq = [[0u16; 32]; 2];
        let mut cum = [[0u32; 32]; 2];
        let mut look = Box::new([[0u8; FREQ_SUM]; 2]);
        let mut off = freq_off;
        for q in 0..2 {
            let mut c = 0u32;
            for y in 0..32 {
                let fv = read_u16_le(buf, off);
                off += 2;
                freq[q][y] = fv;
                cum[q][y] = c;
                let end = c.checked_add(u32::from(fv)).ok_or(ZError::DamagedHeader("freq overflow"))?;
                if end as usize > FREQ_SUM {
                    return Err(ZError::DamagedHeader("frequency sum exceeds 16384"));
                }
                for slot in &mut look[q][c as usize..end as usize] {
                    *slot = y as u8;
                }
                c = end;
            }
            if c as usize != FREQ_SUM {
                return Err(ZError::DamagedHeader("frequency sum != 16384"));
            }
        }
        Ok(Self { freq, cum, look, scale, rows, block_bytes })
    }

    fn decode_ztab4(&self, block: &[u8], y: &mut [f32; 128]) {
        let s = self.block_bytes;
        let mut pos = 0usize;
        let mut next = || {
            let v = if pos < s { u64::from(block[pos]) } else { 0 };
            pos += 1;
            v
        };
        let mut range = 1u64 << 60;
        let mut code = 0u64;
        for _ in 0..8 {
            code = (code << 8) | next();
        }
        let scale = self.scale[(code >> 60) as usize];
        code &= (1u64 << 60) - 1;
        let mut state = 0usize;
        for slot in y.iter_mut() {
            let q = state & 1;
            let r = range >> 14;
            let v = (code / r).min((FREQ_SUM - 1) as u64) as usize;
            let i = self.look[q][v] as usize;
            code = code.wrapping_sub(r * self.cum[q][i] as u64);
            range = r * u64::from(self.freq[q][i]);
            while range < (1u64 << 56) {
                code = (code << 8) | next();
                range <<= 8;
            }
            *slot = (2 * (i as i32 - 16) + q as i32) as f32;
            state = next4(state, i & 1);
        }
        hadamard64(&mut y[..64]);
        hadamard64(&mut y[64..]);
        for j in 0..128 {
            y[j] *= scale * SIGN[j];
        }
    }

    fn decode_ztab5(&self, block: &[u8], width: usize, y: &mut [f32]) {
        let s = self.block_bytes;
        let mut pos = 0usize;
        let mut next = || {
            let v = if pos < s { u64::from(block[pos]) } else { 0 };
            pos += 1;
            v
        };
        let mut range = u64::MAX;
        let mut code = 0u64;
        for _ in 0..8 {
            code = (code << 8) | next();
        }
        let mut state = 0usize;
        for slot in y.iter_mut().take(width) {
            let q = state & 1;
            let r = range >> 14;
            let v = (code / r).min((FREQ_SUM - 1) as u64) as usize;
            let i = self.look[q][v] as usize;
            code = code.wrapping_sub(r * self.cum[q][i] as u64);
            range = r * u64::from(self.freq[q][i]);
            while range < (1u64 << 56) {
                code = (code << 8) | next();
                range <<= 8;
            }
            *slot = (2 * (i as i32 - 16) + q as i32) as f32;
            state = next4(state, i & 1);
        }
    }
}

enum Decoder {
    V3(Box<Tab3>),
    V4 { groups: Vec<Tab256> },
    V5(Box<Tab256>),
}

/// Borrowed reader over a `.z3` file stored in memory (or `mmap`).
pub struct ZTable<'a> {
    data: &'a [u8],
    version: Version,
    decoder: Decoder,
    hsize: usize,
    ghead: u64,
    start: usize,
    rows: u64,
    width: usize,
    vsize: u64,
}

impl<'a> ZTable<'a> {
    /// Parse and validate a `.z3` table (`ZTAB3`, `ZTAB4`, or `ZTAB5`).
    pub fn open(data: &'a [u8]) -> Result<Self, ZError> {
        if data.len() < 8 {
            return Err(ZError::NotATableFile);
        }
        if &data[0..8] == b"ZTAB4\0\0\0" {
            return Self::open4(data);
        }
        if &data[0..8] == b"ZTAB5\0\0\0" {
            return Self::open5(data);
        }
        if data.len() < HEAD3_SIZE || &data[0..6] != b"ZTAB3\0" {
            return Err(ZError::NotATableFile);
        }
        let s = read_u32_le(data, 8) as u64;
        let ghead = u64::from(read_u32_le(data, 12));
        let rows = read_u64_le(data, 16);
        if !(16..=158).contains(&s) || !(24..=MAX_GHEAD).contains(&ghead) || rows == 0 || rows > MAX_ROWS {
            return Err(ZError::DamagedHeader("ZTAB3 bounds invalid"));
        }
        let body = rows.checked_mul(s + 2).ok_or(ZError::DamagedHeader("ZTAB3 size overflow"))?;
        let start = (HEAD3_SIZE as u64).checked_add(ghead).ok_or(ZError::DamagedHeader("ZTAB3 offset overflow"))?;
        let expected = start.checked_add(body).ok_or(ZError::DamagedHeader("ZTAB3 total overflow"))?;
        if data.len() as u64 != expected {
            return Err(ZError::IncompleteFile { expected, actual: data.len() as u64 });
        }
        if &data[HEAD3_SIZE..HEAD3_SIZE + 4] != b"GGUF" {
            return Err(ZError::DamagedHeader("missing GGUF magic"));
        }
        let tab = Tab3::from_header(data)?;
        let vsize = ghead + rows * 256;
        Ok(Self {
            data,
            version: Version::Ztab3,
            decoder: Decoder::V3(Box::new(tab)),
            hsize: HEAD3_SIZE,
            ghead,
            start: start as usize,
            rows,
            width: 128,
            vsize,
        })
    }

    fn open4(data: &'a [u8]) -> Result<Self, ZError> {
        if data.len() < HEAD4_SIZE {
            return Err(ZError::NotATableFile);
        }
        let ngroups = read_u32_le(data, 8) as usize;
        let ghead = u64::from(read_u32_le(data, 12));
        let rows = read_u64_le(data, 16);
        if !(1..=2).contains(&ngroups) || !(24..=MAX_GHEAD).contains(&ghead) || rows == 0 || rows > MAX_ROWS {
            return Err(ZError::DamagedHeader("ZTAB4 bounds invalid"));
        }
        let mut total_rows = 0u64;
        let mut body = 0u64;
        let mut groups = Vec::with_capacity(ngroups);
        for i in 0..ngroups {
            let base = 24 + i * 208;
            let g_rows = read_u64_le(data, base);
            let g_s = read_u32_le(data, base + 8) as usize;
            if !(16..=160).contains(&g_s) || g_rows == 0 || g_rows > rows {
                return Err(ZError::DamagedHeader("ZTAB4 group bounds invalid"));
            }
            let mut scale = [0.0f32; 16];
            for (k, sc) in scale.iter_mut().enumerate() {
                let x = read_f32_le(data, base + 16 + k * 4);
                if !(x > 0.0 && x < 1e6) {
                    return Err(ZError::DamagedHeader("ZTAB4 scale out of range"));
                }
                *sc = x;
            }
            groups.push(Tab256::from_freq_bytes(data, base + 80, scale, g_rows, g_s)?);
            total_rows = total_rows.checked_add(g_rows).ok_or(ZError::DamagedHeader("ZTAB4 rows overflow"))?;
            let g_bytes = g_rows.checked_mul(g_s as u64).ok_or(ZError::DamagedHeader("ZTAB4 group size overflow"))?;
            body = body.checked_add(g_bytes).ok_or(ZError::DamagedHeader("ZTAB4 body overflow"))?;
        }
        if total_rows != rows {
            return Err(ZError::DamagedHeader("ZTAB4 group row sum mismatch"));
        }
        let start = (HEAD4_SIZE as u64).checked_add(ghead).ok_or(ZError::DamagedHeader("ZTAB4 offset overflow"))?;
        let expected = start.checked_add(body).ok_or(ZError::DamagedHeader("ZTAB4 total overflow"))?;
        if data.len() as u64 != expected {
            return Err(ZError::IncompleteFile { expected, actual: data.len() as u64 });
        }
        if &data[HEAD4_SIZE..HEAD4_SIZE + 4] != b"GGUF" {
            return Err(ZError::DamagedHeader("missing GGUF magic"));
        }
        let vsize = ghead + rows * 256;
        Ok(Self {
            data,
            version: Version::Ztab4,
            decoder: Decoder::V4 { groups },
            hsize: HEAD4_SIZE,
            ghead,
            start: start as usize,
            rows,
            width: 128,
            vsize,
        })
    }

    fn open5(data: &'a [u8]) -> Result<Self, ZError> {
        if data.len() < HEAD5_SIZE {
            return Err(ZError::NotATableFile);
        }
        let width = read_u32_le(data, 8) as usize;
        let s = read_u32_le(data, 12) as usize;
        let ghead = u64::from(read_u32_le(data, 16));
        let zero = read_u32_le(data, 20);
        let rows = read_u64_le(data, 24);
        if !(16..=128).contains(&width)
            || !(8..=160).contains(&s)
            || !(24..=MAX_GHEAD).contains(&ghead)
            || zero != 0
            || rows == 0
            || rows > MAX_ROWS
        {
            return Err(ZError::DamagedHeader("ZTAB5 bounds invalid"));
        }
        let tab = Tab256::from_freq_bytes(data, 32, [1.0; 16], rows, s)?;
        let body = rows.checked_mul(s as u64).ok_or(ZError::DamagedHeader("ZTAB5 body overflow"))?;
        let start = (HEAD5_SIZE as u64).checked_add(ghead).ok_or(ZError::DamagedHeader("ZTAB5 offset overflow"))?;
        let expected = start.checked_add(body).ok_or(ZError::DamagedHeader("ZTAB5 total overflow"))?;
        if data.len() as u64 != expected {
            return Err(ZError::IncompleteFile { expected, actual: data.len() as u64 });
        }
        if &data[HEAD5_SIZE..HEAD5_SIZE + 4] != b"GGUF" {
            return Err(ZError::DamagedHeader("missing GGUF magic"));
        }
        let vsize = ghead + rows * (width as u64) * 2;
        Ok(Self {
            data,
            version: Version::Ztab5,
            decoder: Decoder::V5(Box::new(tab)),
            hsize: HEAD5_SIZE,
            ghead,
            start: start as usize,
            rows,
            width,
            vsize,
        })
    }

    /// Format version (`ZTAB3`, `ZTAB4`, or `ZTAB5`).
    pub fn version(&self) -> Version {
        self.version
    }

    /// Number of compressed rows/blocks in the table.
    pub fn rows(&self) -> u64 {
        self.rows
    }

    /// Number of float values per decoded row (`128` for `ZTAB3`/`ZTAB4`, `16..=128` for `ZTAB5`).
    pub fn width(&self) -> usize {
        self.width
    }

    /// Size of the virtual uncompressed BF16 GGUF file in bytes.
    pub fn virtual_size(&self) -> u64 {
        self.vsize
    }

    /// Decode a single row into `out` (`out.len() >= self.width()`).
    pub fn decode_row(&self, row: u64, out: &mut [f32]) -> Result<(), ZError> {
        if row >= self.rows {
            return Err(ZError::RowOutOfRange { row, rows: self.rows });
        }
        if out.len() < self.width {
            return Err(ZError::BufferTooSmall { needed: self.width, actual: out.len() });
        }
        match &self.decoder {
            Decoder::V3(tab) => {
                let stride = tab.block_bytes + 2;
                let off = self.start + (row as usize) * stride;
                let mut tmp = [0.0f32; 128];
                tab.decode(&self.data[off..off + stride], &mut tmp);
                out[..128].copy_from_slice(&tmp);
            }
            Decoder::V4 { groups } => {
                let g0 = &groups[0];
                let mut tmp = [0.0f32; 128];
                if row < g0.rows {
                    let off = self.start + (row as usize) * g0.block_bytes;
                    g0.decode_ztab4(&self.data[off..off + g0.block_bytes], &mut tmp);
                } else {
                    let g1 = &groups[1];
                    let off = self.start + (g0.rows as usize) * g0.block_bytes + ((row - g0.rows) as usize) * g1.block_bytes;
                    g1.decode_ztab4(&self.data[off..off + g1.block_bytes], &mut tmp);
                }
                out[..128].copy_from_slice(&tmp);
            }
            Decoder::V5(tab) => {
                let off = self.start + (row as usize) * tab.block_bytes;
                tab.decode_ztab5(&self.data[off..off + tab.block_bytes], self.width, &mut out[..self.width]);
            }
        }
        Ok(())
    }

    /// Read byte range `[off, off + dst.len())` of the virtual uncompressed BF16 GGUF file.
    /// Returns bytes written (truncated at `virtual_size()`).
    pub fn read_virtual(&self, mut off: u64, mut dst: &mut [u8]) -> Result<usize, ZError> {
        if off >= self.vsize || dst.is_empty() {
            return Ok(0);
        }
        let max_len = (self.vsize - off).min(dst.len() as u64) as usize;
        dst = &mut dst[..max_len];
        let mut written = 0usize;
        let row_bytes = self.width * 2;
        while !dst.is_empty() {
            let n = if off < self.ghead {
                let take = (self.ghead - off).min(dst.len() as u64) as usize;
                let src_off = self.hsize + off as usize;
                dst[..take].copy_from_slice(&self.data[src_off..src_off + take]);
                take
            } else {
                let p = off - self.ghead;
                let r = p / (row_bytes as u64);
                let i = (p % (row_bytes as u64)) as usize;
                let take = dst.len().min(row_bytes - i);
                let mut y = [0.0f32; 128];
                self.decode_row(r, &mut y[..self.width])?;
                let mut raw = [0u8; 256];
                for j in 0..self.width {
                    let b = fp32_to_bf16_rne(y[j]).to_le_bytes();
                    raw[j * 2] = b[0];
                    raw[j * 2 + 1] = b[1];
                }
                dst[..take].copy_from_slice(&raw[i..i + take]);
                take
            };
            off += n as u64;
            written += n;
            let rest = &mut dst[n..];
            dst = rest;
        }
        Ok(written)
    }

    /// Compute the exact 64-bit fingerprint defined by `ZTable::check` in `ngocchau-ai/tam`.
    pub fn fingerprint(&self) -> Result<u64, ZError> {
        let n_chunks = self.vsize.div_ceil(CHECK_CHUNK as u64);
        let mut sum = 0u64;
        let mut buf = vec![0u8; CHECK_CHUNK];
        for i in 0..n_chunks {
            let chunk_off = i * (CHECK_CHUNK as u64);
            let len = (self.vsize - chunk_off).min(CHECK_CHUNK as u64) as usize;
            buf.fill(0);
            self.read_virtual(chunk_off, &mut buf[..len])?;
            let mut h = 1_469_598_103_934_665_603u64 ^ i;
            for chunk in buf.chunks_exact(8) {
                let x = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                h = (h ^ x).wrapping_mul(1_099_511_628_211);
                h ^= h >> 29;
            }
            sum = sum.wrapping_add(h);
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_and_bad_magic() {
        assert_eq!(ZTable::open(&[]).err(), Some(ZError::NotATableFile));
        assert_eq!(ZTable::open(b"NOT_Z3_FILE_AT_ALL").err(), Some(ZError::NotATableFile));
    }

    #[test]
    fn fp16_handles_special_values() {
        assert_eq!(fp16_to_fp32(0x0000), 0.0);
        assert_eq!(fp16_to_fp32(0x3C00), 1.0);
        assert_eq!(fp16_to_fp32(0xBC00), -1.0);
        assert!(fp16_to_fp32(0x7C00).is_infinite());
        assert!(fp16_to_fp32(0x7E00).is_nan());
    }

    #[test]
    fn bf16_round_nearest_even() {
        assert_eq!(fp32_to_bf16_rne(1.0), 0x3F80);
        assert_eq!(fp32_to_bf16_rne(-2.0), 0xC000);
        // Exact halfway with even LSB rounds down; odd LSB rounds up.
        assert_eq!(fp32_to_bf16_rne(f32::from_bits(0x3F80_8000)), 0x3F80);
        assert_eq!(fp32_to_bf16_rne(f32::from_bits(0x3F81_8000)), 0x3F82);
    }
}
