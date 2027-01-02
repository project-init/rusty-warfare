//! Pure-Rust PNG sprite payload validation during Pass-3 mod baking.
//!
//! Enforces canonical mod-sprite limits shared with `rw-render`
//! ([`MAX_MOD_PNG_FILE_BYTES`], [`MAX_MOD_PNG_DIM`], [`MAX_MOD_PNG_DECODED_BYTES`]),
//! PNG signature, chunk framing & IEEE CRC-32 integrity, IHDR fields, PNG spec §5.4
//! critical-chunk rejection, `PLTE` color-type / bit-depth rules, consecutive `IDAT`
//! chunk ordering, and bounded RFC 1950 (zlib) + RFC 1951 (DEFLATE) decompression with
//! Adler-32 and scanline-filter verification.

use std::fs::File;
use std::io::Read;
use std::path::Path;

use rw_types::{MAX_MOD_PNG_DECODED_BYTES, MAX_MOD_PNG_DIM, MAX_MOD_PNG_FILE_BYTES};

use crate::ModError;

/// Standard 8-byte PNG signature.
const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Size of the DEFLATE LZ77 sliding window (32 KiB).
const WINDOW_SIZE: usize = 32_768;
const WINDOW_MASK: usize = WINDOW_SIZE - 1;
const MAX_HUFF_BITS: usize = 15;
const FAST_BITS: usize = 9;
const FAST_SIZE: usize = 1 << FAST_BITS;
const FAST_MASK: u64 = (FAST_SIZE as u64) - 1;

const CL_ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];

const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];

pub(crate) fn validate_file(path: &Path, kind: &str) -> Result<(), ModError> {
    let mut bytes = Vec::new();
    File::open(path)
        .and_then(|file| {
            file.take(MAX_MOD_PNG_FILE_BYTES + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|err| ModError::Io {
            path: path.to_owned(),
            message: err.to_string(),
        })?;
    validate_bytes(&bytes).map_err(|message| ModError::InvalidValue {
        context: format!("{kind} '{}'", path.display()),
        message: format!("invalid PNG: {message}"),
    })
}

fn be_u32(bytes: &[u8]) -> u32 {
    u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn crc32_ieee(chunk_type: &[u8], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFF_u32;
    for &byte in chunk_type.iter().chain(data.iter()) {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

fn valid_color_and_depth(color_type: u8, bit_depth: u8) -> bool {
    matches!(
        (color_type, bit_depth),
        (0, 1 | 2 | 4 | 8 | 16) | (2 | 4 | 6, 8 | 16) | (3, 1 | 2 | 4 | 8)
    )
}

fn channels_for_color_type(color_type: u8) -> usize {
    match color_type {
        2 => 3,
        4 => 2,
        6 => 4,
        _ => 1,
    }
}

#[derive(Copy, Clone)]
struct IhdrInfo {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    interlace: u8,
}

fn parse_ihdr(data: &[u8]) -> Result<IhdrInfo, &'static str> {
    if data.len() != 13 {
        return Err("IHDR chunk must be 13 bytes");
    }
    let width = be_u32(&data[0..4]);
    let height = be_u32(&data[4..8]);
    if !(1..=MAX_MOD_PNG_DIM).contains(&width) || !(1..=MAX_MOD_PNG_DIM).contains(&height) {
        return Err("dimensions must be within 1..=2048");
    }
    let decoded_rgba = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(4))
        .ok_or("decoded RGBA size overflow")?;
    if decoded_rgba > MAX_MOD_PNG_DECODED_BYTES {
        return Err("decoded RGBA buffer exceeds 16 MiB");
    }
    let bit_depth = data[8];
    let color_type = data[9];
    let compression = data[10];
    let filter = data[11];
    let interlace = data[12];
    if !valid_color_and_depth(color_type, bit_depth) {
        return Err("unsupported PNG color type or bit depth");
    }
    if compression != 0 || filter != 0 || interlace > 1 {
        return Err("invalid IHDR compression, filter, or interlace method");
    }
    Ok(IhdrInfo {
        width,
        height,
        bit_depth,
        color_type,
        interlace,
    })
}

fn validate_bytes(bytes: &[u8]) -> Result<(), &'static str> {
    if bytes.len() as u64 > MAX_MOD_PNG_FILE_BYTES {
        return Err("file exceeds 8 MiB");
    }
    let Some(mut rest) = bytes.strip_prefix(&PNG_SIGNATURE) else {
        return Err("expected PNG signature");
    };

    let mut ihdr: Option<IhdrInfo> = None;
    let mut seen_plte = false;
    let mut seen_idat = false;
    let mut idat_finished = false;
    let mut idat_stream = Vec::new();
    let mut seen_iend = false;

    while !rest.is_empty() {
        if seen_iend {
            return Err("trailing data after IEND chunk");
        }
        let (header, after_header) = rest.split_at_checked(8).ok_or("truncated chunk header")?;
        let chunk_len = be_u32(&header[0..4]);
        if chunk_len > 0x7FFF_FFFF {
            return Err("chunk length exceeds PNG specification limit");
        }
        let chunk_type = &header[4..8];
        let data_len = chunk_len as usize;
        let (data, after_data) = after_header
            .split_at_checked(data_len)
            .ok_or("truncated chunk data")?;
        let (crc_bytes, tail) = after_data
            .split_at_checked(4)
            .ok_or("truncated chunk CRC")?;
        let expected_crc = be_u32(crc_bytes);
        if crc32_ieee(chunk_type, data) != expected_crc {
            return Err("chunk CRC mismatch");
        }

        if let Some(info) = ihdr {
            if seen_idat && chunk_type != b"IDAT" {
                idat_finished = true;
            }
            match chunk_type {
                b"IHDR" => return Err("duplicate IHDR chunk"),
                b"PLTE" => {
                    if info.color_type == 0 || info.color_type == 4 {
                        return Err("PLTE chunk is forbidden for grayscale PNG");
                    }
                    if seen_plte || seen_idat {
                        return Err("duplicate or misordered PLTE chunk");
                    }
                    if data.is_empty() || data.len() > 768 || !data.len().is_multiple_of(3) {
                        return Err("invalid PLTE chunk length");
                    }
                    if info.color_type == 3 {
                        let entries = data.len() / 3;
                        let max_entries = 1_usize << u32::from(info.bit_depth);
                        if entries > max_entries {
                            return Err("PLTE entry count exceeds bit depth capacity");
                        }
                    }
                    seen_plte = true;
                }
                b"IDAT" => {
                    if idat_finished {
                        return Err("non-consecutive IDAT chunks");
                    }
                    seen_idat = true;
                    idat_stream.extend_from_slice(data);
                }
                b"IEND" => {
                    if !data.is_empty() {
                        return Err("IEND chunk must be empty");
                    }
                    seen_iend = true;
                }
                _ => {
                    // PNG spec §5.4: bit 5 of the first chunk-type byte is the ancillary bit
                    // (`0` = critical, `1` = ancillary). Unrecognized critical chunks MUST be
                    // rejected (matching the renderer's `png` decoder), while ancillary chunks
                    // (e.g. `tEXt`, `iTXt`, `pHYs`, `gAMA`, `sRGB`, `tRNS`) are safely skipped.
                    if (chunk_type[0] & 0x20) == 0 {
                        return Err("unrecognized critical PNG chunk");
                    }
                }
            }
        } else {
            if chunk_type != b"IHDR" {
                return Err("first chunk must be IHDR");
            }
            ihdr = Some(parse_ihdr(data)?);
        }
        rest = tail;
    }

    let Some(info) = ihdr else {
        return Err("missing IHDR chunk");
    };
    if info.color_type == 3 && !seen_plte {
        return Err("indexed PNG missing required PLTE chunk");
    }
    if !seen_idat || idat_stream.is_empty() {
        return Err("missing or empty IDAT image data");
    }
    if !seen_iend {
        return Err("missing IEND chunk");
    }

    validate_zlib_idat(&idat_stream, info)
}

#[derive(Copy, Clone, Default)]
struct PassLayout {
    row_stride: usize,
    rows: usize,
}

fn build_pass_layouts(info: IhdrInfo) -> Result<([PassLayout; 7], usize, usize), &'static str> {
    let bpp = channels_for_color_type(info.color_type) * usize::from(info.bit_depth);
    let mut passes = [PassLayout::default(); 7];
    let mut pass_count = 0usize;
    let mut total_bytes = 0usize;

    let mut push_pass = |pw: u32, ph: u32| -> Result<(), &'static str> {
        if pw == 0 || ph == 0 {
            return Ok(());
        }
        let row_bits = (pw as usize)
            .checked_mul(bpp)
            .ok_or("scanline size overflow")?;
        let row_stride = row_bits
            .div_ceil(8)
            .checked_add(1)
            .ok_or("scanline size overflow")?;
        let pass_bytes = row_stride
            .checked_mul(ph as usize)
            .ok_or("scanline size overflow")?;
        total_bytes = total_bytes
            .checked_add(pass_bytes)
            .ok_or("scanline size overflow")?;
        passes[pass_count] = PassLayout {
            row_stride,
            rows: ph as usize,
        };
        pass_count += 1;
        Ok(())
    };

    if info.interlace == 0 {
        push_pass(info.width, info.height)?;
    } else {
        const ADAM7: [(u32, u32, u32, u32); 7] = [
            (0, 0, 8, 8),
            (4, 0, 8, 8),
            (0, 4, 4, 8),
            (2, 0, 4, 4),
            (0, 2, 2, 4),
            (1, 0, 2, 2),
            (0, 1, 1, 2),
        ];
        for (x0, y0, dx, dy) in ADAM7 {
            let pw = if info.width > x0 {
                (info.width - x0).div_ceil(dx)
            } else {
                0
            };
            let ph = if info.height > y0 {
                (info.height - y0).div_ceil(dy)
            } else {
                0
            };
            push_pass(pw, ph)?;
        }
    }

    Ok((passes, pass_count, total_bytes))
}

struct InflateSink {
    window: Vec<u8>,
    passes: [PassLayout; 7],
    pass_count: usize,
    pass_idx: usize,
    row_idx: usize,
    col_idx: usize,
    emitted: usize,
    expected_total: usize,
    adler_s1: u32,
    adler_s2: u32,
}

impl InflateSink {
    fn new(passes: [PassLayout; 7], pass_count: usize, expected_total: usize) -> Self {
        Self {
            window: vec![0_u8; WINDOW_SIZE],
            passes,
            pass_count,
            pass_idx: 0,
            row_idx: 0,
            col_idx: 0,
            emitted: 0,
            expected_total,
            adler_s1: 1,
            adler_s2: 0,
        }
    }

    #[inline]
    fn push_byte(&mut self, byte: u8) -> Result<(), &'static str> {
        if self.emitted >= self.expected_total {
            return Err("IDAT decompressed data exceeds image dimensions");
        }
        if self.col_idx == 0 && byte > 4 {
            return Err("invalid PNG scanline filter type");
        }
        self.window[self.emitted & WINDOW_MASK] = byte;
        self.emitted += 1;

        self.adler_s1 += u32::from(byte);
        if self.adler_s1 >= 65_521 {
            self.adler_s1 -= 65_521;
        }
        self.adler_s2 += self.adler_s1;
        if self.adler_s2 >= 65_521 {
            self.adler_s2 -= 65_521;
        }

        self.col_idx += 1;
        let pass = self.passes[self.pass_idx];
        if self.col_idx == pass.row_stride {
            self.col_idx = 0;
            self.row_idx += 1;
            if self.row_idx == pass.rows && self.pass_idx + 1 < self.pass_count {
                self.row_idx = 0;
                self.pass_idx += 1;
            }
        }
        Ok(())
    }

    fn copy_match(&mut self, dist: usize, len: usize) -> Result<(), &'static str> {
        if dist == 0 || dist > self.emitted || dist > WINDOW_SIZE {
            return Err("invalid DEFLATE back-reference distance");
        }
        if self.emitted.saturating_add(len) > self.expected_total {
            return Err("IDAT decompressed data exceeds image dimensions");
        }
        for _ in 0..len {
            let src = self.window[(self.emitted - dist) & WINDOW_MASK];
            self.push_byte(src)?;
        }
        Ok(())
    }

    fn adler32(&self) -> u32 {
        (self.adler_s2 << 16) | self.adler_s1
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    buf: u64,
    bits: u32,
}

impl<'a> BitReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            buf: 0,
            bits: 0,
        }
    }

    #[inline]
    fn refill(&mut self) {
        while self.bits <= 56 && self.pos < self.data.len() {
            self.buf |= u64::from(self.data[self.pos]) << self.bits;
            self.pos += 1;
            self.bits += 8;
        }
    }

    #[inline]
    fn read_bits(&mut self, n: u32) -> Result<u32, &'static str> {
        if n == 0 {
            return Ok(0);
        }
        if self.bits < n {
            self.refill();
            if self.bits < n {
                return Err("truncated DEFLATE bitstream");
            }
        }
        let mask = (1_u64 << n) - 1;
        #[expect(clippy::cast_possible_truncation, reason = "n <= 16")]
        let val = (self.buf & mask) as u32;
        self.buf >>= n;
        self.bits -= n;
        Ok(val)
    }

    fn align_to_byte(&mut self) {
        let drop_bits = self.bits & 7;
        self.buf >>= drop_bits;
        self.bits -= drop_bits;
    }

    fn read_aligned_bytes(&mut self, len: usize) -> Result<&'a [u8], &'static str> {
        self.align_to_byte();
        let buffered_bytes = (self.bits / 8) as usize;
        self.pos -= buffered_bytes;
        self.buf = 0;
        self.bits = 0;
        let end = self
            .pos
            .checked_add(len)
            .ok_or("truncated DEFLATE stored block")?;
        let slice = self
            .data
            .get(self.pos..end)
            .ok_or("truncated DEFLATE stored block")?;
        self.pos = end;
        Ok(slice)
    }

    fn read_adler32(&mut self) -> Result<u32, &'static str> {
        let tail = self.read_aligned_bytes(4)?;
        Ok(be_u32(tail))
    }
}

struct HuffmanTable {
    /// Fast lookup table for codes up to `FAST_BITS` (9 bits):
    /// `0` = slow path / invalid; otherwise `(symbol << 4) | code_len`.
    fast: [u16; FAST_SIZE],
    /// Number of symbols for each bit length `1..=15`.
    counts: [u16; MAX_HUFF_BITS + 1],
    /// Canonical symbols sorted by `(bit_length, symbol)`.
    symbols: Vec<u16>,
}

impl HuffmanTable {
    fn build(lengths: &[u8], allow_empty: bool) -> Result<Self, &'static str> {
        let mut counts = [0_u16; MAX_HUFF_BITS + 1];
        let mut total_syms = 0usize;
        for &len in lengths {
            let l = usize::from(len);
            if l > MAX_HUFF_BITS {
                return Err("invalid Huffman code length");
            }
            if l > 0 {
                counts[l] = counts[l]
                    .checked_add(1)
                    .ok_or("invalid Huffman code table")?;
                total_syms += 1;
            }
        }
        if total_syms == 0 {
            if allow_empty {
                return Ok(Self {
                    fast: [0; FAST_SIZE],
                    counts,
                    symbols: Vec::new(),
                });
            }
            return Err("empty Huffman code table");
        }

        // Check for oversubscribed or incomplete Huffman tree.
        let mut left: i32 = 1;
        for &c in &counts[1..=MAX_HUFF_BITS] {
            left = (left << 1) - i32::from(c);
            if left < 0 {
                return Err("oversubscribed Huffman code table");
            }
        }
        if left > 0 && !(total_syms == 1 && counts[1] == 1) {
            return Err("incomplete Huffman code table");
        }

        let mut offsets = [0_usize; MAX_HUFF_BITS + 1];
        let mut acc = 0usize;
        for bits in 1..=MAX_HUFF_BITS {
            offsets[bits] = acc;
            acc += usize::from(counts[bits]);
        }

        let mut symbols = vec![0_u16; total_syms];
        let mut write_pos = offsets;
        for (sym, &len) in lengths.iter().enumerate() {
            let l = usize::from(len);
            if l > 0 {
                symbols[write_pos[l]] = u16::try_from(sym).map_err(|_| "invalid Huffman symbol")?;
                write_pos[l] += 1;
            }
        }

        let mut fast = [0_u16; FAST_SIZE];
        let mut code = 0_u32;
        for bits in 1..=FAST_BITS {
            let start = offsets[bits];
            let count = usize::from(counts[bits]);
            for &sym in &symbols[start..start + count] {
                let rev = reverse_bits(code, bits);
                let step = 1_usize << bits;
                let entry = (sym << 4) | u16::try_from(bits).unwrap_or(0);
                let mut idx = rev;
                while idx < FAST_SIZE {
                    fast[idx] = entry;
                    idx += step;
                }
                code += 1;
            }
            code <<= 1;
        }

        Ok(Self {
            fast,
            counts,
            symbols,
        })
    }

    #[inline]
    fn decode(&self, br: &mut BitReader<'_>) -> Result<u16, &'static str> {
        if self.symbols.is_empty() {
            return Err("DEFLATE symbol decoded from empty Huffman table");
        }
        if br.bits < 15 {
            br.refill();
        }
        if br.bits >= 1 {
            let idx = usize::try_from(br.buf & FAST_MASK).unwrap_or(0);
            let entry = self.fast[idx];
            if entry != 0 {
                let len = u32::from(entry & 0x0F);
                if br.bits >= len {
                    br.buf >>= len;
                    br.bits -= len;
                    return Ok(entry >> 4);
                }
            }
        }

        // Slow path for 10..=15 bit codes or end-of-stream short codes.
        let mut code = 0_i32;
        let mut first = 0_i32;
        let mut index = 0_usize;
        for bits in 1..=MAX_HUFF_BITS {
            let bit = br.read_bits(1)?;
            code |= i32::try_from(bit).unwrap_or(0);
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let sym_idx = index + usize::try_from(code - first).unwrap_or(0);
                return self
                    .symbols
                    .get(sym_idx)
                    .copied()
                    .ok_or("invalid DEFLATE Huffman symbol");
            }
            index += usize::from(self.counts[bits]);
            first = (first + count) << 1;
            code <<= 1;
        }
        Err("invalid DEFLATE Huffman code")
    }
}

fn reverse_bits(mut code: u32, bits: usize) -> usize {
    let mut out = 0_usize;
    for _ in 0..bits {
        out = (out << 1) | ((code & 1) as usize);
        code >>= 1;
    }
    out
}

fn fixed_huffman_tables() -> Result<(HuffmanTable, HuffmanTable), &'static str> {
    let mut litlen = [0_u8; 288];
    litlen[0..=143].fill(8);
    litlen[144..=255].fill(9);
    litlen[256..=279].fill(7);
    litlen[280..=287].fill(8);
    let dist = [5_u8; 32];
    Ok((
        HuffmanTable::build(&litlen, false)?,
        HuffmanTable::build(&dist, false)?,
    ))
}

fn decode_dynamic_tables(
    br: &mut BitReader<'_>,
) -> Result<(HuffmanTable, HuffmanTable), &'static str> {
    let hlit = (br.read_bits(5)? as usize) + 257;
    let hdist = (br.read_bits(5)? as usize) + 1;
    let hclen = (br.read_bits(4)? as usize) + 4;
    if hlit > 286 || hdist > 32 {
        return Err("invalid DEFLATE dynamic Huffman header");
    }

    let mut cl_lengths = [0_u8; 19];
    for &slot in &CL_ORDER[..hclen] {
        #[expect(clippy::cast_possible_truncation, reason = "3-bit value fits in u8")]
        let v = br.read_bits(3)? as u8;
        cl_lengths[slot] = v;
    }
    let cl_table = HuffmanTable::build(&cl_lengths, false)?;

    let total = hlit + hdist;
    let mut lengths = vec![0_u8; total];
    let mut i = 0usize;
    while i < total {
        let sym = cl_table.decode(br)?;
        match sym {
            0..=15 => {
                #[expect(clippy::cast_possible_truncation, reason = "sym <= 15")]
                {
                    lengths[i] = sym as u8;
                }
                i += 1;
            }
            16 => {
                if i == 0 {
                    return Err("invalid DEFLATE repeat-previous code");
                }
                let repeat = (br.read_bits(2)? as usize) + 3;
                if i + repeat > total {
                    return Err("DEFLATE code length overflow");
                }
                let prev = lengths[i - 1];
                lengths[i..i + repeat].fill(prev);
                i += repeat;
            }
            17 => {
                let repeat = (br.read_bits(3)? as usize) + 3;
                if i + repeat > total {
                    return Err("DEFLATE code length overflow");
                }
                i += repeat;
            }
            18 => {
                let repeat = (br.read_bits(7)? as usize) + 11;
                if i + repeat > total {
                    return Err("DEFLATE code length overflow");
                }
                i += repeat;
            }
            _ => return Err("invalid DEFLATE code-length symbol"),
        }
    }

    if lengths.get(256).copied().unwrap_or(0) == 0 {
        return Err("DEFLATE dynamic block missing end-of-block symbol");
    }

    let litlen_table = HuffmanTable::build(&lengths[..hlit], false)?;
    let dist_table = HuffmanTable::build(&lengths[hlit..], true)?;
    Ok((litlen_table, dist_table))
}

fn validate_zlib_idat(idat: &[u8], info: IhdrInfo) -> Result<(), &'static str> {
    if idat.len() < 6 {
        return Err("truncated zlib stream in IDAT");
    }
    let cmf = idat[0];
    let flg = idat[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return Err("unsupported zlib compression method or window size");
    }
    if !((u16::from(cmf) << 8) | u16::from(flg)).is_multiple_of(31) {
        return Err("invalid zlib header checksum");
    }
    if (flg & 0x20) != 0 {
        return Err("PNG IDAT zlib stream cannot use preset dictionary");
    }

    let (passes, pass_count, expected_total) = build_pass_layouts(info)?;
    let mut sink = InflateSink::new(passes, pass_count, expected_total);
    let mut br = BitReader::new(&idat[2..]);

    loop {
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                let hdr = br.read_aligned_bytes(4)?;
                let len = u16::from_le_bytes([hdr[0], hdr[1]]);
                let nlen = u16::from_le_bytes([hdr[2], hdr[3]]);
                if len != !nlen {
                    return Err("corrupt DEFLATE stored block length");
                }
                let raw = br.read_aligned_bytes(usize::from(len))?;
                for &b in raw {
                    sink.push_byte(b)?;
                }
            }
            1 | 2 => {
                let (litlen_table, dist_table) = if btype == 1 {
                    fixed_huffman_tables()?
                } else {
                    decode_dynamic_tables(&mut br)?
                };
                loop {
                    let sym = litlen_table.decode(&mut br)?;
                    match sym {
                        0..=255 => {
                            #[expect(clippy::cast_possible_truncation, reason = "sym <= 255")]
                            sink.push_byte(sym as u8)?;
                        }
                        256 => break,
                        257..=285 => {
                            let lidx = usize::from(sym - 257);
                            let length = usize::from(LEN_BASE[lidx])
                                + (br.read_bits(u32::from(LEN_EXTRA[lidx]))? as usize);
                            let dsym = dist_table.decode(&mut br)?;
                            if dsym > 29 {
                                return Err("invalid DEFLATE distance symbol");
                            }
                            let didx = usize::from(dsym);
                            let distance = usize::from(DIST_BASE[didx])
                                + (br.read_bits(u32::from(DIST_EXTRA[didx]))? as usize);
                            sink.copy_match(distance, length)?;
                        }
                        _ => return Err("invalid DEFLATE literal/length symbol"),
                    }
                }
            }
            _ => return Err("invalid DEFLATE block type"),
        }
        if bfinal != 0 {
            break;
        }
    }

    if sink.emitted != expected_total {
        return Err("IDAT decompressed data does not match image dimensions");
    }
    let expected_adler = br.read_adler32()?;
    if sink.adler32() != expected_adler {
        return Err("zlib Adler-32 checksum mismatch");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_chunk(buf: &mut Vec<u8>, chunk_type: [u8; 4], data: &[u8]) {
        buf.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        buf.extend_from_slice(&chunk_type);
        buf.extend_from_slice(data);
        buf.extend_from_slice(&crc32_ieee(&chunk_type, data).to_be_bytes());
    }

    /// Compresses `raw` into a valid RFC 1950 zlib stream using DEFLATE stored blocks
    /// (plus optional LZ77 fixed-Huffman encoding for large uniform buffers).
    fn zlib_compress_zeros(len: usize) -> Vec<u8> {
        let mut out = vec![0x78, 0x01]; // zlib header, FCHECK valid
        // Emit zero bytes via fixed-Huffman RLE when large, or stored blocks when tiny.
        if len == 0 {
            out.extend_from_slice(&[0x03, 0x00]); // empty fixed block
        } else if len <= 128 {
            let mut rem = len;
            while rem > 0 {
                let chunk = rem.min(65_535);
                let final_flag = u8::from(chunk == rem);
                out.push(final_flag);
                let l = u16::try_from(chunk).unwrap();
                out.extend_from_slice(&l.to_le_bytes());
                out.extend_from_slice(&(!l).to_le_bytes());
                out.resize(out.len() + chunk, 0);
                rem -= chunk;
            }
        } else {
            // Fixed Huffman: BFINAL=1, BTYPE=01 -> 3 bits: 0b011 = 3.
            // Literal 0 -> 8-bit fixed code 00110000 (0x30), reversed = 00001100 (0x0C).
            // Match len 258 (sym 285 -> 8-bit fixed code 11000101 (0xC5), reversed = 0xA3)
            // at dist 1 (5-bit fixed code 00000).
            // EOB (sym 256 -> 7-bit fixed code 0000000).
            let mut bit_buf = 0_u64;
            let mut bit_cnt = 0_u32;
            let mut emit = |bits: u64, count: u32, dst: &mut Vec<u8>| {
                bit_buf |= bits << bit_cnt;
                bit_cnt += count;
                while bit_cnt >= 8 {
                    dst.push((bit_buf & 0xFF) as u8);
                    bit_buf >>= 8;
                    bit_cnt -= 8;
                }
            };
            emit(0b011, 3, &mut out);
            // Emit first literal 0x00 (code 0x30 reversed = 0x0C, 8 bits).
            emit(0x0C, 8, &mut out);
            let mut rem = len - 1;
            while rem >= 258 {
                // sym 285 -> 8-bit code (192 + 5 = 197 = 0b1100_0101), reversed = 0b1010_0011 = 0xA3
                emit(0xA3, 8, &mut out);
                // dist 1 -> 5-bit code 0
                emit(0, 5, &mut out);
                rem -= 258;
            }
            while rem > 0 {
                emit(0x0C, 8, &mut out);
                rem -= 1;
            }
            // EOB (sym 256 -> 7 zero bits)
            emit(0, 7, &mut out);
            if bit_cnt > 0 {
                out.push((bit_buf & 0xFF) as u8);
            }
        }
        // Adler-32 of `len` zero bytes: s1 = 1, s2 = (len % 65521)
        let s1 = 1_u32;
        let s2 = u32::try_from(len % 65_521).unwrap();
        let adler = (s2 << 16) | s1;
        out.extend_from_slice(&adler.to_be_bytes());
        out
    }

    fn build_png(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        plte: Option<&[u8]>,
    ) -> Vec<u8> {
        let info = IhdrInfo {
            width,
            height,
            bit_depth,
            color_type,
            interlace: 0,
        };
        let (_, _, total_bytes) = build_pass_layouts(info).unwrap();
        let idat = zlib_compress_zeros(total_bytes);
        build_png_with_idat(width, height, bit_depth, color_type, 0, plte, &[&idat])
    }

    fn build_png_with_idat(
        width: u32,
        height: u32,
        bit_depth: u8,
        color_type: u8,
        interlace: u8,
        plte: Option<&[u8]>,
        idats: &[&[u8]],
    ) -> Vec<u8> {
        let mut out = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::with_capacity(13);
        ihdr.extend_from_slice(&width.to_be_bytes());
        ihdr.extend_from_slice(&height.to_be_bytes());
        ihdr.extend_from_slice(&[bit_depth, color_type, 0, 0, interlace]);
        push_chunk(&mut out, *b"IHDR", &ihdr);
        if let Some(p) = plte {
            push_chunk(&mut out, *b"PLTE", p);
        }
        for chunk in idats {
            push_chunk(&mut out, *b"IDAT", chunk);
        }
        push_chunk(&mut out, *b"IEND", &[]);
        out
    }

    #[test]
    fn validates_canonical_dimensions_color_types_and_plte_rules() {
        assert!(validate_bytes(&build_png(1, 1, 8, 6, None)).is_ok());
        assert!(validate_bytes(&build_png(2048, 2048, 8, 6, None)).is_ok());
        assert!(validate_bytes(&build_png(1, 1, 8, 3, Some(&[255, 0, 0]))).is_ok());
        assert!(validate_bytes(&build_png(2, 2, 1, 3, Some(&[0, 0, 0, 255, 255, 255]))).is_ok());

        // Zero and > 2048 dimensions (including legacy 4096x4096!) MUST be rejected.
        assert!(validate_bytes(&build_png(0, 1, 8, 6, None)).is_err());
        assert!(validate_bytes(&build_png(1, 0, 8, 6, None)).is_err());
        assert!(validate_bytes(&build_png(2049, 1, 8, 6, None)).is_err());
        assert!(validate_bytes(&build_png(1, 2049, 8, 6, None)).is_err());
        assert!(validate_bytes(&build_png(4096, 4096, 8, 2, None)).is_err());

        // Invalid color type / bit depth combinations.
        assert!(validate_bytes(&build_png(1, 1, 4, 6, None)).is_err());
        assert!(validate_bytes(&build_png(1, 1, 8, 5, None)).is_err());
        assert!(validate_bytes(&build_png(1, 1, 8, 3, None)).is_err());

        // PNG spec §11.2.3: PLTE forbidden on grayscale color types 0 and 4.
        assert_eq!(
            validate_bytes(&build_png(1, 1, 8, 0, Some(&[10, 20, 30]))),
            Err("PLTE chunk is forbidden for grayscale PNG")
        );
        assert_eq!(
            validate_bytes(&build_png(1, 1, 8, 4, Some(&[10, 20, 30]))),
            Err("PLTE chunk is forbidden for grayscale PNG")
        );

        // PNG spec §11.2.3: indexed PLTE entries cannot exceed 2^bit_depth.
        let three_entries = [0, 0, 0, 1, 1, 1, 2, 2, 2]; // 3 > 2^1 = 2
        assert_eq!(
            validate_bytes(&build_png(1, 1, 1, 3, Some(&three_entries))),
            Err("PLTE entry count exceeds bit depth capacity")
        );
    }

    #[test]
    fn validates_consecutive_idat_and_zlib_payload_integrity() {
        // Multi-chunk consecutive IDAT stream succeeds.
        let idat = zlib_compress_zeros(5); // 1x1 RGBA = 1 filter + 4 bytes
        let (first, second) = idat.split_at(idat.len() / 2);
        let split_ok = build_png_with_idat(1, 1, 8, 6, 0, None, &[first, second]);
        assert!(validate_bytes(&split_ok).is_ok());

        // Non-consecutive IDAT chunks separated by an ancillary chunk MUST be rejected.
        let mut non_consec = PNG_SIGNATURE.to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&1_u32.to_be_bytes());
        ihdr.extend_from_slice(&[8, 6, 0, 0, 0]);
        push_chunk(&mut non_consec, *b"IHDR", &ihdr);
        push_chunk(&mut non_consec, *b"IDAT", first);
        push_chunk(&mut non_consec, *b"tEXt", b"Key\0Val");
        push_chunk(&mut non_consec, *b"IDAT", second);
        push_chunk(&mut non_consec, *b"IEND", &[]);
        assert_eq!(
            validate_bytes(&non_consec),
            Err("non-consecutive IDAT chunks")
        );

        // Corrupt IDAT payload with valid PNG chunk CRC MUST be rejected.
        let garbage = build_png_with_idat(1, 1, 8, 6, 0, None, &[b"not-a-zlib-stream"]);
        assert!(validate_bytes(&garbage).is_err());

        // Wrong decompressed length (2 bytes instead of 5 for 1x1 RGBA) MUST be rejected.
        let short_idat = zlib_compress_zeros(2);
        let wrong_len = build_png_with_idat(1, 1, 8, 6, 0, None, &[&short_idat]);
        assert_eq!(
            validate_bytes(&wrong_len),
            Err("IDAT decompressed data does not match image dimensions")
        );

        // Corrupt Adler-32 checksum MUST be rejected.
        let mut bad_adler = idat.clone();
        let last = bad_adler.len() - 1;
        bad_adler[last] ^= 0x01;
        let bad_adler_png = build_png_with_idat(1, 1, 8, 6, 0, None, &[&bad_adler]);
        assert_eq!(
            validate_bytes(&bad_adler_png),
            Err("zlib Adler-32 checksum mismatch")
        );

        // Invalid scanline filter byte (> 4) MUST be rejected.
        let mut bad_filter_zlib = vec![0x78, 0x01, 0x01, 5, 0, !5, !0, 9, 0, 0, 0, 0];
        let mut s1 = 1_u32;
        let mut s2 = 0_u32;
        for b in [9_u8, 0, 0, 0, 0] {
            s1 = (s1 + u32::from(b)) % 65_521;
            s2 = (s2 + s1) % 65_521;
        }
        bad_filter_zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());
        let bad_filter_png = build_png_with_idat(1, 1, 8, 6, 0, None, &[&bad_filter_zlib]);
        assert_eq!(
            validate_bytes(&bad_filter_png),
            Err("invalid PNG scanline filter type")
        );

        // Adam7 interlaced PNG succeeds when scanline layout matches.
        let adam7_info = IhdrInfo {
            width: 8,
            height: 8,
            bit_depth: 8,
            color_type: 6,
            interlace: 1,
        };
        let (_, _, adam7_bytes) = build_pass_layouts(adam7_info).unwrap();
        let adam7_idat = zlib_compress_zeros(adam7_bytes);
        let adam7_png = build_png_with_idat(8, 8, 8, 6, 1, None, &[&adam7_idat]);
        assert!(validate_bytes(&adam7_png).is_ok());
    }

    #[test]
    fn rejects_unrecognized_critical_chunks_and_accepts_ancillary_chunks() {
        let build_with_extra = |color_type: u8,
                                before_idat: &[([u8; 4], &[u8])],
                                after_idat: &[([u8; 4], &[u8])]|
         -> Vec<u8> {
            let info = IhdrInfo {
                width: 1,
                height: 1,
                bit_depth: 8,
                color_type,
                interlace: 0,
            };
            let (_, _, total_bytes) = build_pass_layouts(info).unwrap();
            let idat = zlib_compress_zeros(total_bytes);
            let mut out = PNG_SIGNATURE.to_vec();
            let mut ihdr = Vec::with_capacity(13);
            ihdr.extend_from_slice(&1_u32.to_be_bytes());
            ihdr.extend_from_slice(&1_u32.to_be_bytes());
            ihdr.extend_from_slice(&[8, color_type, 0, 0, 0]);
            push_chunk(&mut out, *b"IHDR", &ihdr);
            for (tag, payload) in before_idat {
                push_chunk(&mut out, *tag, payload);
            }
            push_chunk(&mut out, *b"IDAT", &idat);
            for (tag, payload) in after_idat {
                push_chunk(&mut out, *tag, payload);
            }
            push_chunk(&mut out, *b"IEND", &[]);
            out
        };

        // Unrecognized critical chunks (first byte uppercase -> bit 5 == 0) MUST be rejected.
        let critical_before = build_with_extra(0, &[(*b"ABCD", b"test")], &[]);
        assert_eq!(
            validate_bytes(&critical_before),
            Err("unrecognized critical PNG chunk")
        );

        let critical_after = build_with_extra(6, &[], &[(*b"ABCD", b"")]);
        assert_eq!(
            validate_bytes(&critical_after),
            Err("unrecognized critical PNG chunk")
        );

        let apple_cgbi = build_with_extra(6, &[(*b"CgBI", &[0x30, 0x00, 0x20, 0x02])], &[]);
        assert_eq!(
            validate_bytes(&apple_cgbi),
            Err("unrecognized critical PNG chunk")
        );

        // Valid ancillary chunks (first byte lowercase -> bit 5 != 0) MUST be accepted.
        let ancillary_ok = build_with_extra(
            6,
            &[
                (*b"gAMA", &45_455_u32.to_be_bytes()),
                (*b"sRGB", &[0]),
                (*b"pHYs", &[0, 0, 0x0B, 0x13, 0, 0, 0x0B, 0x13, 1]),
                (*b"tEXt", b"Software\0RustyWarfare"),
            ],
            &[(*b"iTXt", b"Comment\0\0\0\0\0ok")],
        );
        assert!(validate_bytes(&ancillary_ok).is_ok());

        let grayscale_trns_ok = build_with_extra(0, &[(*b"tRNS", &[0x00, 0x00])], &[]);
        assert!(validate_bytes(&grayscale_trns_ok).is_ok());
    }
}
