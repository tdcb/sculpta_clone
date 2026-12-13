//! Zero-dependency pure-Rust RGB PNG encoder (Sub-filter + RFC 1951 Fixed-Huffman LZ77/RLE).

/// Encode an 8-bit RGB buffer (`rgb.len() == w * h * 3`) into a valid PNG byte stream.
pub fn encode_png_rgb(w: u32, h: u32, rgb: &[u8]) -> Vec<u8> {
    assert_eq!(
        rgb.len(),
        (w as usize) * (h as usize) * 3,
        "PNG RGB buffer length mismatch"
    );
    let row_len = (w as usize) * 3;
    let stride = 1 + row_len;
    let raw_len = (h as usize) * stride;
    let check_stride = stride <= 32768;

    let mut cur_row = vec![0u8; stride];
    let mut prev_row = vec![0u8; stride];

    let mut bw = BitWriter::new(raw_len / 4 + 64);
    bw.out.push(0x78); // zlib CMF
    bw.out.push(0x01); // zlib FLG (0x7801 % 31 == 0)
    bw.write_bits_lsb(1, 1); // BFINAL = 1
    bw.write_bits_lsb(1, 2); // BTYPE = 01 (Fixed Huffman)

    const ADLER_MOD: u32 = 65521;
    let mut s1 = 1u32;
    let mut s2 = 0u32;

    for y in 0..(h as usize) {
        // Sub-filter scanline
        cur_row[0] = 1u8;
        let off = y * row_len;
        let src_row = &rgb[off..off + row_len];
        if row_len >= 3 {
            cur_row[1..4].copy_from_slice(&src_row[0..3]);
            for ((d, &cur), &left) in cur_row[4..]
                .iter_mut()
                .zip(&src_row[3..])
                .zip(&src_row[..row_len - 3])
            {
                *d = cur.wrapping_sub(left);
            }
        }

        // Incremental Adler-32
        for chunk in cur_row.chunks(5552) {
            for &b in chunk {
                s1 += b as u32;
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }

        // Fixed-Huffman deflate with RLE (dist=1) and previous-scanline match (dist=stride)
        let has_prev = y > 0 && check_stride;
        let mut i = 0usize;
        while i < stride {
            let b0 = cur_row[i];
            let max_len = (stride - i).min(258);
            if max_len >= 3 {
                let b1 = cur_row[i + 1];
                let b2 = cur_row[i + 2];
                if i >= 1 && b0 == cur_row[i - 1] && b0 == b1 && b0 == b2 {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == b0 {
                        l += 1;
                    }
                    bw.write_match(l, 1);
                    i += l;
                    continue;
                }
                if has_prev && prev_row[i] == b0 && prev_row[i + 1] == b1 && prev_row[i + 2] == b2 {
                    let mut l = 3usize;
                    while l < max_len && cur_row[i + l] == prev_row[i + l] {
                        l += 1;
                    }
                    bw.write_match(l, stride);
                    i += l;
                    continue;
                }
            }
            bw.write_fixed_lit(b0 as u16);
            i += 1;
        }
        std::mem::swap(&mut prev_row, &mut cur_row);
    }

    bw.write_fixed_lit(256);
    let mut zlib = bw.finish();
    let adler = (s2 << 16) | s1;
    zlib.extend_from_slice(&adler.to_be_bytes());

    let mut png = Vec::with_capacity(zlib.len() + 64);
    png.extend_from_slice(&[137, 80, 78, 71, 13, 10, 26, 10]);

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // bit depth
    ihdr[9] = 2; // RGB truecolor
    write_png_chunk(&mut png, b"IHDR", &ihdr);
    write_png_chunk(&mut png, b"IDAT", &zlib);
    write_png_chunk(&mut png, b"IEND", &[]);
    png
}

/// Encode a single-channel grayscale `[0, 1]` map into an RGB PNG for easy inspection.
pub fn encode_grayscale_png(w: u32, h: u32, values: &[f32]) -> Vec<u8> {
    let mut rgb = Vec::with_capacity(values.len() * 3);
    for &v in values {
        let b = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
        rgb.push(b);
        rgb.push(b);
        rgb.push(b);
    }
    encode_png_rgb(w, h, &rgb)
}

fn write_png_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(tag);
    out.extend_from_slice(data);
    let crc = crc32(tag, data);
    out.extend_from_slice(&crc.to_be_bytes());
}

fn crc32(tag: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

struct BitWriter {
    out: Vec<u8>,
    bitbuf: u64,
    bitcnt: u32,
}

impl BitWriter {
    fn new(cap: usize) -> Self {
        Self {
            out: Vec::with_capacity(cap),
            bitbuf: 0,
            bitcnt: 0,
        }
    }

    #[inline]
    fn write_bits_lsb(&mut self, bits: u32, n: u32) {
        self.bitbuf |= (bits as u64) << self.bitcnt;
        self.bitcnt += n;
        while self.bitcnt >= 8 {
            self.out.push((self.bitbuf & 0xFF) as u8);
            self.bitbuf >>= 8;
            self.bitcnt -= 8;
        }
    }

    #[inline]
    fn write_bits_msb(&mut self, code: u32, n: u32) {
        let rev = code.reverse_bits() >> (32 - n);
        self.write_bits_lsb(rev, n);
    }

    #[inline]
    fn write_fixed_lit(&mut self, sym: u16) {
        if sym <= 143 {
            self.write_bits_msb(0x30 + sym as u32, 8);
        } else if sym <= 255 {
            self.write_bits_msb(0x190 + (sym as u32 - 144), 9);
        } else if sym <= 279 {
            self.write_bits_msb(sym as u32 - 256, 7);
        } else {
            self.write_bits_msb(0xC0 + (sym as u32 - 280), 8);
        }
    }

    fn write_match(&mut self, len: usize, dist: usize) {
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u32; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u32; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];

        let mut li = 28usize;
        for k in 0..28 {
            if len < LEN_BASE[k + 1] {
                li = k;
                break;
            }
        }
        self.write_fixed_lit(257 + li as u16);
        if LEN_EXTRA[li] > 0 {
            self.write_bits_lsb((len - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
        }

        let mut di = 29usize;
        for k in 0..29 {
            if dist < DIST_BASE[k + 1] {
                di = k;
                break;
            }
        }
        self.write_bits_msb(di as u32, 5);
        if DIST_EXTRA[di] > 0 {
            self.write_bits_lsb((dist - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bitcnt > 0 {
            self.out.push((self.bitbuf & 0xFF) as u8);
        }
        self.out
    }
}
