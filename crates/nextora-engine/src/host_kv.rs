//! Per-sequence, token-major CPU history. This is a private runtime layout,
//! independent of GGUF weights and of the Vulkan Q4_64 cache.
//! Each token stores one packed key row followed by one packed value row.
//! A final short block stores only the bits it uses.

use crate::math;
use anyhow::{Context, Result, ensure};
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

const BLOCK: usize = 32;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub(crate) enum Format {
    #[default]
    F32,
    Q8,
    Q4,
    Q3,
}

impl Format {
    pub(crate) fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
            Self::Q3 => "q3",
        }
    }

    fn bits(self) -> usize {
        match self {
            Self::F32 => 32,
            Self::Q8 => 8,
            Self::Q4 => 4,
            Self::Q3 => 3,
        }
    }

    fn header(self) -> usize {
        match self {
            Self::F32 => 0,
            Self::Q8 => 4,           // F32 scale, signed byte codes
            Self::Q4 | Self::Q3 => 8, // F32 scale and offset, unsigned codes
        }
    }

    fn block_bytes(self) -> usize {
        self.header() + BLOCK * self.bits() / 8
    }

    /// Initialized bytes for a single key OR value row, including metadata.
    pub(crate) fn row_bytes(self, width: usize) -> Result<usize> {
        ensure!(width > 0, "empty host KV row");
        let full = (width / BLOCK).checked_mul(self.block_bytes()).context("host KV width overflow")?;
        let tail = width % BLOCK;
        let extra = if tail == 0 { 0 } else { self.header() + (tail * self.bits()).div_ceil(8) };
        full.checked_add(extra).filter(|&n| n <= isize::MAX as usize)
            .context("host KV row exceeds allocation range")
    }

    /// The destination is zero-initialized by append. Q3 packs across byte
    /// boundaries, including the last code of a short block.
    fn pack(self, input: &[f32], row: &mut [u8]) -> Result<()> {
        let bits = self.bits();
        for (src, dst) in input.chunks(BLOCK).zip(row.chunks_mut(self.block_bytes())) {
            let (header, data) = dst.split_at_mut(self.header());
            let lo = src.iter().copied().fold(f32::INFINITY, f32::min);
            let hi = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let signed = self == Self::Q8;
            let bias = if signed { 0.0 } else { lo };
            let levels = if signed { 127 } else { (1u32 << bits) - 1 };
            // Subtract in f64 so finite extrema with opposite signs do not
            // overflow before division. Preserve subnormal non-constant spans.
            let span = if signed { lo.abs().max(hi.abs()) as f64 } else { hi as f64 - lo as f64 };
            let scale = if span == 0.0 { 0.0 } else {
                ((span / levels as f64) as f32).max(f32::from_bits(1))
            };
            header[..4].copy_from_slice(&scale.to_le_bytes());
            if !signed {
                header[4..].copy_from_slice(&bias.to_le_bytes());
            }
            if scale == 0.0 {
                continue;
            }
            for (i, &x) in src.iter().enumerate() {
                let code = ((x as f64 - bias as f64) / scale as f64).round();
                let code = code.clamp(if signed { -127.0 } else { 0.0 }, levels as f64) as i32;
                ensure!((code as f32).mul_add(scale, bias).is_finite(), "host KV reconstruction overflow");
                if signed {
                    data[i] = code as i8 as u8;
                } else {
                    let offset = i * bits;
                    let byte = offset / 8;
                    let shift = offset % 8;
                    let chunk = (code as u16) << shift;
                    data[byte] |= chunk as u8;
                    if shift + bits > 8 {
                        data[byte + 1] |= (chunk >> 8) as u8;
                    }
                }
            }
        }
        Ok(())
    }

    /// Decode the requested head directly into the dot product or weighted
    /// sum. A head may start or end part-way through a quantization block.
    fn visit(self, row: &[u8], start: usize, count: usize, mut consume: impl FnMut(usize, f32)) {
        let bits = self.bits();
        let step = self.block_bytes();
        let mut coord = start;
        while coord < start + count {
            let block = &row[coord / BLOCK * step..];
            let (header, data) = block.split_at(self.header());
            let scale = f32::from_le_bytes(header[..4].try_into().unwrap());
            let first = coord % BLOCK;
            let n = (BLOCK - first).min(start + count - coord);
            if self == Self::Q8 {
                for (j, &raw) in data[first..first + n].iter().enumerate() {
                    consume(coord - start + j, (raw as i8 as f32) * scale);
                }
            } else {
                let bias = f32::from_le_bytes(header[4..].try_into().unwrap());
                let mask = (1u16 << bits) - 1;
                for j in 0..n {
                    let offset = (first + j) * bits;
                    let byte = offset / 8;
                    let shift = offset % 8;
                    let mut chunk = data[byte] as u16;
                    if shift + bits > 8 {
                        chunk |= (data[byte + 1] as u16) << 8;
                    }
                    let code = ((chunk >> shift) & mask) as f32;
                    consume(coord - start + j, code.mul_add(scale, bias));
                }
            }
            coord += n;
        }
    }
}

#[derive(Debug)]
pub(crate) struct Cache {
    format: Format,
    width: usize,
    row: usize,
    bytes: Vec<u8>,
}

impl Cache {
    pub(crate) fn new(format: Format) -> Self {
        Self { format, width: 0, row: 0, bytes: Vec::new() }
    }

    pub(crate) fn append(&mut self, keys: &[f32], values: &[f32]) -> Result<()> {
        ensure!(self.format != Format::F32, "F32 uses the ordinary host cache");
        ensure!(keys.len() == values.len() && (self.width == 0 || keys.len() == self.width),
            "host KV row width mismatch");
        let row = self.format.row_bytes(keys.len())?;
        let stride = row.checked_mul(2).context("host KV token size overflow")?;
        let base = self.bytes.len();
        let end = base.checked_add(stride).context("host KV history size overflow")?;
        math::finite(keys, "host KV keys")?;
        math::finite(values, "host KV values")?;
        self.bytes.try_reserve(stride).context("reserve packed host KV token")?;
        self.bytes.resize(end, 0);
        let (k, v) = self.bytes[base..].split_at_mut(row);
        if let Err(e) = self.format.pack(keys, k).and_then(|_| self.format.pack(values, v)) {
            self.bytes.truncate(base);
            return Err(e);
        }
        self.width = keys.len();
        self.row = row;
        Ok(())
    }

    pub(crate) fn truncate(&mut self, tokens: usize) {
        self.bytes.truncate(tokens.saturating_mul(2 * self.row));
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn attention(
        &self, query: &[f32], tokens: usize, query_heads: usize, kv_heads: usize,
        head_dim: usize, scores: &mut Vec<f32>, out: &mut [f32],
    ) -> Result<()> {
        ensure!(
            tokens > 0 && query_heads > 0 && kv_heads > 0 && head_dim > 0
                && query_heads % kv_heads == 0 && self.row > 0
                && query_heads.checked_mul(head_dim) == Some(query.len())
                && query.len() == out.len()
                && kv_heads.checked_mul(head_dim) == Some(self.width)
                && tokens.checked_mul(2 * self.row) == Some(self.bytes.len()),
            "packed host attention: inconsistent cache/query dimensions"
        );
        math::finite(query, "packed host query")?;
        scores.try_reserve(tokens.saturating_sub(scores.len())).context("reserve packed attention scores")?;
        scores.resize(tokens, 0.0);
        let scale = (head_dim as f32).sqrt().recip();
        let group = query_heads / kv_heads;
        for (head, (q, dst)) in query.chunks_exact(head_dim).zip(out.chunks_exact_mut(head_dim)).enumerate() {
            let start = (head / group) * head_dim;
            for (score, pair) in scores.iter_mut().zip(self.bytes.chunks_exact(2 * self.row)) {
                let mut dot = 0.0f32;
                self.format.visit(&pair[..self.row], start, head_dim, |j, key| dot += q[j] * key);
                *score = dot * scale;
            }
            math::softmax_in_place(scores)?;
            dst.fill(0.0);
            for (&weight, pair) in scores.iter().zip(self.bytes.chunks_exact(2 * self.row)) {
                self.format.visit(&pair[self.row..], start, head_dim, |j, value| dst[j] += weight * value);
            }
        }
        math::finite(out, "packed host attention output")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PACKED: [Format; 3] = [Format::Q8, Format::Q4, Format::Q3];

    #[test]
    fn layout_matches_known_codes_and_tight_tail_lengths() {
        assert_eq!(Format::default(), Format::F32);
        assert_eq!(Format::F32.row_bytes(35).unwrap(), 140);
        assert_eq!(Format::Q8.row_bytes(35).unwrap(), 43);
        assert_eq!(Format::Q4.row_bytes(35).unwrap(), 34);
        assert_eq!(Format::Q3.row_bytes(35).unwrap(), 30);
        for format in [Format::F32, Format::Q8, Format::Q4, Format::Q3] {
            assert!(format.row_bytes(0).is_err());
            assert!(format.row_bytes(usize::MAX).is_err());
            let name = format.name();
            assert_eq!(serde_json::to_value(format).unwrap(), name);
            assert_eq!(Format::from_str(name, false).unwrap(), format);
        }
        let mut cache = Cache::new(Format::Q3);
        let data = [100., 101., 102., 103., 104., 105., 106., 107.];
        cache.append(&data, &data).unwrap();
        assert_eq!(&cache.bytes[..4], &1.0f32.to_le_bytes());
        assert_eq!(&cache.bytes[4..8], &100.0f32.to_le_bytes());
        assert_eq!(&cache.bytes[8..11], &[0x88, 0xc6, 0xfa]);
        let mut signed = Cache::new(Format::Q8);
        signed.append(&[-127., 0., 127.], &[0.; 3]).unwrap();
        assert_eq!(&signed.bytes[4..7], &[129, 0, 127]);
    }

    #[test]
    fn every_tail_width_stays_inside_half_step_and_constant_blocks_survive() {
        for format in PACKED {
            for width in 1..=97 {
                let k: Vec<f32> = (0..width).map(|i| {
                    let offset = ((i / 32) as f32 - 1.0) * 25.0;
                    offset + ((i * 17) % 31) as f32 * 0.013
                }).collect();
                let mut cache = Cache::new(format);
                cache.append(&k, &vec![0.; width]).unwrap();
                assert_eq!(cache.bytes.len(), 2 * format.row_bytes(width).unwrap());
                let mut actual = vec![f32::NAN; width];
                format.visit(&cache.bytes[..cache.row], 0, width, |j, x| actual[j] = x);
                for (src, dst) in k.chunks(BLOCK).zip(actual.chunks(BLOCK)) {
                    let lo = src.iter().copied().fold(f32::INFINITY, f32::min);
                    let hi = src.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let max_abs = lo.abs().max(hi.abs());
                    let step = match format {
                        Format::Q8 => max_abs / 127.,
                        Format::Q4 => (hi - lo) / 15.,
                        Format::Q3 => (hi - lo) / 7.,
                        Format::F32 => unreachable!(),
                    };
                    for (&x, &y) in src.iter().zip(dst) {
                        assert!((x - y).abs() <= 0.5 * step + 2.0 * f32::EPSILON * max_abs);
                    }
                }
                let mut v = vec![f32::NAN; width];
                format.visit(&cache.bytes[cache.row..], 0, width, |j, x| v[j] = x);
                assert!(v.iter().all(|&x| x == 0.0));
            }
        }
    }

    #[test]
    fn grouped_attention_matches_scalar_on_reconstructed_cross_block_heads() {
        let (heads, kv_heads, dim, tokens) = (6, 3, 35, 5);
        let width = kv_heads * dim;
        let query: Vec<f32> = (0..heads * dim).map(|i| (i as f32 * 0.17).sin()).collect();
        for format in PACKED {
            let mut cache = Cache::new(format);
            for t in 0..tokens {
                let keys: Vec<f32> = (0..width).map(|i| ((t * width + i) as f32 * 0.15).cos()).collect();
                let values: Vec<f32> = (0..width).map(|i| (i as f32 * 0.1).sin() + t as f32).collect();
                cache.append(&keys, &values).unwrap();
            }
            let (mut k, mut v) = (Vec::new(), Vec::new());
            for pair in cache.bytes.chunks_exact(2 * cache.row) {
                format.visit(&pair[..cache.row], 0, width, |_, x| k.push(x));
                format.visit(&pair[cache.row..], 0, width, |_, x| v.push(x));
            }
            let mut reference = vec![0.; query.len()];
            let mut actual = vec![0.; query.len()];
            let mut scratch = Vec::new();
            math::attention(&query, &k, &v, tokens, heads, kv_heads, dim, &mut scratch, &mut reference).unwrap();
            cache.attention(&query, tokens, heads, kv_heads, dim, &mut scratch, &mut actual).unwrap();
            assert_eq!(actual, reference);
            assert_eq!(scratch.len(), tokens);
        }
    }

    #[test]
    fn failed_appends_are_atomic_and_rewind_drops_stale_codes() {
        for format in PACKED {
            let mut cache = Cache::new(format);
            cache.append(&[0.; 3], &[0.; 3]).unwrap();
            let first = cache.bytes.clone();
            assert!(cache.append(&[1.; 2], &[1.; 2]).is_err());
            assert!(cache.append(&[1.; 3], &[1.; 2]).is_err());
            assert!(cache.append(&[f32::NAN; 3], &[1.; 3]).is_err());
            assert!(cache.append(&[1.; 3], &[f32::INFINITY; 3]).is_err());
            assert_eq!(cache.bytes, first);
            cache.append(&[1., 2., 3.], &[5., 6., 7.]).unwrap();
            cache.truncate(1);
            assert_eq!(cache.bytes, first);
            cache.append(&[0.; 3], &[0.; 3]).unwrap();
            assert_eq!(&cache.bytes[first.len()..], &first[..]);
            let mut out = [0.; 3];
            let mut scores = Vec::new();
            assert!(cache.attention(&[0.; 3], 1, 1, 1, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[0.; 3], 2, 1, 0, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[0.; 3], 2, usize::MAX, 1, 3, &mut scores, &mut out).is_err());
            assert!(cache.attention(&[f32::NAN; 3], 2, 1, 1, 3, &mut scores, &mut out).is_err());
            cache.truncate(0);
            assert!(cache.bytes.is_empty());
        }
    }
}
