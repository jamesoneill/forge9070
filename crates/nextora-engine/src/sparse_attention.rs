//! Exact online softmax over the cells selected by QSA.
//!
//! Evaluation/storage order changes; the selected token set does not.
//! Algorithm references: <https://arxiv.org/abs/1805.02867> and
//! <https://arxiv.org/abs/2205.14135>.

use anyhow::{Context, Result, bail, ensure};

pub(crate) const CHUNK_CELLS: usize = 512;
pub(crate) const MAX_HEAD_WIDTH: usize = 256;
const TILE_CELLS: usize = 16;

pub(crate) fn requested() -> Result<bool> {
    match std::env::var("NEXTORA_SPARSE_FLASH_ATTENTION") {
        Err(std::env::VarError::NotPresent) => Ok(false),
        Ok(value) if value == "0" => Ok(false),
        Ok(value) if value == "1" => {
            ensure!(
                cfg!(feature = "experimental-sparse-attention"),
                "NEXTORA_SPARSE_FLASH_ATTENTION=1 requires experimental-sparse-attention"
            );
            Ok(true)
        }
        _ => bail!("NEXTORA_SPARSE_FLASH_ATTENTION must be 0 or 1"),
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Shape {
    pub heads: usize,
    pub kv_heads: usize,
    pub width: usize,
}

pub(crate) fn partial_elements(shape: Shape, capacity: usize) -> Result<usize> {
    ensure!(
        capacity > 0,
        "sparse attention requires nonzero cell capacity"
    );
    ensure!(
        shape.heads > 0
            && shape.kv_heads > 0
            && shape.heads.is_multiple_of(shape.kv_heads)
            && (1..=MAX_HEAD_WIDTH).contains(&shape.width),
        "invalid sparse attention geometry"
    );
    shape
        .heads
        .checked_mul(capacity.div_ceil(CHUNK_CELLS))
        .and_then(|n| n.checked_mul(shape.width + 2))
        .filter(|&n| n <= u32::MAX as usize / 4)
        .context("sparse attention scratch exceeds shader index range")
}

pub(crate) fn attention(
    query: &[f32],
    keys: &[f32],
    values: &[f32],
    cells: &[usize],
    shape: Shape,
    output: &mut [f32],
) -> Result<()> {
    let Shape {
        heads,
        kv_heads,
        width,
    } = shape;
    ensure!(
        heads > 0 && kv_heads > 0 && heads.is_multiple_of(kv_heads) && width > 0,
        "invalid sparse attention geometry"
    );
    let query_width = heads.checked_mul(width).context("query width overflow")?;
    let kv_width = kv_heads.checked_mul(width).context("KV width overflow")?;
    ensure!(
        query.len() == query_width
            && output.len() == query_width
            && keys.len() == values.len()
            && keys.len().is_multiple_of(kv_width),
        "sparse attention buffer geometry mismatch"
    );
    let tokens = keys.len() / kv_width;
    ensure!(
        !cells.is_empty()
            && cells.iter().all(|&cell| cell < tokens)
            && cells.windows(2).all(|pair| pair[0] < pair[1]),
        "sparse attention cells must be nonempty, ordered and within initialized KV"
    );
    crate::math::finite(query, "sparse attention query")?;
    output.fill(0.0);
    let scale = 1.0 / (width as f32).sqrt();
    for head in 0..heads {
        let query = &query[head * width..(head + 1) * width];
        let out = &mut output[head * width..(head + 1) * width];
        let kv_head = head / (heads / kv_heads);
        let mut maximum = f32::NEG_INFINITY;
        let mut denominator = 0.0;
        for tile in cells.chunks(TILE_CELLS) {
            let mut scores = [0.0; TILE_CELLS];
            for (&cell, score) in tile.iter().zip(&mut scores) {
                let base = cell * kv_width + kv_head * width;
                *score = query
                    .iter()
                    .zip(&keys[base..base + width])
                    .map(|(q, k)| q * k)
                    .sum::<f32>()
                    * scale;
            }
            crate::math::finite(&scores[..tile.len()], "sparse attention score")?;
            let next_max = scores[..tile.len()].iter().copied().fold(maximum, f32::max);
            let correction = (maximum - next_max).exp();
            denominator *= correction;
            for value in out.iter_mut() {
                *value *= correction;
            }
            for (&cell, score) in tile.iter().zip(&scores) {
                let probability = (*score - next_max).exp();
                denominator += probability;
                let base = cell * kv_width + kv_head * width;
                for (sum, &value) in out.iter_mut().zip(&values[base..base + width]) {
                    *sum += probability * value;
                }
            }
            maximum = next_max;
        }
        ensure!(
            denominator.is_finite() && denominator > 0.0,
            "invalid sparse softmax denominator"
        );
        for value in out {
            *value /= denominator;
        }
    }
    crate::math::finite(output, "sparse attention output")
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// Independent materialized F64 softmax, shared only with GPU parity tests.
    pub(crate) fn reference(
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        cells: &[usize],
        shape: Shape,
    ) -> Vec<f32> {
        let mut output = vec![0.0; shape.heads * shape.width];
        let kv_width = shape.kv_heads * shape.width;
        for head in 0..shape.heads {
            let kv_head = head / (shape.heads / shape.kv_heads);
            let scores = cells
                .iter()
                .map(|&cell| {
                    (0..shape.width)
                        .map(|i| {
                            query[head * shape.width + i] as f64
                                * keys[cell * kv_width + kv_head * shape.width + i] as f64
                        })
                        .sum::<f64>()
                        / (shape.width as f64).sqrt()
                })
                .collect::<Vec<_>>();
            let maximum = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights = scores
                .iter()
                .map(|score| (score - maximum).exp())
                .collect::<Vec<_>>();
            let denominator: f64 = weights.iter().sum();
            for i in 0..shape.width {
                // Keep the reference accumulation in F64 until normalization.
                output[head * shape.width + i] = (cells
                    .iter()
                    .zip(&weights)
                    .map(|(&cell, weight)| {
                        weight * values[cell * kv_width + kv_head * shape.width + i] as f64
                    })
                    .sum::<f64>()
                    / denominator) as f32;
            }
        }
        output
    }

    #[test]
    fn tiled_online_attention_matches_independent_f64_softmax() {
        for width in [1, 7, 64, 128, 256] {
            let shape = Shape {
                heads: 4,
                kv_heads: 2,
                width,
            };
            let tokens = 2055;
            let query = (0..shape.heads * width)
                .map(|i| ((i * 17 % 43) as f32 - 21.0) / 13.0)
                .collect::<Vec<_>>();
            let keys = (0..tokens * shape.kv_heads * width)
                .map(|i| ((i * 29 % 101) as f32 - 50.0) / 19.0)
                .collect::<Vec<_>>();
            let values = (0..keys.len())
                .map(|i| ((i * 37 % 137) as f32 - 68.0) / 23.0)
                .collect::<Vec<_>>();
            for count in [1, 15, 16, 17, 511, 512, 513, 1027] {
                let cells = (0..count).map(|i| i * 2).collect::<Vec<_>>();
                let expected = reference(&query, &keys, &values, &cells, shape);
                let mut actual = vec![f32::NAN; shape.heads * width];
                attention(&query, &keys, &values, &cells, shape, &mut actual).unwrap();
                for (i, (&actual, &expected)) in actual.iter().zip(&expected).enumerate() {
                    assert!(
                        (actual - expected).abs() <= 3e-5 + 3e-5 * expected.abs(),
                        "width={width}, count={count}, index={i}: {actual} != {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn sparse_attention_preserves_mask_and_handles_extreme_scores() {
        let shape = Shape {
            heads: 1,
            kv_heads: 1,
            width: 1,
        };
        let keys = [1.0, f32::NAN, -1.0];
        let values = [3.0, f32::NAN, 9.0];
        for (query, expected) in [(1000.0, 3.0), (-1000.0, 9.0)] {
            let mut output = [f32::NAN];
            attention(&[query], &keys, &values, &[0, 2], shape, &mut output).unwrap();
            assert_eq!(output, [expected]);
        }
    }

    #[test]
    fn rejects_invalid_cells_geometry_and_nonfinite_values() {
        let shape = Shape {
            heads: 1,
            kv_heads: 1,
            width: 1,
        };
        for cells in [&[][..], &[0, 0], &[1, 0], &[2]] {
            assert!(attention(&[1.0], &[1.0; 2], &[1.0; 2], cells, shape, &mut [0.0]).is_err());
        }
        assert!(attention(&[1.0], &[f32::INFINITY], &[1.0], &[0], shape, &mut [0.0]).is_err());
        assert!(attention(&[1.0], &[1.0], &[f32::NAN], &[0], shape, &mut [0.0]).is_err());
        assert!(
            attention(
                &[1.0],
                &[1.0],
                &[1.0],
                &[0],
                Shape {
                    kv_heads: 0,
                    ..shape
                },
                &mut [0.0]
            )
            .is_err()
        );
        assert!(partial_elements(shape, 0).is_err());
        assert!(
            partial_elements(
                Shape {
                    heads: usize::MAX,
                    ..shape
                },
                1024
            )
            .is_err()
        );
        assert_eq!(
            partial_elements(
                Shape {
                    heads: 32,
                    kv_heads: 4,
                    width: 128
                },
                2051
            )
            .unwrap(),
            32 * 5 * 130
        );
    }
}
