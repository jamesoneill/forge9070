//! Target residual-tap validation and serial block reference.
use super::*;

pub(crate) fn fixture() -> Arc<Gguf> {
    let path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/tiny-qwen3.gguf");
    let mut source = Gguf::open(path).unwrap();
    // Reuse immutable synthetic payloads to make four decoder blocks without
    // adding another fixture file. Each block has distinct validated names.
    let first = source
        .tensors
        .iter()
        .filter(|(name, _)| name.starts_with("blk.0."))
        .map(|(_, tensor)| tensor.clone())
        .collect::<Vec<_>>();
    for layer in 1..4 {
        for original in &first {
            let mut tensor = original.clone();
            tensor.name = original
                .name
                .replacen("blk.0.", &format!("blk.{layer}."), 1);
            source.tensors.insert(tensor.name.clone(), tensor);
        }
    }
    source
        .meta
        .insert("qwen3.block_count".into(), Value::U32(4));
    Arc::new(source)
}

#[test]
fn target_tap_block_bounds_and_layer_validation() {
    let model = Model::load(fixture(), 32).unwrap();
    let config = model.config();
    for layers in [&[][..], &[0, 0], &[2, 0], &[4]] {
        assert!(target_tap_block_bytes(config, 1, layers, true).is_err());
    }
    for count in [0, 33] {
        assert!(target_tap_block_bytes(config, count, &[0, 2], true).is_err());
    }
    assert_eq!(
        target_tap_block_bytes(config, 4, &[0, 2], true).unwrap(),
        (config.vocab_size + 3 * config.embedding_length) * 4 * 4 + 4,
    );
    assert_eq!(
        target_tap_block_bytes(config, 1, &[0, 2], false).unwrap(),
        2 * config.embedding_length * 4 + 4,
    );
    let mut overflow = config.clone();
    overflow.embedding_length = usize::MAX;
    assert!(target_tap_block_bytes(&overflow, 1, &[0, 2], true).is_err());
    let mut too_large = config.clone();
    too_large.vocab_size = 2_000_000;
    too_large.embedding_length = 65_536;
    too_large.block_count = 18;
    assert!(target_tap_block_bytes(&too_large, 32, &(0..16).collect::<Vec<_>>(), true).is_err());
    let mut unsupported = config.clone();
    unsupported.architecture = "qwen3moe".into();
    assert!(target_tap_block_bytes(&unsupported, 1, &[0], true).is_err());
}

#[test]
fn target_tap_block_cpu_reference_preserves_rows_and_rollback() {
    let model = Model::load(fixture(), 32).unwrap();
    let layers = [0, 2];
    let mut block = model.new_sequence();
    let mut serial = model.new_sequence();
    let prefix = [2, 19, 77];
    model.prefill(&mut block, &prefix).unwrap();
    model.prefill(&mut serial, &prefix).unwrap();
    let mut rows = Vec::new();
    let candidates = [8, 9, 10, 11];
    model
        .verify_tokens_with_taps(&mut block, &candidates, &layers, &mut rows)
        .unwrap();
    let mut expected = Step::default();
    let mut taps = Vec::new();
    for (&token, row) in candidates.iter().zip(&rows) {
        model
            .step_with_taps(
                &mut serial,
                token,
                &layers,
                true,
                true,
                &mut expected,
                &mut taps,
            )
            .unwrap();
        assert_eq!(row.output.logits, expected.logits);
        assert_eq!(row.output.hidden, expected.hidden);
        assert_eq!(row.taps, taps);
    }
    let before = block.position();
    assert!(
        model
            .verify_tokens_with_taps(&mut block, &[1, u32::MAX], &layers, &mut rows)
            .is_err()
    );
    assert_eq!(block.position(), before);
    let other = Model::load(fixture(), 32).unwrap();
    assert!(
        other
            .verify_tokens_with_taps(&mut block, &[1], &layers, &mut rows)
            .is_err()
    );
    assert_eq!(block.position(), before);
    model.rewind_speculative(&mut block, 4).unwrap();
    let mut fresh = model.new_sequence();
    model.prefill(&mut fresh, &[2, 19, 77, 8]).unwrap();
    model
        .verify_tokens_with_taps(&mut block, &[23, 24], &layers, &mut rows)
        .unwrap();
    for (&token, row) in [23, 24].iter().zip(&rows) {
        model
            .step_with_taps(
                &mut fresh,
                token,
                &layers,
                true,
                true,
                &mut expected,
                &mut taps,
            )
            .unwrap();
        assert_eq!(row.output.logits, expected.logits);
        assert_eq!(row.output.hidden, expected.hidden);
        assert_eq!(row.taps, taps);
    }
    for layer in 0..model.config().block_count {
        assert_eq!(block.kv(layer), fresh.kv(layer));
    }
}
