use super::*;
use crate::{
    gguf::RemoteHeader,
    model::{CpuMatvec, Model, validate_hub_header},
};
use std::path::PathBuf;

fn path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-inkling2-loop.gguf")
}
fn source() -> Gguf {
    Gguf::open(path()).unwrap()
}
fn remote() -> Gguf {
    let bytes = std::fs::read(path()).unwrap();
    let end = source().data_offset;
    Gguf::from_remote_headers(vec![
        RemoteHeader::parse("tiny-inkling2-loop.gguf", &bytes[..end], bytes.len() as u64).unwrap(),
    ])
    .unwrap()
}
#[test]
fn inkling_discovery_gate_and_header_only_validation_are_consistent() {
    assert_eq!(
        crate::supports_architecture(ARCH),
        cfg!(feature = "experimental-inkling2")
    );
    assert_eq!(
        crate::capabilities()["experimental_inkling2"]["compiled"],
        cfg!(feature = "experimental-inkling2")
    );
    let header = Arc::new(remote());
    if cfg!(feature = "experimental-inkling2") {
        assert_eq!(
            validate_hub_header(header.clone()).unwrap(),
            (ARCH.into(), 64)
        );
        assert!(
            Inkling::load(header, 8, Arc::new(CpuMatvec))
                .unwrap_err()
                .to_string()
                .contains("downloaded")
        );
        let m = Model::load(Arc::new(source()), 8).unwrap();
        assert_eq!(m.inkling_config().unwrap().executed_layer_visits, 16);
        let mut squeezed = remote();
        for i in [2, 4, 6] {
            squeezed
                .tensors
                .get_mut(&format!("blk.{i}.attn_res_query.weight"))
                .unwrap()
                .dims
                .pop();
        }
        assert_eq!(
            validate_hub_header(Arc::new(squeezed)).unwrap(),
            (ARCH.into(), 64)
        );
    } else {
        assert!(
            Model::load(Arc::new(source()), 8)
                .unwrap_err()
                .to_string()
                .contains("experimental-inkling2")
        );
        assert!(validate_hub_header(header).is_err());
    }
}

#[cfg(feature = "experimental-inkling2")]
mod executable {
    use super::*;
    use serde_json::Value as Json;
    use std::sync::atomic::{AtomicUsize, Ordering};
    fn model() -> Inkling {
        Inkling::load(Arc::new(source()), 64, Arc::new(CpuMatvec)).unwrap()
    }
    fn golden() -> Json {
        serde_json::from_str(include_str!(
            "../../../tests/fixtures/tiny-inkling2-loop-reference.json"
        ))
        .unwrap()
    }
    fn values(json: &Json) -> Vec<f32> {
        json.as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_f64().unwrap() as f32)
            .collect()
    }
    fn flat(json: &Json) -> Vec<f32> {
        json.as_array().unwrap().iter().flat_map(values).collect()
    }
    fn close(actual: &[f32], expected: &[f32], label: &str) {
        close_at(actual, expected, label, 0.00003)
    }
    fn close_at(actual: &[f32], expected: &[f32], label: &str, tolerance: f32) {
        assert_eq!(actual.len(), expected.len(), "{label} length");
        let mut worst = 0.0f32;
        for (index, (&a, &e)) in actual.iter().zip(expected).enumerate() {
            worst = worst.max((a - e).abs());
            assert!(
                (a - e).abs() <= tolerance * (1.0 + e.abs()),
                "{label}[{index}]: {a} != {e}; maximum error {worst}"
            );
        }
    }
    fn same(a: &InklingState, b: &InklingState) {
        assert_eq!(a.position, b.position);
        assert_eq!(a.expert_evaluations, b.expert_evaluations);
        assert_eq!(a.last_routes, b.last_routes);
        assert_eq!(a.last_visits, b.last_visits);
        for (a, b) in a.slots.iter().zip(&b.slots) {
            assert_eq!(a.keys, b.keys);
            assert_eq!(a.values, b.values);
            assert_eq!(a.convolution, b.convolution);
        }
    }
    #[test]
    fn inkling_nvfp4_stored_experts_and_outer_scales_match_independent_model_oracle() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-inkling2-nvfp4.gguf");
        let mut g = Gguf::open(path).unwrap();
        let stored_expert_tensors = g
            .tensors
            .values()
            .filter(|t| t.ty == crate::quant::QuantType::NVFP4)
            .count();
        g.set_expert_cache_capacity(1024 * 1024).unwrap();
        let m = Inkling::load(Arc::new(g), 64, Arc::new(CpuMatvec)).unwrap();
        let expected: Json = serde_json::from_str(include_str!(
            "../../../tests/fixtures/tiny-inkling2-nvfp4-reference.json"
        ))
        .unwrap();
        let architecture = m.architecture();
        let geometry = &expected["geometry"];
        for (key, actual) in [
            ("physical_layers", architecture.stored_layers),
            ("core_start", architecture.core_start),
            ("core_end", architecture.core_end),
            ("loop_passes", architecture.loop_passes),
            ("residual_block_size", architecture.residual_block_size),
            ("logical_visits", architecture.executed_layer_visits),
            ("experts", m.common_config().expert_count),
        ] {
            assert_eq!(actual, geometry[key].as_u64().unwrap() as usize, "{key}");
        }
        assert_eq!(stored_expert_tensors, 2 * architecture.stored_layers);
        let visits = architecture.executed_layer_visits;
        let selected = geometry["selected_experts"].as_u64().unwrap() as usize;
        assert_eq!(selected, 8);
        assert!(m.common_config().expert_count > selected);
        assert!(architecture.core_start > 0 && architecture.core_end < architecture.stored_layers);
        assert!(architecture.loop_passes > 1);
        let core = &architecture.layers[architecture.core_start..architecture.core_end];
        assert!(core.iter().any(|g| g.sliding) && core.iter().any(|g| !g.sliding));
        let evaluations_per_token: usize = (0..visits)
            .map(|slot| architecture.layers[m.geometry.physical(slot)].selected_experts)
            .sum();
        let mut state = m.new_state();
        let mut out = Step::default();
        let rows = expected["steps"].as_array().unwrap();
        for (position, row) in rows.iter().enumerate() {
            m.step(
                &mut state,
                row["token"].as_u64().unwrap() as u32,
                true,
                true,
                &mut out,
            )
            .unwrap();
            close_at(&out.hidden, &values(&row["hidden"]), "NVFP4 hidden", 0.0002);
            close_at(&out.logits, &values(&row["logits"]), "NVFP4 logits", 0.0002);
            assert_eq!(state.last_visits.len(), visits);
            assert_eq!(row["visits"].as_array().unwrap().len(), visits);
            for (actual, expected) in state
                .last_visits
                .iter()
                .zip(row["visits"].as_array().unwrap())
            {
                close_at(actual, &values(expected), "NVFP4 loop visit", 0.0002);
            }
            assert_eq!(state.routes().len(), visits);
            assert_eq!(row["routes"].as_array().unwrap().len(), visits);
            for (actual, expected) in state.routes().iter().zip(row["routes"].as_array().unwrap()) {
                assert_eq!(actual.len(), selected);
                assert_eq!(expected.as_array().unwrap().len(), selected);
                for ((id, weight), expected) in actual.iter().zip(expected.as_array().unwrap()) {
                    assert_eq!(*id, expected[0].as_u64().unwrap() as usize);
                    close(
                        &[*weight],
                        &[expected[1].as_f64().unwrap() as f32],
                        "NVFP4 route",
                    );
                }
            }
            assert_eq!(
                state.expert_evaluations(),
                ((position + 1) * evaluations_per_token) as u64
            );
        }
        assert_eq!(state.slots.len(), visits);
        assert_eq!(expected["state"].as_array().unwrap().len(), visits);
        // Unbounded intermediate state accumulates 64-wide F32 versus Python-f64
        // error: measured worst normalized state error was 0.000200126.
        // Keep the stricter existing output, visit and route gates above.
        for (slot, expected) in state
            .slots
            .iter()
            .zip(expected["state"].as_array().unwrap())
        {
            let first = state.position.saturating_sub(slot.capacity);
            let chronological = |data: &[f32]| {
                (first..state.position)
                    .flat_map(|pos| {
                        let offset = pos % slot.capacity * slot.kv_width;
                        data[offset..offset + slot.kv_width].to_vec()
                    })
                    .collect::<Vec<_>>()
            };
            close_at(
                &chronological(&slot.keys),
                &flat(&expected["keys"]),
                "NVFP4 KV keys",
                0.00025,
            );
            close_at(
                &chronological(&slot.values),
                &flat(&expected["values"]),
                "NVFP4 KV values",
                0.00025,
            );
            for (actual, expected) in slot
                .convolution
                .iter()
                .zip(expected["convolution"].as_array().unwrap())
            {
                let expected = flat(expected);
                let padding = actual.len() - expected.len();
                assert!(actual[..padding].iter().all(|&v| v == 0.0));
                close_at(
                    &actual[padding..],
                    &expected,
                    "NVFP4 convolution history",
                    0.00025,
                );
            }
        }
        // Repeated uses of both core layer types must retain different state.
        let core_layers = architecture.core_end - architecture.core_start;
        for layer in 0..core_layers {
            let mut previous = architecture.core_start + layer;
            for pass in 1..architecture.loop_passes {
                let current = architecture.stored_layers + (pass - 1) * core_layers + layer;
                assert_ne!(state.slots[previous].keys, state.slots[current].keys);
                previous = current;
            }
        }
        let cache = m.source.expert_cache_stats().unwrap();
        assert!(cache.hits > 0 && cache.resident_bytes > 0);
    }

    #[test]
    #[ignore = "requires separately captured pinned public GGUF header only; never downloads weights"]
    fn inkling_real_mainline_header_matches_loader_tokenizer_and_template_contract() {
        use sha2::{Digest, Sha256};
        let directory = PathBuf::from(
            std::env::var("NEXTORA_INKLING_HEADER_DIR").expect("set NEXTORA_INKLING_HEADER_DIR"),
        );
        let manifest: Json =
            serde_json::from_slice(&std::fs::read(directory.join("manifest.json")).unwrap())
                .unwrap();
        assert_eq!(
            manifest["revision"],
            "8078d149286eec7193795413b9e0643da6d11fa1"
        );
        let raw = std::fs::read(directory.join("header.gguf")).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(&raw)),
            manifest["header_sha256"].as_str().unwrap()
        );
        let header = RemoteHeader::parse(
            "Inkling-2-Mini-UD-Q4_K_M.gguf",
            &raw,
            manifest["file_bytes"].as_u64().unwrap(),
        )
        .unwrap();
        let g = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
        assert_eq!(g.tensors.len(), 744);
        assert_eq!(
            g.tensors
                .values()
                .filter(|t| t.ty == crate::quant::QuantType::NVFP4)
                .count(),
            40
        );
        assert_eq!(
            validate_hub_header(g.clone()).unwrap(),
            (ARCH.into(), 1048576)
        );
        let model = Inkling::prepare(g, 8192, Arc::new(CpuMatvec)).unwrap();
        assert_eq!(model.architecture().executed_layer_visits, 48);
        assert_eq!(model.common_config().experts_per_token, 8);
    }

    #[test]
    fn every_loop_visit_logit_route_and_cache_matches_independent_scalar_oracle() {
        let m = model();
        let mut state = m.new_state();
        let mut out = Step::default();
        let expected = golden();
        for (position, row) in expected["steps"].as_array().unwrap().iter().enumerate() {
            m.step(
                &mut state,
                row["token"].as_u64().unwrap() as u32,
                true,
                true,
                &mut out,
            )
            .unwrap();
            close(&out.hidden, &values(&row["hidden"]), "hidden");
            close(&out.logits, &values(&row["logits"]), "logits");
            assert_eq!(out.logits.len(), 264);
            assert!(out.logits.iter().all(|v| v.abs() <= 3.0));
            assert_eq!(state.last_visits.len(), 16);
            for (actual, expected) in state
                .last_visits
                .iter()
                .zip(row["visits"].as_array().unwrap())
            {
                close(actual, &values(expected), "visit hidden");
            }
            for (actual, expected) in state.routes().iter().zip(row["routes"].as_array().unwrap()) {
                assert_eq!(actual.len(), 8);
                for ((id, weight), expected) in actual.iter().zip(expected.as_array().unwrap()) {
                    assert_eq!(*id, expected[0].as_u64().unwrap() as usize);
                    close(
                        &[*weight],
                        &[expected[1].as_f64().unwrap() as f32],
                        "mixture weight",
                    );
                }
                close(&[actual.iter().map(|v| v.1).sum()], &[2.0], "route scale");
            }
            assert_eq!(state.expert_evaluations(), ((position + 1) * 16 * 8) as u64);
        }
        for (index, (slot, expected)) in state
            .slots
            .iter()
            .zip(expected["state"].as_array().unwrap())
            .enumerate()
        {
            let physical = m.geometry.physical(index);
            let local = m.architecture().layers[physical].sliding;
            let first = if local {
                state.position.saturating_sub(slot.capacity)
            } else {
                0
            };
            let chronological = |data: &[f32]| {
                (first..state.position)
                    .flat_map(|pos| {
                        let offset = pos % slot.capacity * slot.kv_width;
                        data[offset..offset + slot.kv_width].to_vec()
                    })
                    .collect::<Vec<_>>()
            };
            close(
                &chronological(&slot.keys),
                &flat(&expected["keys"]),
                "KV keys",
            );
            close(
                &chronological(&slot.values),
                &flat(&expected["values"]),
                "KV values",
            );
            assert_eq!(
                slot.keys.len(),
                if local {
                    3 * slot.kv_width
                } else {
                    7 * slot.kv_width
                }
            );
            for (conv, expected) in slot
                .convolution
                .iter()
                .zip(expected["convolution"].as_array().unwrap())
            {
                close(conv, &flat(expected), "convolution history");
            }
        }
        // Shared weights cannot mean shared recurrent state: learned messages
        // produce observably distinct keys in every core pass.
        assert_ne!(state.slots[2].keys, state.slots[8].keys);
        assert_ne!(state.slots[8].keys, state.slots[12].keys);
    }
    #[test]
    fn chunked_prefill_reset_and_independent_sequences_preserve_execution() {
        let m = model();
        let tokens = [65, 66, 90, 65, 88, 91, 65];
        let mut sequential = m.new_state();
        let mut expected = Step::default();
        for token in tokens {
            m.step(&mut sequential, token, true, true, &mut expected)
                .unwrap();
        }
        let mut chunked = m.new_state();
        let mut out = Step::default();
        m.prefill(&mut chunked, &tokens[..2], &mut out).unwrap();
        m.prefill(&mut chunked, &tokens[2..], &mut out).unwrap();
        same(&chunked, &sequential);
        assert_eq!(out.logits, expected.logits);
        chunked.reset();
        assert_eq!(chunked.position(), 0);
        assert_eq!(chunked.expert_evaluations(), 0);
        m.prefill(&mut chunked, &tokens, &mut out).unwrap();
        same(&chunked, &sequential);
        let mut second = m.new_state();
        m.step(&mut second, 88, true, true, &mut out).unwrap();
        same(&chunked, &sequential);
        let facade = Model::load(Arc::new(source()), 64).unwrap();
        let mut request = facade.new_sequence();
        let result = facade.prefill(&mut request, &tokens).unwrap();
        assert_eq!(result.logits, expected.logits);
        assert_eq!(request.position(), 7);
        assert!(request.kv(0).is_none());
        request.reset();
        assert_eq!(request.position(), 0);
        assert_eq!(
            facade.prefill(&mut request, &tokens).unwrap().logits,
            expected.logits
        );
    }
    #[derive(Debug)]
    struct Failing {
        remaining: AtomicUsize,
        fail_head: AtomicUsize,
    }
    impl MatvecExecutor for Failing {
        fn matvec(
            &self,
            t: &crate::gguf::Tensor<'_>,
            input: &[f32],
            output: &mut [f32],
        ) -> Result<()> {
            if self.remaining.load(Ordering::Relaxed) != usize::MAX {
                ensure!(
                    self.remaining.fetch_sub(1, Ordering::Relaxed) > 0,
                    "injected middle-visit failure"
                );
            }
            ensure!(
                !(output.len() == 272 && self.fail_head.load(Ordering::Relaxed) != 0),
                "injected output failure"
            );
            t.matvec_into(input, output)
        }
        fn name(&self) -> &'static str {
            "injected_cpu"
        }
    }
    #[test]
    fn failed_step_and_multitoken_prefill_restore_ring_kv_convolutions_and_diagnostics() {
        let executor = Arc::new(Failing {
            remaining: AtomicUsize::new(usize::MAX),
            fail_head: AtomicUsize::new(0),
        });
        let m = Inkling::load(Arc::new(source()), 64, executor.clone()).unwrap();
        let mut good = m.new_state();
        let mut actual = m.new_state();
        let mut out = Step::default();
        for s in [&mut good, &mut actual] {
            m.prefill(s, &[65, 66, 90, 65, 88], &mut out).unwrap();
        }
        executor.remaining.store(120, Ordering::Relaxed);
        assert!(m.step(&mut actual, 91, true, true, &mut out).is_err());
        same(&actual, &good);
        executor.remaining.store(usize::MAX, Ordering::Relaxed);
        executor.fail_head.store(1, Ordering::Relaxed);
        assert!(m.step(&mut actual, 91, true, true, &mut out).is_err());
        same(&actual, &good);
        // Earlier prefill tokens commit and wrap the local ring; the final
        // output failure must restore the complete original state.
        assert!(m.prefill(&mut actual, &[91, 65, 70], &mut out).is_err());
        same(&actual, &good);
        executor.fail_head.store(0, Ordering::Relaxed);
        let mut reference = Step::default();
        for token in [91, 65, 70] {
            m.step(&mut good, token, true, true, &mut reference)
                .unwrap();
            m.step(&mut actual, token, true, true, &mut out).unwrap();
            assert_eq!(out.logits, reference.logits);
            same(&actual, &good);
        }
    }
    #[test]
    fn ownership_invalid_tokens_and_context_fail_before_state_changes() {
        let m = model();
        let other = model();
        let mut s = m.new_state();
        let mut out = Step::default();
        assert!(other.step(&mut s, 65, true, true, &mut out).is_err());
        assert_eq!(s.position(), 0);
        for tokens in [vec![], vec![65, 264], vec![65; 65]] {
            assert!(m.prefill(&mut s, &tokens, &mut out).is_err());
            assert_eq!(s.position(), 0);
        }
        assert!(m.step(&mut s, 264, true, true, &mut out).is_err());
        assert_eq!(s.expert_evaluations(), 0);
    }
    #[test]
    fn malformed_architectures_and_unknown_tensors_fail_closed() {
        let check = |g: Gguf| Inkling::prepare(Arc::new(g), 8, Arc::new(CpuMatvec)).is_err();
        for (suffix, value) in [
            ("loop.start", Value::U32(1)),
            ("loop.end", Value::U32(5)),
            ("loop.count", Value::U32(0)),
            ("loop.varying", Value::Bool(true)),
            ("expert_weights_norm", Value::Bool(false)),
            ("attention.causal", Value::Bool(false)),
            ("expert_used_count", Value::U32(11)),
            ("attention.head_count_kv", Value::U32(2)),
            ("expert_gating_func", Value::U32(1)),
            ("rope.dimension_count", Value::U32(2)),
            ("vocab_size_unpadded", Value::U32(265)),
        ] {
            let mut g = source();
            g.meta.insert(format!("{ARCH}.{suffix}"), value);
            assert!(check(g), "accepted {suffix}");
        }
        for name in [
            "blk.3.loop_msg_query.weight",
            "blk.3.loop_k_ctrl_forget.weight",
            "blk.3.attn_k_conv_proj.weight",
            "blk.0.ffn_gate_up_exps.weight",
        ] {
            let mut g = source();
            g.tensors.remove(name);
            assert!(check(g), "accepted missing {name}");
        }
        let mut g = source();
        let t = g.tensors["output_norm.weight"].clone();
        g.tensors.insert("vision.weight".into(), t);
        assert!(check(g));
        let mut g = source();
        g.tensors
            .get_mut("blk.0.attn_rel_bias.weight")
            .unwrap()
            .dims[1] = 4;
        assert!(check(g));
        let mut g = source();
        g.meta.insert(
            format!("{ARCH}.attention.sliding_window_pattern"),
            Value::Array(vec![Value::Bool(true)]),
        );
        assert!(check(g));
    }
    #[test]
    fn logical_visit_memory_and_fused_expert_payload_are_accounted() {
        let g = source();
        let short = Geometry::parse(&g, 8).unwrap();
        let long = Geometry::parse(&g, 32).unwrap();
        assert_eq!(short.architecture.executed_layer_visits, 16);
        // Eight full-attention visits, not four physical full layers. Two KV
        // arrays times 8 coordinates times F32 times current+rollback copies;
        // plus the explicitly reserved context-length score scratch.
        let expected_growth = 8 * 24 * 2 * 8 * 4 * 2 + 24 * 2 * 4;
        assert_eq!(
            long.state_reserve_bytes().unwrap() - short.state_reserve_bytes().unwrap(),
            expected_growth
        );
        let plan =
            crate::memory::plan_for_managed_residency(&g, 32, 2, true, 0, 1024 * 1024 * 1024)
                .unwrap();
        assert_eq!(
            plan.state_reserve_bytes,
            2 * long.state_reserve_bytes().unwrap()
        );
        let experts: u64 = g
            .tensors
            .iter()
            .filter(|(n, _)| n.contains("_exps.weight"))
            .map(|(_, t)| t.byte_len as u64)
            .sum();
        assert_eq!(plan.routed_expert_payload_bytes, experts);
        assert_eq!(experts, 8 * 10 * (8 * 12 + 6 * 8) * 4);
    }
}
