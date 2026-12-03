//! Real pinned T-Decision metadata and New256 boundary checks; no weight inference.
use crate::{
    gguf::{Gguf, RemoteHeader},
    protocol::{ChatRequest, ChatTemplate},
    routing::LabelProfile,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures")
}

fn pin() -> Value {
    serde_json::from_slice(&std::fs::read(fixtures().join("tdecision-header-source.json")).unwrap())
        .unwrap()
}

fn profile() -> LabelProfile {
    let pin = pin();
    let bytes =
        std::fs::read(fixtures().join(pin["label_profile"]["fixture"].as_str().unwrap())).unwrap();
    assert_eq!(
        bytes.len() as u64,
        pin["label_profile"]["bytes"].as_u64().unwrap()
    );
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        pin["label_profile"]["sha256"]
    );
    let profile: LabelProfile = serde_json::from_slice(&bytes).unwrap();
    profile.validate().unwrap();
    profile
}

#[test]
fn tdecision_published_label_profile_matches_pinned_source() {
    profile();
}

#[test]
#[ignore = "requires explicitly fetched pinned T-Decision-1-2B header; no weights"]
fn tdecision_real_header_passes_native_shapes_template_and_all_label_boundaries() {
    let manifest_path = std::env::var("NEXTORA_TDECISION_HEADER_MANIFEST")
        .expect("set NEXTORA_TDECISION_HEADER_MANIFEST");
    let manifest: Value = serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
    let pin = pin();
    for key in [
        "repo",
        "revision",
        "filename",
        "file_bytes",
        "header_bytes",
        "header_sha256",
    ] {
        assert_eq!(manifest[key], pin[key], "{key}");
    }
    let bytes = std::fs::read(manifest["header_path"].as_str().unwrap()).unwrap();
    assert_eq!(bytes.len() as u64, pin["header_bytes"].as_u64().unwrap());
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        pin["header_sha256"]
    );
    let header = RemoteHeader::parse(
        pin["filename"].as_str().unwrap(),
        &bytes,
        pin["file_bytes"].as_u64().unwrap(),
    )
    .unwrap();
    let source = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
    assert_eq!(
        crate::model::validate_hub_header(Arc::clone(&source)).unwrap(),
        ("qwen35".into(), 262144)
    );
    let model = crate::qwen35::Qwen35::prepare(
        Arc::clone(&source),
        2048,
        Arc::new(crate::model::CpuMatvec),
    )
    .unwrap();
    let config = model.common_config();
    assert_eq!(source.tensors.len(), 285);
    assert_eq!(config.block_count, 24);
    assert_eq!(config.embedding_length, 2048);
    assert_eq!(config.head_count, 8);
    assert_eq!(config.head_count_kv, 2);
    assert_eq!(config.head_dim, 256);
    assert_eq!(config.vocab_size, 248320);
    assert_eq!(config.context_length, 2048);
    assert!(!model.architecture().causal_attention);
    assert_eq!(model.architecture().full_attention_interval, 4);
    assert_eq!(model.architecture().mtp_layers, 0);
    let recurrent = source.meta["qwen35.attention.recurrent_layers"]
        .as_array()
        .unwrap();
    assert_eq!(recurrent.len(), 24);
    for (index, value) in recurrent.iter().enumerate() {
        assert_eq!(value.as_bool(), Some((index + 1) % 4 != 0));
    }
    let template_source = source.meta["tokenizer.chat_template"].as_str().unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(template_source.as_bytes())),
        pin["chat_template_sha256"]
    );
    let template = ChatTemplate::new(&source).unwrap();
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&source).unwrap();
    let profile = profile();
    for (label, &id) in profile.labels.iter().zip(&profile.token_ids) {
        assert!((id as usize) < config.vocab_size);
        assert_eq!(tokenizer.decode(&[id]).unwrap(), *label);
        assert_eq!(tokenizer.encode(label).unwrap(), vec![id]);
    }

    // Cover ordinary routing, Unicode/tool state, and the complete New256 choice
    // set. This checks the actual embedded template and native tokenizer against
    // the publisher's independent label IDs, not logits from synthetic weights.
    let all_options = profile
        .labels
        .iter()
        .enumerate()
        .map(|(index, label)| format!("{label}: Specialist {index}"))
        .collect::<Vec<_>>()
        .join("\n");
    let cases = [
        (
            "english_two_routes",
            json!({"messages":[{"role":"user","content":"Explain this compiler error."}],"tools":null}),
            "Choose the specialist matching the current request.",
            "A: General coding and editing.\nB: Research using search and reading tools."
                .to_owned(),
        ),
        (
            "unicode_tool_state",
            json!({"messages":[{"role":"user","content":"Проверь память GPU: fn main() { println!(\"英国 🦀\"); }"}],
         "tools":[{"type":"function","function":{"name":"search","parameters":{"type":"object","properties":{"query":{"type":"string"}}}}}]}),
            "Выберите подходящего специалиста.",
            "A: Code, Vulkan and memory analysis.\nB: Web research with source citations."
                .to_owned(),
        ),
        (
            "all_256_options",
            json!({"messages":[{"role":"user","content":"Choose the most suitable specialist."}],"tools":null}),
            "Choose one of the available specialists.",
            all_options,
        ),
    ];
    let mut checked = Vec::new();
    for (name, state, instruction, options) in cases {
        let content = format!(
            "Decide using the state below. Return only the label of the best option.\nState:\n{}\nQuestion:\n{instruction}\nOptions:\n{options}",
            serde_json::to_string(&state).unwrap()
        );
        let request = ChatRequest::parse(
            &json!({"model":pin["filename"],"messages":[{"role":"user","content":content}],
            "max_tokens":1,"temperature":0,"chat_template_kwargs":{"enable_thinking":false}}),
            1,
        )
        .unwrap();
        let rendered = template.render(&request).unwrap();
        // Exact simple-user rendering derived from the pinned upstream template.
        assert_eq!(
            rendered,
            format!(
                "<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
            ),
            "{name}"
        );
        let tokens = tokenizer.encode(&rendered).unwrap();
        assert!(!tokens.is_empty() && tokens.iter().all(|id| (*id as usize) < config.vocab_size));
        for (label, &id) in profile.labels.iter().zip(&profile.token_ids) {
            let extension = tokenizer.encode(&(rendered.clone() + label)).unwrap();
            assert_eq!(extension.len(), tokens.len() + 1, "{name}: {label}");
            assert_eq!(&extension[..tokens.len()], &tokens, "{name}: {label}");
            assert_eq!(extension.last(), Some(&id), "{name}: {label}");
        }
        checked.push(
            json!({"case":name,"prompt_tokens":tokens.len(),"label_extensions_checked":256,
            "fits_example_2048_limit":tokens.len() <= 2048}),
        );
    }
    let workspace = crate::qwen35::decision::workspace_bytes(config, 2048).unwrap();
    let report = json!({"header_validation":"passed","tensor_count":source.tensors.len(),
        "architecture":model.architecture(),"vocab_size":config.vocab_size,
        "label_profile_labels":256,"standalone_label_encode_decode_checks":256,
        "exact_prompt_label_extension_checks":768,"cases":checked,
        "context_used_for_shape_preparation":2048,"decision_workspace_bytes_at_2048":workspace,
        "scope":"Header geometry/quantization/tokenizer/template and workspace arithmetic only; no weight inference, state allocation, full-file integrity or performance validation."});
    println!("{}", serde_json::to_string_pretty(&report).unwrap());
    if let Ok(output) = std::env::var("NEXTORA_TDECISION_HEADER_REPORT") {
        std::fs::write(
            output,
            serde_json::to_string_pretty(&report).unwrap() + "\n",
        )
        .unwrap();
    }
}
