//! Pinned upstream DR-Tulu2 protocol checks. Synthetic inference lives in the HTTP harness.
use crate::{
    gguf::Gguf,
    protocol::{ChatRequest, ChatTemplate, parse_output},
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/dr-tulu2")
}
fn reference() -> Value {
    serde_json::from_slice(&std::fs::read(fixtures().join("cases.json")).unwrap()).unwrap()
}
fn template() -> ChatTemplate {
    let mut source = Gguf::open(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-qwen35.gguf"),
    )
    .unwrap();
    source.meta.insert(
        "tokenizer.chat_template".into(),
        crate::gguf::Value::String(
            std::fs::read_to_string(fixtures().join("chat_template.jinja")).unwrap(),
        ),
    );
    ChatTemplate::new(&source).unwrap()
}

#[test]
fn dr_tulu2_source_fixtures_match_pinned_hashes() {
    let manifest: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("source.json")).unwrap()).unwrap();
    assert_eq!(
        manifest["revision"],
        "bde87918a2252548660c1ed7cdb46bc87fc341d9"
    );
    for (name, entry) in manifest["files"].as_object().unwrap() {
        let bytes = std::fs::read(fixtures().join(name)).unwrap();
        assert_eq!(
            bytes.len() as u64,
            entry["bytes"].as_u64().unwrap(),
            "{name}"
        );
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            entry["sha256"].as_str().unwrap(),
            "{name}"
        );
    }
}

#[test]
fn dr_tulu2_official_template_matches_independent_jinja_cases() {
    let reference = reference();
    let template = template();
    assert_eq!(reference["cases"].as_array().unwrap().len(), 10);
    for case in reference["cases"].as_array().unwrap() {
        let request = ChatRequest::parse(&case["request"], 4096).unwrap();
        assert_eq!(
            template.render(&request).unwrap(),
            case["expected"].as_str().unwrap(),
            "{}",
            case["name"]
        );
    }
}

#[test]
fn dr_tulu2_preserves_active_tool_loop_reasoning_with_official_query_boundary() {
    let template = template();
    for case in reference()["cases"].as_array().unwrap() {
        let request = ChatRequest::parse(&case["request"], 4096).unwrap();
        let rendered = template.render(&request).unwrap();
        match case["name"].as_str().unwrap() {
            "active_research_loop_preserves_both_reasoning_steps" => {
                assert!(rendered.contains("FIRST_RESEARCH_PLAN"));
                assert!(rendered.contains("SECOND_RESEARCH_PLAN"));
                assert_eq!(rendered.matches("<tool_response>").count(), 2);
            }
            "older_user_query_reasoning_follows_official_template" => {
                assert!(!rendered.contains("OLD_QUERY_REASONING"));
                assert!(rendered.contains("Earlier answer."));
            }
            "literal_content_reasoning_markup" => {
                assert!(rendered.contains("INLINE_RESEARCH_PLAN"))
            }
            "plain_reasoning" => assert!(rendered.ends_with("<think>\n")),
            "plain_nonreasoning" => assert!(rendered.ends_with("<think>\n\n</think>\n\n")),
            _ => (),
        }
    }
}

#[test]
fn dr_tulu2_source_rendered_tool_outputs_round_trip_and_resume() {
    let template = template();
    let data = reference();
    for case in data["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|c| c.get("wire_output").is_some())
    {
        let mut request = ChatRequest::parse(&case["request"], 4096).unwrap();
        let wire = case["wire_output"].as_str().unwrap();
        for open in [false, true] {
            request.opens_reasoning = open;
            let output = if open {
                wire.strip_prefix("<think>\n").unwrap()
            } else {
                wire
            };
            let message = parse_output(output, &request, "dr-test").unwrap();
            assert_eq!(message["reasoning_content"], case["expected_reasoning"]);
            let calls = message["tool_calls"].as_array().unwrap();
            assert_eq!(
                calls.len(),
                case["expected_calls"].as_array().unwrap().len()
            );
            for (actual, expected) in calls.iter().zip(case["expected_calls"].as_array().unwrap()) {
                assert_eq!(actual["function"]["name"], expected["name"]);
                let args: Value =
                    serde_json::from_str(actual["function"]["arguments"].as_str().unwrap())
                        .unwrap();
                assert_eq!(args, expected["arguments"], "{}", case["name"]);
            }
            let mut continued = case["request"].clone();
            let messages = continued["messages"].as_array_mut().unwrap();
            messages.push(message.clone());
            for call in calls {
                messages.push(json!({"role":"tool","tool_call_id":call["id"],"content":"Observed result from the client tool service."}));
            }
            let continued = ChatRequest::parse(&continued, 4096).unwrap();
            let rendered = template.render(&continued).unwrap();
            assert!(rendered.contains("Observed result from the client tool service."));
            assert!(rendered.contains(case["expected_reasoning"].as_str().unwrap()));
        }
    }
}

#[test]
#[ignore = "requires explicitly fetched pinned DR-Tulu2 GGUF header; no weights"]
fn dr_tulu2_real_header_passes_native_shape_quant_tokenizer_and_template_checks() {
    let path = std::env::var("NEXTORA_DR_TULU2_HEADER_MANIFEST")
        .expect("set NEXTORA_DR_TULU2_HEADER_MANIFEST");
    let manifest: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(
        manifest["revision"],
        "71847f39f71b2c9efa2eb76676c599f008e8fd22"
    );
    let pin: Value =
        serde_json::from_slice(&std::fs::read(fixtures().join("source.json")).unwrap()).unwrap();
    for key in [
        "repo",
        "revision",
        "filename",
        "file_bytes",
        "header_bytes",
        "header_sha256",
    ] {
        assert_eq!(manifest[key], pin["gguf"][key], "{key}");
    }
    let bytes = std::fs::read(manifest["header_path"].as_str().unwrap()).unwrap();
    assert_eq!(
        format!("{:x}", Sha256::digest(&bytes)),
        manifest["header_sha256"]
    );
    let header = crate::gguf::RemoteHeader::parse(
        manifest["filename"].as_str().unwrap(),
        &bytes,
        manifest["file_bytes"].as_u64().unwrap(),
    )
    .unwrap();
    let source = Arc::new(Gguf::from_remote_headers(vec![header]).unwrap());
    assert_eq!(
        crate::model::validate_hub_header(Arc::clone(&source)).unwrap(),
        ("qwen35".into(), 262144)
    );
    let model = crate::qwen35::Qwen35::prepare(
        Arc::clone(&source),
        8192,
        Arc::new(crate::model::CpuMatvec),
    )
    .unwrap();
    assert_eq!(model.common_config().block_count, 32);
    assert_eq!(model.common_config().embedding_length, 2560);
    assert_eq!(model.common_config().head_count_kv, 4);
    assert_eq!(model.common_config().head_dim, 256);
    assert_eq!(model.common_config().vocab_size, 248320);
    // This published conversion contains no MTP tensors: do not infer support
    // from the original Transformers config's mtp_num_hidden_layers=1 alone.
    assert!(source.meta.get("qwen35.nextn_predict_layers").is_none());
    assert_eq!(
        source.meta["tokenizer.chat_template"].as_str().unwrap(),
        std::fs::read_to_string(fixtures().join("chat_template.jinja")).unwrap()
    );
    let tokenizer = crate::tokenizer::Tokenizer::from_gguf(&source).unwrap();
    let template = ChatTemplate::new(&source).unwrap();
    let cases = reference();
    for case in cases["cases"].as_array().unwrap() {
        let request = ChatRequest::parse(&case["request"], 4096).unwrap();
        let rendered = template.render(&request).unwrap();
        assert_eq!(rendered, case["expected"].as_str().unwrap());
        let ids = tokenizer.encode(&rendered).unwrap();
        assert!(!ids.is_empty() && ids.iter().all(|id| *id < 248320));
    }
    let memory = crate::memory::plan_for_managed_residency(
        &source,
        8192,
        1,
        true,
        0,
        16 * 1024 * 1024 * 1024,
    )
    .unwrap();
    println!(
        "{}",
        json!({"header_validation":"passed","tensor_count":source.tensors.len(),"context_used_for_planning":8192,
        "state_slots":1,"state_reserve_bytes":memory.state_reserve_bytes,"dense_page_allowance_bytes":memory.dense_page_allowance_bytes,
        "scope":"header geometry/tokenizer/template and conservative planning only; no weight inference or allocation"})
    );
}
