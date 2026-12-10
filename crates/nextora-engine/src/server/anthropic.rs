//! Conservative Anthropic Messages <-> native Chat Completions translation.
//! This is a text/function tool subset, not a claim of full Claude Code compatibility.
use anyhow::{Context, Result, bail, ensure};
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::io::Write;

fn text_blocks(value: &Value) -> Result<String> {
    if let Some(text) = value.as_str() { return Ok(text.to_string()); }
    let blocks = value.as_array().context("content must be text or a text-block array")?;
    let mut text = String::new();
    for block in blocks {
        ensure!(block["type"] == "text", "only text blocks are supported (no image, audio, or thinking blocks)");
        text.push_str(block["text"].as_str().context("text block requires text")?);
    }
    Ok(text)
}

/// Translate a supported Anthropic request to the native protocol.
/// Unsupported controls fail before model resolution or cold loading.
pub(super) fn to_chat(value: &Value) -> Result<Value> {
    let obj = value.as_object().context("Anthropic request must be a JSON object")?;
    const ALLOWED: &[&str] = &[
        "model", "messages", "system", "max_tokens", "stream", "temperature",
        "top_p", "stop_sequences", "tools", "tool_choice",
    ];
    for key in obj.keys() {
        ensure!(ALLOWED.contains(&key.as_str()), "unsupported Anthropic request field: {key}");
    }
    let stream = match obj.get("stream") {
        None => false,
        Some(value) => value.as_bool().context("stream must be boolean")?,
    };
    let model = value["model"].as_str().filter(|s| !s.is_empty())
        .context("model must name a local model or registered alias")?;
    let max_tokens = value["max_tokens"].as_u64().filter(|n| *n > 0)
        .context("max_tokens must be a positive integer")?;
    let source = value["messages"].as_array().context("messages must be an array")?;
    ensure!(!source.is_empty() && source.len() <= 4096, "messages must contain 1..=4096 entries");

    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = obj.get("system") {
        let text = text_blocks(system)?;
        if !text.is_empty() { messages.push(json!({"role":"system","content":text})); }
    }

    for source_message in source {
        let message = source_message.as_object().context("message must be an object")?;
        ensure!(message.len() == 2 && message.contains_key("role") && message.contains_key("content"),
            "Anthropic messages support only role and content");
        let role = source_message["role"].as_str().context("message role must be a string")?;
        ensure!(matches!(role, "user" | "assistant"), "message role must be user or assistant");
        let content = &source_message["content"];
        if content.is_string() {
            messages.push(json!({"role":role,"content":content}));
            continue;
        }
        let blocks = content.as_array().context("message content must be text or an array")?;
        let mut text = String::new();
        let mut calls = Vec::new();
        let mut results = Vec::new();
        for block in blocks {
            let kind = block["type"].as_str().context("content block type required")?;
            match (role, kind) {
                (_, "text") => text.push_str(block["text"].as_str().context("text block requires text")?),
                ("assistant", "tool_use") => {
                    let id = block["id"].as_str().filter(|v| !v.is_empty()).context("tool_use needs id")?;
                    let name = block["name"].as_str().filter(|v| !v.is_empty()).context("tool_use needs name")?;
                    let args = block.get("input").context("tool_use needs input")?;
                    ensure!(args.is_object(), "tool_use input must be an object");
                    calls.push(json!({"id":id,"type":"function",
                        "function":{"name":name,"arguments":args}}));
                }
                ("user", "tool_result") => {
                    let id = block["tool_use_id"].as_str().filter(|v| !v.is_empty())
                        .context("tool_result needs tool_use_id")?;
                    ensure!(block.get("is_error").is_none_or(Value::is_boolean),
                        "tool_result is_error must be boolean");
                    let result = text_blocks(block.get("content").context("tool_result needs content")?)?;
                    results.push(json!({"role":"tool","tool_call_id":id,"content":result}));
                }
                _ => bail!("unsupported Anthropic content block {kind} for {role}"),
            }
        }
        if role == "assistant" {
            let mut entry = json!({"role":"assistant","content":text});
            if !calls.is_empty() { entry["tool_calls"] = json!(calls); }
            messages.push(entry);
        } else if !results.is_empty() {
            ensure!(text.is_empty(), "mixed user text and tool results are not supported");
            messages.extend(results);
        } else {
            messages.push(json!({"role":"user","content":text}));
        }
    }

    let mut chat = json!({"model":model,"messages":messages,"max_tokens":max_tokens,
        "stream":stream,"chat_template_kwargs":{"enable_thinking":false}});
    for key in ["temperature", "top_p"] {
        if let Some(value) = obj.get(key) { chat[key] = value.clone(); }
    }
    if let Some(stop) = obj.get("stop_sequences") {
        ensure!(stop.is_array(), "stop_sequences must be an array");
        chat["stop"] = stop.clone();
    }
    if let Some(choice) = obj.get("tool_choice") {
        let action = choice["type"].as_str().context("tool_choice.type must be provided")?;
        ensure!(choice.as_object().is_some_and(|c| c.len() == 1), "unsupported tool_choice option");
        ensure!(matches!(action,"auto"|"none"), "only tool_choice auto/none is supported");
        chat["tool_choice"] = json!(action);
    }
    if let Some(tools) = obj.get("tools") {
        let tools = tools.as_array().context("tools must be an array")?;
        ensure!(tools.len() <= 128, "too many tools");
        let mut converted = Vec::new();
        let mut names = BTreeSet::new();
        for tool in tools {
            ensure!(tool.as_object().is_some_and(|t| t.keys().all(|k|
                matches!(k.as_str(), "name" | "description" | "input_schema"))),
                "only local function names, descriptions and input schemas are supported");
            let name = tool["name"].as_str().filter(|v| !v.is_empty()).context("tool name required")?;
            ensure!(names.insert(name), "duplicate tool name");
            let schema = tool.get("input_schema").context("tool input_schema required")?;
            ensure!(schema.is_object(), "tool input_schema must be an object");
            let mut func = json!({"name":name, "parameters":schema});
            if let Some(description) = tool.get("description") {
                ensure!(description.is_string(), "tool description must be text");
                func["description"] = description.clone();
            }
            converted.push(json!({"type":"function","function":func}));
        }
        chat["tools"] = json!(converted);
    }
    Ok(chat)
}

/// Share one conversion and argument-validation path for JSON and SSE.
pub(super) fn from_chat(value: &Value, matched_stop: Option<&str>) -> Result<Value> {
    let message = &value["choices"][0]["message"];
    let mut content = Vec::new();
    if let Some(text) = message["content"].as_str().filter(|s| !s.is_empty()) {
        content.push(json!({"type":"text","text":text}));
    }
    if let Some(calls) = message.get("tool_calls") {
        for call in calls.as_array().context("tool_calls must be an array")? {
            let id = call["id"].as_str().context("tool call id missing")?;
            let name = call["function"]["name"].as_str().context("tool name missing")?;
            let raw = &call["function"]["arguments"];
            let input = match raw {
                Value::String(text) => serde_json::from_str::<Value>(text)?,
                Value::Object(_) => raw.clone(),
                _ => bail!("tool arguments must contain a JSON object"),
            };
            ensure!(input.is_object(), "tool arguments must be a JSON object");
            content.push(json!({"type":"tool_use","id":id,"name":name,"input":input}));
        }
    }
    let reason = match value["choices"][0]["finish_reason"].as_str() {
        Some("length") => "max_tokens",
        Some("tool_calls") => "tool_use",
        Some("stop") if matched_stop.is_some() => "stop_sequence",
        Some("stop") => "end_turn",
        _ => bail!("unsupported finish reason"),
    };
    Ok(json!({"id":value["id"],"type":"message","role":"assistant","model":value["model"],
        "content":content,"stop_reason":reason,
        "stop_sequence":matched_stop.filter(|_| reason == "stop_sequence"),
        "usage":{"input_tokens":value["usage"]["prompt_tokens"],
                 "output_tokens":value["usage"]["completion_tokens"]}}))
}

fn event(stream: &mut impl Write, data: Value) -> Result<()> {
    // The event name comes from the adapter, never from generated text.
    let kind = data["type"].as_str().context("missing event type")?;
    write!(stream, "event: {kind}\ndata: {data}\n\n")?;
    stream.flush()?;
    Ok(())
}

pub(super) fn start(stream: &mut impl Write, id: &str, model: &str, tokens: usize) -> Result<()> {
    event(stream, json!({"type":"message_start","message":{
        "id":id,"type":"message","role":"assistant","model":model,"content":[],
        "stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":tokens,"output_tokens":0}
    }}))
}

pub(super) fn error(stream: &mut impl Write, message: &str) -> Result<()> {
    event(stream, json!({"type":"error","error":{"type":"api_error","message":message}}))
}

pub(super) fn text_delta(stream: &mut impl Write, first: bool, text: &str) -> Result<()> {
    if text.is_empty() {
        return Ok(());
    }
    if first {
        event(stream, json!({"type":"content_block_start","index":0,
            "content_block":{"type":"text","text":""}}))?;
    }
    event(stream, json!({"type":"content_block_delta","index":0,
        "delta":{"type":"text_delta","text":text}}))
}

/// Close any live text block, then send only fully parsed and validated tool
/// calls. The converter emits at most one text block, before all tool blocks.
pub(super) fn finish(stream: &mut impl Write, message: &Value, prefix: &str) -> Result<()> {
    let blocks = message["content"].as_array().context("missing message content")?;
    let text = blocks.first().and_then(|b| b["text"].as_str()).unwrap_or("");
    let Some(suffix) = text.strip_prefix(prefix) else {
        return error(stream, "streamed prefix differs from final text");
    };
    text_delta(stream, prefix.is_empty(), suffix)?;
    for (index, block) in blocks.iter().enumerate() {
        if block["type"] == "tool_use" {
            let input = serde_json::to_string(&block["input"])?;
            event(stream, json!({"type":"content_block_start","index":index,
                "content_block":{"type":"tool_use","id":block["id"],"name":block["name"],"input":{}}}))?;
            event(stream, json!({"type":"content_block_delta","index":index,
                "delta":{"type":"input_json_delta","partial_json":input}}))?;
        }
        event(stream, json!({"type":"content_block_stop","index":index}))?;
    }
    event(stream, json!({"type":"message_delta",
        "delta":{"stop_reason":message["stop_reason"],"stop_sequence":message["stop_sequence"]},
        "usage":{"output_tokens":message["usage"]["output_tokens"]}}))?;
    event(stream, json!({"type":"message_stop"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::ChatRequest;

    #[test]
    fn text_round_trip_and_limits() {
        let input=json!({"model":"model.gguf","max_tokens":64,"system":"You are concise.",
            "messages":[{"role":"user","content":[{"type":"text","text":"Hello"}]}]});
        let chat=to_chat(&input).unwrap();
        assert_eq!(chat["messages"][0]["role"],"system");
        assert_eq!(chat["messages"][1]["content"],"Hello");
        assert!(ChatRequest::parse(&chat,256).is_ok());
        let output=from_chat(&json!({"id":"msg1","model":"model.gguf",
            "choices":[{"message":{"content":"Hi"},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":5,"completion_tokens":2}}), None).unwrap();
        assert_eq!(output["content"][0]["text"],"Hi");
        assert_eq!(output["usage"]["output_tokens"],2);
        assert_eq!(output["stop_reason"],"end_turn");
    }

    #[test]
    fn tool_history_preserves_pairing() {
        let input=json!({"model":"m","max_tokens":32,"messages":[
            {"role":"user","content":"Read code"},
            {"role":"assistant","content":[{"type":"text","text":"Reading"},
              {"type":"tool_use","id":"toolu_1","name":"read_file","input":{"path":"main.rs"}}]},
            {"role":"user","content":[{"type":"tool_result","tool_use_id":"toolu_1","content":"source"}]}
        ],"tools":[{"name":"read_file","description":"read file","input_schema":{"type":"object"}}]});
        // System instructions are optional. The bridge must preserve the
        // assistant call and its result regardless of a leading system turn.
        for with_system in [false, true] {
            let mut request = input.clone();
            if with_system {
                request["system"] = json!("Read the requested file.");
            }
            let chat = to_chat(&request).unwrap();
            let messages = chat["messages"].as_array().unwrap();
            let offset = usize::from(with_system);
            assert_eq!(messages.len(), offset + 3);
            if with_system {
                assert_eq!(messages[0]["role"], "system");
            }
            assert_eq!(messages[offset]["role"], "user");
            let assistant = &messages[offset + 1];
            assert_eq!(assistant["role"], "assistant");
            let call = &assistant["tool_calls"][0];
            assert_eq!(call["id"], "toolu_1");
            assert_eq!(call["function"]["name"], "read_file");
            assert_eq!(call["function"]["arguments"]["path"], "main.rs");
            let result = &messages[offset + 2];
            assert_eq!(result["role"], "tool");
            assert_eq!(result["tool_call_id"], call["id"]);
            assert_eq!(result["content"], "source");
            assert!(ChatRequest::parse(&chat, 256).is_ok());
            let mut orphan = chat.clone();
            orphan["messages"][offset + 2]["tool_call_id"] = json!("missing");
            assert!(ChatRequest::parse(&orphan, 256).is_err());
        }
        let response=from_chat(&json!({"id":"x","model":"m","choices":[{"message":{"content":"",
            "tool_calls":[{"id":"toolu_2","function":{"name":"read_file","arguments":"{\"path\":\"x\"}"}}]},
            "finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":4}}), None).unwrap();
        assert_eq!(response["content"][0]["input"]["path"],"x");
        assert_eq!(response["stop_reason"],"tool_use");
    }

    #[test]
    fn reject_unimplemented_features_explicitly() {
        let base=json!({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}]});
        for (field, val) in [("stream",json!("true")),("top_k",json!(5)),("thinking",json!({"type":"enabled"})),
            ("tool_choice",json!({"type":"any"})),("stop_sequences",json!("stop"))] {
            let mut request=base.clone();request[field]=val;
            assert!(to_chat(&request).is_err(), "{field} unexpectedly accepted");
        }
        let mut bad=base;
        bad["messages"]=json!([{"role":"user","content":[{"type":"image","source":{}}]}]);
        assert!(to_chat(&bad).is_err());
    }

    fn events(buffer: Vec<u8>) -> Vec<Value> {
        let wire = String::from_utf8(buffer).unwrap();
        assert!(wire.ends_with("\n\n"));
        wire.split_terminator("\n\n").map(|frame| {
            let (name, data) = frame.split_once("\ndata: ").unwrap();
            let value: Value = serde_json::from_str(data).unwrap();
            assert_eq!(name.strip_prefix("event: ").unwrap(), value["type"].as_str().unwrap());
            value
        }).collect()
    }

    #[test]
    fn streaming_preserves_utf8_and_indexes_validated_tools() {
        let request = to_chat(&json!({"model":"m","max_tokens":16,"stream":true,
            "messages":[{"role":"user","content":"hello"}]})).unwrap();
        let parsed = ChatRequest::parse(&request, 256).unwrap();
        assert!(parsed.stream && !parsed.thinking);
        let mut wire = Vec::new();
        start(&mut wire, "msg", "local", 7).unwrap();
        text_delta(&mut wire, true, "café\n").unwrap();
        text_delta(&mut wire, false, "😀").unwrap();
        let message = from_chat(&json!({"id":"msg","model":"local","choices":[{
            "message":{"content":"café\n😀!","tool_calls":[
                {"id":"a","function":{"name":"read","arguments":{"path":"あ\n.rs"}}},
                {"id":"b","function":{"name":"list","arguments":"{}"}}]},
            "finish_reason":"tool_calls"}],"usage":{"prompt_tokens":7,"completion_tokens":11}
        }), None).unwrap();
        finish(&mut wire, &message, "café\n😀").unwrap();
        let got = events(wire);
        assert_eq!(got.len(), 14);
        assert_eq!(got[0]["message"]["usage"]["input_tokens"], 7);
        assert_eq!(got[1]["content_block"]["type"], "text");
        assert_eq!(got[2]["delta"]["text"], "café\n");
        assert_eq!(got[3]["delta"]["text"], "😀");
        assert_eq!(got[4]["delta"]["text"], "!");
        assert_eq!(got[5]["type"], "content_block_stop");
        for (offset, index, id) in [(6usize, 1usize, "a"), (9, 2, "b")] {
            assert_eq!(got[offset]["content_block"]["id"], id);
            assert_eq!(got[offset]["content_block"]["input"], json!({}));
            assert_eq!(got[offset + 1]["delta"]["type"], "input_json_delta");
            let args = got[offset + 1]["delta"]["partial_json"].as_str().unwrap();
            assert_eq!(serde_json::from_str::<Value>(args).unwrap(), message["content"][index]["input"]);
            assert_eq!(got[offset + 2], json!({"type":"content_block_stop","index":index}));
        }
        assert_eq!(got[12]["delta"]["stop_reason"], "tool_use");
        assert_eq!(got[12]["usage"]["output_tokens"], 11);
        assert_eq!(got[13]["type"], "message_stop");
    }

    #[test]
    fn streaming_stop_sequences_and_errors_do_not_fabricate_content() {
        let response = json!({"id":"msg","model":"m","choices":[
            {"message":{"content":""},"finish_reason":"stop"}],
            "usage":{"prompt_tokens":2,"completion_tokens":1}});
        let message = from_chat(&response, Some("stop!")).unwrap();
        let mut wire = Vec::new();
        finish(&mut wire, &message, "").unwrap();
        let got = events(wire);
        assert_eq!(got.len(), 2);
        assert_eq!(got[0]["delta"], json!({"stop_reason":"stop_sequence","stop_sequence":"stop!"}));
        assert_eq!(got[1]["type"], "message_stop");
        let mut failed = Vec::new();
        finish(&mut failed, &message, "changed").unwrap();
        let got = events(failed);
        assert_eq!(got.len(), 1);
        assert_eq!(got[0]["type"], "error");
        assert_eq!(got[0]["error"]["type"], "api_error");
    }
}
