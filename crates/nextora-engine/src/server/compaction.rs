//! Explicit context tools, sharing model routing, memory reservations and inference admission.
use super::*;
use crate::context_compaction::{
    CompactionRequest, MAX_SUMMARY_BYTES, Mode, SUMMARY_STOP, TokenBudget,
};

struct Failure {
    status: u16,
    message: String,
}
type Outcome<T> = std::result::Result<T, Failure>;
impl Failure {
    fn new(status: u16, message: impl std::fmt::Display) -> Self {
        Self {
            status,
            message: message.to_string(),
        }
    }
}

pub(super) fn handle(
    server: &Arc<Server>,
    stream: &mut TcpStream,
    request: &Request,
) -> Result<()> {
    let mode = if request.path == "/api/context/summarize" {
        Mode::Native
    } else {
        Mode::Caller
    };
    match prepare(server, stream, request, mode) {
        Ok(value) => json_response(stream, 200, &value),
        Err(error) if error.status == 499 => Ok(()),
        Err(error) => json_response(stream, error.status, &error_value(&error.message)),
    }
}

fn prepare(
    server: &Arc<Server>,
    stream: &mut TcpStream,
    request: &Request,
    mode: Mode,
) -> Outcome<Value> {
    // All structural validation precedes a possible cold load.
    let (input, plan) =
        CompactionRequest::parse(&request.body, mode).map_err(|e| Failure::new(400, e))?;
    let queue_deadline = Instant::now() + server.admission.state.lock().unwrap().timeout;
    let mut routed = if let Some(router) = &server.router {
        Some(
            router
                .acquire(&input.model, stream, queue_deadline, request.body.len())
                .map_err(|e| Failure::new(e.status, e.message))?,
        )
    } else {
        None
    };
    let loaded = if let Some(lease) = &routed {
        Arc::clone(&lease.model)
    } else {
        let gate = server.admission.state.lock().unwrap();
        if gate.changing {
            return Err(Failure::new(503, "service configuration is changing"));
        }
        let loaded = server.loaded.read().unwrap().clone().ok_or_else(|| {
            Failure::new(
                503,
                "context compaction requires a loaded model for exact token accounting",
            )
        })?;
        if input.model != loaded.id {
            return Err(Failure::new(
                400,
                "requested model is not loaded; select an exact catalogue ID with POST /api/models/load",
            ));
        }
        loaded
    };
    if let Some(lease) = &mut routed {
        lease.route["execution_backend"] = json!(loaded.model.backend());
    }
    if mode == Mode::Native && loaded.model.is_decision_model() {
        return Err(Failure::new(400,
            "native summarization requires a causal generation model; this checkpoint is a decision classifier"));
    }
    let original = input
        .chat(&input.messages, loaded.default_max_tokens)
        .map_err(|e| Failure::new(400, e))?;
    let before = tokenize(&loaded, &original)?.len();
    drop(original);
    if input.max_tokens >= loaded.model.context() {
        return Err(Failure::new(
            400,
            "max_tokens must leave space for a prompt within model context",
        ));
    }
    let mut generation = None;
    let summary = match mode {
        Mode::Caller => input
            .summary
            .as_ref()
            .expect("validated summary")
            .trim()
            .to_owned(),
        Mode::Native => {
            let max_tokens = input
                .max_summary_tokens
                .unwrap_or(256.min(loaded.default_max_tokens));
            if max_tokens > loaded.default_max_tokens {
                return Err(Failure::new(
                    400,
                    format!(
                        "max_summary_tokens exceeds this model's output cap {}",
                        loaded.default_max_tokens
                    ),
                ));
            }
            let mut summary_request = plan
                .summary_request(&input, max_tokens)
                .map_err(|e| Failure::new(400, e))?;
            summary_request.model = loaded.id.clone();
            let text = loaded
                .template
                .render(&summary_request)
                .map_err(|e| Failure::new(400, format!("summary chat template: {e}")))?;
            summary_request.opens_reasoning = text.trim_end().ends_with("<think>");
            let prompt = loaded
                .model
                .tokenizer
                .encode(&text)
                .map_err(|e| Failure::new(400, e))?;
            if prompt.is_empty()
                || prompt
                    .len()
                    .checked_add(max_tokens)
                    .is_none_or(|n| n > loaded.model.context())
            {
                return Err(Failure::new(
                    422,
                    format!(
                        "summary prompt {} + output {} exceeds context {}; compact earlier, select an earlier end, or supply a caller summary",
                        prompt.len(),
                        max_tokens,
                        loaded.model.context()
                    ),
                ));
            }
            let queue_started = Instant::now();
            // The router lease stays alive through inference: model residency and
            // per-model sequence limits remain governed by its shared budgets.
            let _permit = server
                .admission
                .acquire_until(stream, prompt.len(), queue_deadline)
                .map_err(|(status, message)| Failure::new(status, message))?;
            if let Some(lease) = &mut routed {
                lease.route["generation_queue_seconds"] =
                    json!(queue_started.elapsed().as_secs_f64());
            }
            if routed.is_none()
                && server
                    .loaded
                    .read()
                    .unwrap()
                    .as_ref()
                    .is_none_or(|m| !Arc::ptr_eq(m, &loaded))
            {
                return Err(Failure::new(
                    409,
                    "model changed while request was preparing; retry",
                ));
            }
            let mut lease = loaded
                .lease(&prompt, Some("nextora:context-summary:v1"))
                .map_err(|e| Failure::new(503, format!("sequence allocation: {e}")))?;
            // A summary is an intermediate task, never an ordinary-chat cache.
            lease.cacheable = false;
            let deadline =
                Instant::now() + Duration::from_secs(input.summary_timeout_secs.unwrap_or(60));
            let pool = Arc::clone(&server.pool.read().unwrap());
            let result = pool.install(|| {
                summarize(
                    server,
                    stream,
                    &loaded,
                    lease,
                    &summary_request,
                    &prompt,
                    deadline,
                )
            })?;
            generation = Some(json!({"model":loaded.id,"prompt_tokens":prompt.len(),
                "completion_tokens":result.tokens,"max_summary_tokens":max_tokens,
                "finish_reason":result.finish,"truncated":false,"seconds":result.seconds,
                "timeout_secs":input.summary_timeout_secs.unwrap_or(60)}));
            result.text
        }
    };
    let messages = plan
        .apply(&input.messages, &summary)
        .map_err(|e| Failure::new(422, e))?;
    let compacted = input
        .chat(&messages, loaded.default_max_tokens)
        .map_err(|e| Failure::new(422, e))?;
    let after = tokenize(&loaded, &compacted)?.len();
    let budget = TokenBudget::check(
        before,
        after,
        loaded.model.context(),
        input.max_tokens,
        input.target_prompt_tokens,
    )
    .map_err(|e| Failure::new(422, e))?;
    Ok(
        json!({"model":loaded.id,"messages":messages,"summary":summary,
        "summary_source":if mode == Mode::Native { "native_model" } else { "caller" },
        "automatic_summary":mode == Mode::Native,"generation":generation,
        "compaction":plan,"inserted_messages":2,"token_budget":budget,
        "routing":routed.as_ref().map(|r| &r.route)}),
    )
}

fn tokenize(loaded: &ServedModel, request: &ChatRequest) -> Outcome<Vec<u32>> {
    let text = loaded
        .template
        .render(request)
        .map_err(|e| Failure::new(400, format!("chat template: {e}")))?;
    loaded
        .model
        .tokenizer
        .encode(&text)
        .map_err(|e| Failure::new(400, e))
}

struct GeneratedSummary {
    text: String,
    tokens: usize,
    finish: &'static str,
    seconds: f64,
}
fn check_running(stream: &TcpStream, deadline: Instant) -> Outcome<()> {
    if disconnected(stream) {
        return Err(Failure::new(499, "client disconnected"));
    }
    if Instant::now() >= deadline {
        return Err(Failure::new(
            504,
            "local summary execution deadline exceeded",
        ));
    }
    Ok(())
}

fn summarize(
    server: &Server,
    stream: &TcpStream,
    loaded: &Arc<ServedModel>,
    mut lease: SequenceLease,
    request: &ChatRequest,
    prompt: &[u32],
    deadline: Instant,
) -> Outcome<GeneratedSummary> {
    let started = Instant::now();
    let cached = lease.history.len();
    let mut trace = server.insight.begin(prompt.len(), cached);
    let state = lease.state.as_mut().expect("leased sequence");
    for chunk in prompt[cached..].chunks(server.args.prefill_chunk_tokens) {
        check_running(stream, deadline)?;
        lease.output = loaded
            .model
            .prefill(state, chunk)
            .map_err(|e| Failure::new(503, format!("summary prefill failed: {e}")))?;
        lease.history.extend_from_slice(chunk);
    }
    trace.prefill_finished(started.elapsed());
    let decode_started = Instant::now();
    let mut sampler = Sampler::new(request.seed, prompt);
    let mut tokens = Vec::with_capacity(request.max_tokens);
    let mut text = String::new();
    let mut finish = "length";
    let mut decoder = loaded.model.tokenizer.stream_decoder();
    for n in 0..request.max_tokens {
        check_running(stream, deadline)?;
        let token = sampler
            .sample(&lease.output.logits, request)
            .map_err(|e| Failure::new(503, e))?;
        if loaded.model.tokenizer.is_eos(token) {
            finish = "stop";
            break;
        }
        tokens.push(token);
        if let Some(next) = decoder(token).map_err(|e| Failure::new(503, e))? {
            text.push_str(&next);
        }
        if text.contains(SUMMARY_STOP) {
            finish = "stop";
            break;
        }
        if text.len() > MAX_SUMMARY_BYTES + SUMMARY_STOP.len() {
            return Err(Failure::new(422, "generated summary exceeds 65536 bytes"));
        }
        if n + 1 < request.max_tokens {
            loaded
                .model
                .step_into(state, token, &mut lease.output)
                .map_err(|e| Failure::new(503, format!("summary generation failed: {e}")))?;
            lease.history.push(token);
        }
    }
    check_running(stream, deadline)?;
    text = loaded
        .model
        .tokenizer
        .decode(&tokens)
        .map_err(|e| Failure::new(503, e))?;
    if let Some(at) = text.find(SUMMARY_STOP) {
        text.truncate(at);
        finish = "stop";
    }
    if finish == "length" {
        return Err(Failure::new(
            422,
            "local summary reached max_summary_tokens without completing; increase the cap or supply a caller summary",
        ));
    }
    let message =
        parse_output(&text, request, "context-summary").map_err(|e| Failure::new(503, e))?;
    let text = message["content"].as_str().unwrap_or("").trim().to_owned();
    crate::context_compaction::validate_summary(&text).map_err(|e| Failure::new(422, e))?;
    trace.complete(tokens.len(), decode_started.elapsed().as_secs_f64());
    Ok(GeneratedSummary {
        text,
        tokens: tokens.len(),
        finish,
        seconds: started.elapsed().as_secs_f64(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_deadline_and_disconnect_are_checked_before_native_work() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (stream, _) = listener.accept().unwrap();
        assert!(check_running(&stream, Instant::now() + Duration::from_secs(5)).is_ok());
        let expired = check_running(&stream, Instant::now()).err().unwrap();
        assert_eq!(expired.status, 504);
        client.shutdown(std::net::Shutdown::Both).unwrap();
        // Wait for the peer's FIN to reach the server socket before polling it.
        stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        assert_eq!(stream.peek(&mut [0u8; 1]).unwrap(), 0);
        let disconnected = check_running(&stream, Instant::now() + Duration::from_secs(5))
            .err()
            .unwrap();
        assert_eq!(disconnected.status, 499);
    }
}
