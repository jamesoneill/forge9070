//! Opt-in single-string last-token embeddings for local Qwen3 models.
//! Raw text in, final normalised hidden state out. No learned pooling head.
use super::*;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct EmbeddingRequest {
    model: String,
    input: String,
    encoding_format: Option<String>,
}

fn parse(body: &[u8]) -> Result<EmbeddingRequest> {
    let request: EmbeddingRequest = serde_json::from_slice(body)?;
    ensure!(!request.model.trim().is_empty() && !request.input.trim().is_empty(),
        "model ID and one nonempty input string are required");
    ensure!(request.encoding_format.as_deref().is_none_or(|format| format == "float"),
        "only float embeddings are supported");
    Ok(request)
}

fn normalize(values: &mut [f32]) -> Result<()> {
    let length = values.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>().sqrt();
    ensure!(length.is_finite() && length > 0.0, "invalid embedding norm");
    for value in values { *value = (f64::from(*value) / length) as f32; }
    Ok(())
}

pub(super) fn handle(server: &Arc<Server>, stream: &mut TcpStream, body: &[u8]) -> Result<()> {
    let request = match parse(body) {
        Ok(v) => v,
        Err(e) => return json_response(stream, 400, &error_value(&e.to_string())),
    };
    let deadline = Instant::now() + server.admission.state.lock().unwrap().timeout;
    let route = if let Some(router) = &server.router {
        match router.acquire(&request.model, stream, deadline, body.len()) {
            Ok(lease) => Some(lease),
            Err(e) => return router_error(stream, e),
        }
    } else { None };
    let loaded = if let Some(lease) = &route {
        Arc::clone(&lease.model)
    } else {
        let gate = server.admission.state.lock().unwrap();
        if gate.changing {
            drop(gate);
            return json_response(stream, 503, &error_value("service configuration is changing"));
        }
        let selected = server.loaded.read().unwrap().clone();
        drop(gate);
        match selected {
            Some(m) if m.id == request.model => m,
            _ => return json_response(stream, 400, &error_value("select the exact loaded model ID")),
        }
    };
    let config = loaded.model.config();
    if !matches!(config.architecture.as_str(), "qwen3" | "qwen3moe") {
        return json_response(stream, 400, &error_value("last-token embeddings require Qwen3 or Qwen3 MoE"));
    }
    let tokens = match loaded.model.tokenizer.encode(&request.input) {
        Ok(tokens) if !tokens.is_empty() && tokens.len() <= loaded.model.context() => tokens,
        _ => return json_response(stream, 400, &error_value("invalid embedding input or context exceeded")),
    };
    let _permit = match server.admission.acquire_until(stream, tokens.len(), deadline) {
        Ok(p) => p,
        Err((499, _)) => return Ok(()),
        Err((status, message)) => return json_response(stream, status, &error_value(message)),
    };
    if route.is_none() && server.loaded.read().unwrap().as_ref().is_none_or(|m| !Arc::ptr_eq(m, &loaded)) {
        return json_response(stream, 409, &error_value("model changed before embedding admission"));
    }
    let pool = Arc::clone(&server.pool.read().unwrap());
    let result = pool.install(|| -> Result<Option<Vec<f32>>> {
        // Empty prefix forces a reset. Raw embedding inputs are never shared
        // with chat, snapshots or subsequent embeddings.
        let mut lease = loaded.lease(&[], None)?;
        lease.cacheable = false;
        let state = lease.state.as_mut().context("missing sequence")?;
        for chunk in tokens.chunks(server.args.prefill_chunk_tokens) {
            if disconnected(stream) { return Ok(None); }
            loaded.model.prefill_chunk_into(state, chunk, tokens.len(), &mut lease.output)?;
        }
        ensure!(lease.output.hidden.len() == config.embedding_length, "wrong embedding width");
        normalize(&mut lease.output.hidden)?;
        Ok(Some(std::mem::take(&mut lease.output.hidden)))
    });
    match result {
        Ok(None) => Ok(()),
        Ok(Some(vector)) => json_response(stream, 200, &json!({
            "object":"list","model":loaded.id,"pooling":"last_token_l2",
            "data":[{"object":"embedding","index":0,"embedding":vector}],
            "usage":{"prompt_tokens":tokens.len(),"total_tokens":tokens.len()},
            "routing":route.as_ref().map(|lease| &lease.route)
        })),
        Err(error) => json_response(stream, 503, &error_value(&error.to_string())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn validate_before_cold_load() {
        assert!(parse(br#"{"model":"local","input":"abc","encoding_format":"float"}"#).is_ok());
        for request in [
            r#"{"model":"local","input":"  "}"#,
            r#"{"model":"local","input":["abc"]}"#,
            r#"{"model":"local","input":"abc","dimensions":1}"#,
            r#"{"model":"local","input":"abc","encoding_format":"base64"}"#,
        ] { assert!(parse(request.as_bytes()).is_err()); }
        let mut v = [3., 4.];
        normalize(&mut v).unwrap();
        assert_eq!(v, [0.6, 0.8]);
        assert!(normalize(&mut [0., 0.]).is_err());
        assert!(normalize(&mut [f32::INFINITY, 1.]).is_err());
    }
}
