//! Native decision routing under the same cold-load, sequence and global
//! admission limits as generation. The decision permit is dropped before a
//! specialist is loaded, avoiding a permit/load dependency cycle.
use super::*;
use router::{Router, RouterError};

pub(super) fn resolve(
    server: &Arc<Server>,
    router: &Arc<Router>,
    raw: &Value,
    stream: &TcpStream,
    deadline: Instant,
    body_bytes: usize,
) -> std::result::Result<Option<(String, Value)>, RouterError> {
    let requested = raw["model"].as_str().unwrap_or("");
    let Some(policy) = router.decision_policy(requested) else {
        return Ok(None);
    };
    let started = Instant::now();
    let config = &policy.config;
    let fallback = |reason: &str, detail: Option<String>, tokens: Option<usize>| {
        Some((
            config.fallback.clone(),
            json!({"classifier":config.model,
            "model":config.fallback,"reason":reason,"detail":detail,
            "prompt_tokens":tokens,"loaded":router.ready(&config.fallback),
            "seconds":started.elapsed().as_secs_f64(),"fallback":true}),
        ))
    };
    let parsed =
        ChatRequest::parse(raw, 1_048_576).map_err(|e| RouterError::new(400, e.to_string()))?;
    // Keep the roles and tool definitions intact as input data for the trained
    // decision model; only the administrator defines routing criteria.
    let state = json!({"messages":parsed.messages,"tools":parsed.tools});
    let mut content = format!(
        "Decide using the state below. Return only the label of the best option.\nState:\n{}\nQuestion:\n{}\nOptions:\n",
        serde_json::to_string(&state).map_err(|e| RouterError::new(400, e.to_string()))?,
        config.instruction
    );
    for (index, route) in config.routes.iter().enumerate() {
        if index != 0 {
            content.push('\n');
        }
        content.push_str(&policy.profile.labels[index]);
        content.push_str(": ");
        content.push_str(&route.description);
    }
    let lease = match router.acquire(&config.model, stream, deadline, body_bytes) {
        Ok(lease) => lease,
        Err(error) if error.status == 499 || error.status == 504 => return Err(error),
        Err(error) => {
            return Ok(fallback(
                "classifier_unavailable",
                Some(error.message),
                None,
            ));
        }
    };
    let model = &lease.model;
    if !model.model.is_decision_model() {
        return Err(RouterError::new(
            400,
            "configured classifier is not a native decision model",
        ));
    }
    let question = ChatRequest::parse(
        &json!({"model":model.id,
        "messages":[{"role":"user","content":content}],"max_tokens":1,
        "temperature":0,"chat_template_kwargs":{"enable_thinking":false}}),
        1,
    )
    .map_err(|e| RouterError::new(400, e.to_string()))?;
    let text = model
        .template
        .render(&question)
        .map_err(|e| RouterError::new(400, format!("decision template: {e}")))?;
    let prompt = model
        .model
        .tokenizer
        .encode(&text)
        .map_err(|e| RouterError::new(400, e.to_string()))?;
    if prompt.is_empty()
        || prompt.len() > config.max_input_tokens
        || prompt.len() > model.model.context()
    {
        return Ok(fallback(
            "classifier_prompt_exceeds_limit",
            None,
            Some(prompt.len()),
        ));
    }
    for (label, &id) in policy
        .profile
        .labels
        .iter()
        .zip(&policy.profile.token_ids)
        .take(config.routes.len())
    {
        let extension = model
            .model
            .tokenizer
            .encode(&(text.clone() + label))
            .map_err(|e| RouterError::new(400, e.to_string()))?;
        if extension.len() != prompt.len() + 1
            || extension[..prompt.len()] != prompt
            || extension.last() != Some(&id)
        {
            return Err(RouterError::new(
                400,
                "decision profile does not match the checkpoint tokenizer at the exact assistant prefix",
            ));
        }
    }
    let _permit = server
        .admission
        .acquire_until(stream, prompt.len(), deadline)
        .map_err(|(status, message)| RouterError::new(status, message))?;
    let pool = Arc::clone(&server.pool.read().unwrap());
    let logits = pool.install(|| {
        model.model.decision_logits(&prompt, || {
            Instant::now() >= deadline || disconnected(stream)
        })
    });
    if disconnected(stream) {
        return Err(RouterError::new(499, "client disconnected"));
    }
    if Instant::now() >= deadline {
        return Err(RouterError::new(504, "decision request deadline exceeded"));
    }
    let logits = match logits {
        Ok(values) => values,
        Err(error) => {
            return Ok(fallback(
                "classifier_evaluation_failed",
                Some(error.to_string()),
                Some(prompt.len()),
            ));
        }
    };
    let selected = crate::routing::select(config, &policy.profile, &logits)
        .map_err(|e| RouterError::new(500, e.to_string()))?;
    let model_id = selected.model.clone();
    let mut report =
        serde_json::to_value(selected).map_err(|e| RouterError::new(500, e.to_string()))?;
    report["classifier"] = json!(config.model);
    report["prompt_tokens"] = json!(prompt.len());
    report["seconds"] = json!(started.elapsed().as_secs_f64());
    report["loaded"] = json!(router.ready(&model_id));
    report["execution"] = json!("native_cpu_full_question");
    report["probability_scope"] = json!("allowed_labels_not_task_success_guarantees");
    Ok(Some((model_id, report)))
}

pub(super) fn preview(
    server: &Arc<Server>,
    stream: &mut TcpStream,
    request: &Request,
) -> Result<()> {
    let Some(router) = &server.router else {
        return json_response(
            stream,
            409,
            &error_value("decision preview requires router mode"),
        );
    };
    let raw: Value = match serde_json::from_slice(&request.body) {
        Ok(value) => value,
        Err(error) => return json_response(stream, 400, &error_value(&error.to_string())),
    };
    let deadline = Instant::now() + server.admission.state.lock().unwrap().timeout;
    match resolve(server, router, &raw, stream, deadline, request.body.len()) {
        Ok(Some((selected, report))) => json_response(
            stream,
            200,
            &json!({"model":selected,"decision":report,"target_loaded":router.ready(&selected)}),
        ),
        Ok(None) => json_response(
            stream,
            400,
            &error_value("model must be the configured native decision alias"),
        ),
        Err(error) => router_error(stream, error),
    }
}
