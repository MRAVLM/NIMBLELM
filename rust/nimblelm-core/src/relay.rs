//! Gateway SSE relay hot path: split upstream bytes into lines, rewrite each
//! OpenAI chunk to the gateway contract, strip unrequested usage and build the
//! outgoing `data: ...` frames in one native call per network read.

use serde_json::{Map, Value};

use crate::text::clean_generated_text;

/// State returned by one batch of native Ollama `/api/chat` lines.
pub struct OllamaBatch {
    /// Incomplete line kept for the next read.
    pub remaining: String,
    /// `(sse_frame, has_generated_text)` in arrival order.
    pub frames: Vec<(String, bool)>,
    /// Latest `usage` object, serialized as JSON.
    pub usage: Option<String>,
    /// The upstream sent the completion marker; stop reading.
    pub done: bool,
    /// Whether the assistant role chunk was already emitted.
    pub sent_role: bool,
    /// Number of tool calls emitted so far.
    pub tool_count: usize,
}

/// Result of one batch of upstream text.
pub struct RelayBatch {
    /// Incomplete line kept for the next read.
    pub remaining: String,
    /// `(sse_frame, has_generated_text)` in arrival order.
    pub frames: Vec<(String, bool)>,
    /// Latest truthy `usage` object, serialized as JSON.
    pub usage: Option<String>,
    /// The upstream sent `data: [DONE]`; stop reading.
    pub done: bool,
}

fn is_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().map(|f| f != 0.0).unwrap_or(true),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

fn normalize_chunk(
    data: &mut Value,
    model: &str,
    clean_output: bool,
) -> Result<bool, String> {
    let obj: &mut Map<String, Value> = data
        .as_object_mut()
        .ok_or_else(|| "upstream stream chunk is not a JSON object".to_string())?;
    obj.insert("model".to_string(), Value::String(model.to_string()));
    let mut has_text = false;
    if let Some(Value::Array(choices)) = obj.get_mut("choices") {
        for choice in choices.iter_mut() {
            let Some(choice_obj) = choice.as_object_mut() else {
                continue;
            };
            for key in ["delta", "message"] {
                if let Some(Value::Object(part)) = choice_obj.get_mut(key) {
                    if let Some(reasoning) = part.remove("reasoning") {
                        let existing = part.get("reasoning_content").is_some_and(is_truthy);
                        if is_truthy(&reasoning) && !existing {
                            part.insert("reasoning_content".to_string(), reasoning);
                        }
                    }
                    if clean_output {
                        if let Some(Value::String(content)) = part.get_mut("content") {
                            *content = clean_generated_text(content);
                        }
                    }
                }
            }
            if let Some(Value::Object(delta)) = choice_obj.get("delta") {
                let content = delta.get("content").is_some_and(is_truthy);
                let reasoning = delta.get("reasoning_content").is_some_and(is_truthy);
                if content || reasoning {
                    has_text = true;
                }
            }
        }
    }
    Ok(has_text)
}

/// Process one upstream line. Returns `(frame, has_text, done)`.
fn process_line(
    line: &str,
    model: &str,
    clean_output: bool,
    forward_usage: bool,
    usage: &mut Option<String>,
) -> Result<(Option<(String, bool)>, bool), String> {
    let trimmed = line.trim();
    if trimmed.is_empty() || !trimmed.starts_with("data:") {
        return Ok((None, false));
    }
    let payload_text = trimmed[5..].trim();
    if payload_text == "[DONE]" {
        return Ok((None, true));
    }
    let mut data: Value =
        serde_json::from_str(payload_text).map_err(|err| format!("invalid upstream JSON: {err}"))?;
    if let Some(error) = data.get("error") {
        if is_truthy(error) {
            return Err(format!("upstream inference failed: {error}"));
        }
    }
    let has_text = normalize_chunk(&mut data, model, clean_output)?;
    let obj = data
        .as_object_mut()
        .ok_or_else(|| "upstream stream chunk is not a JSON object".to_string())?;
    if let Some(value) = obj.get("usage") {
        if is_truthy(value) {
            *usage = Some(value.to_string());
        }
    }
    if !forward_usage && obj.contains_key("usage") {
        obj.remove("usage");
        if !obj.get("choices").is_some_and(is_truthy) {
            return Ok((None, false));
        }
    }
    let text = serde_json::to_string(&data).map_err(|err| format!("cannot encode chunk: {err}"))?;
    Ok((Some((format!("data: {text}\n\n"), has_text)), false))
}

/// Process a chunk of decoded upstream text.
///
/// `finished` tells the function that no more text will arrive, so a trailing
/// line without `\n` is processed instead of kept in `remaining`.
pub fn process_sse(
    buffer: &str,
    model: &str,
    clean_output: bool,
    forward_usage: bool,
    finished: bool,
) -> Result<RelayBatch, String> {
    let mut batch = RelayBatch {
        remaining: String::new(),
        frames: Vec::new(),
        usage: None,
        done: false,
    };
    let mut rest = buffer;
    loop {
        if let Some(index) = rest.find('\n') {
            let line = &rest[..index];
            let line = line.strip_suffix('\r').unwrap_or(line);
            rest = &rest[index + 1..];
            let (frame, done) = process_line(line, model, clean_output, forward_usage, &mut batch.usage)?;
            if let Some(frame) = frame {
                batch.frames.push(frame);
            }
            if done {
                batch.done = true;
                return Ok(batch);
            }
        } else {
            if finished {
                let line = rest.strip_suffix('\r').unwrap_or(rest);
                let (frame, done) = process_line(line, model, clean_output, forward_usage, &mut batch.usage)?;
                if let Some(frame) = frame {
                    batch.frames.push(frame);
                }
                batch.done = done;
            } else {
                batch.remaining = rest.to_string();
            }
            return Ok(batch);
        }
    }
}

fn number_or_zero(value: Option<&Value>) -> i64 {
    value.and_then(Value::as_i64).unwrap_or(0)
}

fn compact_arguments(value: Option<&Value>) -> Value {
    match value {
        Some(Value::String(text)) => Value::String(text.clone()),
        Some(other) => Value::String(
            serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
        ),
        None => Value::String("{}".to_string()),
    }
}

/// Translate one native Ollama `/api/chat` NDJSON line to gateway SSE frames.
///
/// Mirrors `ollama.CompletionAdapter` and `iter_payloads`: the first chunk gets
/// the assistant role, thinking becomes `reasoning_content`, tool arguments are
/// encoded as JSON strings, and a done chunk is followed by a usage chunk when
/// the client asked for usage.
fn process_ollama_line(
    line: &str,
    model: &str,
    chat_id: &str,
    created: i64,
    sent_role: &mut bool,
    tool_count: &mut usize,
    clean_output: bool,
    forward_usage: bool,
    usage_out: &mut Option<String>,
) -> Result<(Vec<(String, bool)>, bool), String> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return Ok((Vec::new(), false));
    }
    let data: Value =
        serde_json::from_str(trimmed).map_err(|err| format!("invalid upstream JSON: {err}"))?;
    if let Some(error) = data.get("error") {
        if is_truthy(error) {
            return Err(format!("upstream inference failed: {error}"));
        }
    }
    let done = data.get("done").is_some_and(is_truthy);
    let message = data.get("message").and_then(Value::as_object);
    let mut delta = Map::new();
    if !*sent_role {
        delta.insert("role".to_string(), Value::String("assistant".to_string()));
        *sent_role = true;
    }
    if let Some(content) = message
        .and_then(|item| item.get("content"))
        .and_then(Value::as_str)
    {
        if !content.is_empty() {
            let cleaned = if clean_output {
                clean_generated_text(content)
            } else {
                content.to_string()
            };
            delta.insert("content".to_string(), Value::String(cleaned));
        }
    }
    if let Some(thinking) = message
        .and_then(|item| item.get("thinking"))
        .and_then(Value::as_str)
    {
        if !thinking.is_empty() {
            delta.insert(
                "reasoning_content".to_string(),
                Value::String(thinking.to_string()),
            );
        }
    }
    let has_text = delta.get("content").is_some_and(is_truthy)
        || delta.get("reasoning_content").is_some_and(is_truthy);
    if let Some(Value::Array(calls)) = message.and_then(|item| item.get("tool_calls")) {
        if !calls.is_empty() {
            let suffix = chat_id.get(9..).unwrap_or("");
            let mut converted = Vec::new();
            for call in calls {
                let Some(call_obj) = call.as_object() else {
                    continue;
                };
                let Some(function) = call_obj.get("function").and_then(Value::as_object) else {
                    continue;
                };
                let id = call_obj
                    .get("id")
                    .and_then(Value::as_str)
                    .filter(|value| !value.is_empty())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("call_{suffix}_{}", *tool_count));
                let mut function_obj = Map::new();
                function_obj.insert(
                    "name".to_string(),
                    function
                        .get("name")
                        .cloned()
                        .unwrap_or_else(|| Value::String(String::new())),
                );
                function_obj.insert(
                    "arguments".to_string(),
                    compact_arguments(function.get("arguments")),
                );
                let mut item = Map::new();
                item.insert("id".to_string(), Value::String(id));
                item.insert("type".to_string(), Value::String("function".to_string()));
                item.insert("function".to_string(), Value::Object(function_obj));
                item.insert("index".to_string(), Value::from(*tool_count));
                converted.push(Value::Object(item));
                *tool_count += 1;
            }
            if !converted.is_empty() {
                delta.insert("tool_calls".to_string(), Value::Array(converted));
            }
        }
    }
    let finish = if done {
        let reason = data
            .get("done_reason")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .unwrap_or("stop");
        let finish = if reason == "stop" && *tool_count > 0 {
            "tool_calls"
        } else {
            reason
        };
        Value::String(finish.to_string())
    } else {
        Value::Null
    };
    let mut choice = Map::new();
    choice.insert("index".to_string(), Value::from(0));
    choice.insert("delta".to_string(), Value::Object(delta));
    choice.insert("finish_reason".to_string(), finish);
    if let Some(logprobs) = data.get("logprobs") {
        if is_truthy(logprobs) {
            let mut container = Map::new();
            container.insert("content".to_string(), logprobs.clone());
            choice.insert("logprobs".to_string(), Value::Object(container));
        }
    }
    let mut base = Map::new();
    base.insert("id".to_string(), Value::String(chat_id.to_string()));
    base.insert(
        "object".to_string(),
        Value::String("chat.completion.chunk".to_string()),
    );
    base.insert("created".to_string(), Value::from(created));
    base.insert("model".to_string(), Value::String(model.to_string()));
    base.insert("choices".to_string(), Value::Array(vec![Value::Object(choice)]));
    let text = serde_json::to_string(&Value::Object(base.clone()))
        .map_err(|err| format!("cannot encode chunk: {err}"))?;
    let mut frames = vec![(format!("data: {text}\n\n"), has_text)];
    if done {
        let prompt = number_or_zero(data.get("prompt_eval_count"));
        let output = number_or_zero(data.get("eval_count"));
        let mut usage = Map::new();
        usage.insert("prompt_tokens".to_string(), Value::from(prompt));
        usage.insert("completion_tokens".to_string(), Value::from(output));
        usage.insert("total_tokens".to_string(), Value::from(prompt + output));
        if let Some(cached) = data
            .get("prompt_eval_cached_count")
            .filter(|value| !value.is_null())
        {
            let mut details = Map::new();
            details.insert("cached_tokens".to_string(), cached.clone());
            usage.insert("prompt_tokens_details".to_string(), Value::Object(details));
        }
        let usage_value = Value::Object(usage);
        *usage_out = Some(usage_value.to_string());
        if forward_usage {
            let mut usage_payload = base;
            usage_payload.insert("choices".to_string(), Value::Array(Vec::new()));
            usage_payload.insert("usage".to_string(), usage_value);
            let utext = serde_json::to_string(&Value::Object(usage_payload))
                .map_err(|err| format!("cannot encode chunk: {err}"))?;
            frames.push((format!("data: {utext}\n\n"), false));
        }
    }
    Ok((frames, done))
}

/// Process one batch of native Ollama `/api/chat` NDJSON text.
pub fn process_ollama_sse(
    buffer: &str,
    model: &str,
    chat_id: &str,
    created: i64,
    sent_role: bool,
    tool_count: usize,
    clean_output: bool,
    forward_usage: bool,
    finished: bool,
) -> Result<OllamaBatch, String> {
    let mut batch = OllamaBatch {
        remaining: String::new(),
        frames: Vec::new(),
        usage: None,
        done: false,
        sent_role,
        tool_count,
    };
    let mut rest = buffer;
    loop {
        if let Some(index) = rest.find('\n') {
            let line = &rest[..index];
            let line = line.strip_suffix('\r').unwrap_or(line);
            rest = &rest[index + 1..];
            let (frames, done) = process_ollama_line(
                line,
                model,
                chat_id,
                created,
                &mut batch.sent_role,
                &mut batch.tool_count,
                clean_output,
                forward_usage,
                &mut batch.usage,
            )?;
            batch.frames.extend(frames);
            if done {
                batch.done = true;
                return Ok(batch);
            }
        } else {
            if finished {
                let line = rest.strip_suffix('\r').unwrap_or(rest);
                let (frames, done) = process_ollama_line(
                    line,
                    model,
                    chat_id,
                    created,
                    &mut batch.sent_role,
                    &mut batch.tool_count,
                    clean_output,
                    forward_usage,
                    &mut batch.usage,
                )?;
                batch.frames.extend(frames);
                batch.done = done;
                if !done {
                    return Err(
                        "native Ollama stream ended without a completion marker".to_string(),
                    );
                }
                return Ok(batch);
            }
            batch.remaining = rest.to_string();
            return Ok(batch);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_model_and_extracts_usage() {
        let raw = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}\r\n\r\n",
            "data: {\"choices\":[],\"usage\":{\"completion_tokens\":2}}\n",
            "data: [DONE]\n\n"
        );
        let batch = process_sse(raw, "m", false, false, false).unwrap();
        assert_eq!(batch.frames.len(), 1);
        let (frame, has_text) = &batch.frames[0];
        assert!(has_text);
        assert!(frame.starts_with("data: {"));
        assert!(frame.contains("\"model\":\"m\""));
        assert_eq!(batch.usage.as_deref(), Some("{\"completion_tokens\":2}"));
        assert!(batch.done);
    }

    #[test]
    fn translates_native_ollama_lines_to_sse_frames() {
        let raw = concat!(
            "{\"message\":{\"content\":\"سلام 世界 \"},\"done\":false}\n",
            "{\"message\":{\"thinking\":\"why\",\"content\":\"tok\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":3,\"eval_count\":4}\n"
        );
        let batch = process_ollama_sse(raw, "m", "chatcmpl-abc", 1, false, 0, true, true, false).unwrap();
        assert!(batch.done);
        assert_eq!(batch.frames.len(), 3);
        assert!(batch.frames[0].1);
        assert!(batch.frames[0].0.contains("\"content\":\"سلام \""));
        assert!(batch.frames[1].0.contains("\"reasoning_content\":\"why\""));
        assert!(batch.frames[1].0.contains("\"finish_reason\":\"stop\""));
        assert!(batch.frames[2].0.contains("\"total_tokens\":7"));
        assert_eq!(
            batch.usage.as_deref(),
            Some("{\"completion_tokens\":4,\"prompt_tokens\":3,\"total_tokens\":7}")
        );
    }

    #[test]
    fn keeps_a_partial_line_for_the_next_read() {
        let first = process_sse("data: {\"choices\":[{\"delta\":{\"con", "m", false, false, false).unwrap();
        assert!(first.frames.is_empty());
        assert!(first.remaining.starts_with("data:"));
        let second = process_sse(
            &(first.remaining + "tent\":\"ok\"}}]}\n"),
            "m",
            false,
            false,
            true,
        )
        .unwrap();
        assert_eq!(second.frames.len(), 1);
        assert!(second.remaining.is_empty());
    }
}
