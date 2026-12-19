//! Gateway SSE relay hot path: split upstream bytes into lines, rewrite each
//! OpenAI chunk to the gateway contract, strip unrequested usage and build the
//! outgoing `data: ...` frames in one native call per network read.

use serde_json::{Map, Value};

use crate::text::clean_generated_text;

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
