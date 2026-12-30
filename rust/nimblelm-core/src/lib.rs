//! NimbleLM core: performance-sensitive primitives in Rust.
//!
//! PyO3 extension module (`nimblelm_core`). Python uses it directly; the
//! pure-Python implementations in `nimblelm` stay as the fallback.

// PyO3 generates a no-op `.into()` on `PyErr` for fallible `#[pyfunction]`s;
// clippy's `useless_conversion` fires on that generated code, so allow it here.
#![allow(clippy::useless_conversion)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

mod relay;
mod text;

// ---------- text and gateway hot paths ----------

#[pyfunction]
fn persian_normalize(text: &str) -> String {
    text::normalize_persian(text)
}

#[pyfunction]
fn persian_has_persian(text: &str) -> bool {
    text::has_persian(text)
}

#[pyfunction]
fn persian_char_stats(text: &str) -> (usize, usize, usize, usize, bool) {
    text::char_stats(text)
}

#[pyfunction]
fn clean_generated_text(text: &str) -> String {
    text::clean_generated_text(text)
}

#[pyfunction]
fn has_rtl(text: &str) -> bool {
    text::has_rtl(text)
}

#[pyfunction]
fn detect_scripts(text: &str) -> Vec<String> {
    text::detect_scripts(text)
}

/// `(remaining, frames, usage_json, done)` for one batch of upstream SSE text.
#[pyfunction]
#[pyo3(signature = (buffer, model_id, clean_output = false, forward_usage = false, finished = false))]
#[allow(clippy::type_complexity)]
fn relay_process(
    buffer: &str,
    model_id: &str,
    clean_output: bool,
    forward_usage: bool,
    finished: bool,
) -> PyResult<(String, Vec<(String, bool)>, Option<String>, bool)> {
    let batch = relay::process_sse(buffer, model_id, clean_output, forward_usage, finished)
        .map_err(PyValueError::new_err)?;
    Ok((batch.remaining, batch.frames, batch.usage, batch.done))
}

/// `(remaining, frames, usage_json, done, sent_role, tool_count)` for one batch
/// of native Ollama `/api/chat` NDJSON lines.
#[pyfunction]
#[pyo3(signature = (buffer, model_id, chat_id, created, sent_role, tool_count, clean_output = false, forward_usage = false, finished = false))]
#[allow(clippy::too_many_arguments)]
#[allow(clippy::type_complexity)]
fn ollama_relay_process(
    buffer: &str,
    model_id: &str,
    chat_id: &str,
    created: i64,
    sent_role: bool,
    tool_count: usize,
    clean_output: bool,
    forward_usage: bool,
    finished: bool,
) -> PyResult<(
    String,
    Vec<(String, bool)>,
    Option<String>,
    bool,
    bool,
    usize,
)> {
    let batch = relay::process_ollama_sse(
        buffer,
        model_id,
        chat_id,
        created,
        sent_role,
        tool_count,
        clean_output,
        forward_usage,
        finished,
    )
    .map_err(PyValueError::new_err)?;
    Ok((
        batch.remaining,
        batch.frames,
        batch.usage,
        batch.done,
        batch.sent_role,
        batch.tool_count,
    ))
}

#[pymodule]
fn nimblelm_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(persian_normalize, m)?)?;
    m.add_function(wrap_pyfunction!(persian_has_persian, m)?)?;
    m.add_function(wrap_pyfunction!(persian_char_stats, m)?)?;
    m.add_function(wrap_pyfunction!(clean_generated_text, m)?)?;
    m.add_function(wrap_pyfunction!(has_rtl, m)?)?;
    m.add_function(wrap_pyfunction!(detect_scripts, m)?)?;
    m.add_function(wrap_pyfunction!(relay_process, m)?)?;
    m.add_function(wrap_pyfunction!(ollama_relay_process, m)?)?;
    Ok(())
}
