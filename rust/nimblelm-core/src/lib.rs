//! NimbleLM core: performance-sensitive primitives in Rust.
//!
//! Single crate exposing BOTH a PyO3 extension module (`nimblelm_core`)
//! and a C ABI (no_mangle) so the same binary serves Python (fast path)
//! and ctypes (fallback).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::os::raw::c_double;

mod relay;
mod text;

// ---------- core implementations (shared) ----------

fn softmax_impl(v: &mut [f64]) {
    if v.is_empty() {
        return;
    }
    let mut max = f64::NEG_INFINITY;
    for &x in v.iter() {
        if x > max {
            max = x;
        }
    }
    let mut sum = 0.0;
    for x in v.iter_mut() {
        *x = (*x - max).exp();
        sum += *x;
    }
    if sum > 0.0 {
        for x in v.iter_mut() {
            *x /= sum;
        }
    }
}

fn dot_impl(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    let mut acc2 = 0.0;
    let mut acc3 = 0.0;
    let mut i = 0;
    while i + 4 <= n {
        acc0 += a[i] * b[i];
        acc1 += a[i + 1] * b[i + 1];
        acc2 += a[i + 2] * b[i + 2];
        acc3 += a[i + 3] * b[i + 3];
        i += 4;
    }
    let mut acc = acc0 + acc1 + acc2 + acc3;
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

fn norm_impl(v: &[f64]) -> f64 {
    let mut acc0 = 0.0;
    let mut acc1 = 0.0;
    let mut acc2 = 0.0;
    let mut acc3 = 0.0;
    let mut i = 0;
    let n = v.len();
    while i + 4 <= n {
        acc0 += v[i] * v[i];
        acc1 += v[i + 1] * v[i + 1];
        acc2 += v[i + 2] * v[i + 2];
        acc3 += v[i + 3] * v[i + 3];
        i += 4;
    }
    let mut acc = acc0 + acc1 + acc2 + acc3;
    while i < n {
        acc += v[i] * v[i];
        i += 1;
    }
    acc.sqrt()
}

// ---------- PyO3 functions ----------

#[pyfunction]
fn softmax(values: Vec<f64>) -> PyResult<Vec<f64>> {
    let mut v = values;
    softmax_impl(&mut v);
    Ok(v)
}

#[pyfunction]
fn dot(a: Vec<f64>, b: Vec<f64>) -> f64 {
    dot_impl(&a, &b)
}

#[pyfunction]
fn norm(values: Vec<f64>) -> f64 {
    norm_impl(&values)
}

#[pyfunction]
fn argmax(values: Vec<f64>) -> usize {
    if values.is_empty() {
        return 0;
    }
    let mut best = 0usize;
    let mut bestv = values[0];
    for (i, &v) in values.iter().enumerate().skip(1) {
        if v > bestv {
            bestv = v;
            best = i;
        }
    }
    best
}

#[pyfunction]
fn scale(values: Vec<f64>, factor: f64) -> Vec<f64> {
    values.into_iter().map(|x| x * factor).collect()
}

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
) -> PyResult<(String, Vec<(String, bool)>, Option<String>, bool, bool, usize)> {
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
    m.add_function(wrap_pyfunction!(softmax, m)?)?;
    m.add_function(wrap_pyfunction!(dot, m)?)?;
    m.add_function(wrap_pyfunction!(norm, m)?)?;
    m.add_function(wrap_pyfunction!(argmax, m)?)?;
    m.add_function(wrap_pyfunction!(scale, m)?)?;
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

// ---------- C ABI (ctypes fallback) ----------

#[no_mangle]
pub extern "C" fn nimble_softmax(data: *mut c_double, n: usize) -> c_double {
    if data.is_null() || n == 0 {
        return 0.0;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(data, n) };
    let mut v: Vec<f64> = slice.to_vec();
    softmax_impl(&mut v);
    slice.copy_from_slice(&v);
    v.iter().sum()
}

#[no_mangle]
pub extern "C" fn nimble_dot(a: *const c_double, b: *const c_double, n: usize) -> c_double {
    if a.is_null() || b.is_null() || n == 0 {
        return 0.0;
    }
    let a = unsafe { std::slice::from_raw_parts(a, n) };
    let b = unsafe { std::slice::from_raw_parts(b, n) };
    dot_impl(a, b)
}

#[no_mangle]
pub extern "C" fn nimble_norm(data: *const c_double, n: usize) -> c_double {
    if data.is_null() || n == 0 {
        return 0.0;
    }
    let s = unsafe { std::slice::from_raw_parts(data, n) };
    norm_impl(s)
}

#[no_mangle]
pub extern "C" fn nimble_scale(data: *mut c_double, n: usize, factor: c_double) {
    if data.is_null() || n == 0 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(data, n) };
    for v in slice.iter_mut() {
        *v *= factor;
    }
}

#[no_mangle]
pub extern "C" fn nimble_argmax(data: *const c_double, n: usize) -> usize {
    if data.is_null() || n == 0 {
        return 0;
    }
    let s = unsafe { std::slice::from_raw_parts(data, n) };
    let mut best = 0usize;
    let mut bestv = s[0];
    for (i, &v) in s.iter().enumerate().skip(1) {
        if v > bestv {
            bestv = v;
            best = i;
        }
    }
    best
}