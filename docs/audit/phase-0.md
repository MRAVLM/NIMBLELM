# Phase 0 audit — 2026-12-09

## What exists now
- Gateway works. It has routing, fallback, admission, metrics, context trim, response cache, warmup, prompt optimizer, web search, and streaming.
- The chat UI uses the supplied SVG logos and icon sprite. The assistant avatar uses `logo-square.svg`.
- `nimblelm/optimize.py` is hardware-aware. It picks quant, context, physical batch, KV quant, threads, and notes.
- `nimblelm/hardware.py` detects physical cores and estimates memory fit.
- `scripts/bench_gateway.py` measures TTFT, total time, decode speed, and cache hit time.
- Rust core source exists in `rust/nimblelm-core`. The built extension is not present on this machine.

## Measured results on this machine
Hardware seen by the tools: RTX 4060 8 GB, 6 physical cores, 12 logical cores, 16 GB RAM.

Long prompt, 3 runs, `persian` model, 8 output tokens:
- `num_batch=256`: TTFT p50 0.1085 s, p95 0.269 s, mean total 0.2339 s.
- `num_batch=512`: TTFT p50 0.0793 s, p95 0.1021 s, mean total 0.1699 s.
- Sample is small. Treat as a signal, not a final claim.

Short prompt, 3 runs, `persian` model, `num_batch=256`:
- TTFT p50 0.0745 s, p95 0.1946 s.
- Decode 85.39 tokens/s p50.
- Cache: miss 0.1008 s, hit 0.0111 s, ratio 9.08.

## Missing pieces
- `packages/llm-agent` does not exist. Root `pyproject.toml` still references it.
- `nimblelm/server.py` is still a simple proxy. It overlaps the gateway.
- No `SECURITY.md`. No threat model. No agent audit log.
- No CI workflow. No `.github` folder.
- No settings store. No memory database. No skills system. No MCP client.
- No voice transcription path. No PDF/DOCX/XLSX/audio extractors.
- Model registry is small. It has no per-model architecture fields or checksums.
- `estimate_fit` uses a rough KV heuristic. It does not use layers, heads, or head dim.
- Rust extension is not built here. Python falls back to NumPy or pure Python.
- `check_js_tmp.js` is a temp file in the repo root. It must be deleted.
- Temporary screenshots in `ui/check-*.png` must be removed before release.

## Brand source of truth
Current supplied brand files:
- `assets/brand/logo-mark.svg`
- `assets/brand/logo-square.svg`
- `assets/brand/logo-mark.png`

UI copies:
- `ui/dist/logo-mark.svg`
- `ui/dist/logo-square.svg`
- `ui/logo-mark.svg`
- `ui/logo-square.svg`

Rule: do not redesign the logo. If the original asset is missing, write:
`Original logo asset missing. Waiting for supplied original.`

## Security gaps
- No secret scanner.
- No path traversal tests.
- No command risk tests.
- No prompt-injection labels for file/web content.
- No audit log for tool calls.

## Next phases
1. Build `packages/llm-agent` with safe tools and approvals.
2. Unify the entry points: gateway + agent API + UI.
3. Add memory, skills, MCP, files, and voice in small steps.
4. Improve the fit estimator with real architecture fields.
5. Add CI and security docs.
