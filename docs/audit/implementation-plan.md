# Implementation plan — verified status

Last verified: 2026-12-09 (this machine, gateway at 127.0.0.1:8000)

## Order of work
1. Create `packages/llm-agent`. Add safe filesystem and terminal tools.
2. Add approvals, audit log, and undo snapshots.
3. Add memory types with secret filtering and conflict notes.
4. Add a model registry in YAML and a real KV estimate.
5. Add auto draft selection with a benchmark gate.
6. Add rich rendering blocks in the UI: code, tables, HTML preview, quiz, chart.
7. Add search activity events and sources.
8. Add skills and MCP behind the same permission model.
9. Add file extractors and local voice transcription.
10. Add CI, security docs, and final release checks.

## Rules for every step
- Test first or test right after. Run the smallest check that proves the change.
- Do not run long Rust builds or large model downloads on this machine.
- Do not store secrets in memory, logs, or audit files.
- Do not execute model output directly. Validate and approve first.
- Keep the supplied logo. Do not replace it.
- Keep UI icons as SVG. Do not add emoji icons.

## Verified status (2026-12-09)

Done and checked on this machine:
- Auto prompt improver is wired hidden: user text stays visible in the UI,
  the optimized copy goes only to the model (`ui/dist/index.html`
  `performSend` + `ui/dist/agent-ui.js` `improvePrompt`, route
  `POST /v1/prompt/improve`). Settings: Auto optimize mode, Reasoning panel,
  Speculative decoding mode (Auto/Off/Advanced). Short greetings are skipped
  by the improver. Debug diff: `localStorage nimblelm_prompt_debug=1`.
- Search activity hook calls `NLM.searchActivity` before streaming when web
  search ran; no fabricated reasoning is shown.
- Sandboxed HTML preview (`sandbox="allow-scripts"`, `referrerpolicy`),
  feedback row (thumbs + reasons) and memory suggestion flow exist in
  `agent-ui.js`; feedback route `POST/GET/DELETE /v1/feedback` verified live.
- Agent package: permissions, audit with secret redaction, unified-diff
  patching (bottom-up, no write on failure), memory store with secret
  blocking, terminal hardening (no chaining, no shell).
- Tests: `18 passed, 1 skipped` (symlink test skipped on Windows).
- `node --check` passes for `agent-ui.js` and the inline script in
  `index.html`.
- Gateway runs light (`127.0.0.1:8000`); `/healthz`, `/v1/prompt/improve`,
  `/v1/feedback` all returned 200 in live checks.

Added after the first status pass (tested):
- File ingestion module `llm_agent/files/extract.py`: content-based type
  detection, PDF (fitz/pypdf), DOCX, XLSX, PPTX, HTML, text/code, secret scan,
  workspace boundary, archive quarantine with zip-slip blocking. Routes
  `POST /v1/files`, `POST /v1/files/extract`, `POST /v1/files/quarantine`.
  Docs: `docs/files.md`. Tests: `tests/test_files_extract.py`.
- Local speech-to-text `llm_gateway/audio.py`. It uses faster-whisper, then a
  whisper.cpp binary. The route answers 501 with install steps when neither is
  present. Docs: `docs/voice.md`.
- Gateway settings are saved to `.nimblelm/settings.json` and loaded at start.
  A new app instance reads them back (covered by a test).
- Settings modal is now tab based (General / Appearance / Memory / Sync) with
  card rows and thin scrollbars. Checked in the browser: tabs switch, no
  console errors.
- Test count: `29 passed, 1 skipped`.

Logo restore and live run (2026-12-09):
- The original mark is `assets/brand/logo-mark.png` (610x420, transparent).
  The UI used an older SVG stand-in. The header, empty state, avatar and
  favicon now load the PNG. `tests/test_brand_logo.py` guards the file hash
  and the HTML references. Docs: `docs/brand.md`.
- Ollama was not running, so every model showed `available: false`. Started
  `ollama serve`; `qwen2.5:3b` and `qwen2.5:1.5b-instruct` are now available
  on the RTX 4060.
- Live chat checked in the browser: a Persian question got a Persian answer
  through the gateway stream. A direct API call returned `2+2 is 4.`.
- Fixed a system prompt line that told the model to start with «می‌توانم».
  That line made the 3B model open with a broken sentence. The reply is now
  natural Persian.
- Full test run: `55 passed, 1 skipped`.

Still open (not claimed done):
- Math/KaTeX, interactive quiz/chart blocks, artifact system backend.
- Approvals UI and approval queue in the gateway.
- No local Whisper backend is installed on this machine, so voice stays on the
  browser fallback until one is added.
- Rust extension build and CI matrix (no git repo in this folder yet:
  `fatal: not a git repository`, so branch `feature/nimblelm-agent-platform`
  and commits are still pending).
- Model downloads (vision/draft) were not pulled on this machine.

## Next steps
1. Restore/create the git repo, branch `feature/nimblelm-agent-platform`,
   small commits.
2. Run ruff/mypy and the full repo test suite.
3. Finish Settings tabs, file ingestion, Whisper local route.
4. Benchmark speculative decoding per model; auto-disable if slower.
