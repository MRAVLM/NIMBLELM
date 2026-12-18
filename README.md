# NimbleLM

Small-model ecosystem for low-resource hardware (Persian + English).

Built on a foundation of local-llm-platform patterns. No from-scratch foundation
training; evaluates open weights (Qwen3, SmolLM2) and documents selection.

## Goals

- Minimize memory footprint
- Maximize tokens/second
- Minimize time-to-first-token (TTFT)
- Acceptable quality for target use cases
- Fully offline operation
- Simple deployment
- Reproducible benchmarks

## Features

- Hardware detection (CPU/GPU, VRAM, RAM)
- Model selection with VRAM-fit scoring
- Optimization config generation for llama.cpp
- Persian text normalization and RTL support
- OpenAI-compatible inference server proxy
- Benchmarking with llm-bench
- Evaluation with llm-evals

## Quick start

```bash
# Detect hardware
nimblelm hardware

# List models
nimblelm models list

# Normalize Persian text
nimblelm normalize "سلام دنیا"

# Generate optimization config
nimblelm optimize qwen3-1.7b
```

## Structure

```
nimblelm/          # Core package
packages/
  llm-bench/       # Benchmarking tool
  evals/           # Evaluation framework
services/
  gateway/         # OpenAI-compatible gateway
configs/           # Configuration files
docs/              # Documentation
scripts/           # Utility scripts
```

## Local chat UI

The gateway serves the glass UI from `ui/dist` on `http://127.0.0.1:8000`.
The current local configuration uses the installed **Qwen3.5 4B** through native
Ollama. Older Qwen2.5 profiles remain available for machines with those weights.

```bash
# Start Ollama first, then the gateway (with workspace dependencies installed)
uv run python -m llm_gateway --config configs/gateway-local.yaml
```

### Models and downloads

`configs/gateway-local.yaml` expects `qwen3.5:4b` to be installed already. Use
`python -m nimblelm.cli models local` to inspect your machine. The following
Qwen2.5 commands are optional legacy profiles, not required for the current setup.

The agent does not download model files. Pull them yourself. If your VPN has a
data cap, **turn the VPN off before these downloads**. Model files are large.

```bash
ollama pull qwen2.5:3b            # default: better Persian
ollama pull qwen2.5:1.5b-instruct # fast option
ollama pull qwen2.5:0.5b          # optional draft model
ollama pull qwen2.5vl:3b          # images (about 3 GB)
ollama pull llama3.2:3b           # multilingual option
ollama pull qwen3:1.7b            # balanced option
```

A model option is disabled in the UI until its file is pulled. The gateway sends
`keep_alive: 30m`, `num_ctx: 4096` and `num_batch: 512` to Ollama by default. These
settings keep the model warm and reduce memory use.

### Optional: faster decoding with a draft model

Speculative decoding uses a small draft model to guess tokens. The main model checks
the guesses, so output quality does not change. Download the draft model yourself:

```bash
ollama pull qwen2.5:0.5b
```

Then remove the `#` marks in `configs/gateway-ollama.yaml`:

```yaml
draft_model: qwen2.5:0.5b
draft_num_predict: 4
```

If the draft model is not pulled, leave the lines commented. Ollama will reject the
request when the draft model is missing. You can also set the draft model in the UI:
open **Chat settings**, type the draft model name, and set the draft tokens per step.

### Cloud account sync

The settings panel can upload your chat and memory to your own sync endpoint, and
download them again. The endpoint must accept:

- `POST /sync` with JSON `{syncId, title, messages, memory, profile}` and return `2xx`.
- `GET /sync?id=<syncId>` and return the same JSON object.
- Optional `Authorization: Bearer <token>` when a token is set.

The app does not ship a cloud service. Use your own server or a serverless function.
Without an endpoint, use the local Export and Import buttons.

### Persian replies

The UI detects Persian script and asks the model to answer in natural Persian. It
also tells the model not to use `می‌توانید` for itself. For best quality, use the
**Persian · Qwen2.5 3B** model. Small models can still make grammar errors. Use
**Reply language → Persian** in Chat settings to force Persian for every reply.

### Markdown replies

The UI renders Markdown while the reply streams. It supports headings, bold and
italic text, lists, tables, blockquotes, links, inline code and fenced code blocks
with a Copy button. The system prompt asks the model to answer in Markdown like
ChatGPT, so tables and code blocks are shown as formatted content, not raw text.

### Web search

Use the globe button in the composer. The gateway searches DuckDuckGo's HTML page,
adds the top results to the prompt, and shows the source links under the reply. No
API key is needed. The computer must have internet access. You can also call it
directly:

```bash
curl "http://127.0.0.1:8000/v1/web/search?q=OpenAI&limit=3"
```

### Improve prompt

The sparkle button calls the local rule-based prompt optimizer. It adds a task,
language, accuracy and output-format section before the request reaches the model.
It is instant and offline. The style can be changed in Chat settings:

```bash
curl -X POST http://127.0.0.1:8000/v1/prompt/optimize \
  -H 'content-type: application/json' \
  -d '{"prompt":"Explain caching","style":"analysis"}'
```

### File and image optimization

Images are resized to at most 1280 px and encoded as JPEG in the browser before
upload. This cuts request size and vision cost. Images over 12 MB are rejected.
Text files are cut at 20,000 characters. Images need a vision model such as
Qwen2.5-VL.

### Inference optimization

**Current model-agnostic path (2026-12-12):** use `configs/gateway-local.yaml` for
the installed `qwen3.5:4b`, with native Ollama options and unchanged model sampling.
The older Qwen2.5 measurements/settings below are historical, not guarantees for other models.

```powershell
python -m nimblelm.cli models local
python -m nimblelm.cli plan --model qwen3.5:4b --memory-gib 6 --context 8192
python -m nimblelm.cli plan --model qwen3.5:4b --target android --memory-gib 4 --context 2048
$env:PYTHONPATH = "services/gateway/src;packages/llm-agent/src"
python -m llm_gateway -c configs/gateway-local.yaml
```

See [the inference report and research references (فارسی)](docs/inference-optimization-fa.md)
for the offline launcher, quality gate, mobile deployment paths and honest memory limits.
No universal lossless compression or verified phone benchmark is claimed.

- **Context budget**: old turns are dropped at `max_context_chars: 12000`.
- **Response cache**: low-temperature non-streaming replies are reused for 300 s.
  A local cached reply returned in 0.019 s; a warm model call took 0.512 s.
- **Warm model**: `keep_alive: 30m` avoids a cold start between messages.
- **Memory limits**: `num_ctx` and `num_batch` are fixed to safe values.
- **Streaming UI**: Markdown rendering is throttled to 70 ms to avoid CPU spikes.
- **Speculative decoding**: use a draft model for faster decoding (see below).
- **Rust core**: `rust/nimblelm-core` provides fast numeric primitives. Python uses
  it when the extension is built and falls back to NumPy or pure Python. The main
  inference hot path stays in Ollama/llama.cpp, where the model runs.

## License

Apache 2.0
