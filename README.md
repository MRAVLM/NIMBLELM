# NimbleLM

Small-model ecosystem for low-resource hardware (Persian + English).

Built on a foundation of local-llm-platform patterns. No from-scratch foundation
training; evaluates open weights (Qwen3, SmolLM2) and documents selection.

<p align="center">
  <img src="assets/brand/logo-mark.svg" alt="NimbleLM logo" width="110">
</p>

## GitHub repository

Repo: [MRAVLM/NIMBLELM](https://github.com/MRAVLM/NIMBLELM)

![NimbleLM repo chart](assets/github-repo-chart.svg)

The chart shows the language share of the default branch, from live GitHub data.

![Animated NimbleLM repo chart](assets/github-repo-chart-animated.svg)

The bars grow from 0 to their share in a loop.

### Snapshot

- Total commits: 85
- Stars: 1
- Forks: 0
- Watchers: 1
- Open issues: 0
- Open pull requests: 0
- Contributors: 1 (MRAVLM, 85 contributions)

### Languages

| Language | Share |
| --- | --- |
| Python | 78% |
| HTML | 17% |
| PowerShell | 3% |
| Shell | 2% |
| Rust | 1% |
| Jinja | 0% |
| Makefile | 0% |

### Benchmark

Numbers are quoted from the llama.cpp/Ollama tuning findings in [inference/README.md](inference/README.md):

| Setup | Throughput |
| --- | --- |
| Qwen3.5-35B-A3B, single-user decode (MoE offloading) | 62–69 tok/s |
| Qwen3.5-35B-A3B, static layer split | 31 tok/s |
| Qwen3.5 via Ollama 0.40.21, 4 users | 285 tok/s |
| Qwen3.5 serialized, Ollama 0.40.12 | 35 tok/s |
| Qwen3.5 with KV quantized, 8 users | 489.5 tok/s |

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
`configs/gateway-local.yaml` uses the installed **Qwen2.5 3B** for `optimized`
(direct llama-server on port 8091) and `local` (Ollama on port 11434), and
**Qwen2.5 1.5B Instruct** for `fast` (Ollama). It does not download or change
model weights.

### Start the local stack (cold start)

Run these steps from the repository root on Windows, in the order shown. Use a
separate terminal for each long-running command.

1. Start Ollama:

   ```bash
   ollama serve
   ```

   Wait until `curl http://127.0.0.1:11434/api/tags` lists `qwen2.5:3b` and
   `qwen2.5:1.5b-instruct`.

2. Start llama-server. Ollama must already be up, because the script finds the
   existing GGUF path through Ollama (it does not copy or download weights):

   ```powershell
   powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/serve-inference.ps1 -Model qwen2.5:3b -Port 8091
   ```

   Wait until `curl http://127.0.0.1:8091/health` returns `200` (about 16 s in the
   verified cold start).

3. Start the gateway (Git Bash on Windows):

   ```bash
   B="$(pwd -W)"
   PYTHONPATH="$B/services/gateway/src;$B/packages/llm-bench/src;$B/packages/llm-agent/src" \
     python -m llm_gateway -c configs/gateway-local.yaml --port 8000 --ui-dir ui/dist
   ```

   Wait until `curl http://127.0.0.1:8000/healthz` returns `200`. Startup warmup
   loads `qwen2.5:1.5b-instruct` with `keep_alive: 24h`; verify with
   `curl http://127.0.0.1:11434/api/ps`. `curl http://127.0.0.1:8000/v1/models`
   should show `local`, `fast` and `optimized` as available.

Only ports `8000`, `8091` and `11434` should listen. If the gateway was started
before the other two services were ready, restart it so warmup can load the fast
model.

### Models and downloads

`configs/gateway-local.yaml` needs `qwen2.5:3b` and `qwen2.5:1.5b-instruct`. Check
installed models with `python -m nimblelm.cli models local`.

The agent does not download model files. Pull them yourself. If your VPN has a
data cap, **turn the VPN off before these downloads**. Model files are large.

```bash
ollama pull qwen2.5:3b            # optimized and local (3B)
ollama pull qwen2.5:1.5b-instruct # fast (1.5B)
```

Older `configs/gateway.yaml` and `configs/gateway-ollama.yaml` profiles reference
other models such as `qwen3.5:4b`, `qwen2.5:0.5b`, `qwen2.5vl:3b`, `llama3.2:3b`
and `qwen3:1.7b`. They are not required for the local stack.

A model option is disabled in the UI until its weights are available. In
`configs/gateway-local.yaml`, `fast` uses `keep_alive: 24h`, `local` uses
`keep_alive: 5m`, and Ollama backends send `num_ctx: 8192` and `num_batch: 512`.
`optimized` targets the llama-server on port 8091 with context 4096.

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

**Current local path:** use `configs/gateway-local.yaml` with the installed
`qwen2.5:3b` and `qwen2.5:1.5b-instruct` models, native Ollama options for the
Ollama backends and the direct llama-server path for `optimized`. Model sampling
is unchanged. See [Start the local stack](#start-the-local-stack-cold-start) for
the verified cold-start order (Ollama, llama-server, gateway).

```powershell
python -m nimblelm.cli models local
python -m nimblelm.cli plan --model qwen2.5:3b --memory-gib 6 --context 8192
python -m nimblelm.cli plan --model qwen2.5:3b --target android --memory-gib 4 --context 2048
```

See [the inference report and research references (فارسی)](docs/inference-optimization-fa.md)
for the offline launcher, quality gate, mobile deployment paths and honest memory limits.
No universal lossless compression or verified phone benchmark is claimed.

- **Context budget**: old turns are dropped at `max_context_chars: 12000`.
- **Response cache**: low-temperature non-streaming replies are reused for 300 s.
  A local cached reply returned in 0.019 s; a warm model call took 0.512 s.
- **Warm model**: gateway startup warmup loads `fast` (`qwen2.5:1.5b-instruct`) with `keep_alive: 24h`; `local` uses `keep_alive: 5m`.
- **Memory limits**: `num_ctx` and `num_batch` are fixed to safe values.
- **Streaming UI**: Markdown rendering is throttled to 70 ms to avoid CPU spikes.
- **Speculative decoding**: use a draft model for faster decoding (see below).
- **Rust core**: `rust/nimblelm-core` provides fast numeric primitives. Python uses
  it when the extension is built and falls back to NumPy or pure Python. The main
  inference hot path stays in Ollama/llama.cpp, where the model runs.

## License

Apache 2.0
