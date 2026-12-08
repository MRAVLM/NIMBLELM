# Architecture

## Target system

```mermaid
flowchart LR
    subgraph clients[Clients]
        app[Apps / OpenAI SDK]
        harness[Agent harness]
        evals[Eval harness]
        bench[llm-bench]
    end

    subgraph docker[Containers]
        gateway[Gateway<br/>OpenAI-compatible API<br/>routing · fallback · limits]
        rag[RAG service]
        vdb[(Vector DB)]
        obs[Prometheus · Grafana<br/>OpenTelemetry]
    end

    subgraph host[Native on the host GPU]
        llamacpp[llama.cpp<br/>CUDA · Metal · Vulkan]
        mlx[MLX-LM<br/>Apple Silicon]
        ollama[Ollama<br/>GGUF · MLX]
    end

    app --> gateway
    harness --> gateway
    evals --> gateway
    rag --> gateway
    rag --> vdb
    bench --> gateway
    bench -.direct.-> llamacpp
    gateway --> llamacpp
    gateway --> mlx
    gateway --> ollama
    gateway -.metrics/traces.-> obs
    llamacpp -.metrics.-> obs
```

## Design principles

**One contract everywhere.** Every component speaks the OpenAI Chat Completions API. An
engine, the gateway, or a hosted provider can replace any other without client changes.
This is also how production stacks avoid lock-in: vLLM, SGLang, TGI, llama.cpp, Ollama and
every major provider expose the same surface.

**Inference native, everything else containerized.** On a Mac only native processes get
Metal. The split also mirrors production, where model servers run on dedicated GPU nodes
with their own lifecycle while stateless services scale independently.

**Measure before claiming.** Performance comes from `llm-bench`; quality comes from the
eval harness. Results are committed with hardware and server-build metadata, so every
number in the docs can be reproduced.

**Config as code.** Engines, scenarios and server flags live in versioned files
(`configs/`, `inference/scripts/`), not in someone's shell history.

Each of these is recorded with its trade-offs in the [architecture decision records](adr/README.md).

## Modules

| Path | Status | Responsibility |
|---|---|---|
| [`inference/`](../inference) | ✅ | Serve Qwen3.5 (`0.8B`–`35B-A3B`) & Qwen4 (`35B-A3B`) across llama.cpp (CUDA/Metal/Vulkan), MLX-LM and Ollama |
| [`packages/llm-bench`](../packages/llm-bench) | ✅ | Load generator + latency & NVIDIA GPU (`VRAM MiB` / `W`) profiler for any OpenAI-compatible server |
| [`services/gateway`](../services/gateway) | ✅ | Routing, engine-quirk normalization, streaming with cancellation, Prometheus metrics, serves the UI |
| [`ui/`](../ui) | ✅ | Chat UI with live metrics, thinking mode and a two-engine Arena |
| [`packages/agent`](../packages/agent) | ✅ | Tool-calling agent loop from scratch, workspace-scoped tools, traces |
| [`packages/evals`](../packages/evals) | ✅ | Programmatic quality evals with confidence intervals and paired tests |
| `services/rag` | 🔒 | Local embeddings, vector search, reranking |
| [`deploy/`](../deploy) | ✅ | Docker Compose with Prometheus, Grafana dashboard and SLO alerts |
