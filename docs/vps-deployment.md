# NimbleLM on a Server or VPS

A small Linux VPS (2+ vCPU, 4 GB RAM, no GPU) can serve a quantized Qwen2.5 3B
model with the same gateway and chat UI used locally:

```
nginx (public :80/:443)
  └─ llm-gateway (127.0.0.1:8000)   one worker, cache, admission, gzip, UI
       └─ llama-server (127.0.0.1:8080)   CPU only, 2 slots, 4096 ctx per slot
```

Nothing except nginx listens on a public address.

## Files

| Path | Purpose |
|---|---|
| [`inference/scripts/serve-llamacpp-vps.sh`](../inference/scripts/serve-llamacpp-vps.sh) | CPU-only llama-server launcher tuned for a VPS |
| [`configs/gateway-vps.yaml`](../configs/gateway-vps.yaml) | Gateway profile that matches the launcher |
| [`deploy/vps/llama-server.service`](../deploy/vps/llama-server.service) | systemd unit for the model server |
| [`deploy/vps/llm-gateway.service`](../deploy/vps/llm-gateway.service) | systemd unit for the gateway |
| [`deploy/vps/nginx-nimblelm.conf`](../deploy/vps/nginx-nimblelm.conf) | Reverse proxy with streaming-safe settings |
| [`scripts/bench_vps_gateway.py`](../scripts/bench_vps_gateway.py) | Reproducible relay and gzip benchmark |

## Install (Ubuntu / Debian)

1. **Packages and model server.** Install a `llama-server` binary (llama.cpp
   release build or `apt`/source build) so that `llama-server --version` works.

2. **User and code.**

   ```bash
   sudo useradd --system --home /opt/nimblelm --shell /usr/sbin/nologin nimblelm
   sudo git clone https://github.com/MRAVLM/NIMBLELM /opt/nimblelm
   cd /opt/nimblelm
   sudo -u nimblelm uv sync          # creates .venv with gateway, bench and agent
   ```

3. **Model weights.** Put one GGUF on disk, for example:

   ```bash
   sudo mkdir -p /srv/models
   sudo hf download Qwen/Qwen2.5-3B-Instruct-GGUF \
     qwen2.5-3b-instruct-q4_k_m.gguf --local-dir /srv/models
   ```

   The launcher uses `LLAMACPP_MODEL` when set and only downloads with `hf` when
   it is empty. Copy the file from another machine with `scp` if the VPS is
   offline or metered.

4. **systemd services.**

   ```bash
   sudo cp deploy/vps/llama-server.service deploy/vps/llm-gateway.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now llama-server llm-gateway
   curl http://127.0.0.1:8080/health          # 200 from llama-server
   curl http://127.0.0.1:8000/healthz         # {"status":"ok"}
   ```

   Optional overrides live in `/etc/nimblelm/llama-server.env` and
   `/etc/nimblelm/gateway.env`.

5. **nginx and firewall.**

   ```bash
   sudo cp deploy/vps/nginx-nimblelm.conf /etc/nginx/sites-available/nimblelm
   sudo ln -s /etc/nginx/sites-available/nimblelm /etc/nginx/sites-enabled/
   sudo nginx -t && sudo systemctl reload nginx
   sudo ufw allow 'Nginx Full'
   ```

   Change `server_name` first. Add HTTPS with `certbot --nginx -d <domain>`.

## What the VPS profile changes

| Setting | Value | Why |
|---|---|---|
| `LLAMACPP_THREADS` | physical cores (not logical) | SMT siblings share one core; extra threads slow memory-bound decode |
| `LLAMACPP_CTX` / `--parallel` | `8192` total / `2` slots | llama.cpp splits one KV pool across slots, so each request gets 4096 tokens |
| `context_tokens` (gateway) | `4096` | Matches `CTX / PARALLEL`; the gateway trims old history before the server can reject it with context overflow |
| `max_concurrency` / `max_queue` | `2` / `8` | Two slots and a short queue; overflow gets `429` + `Retry-After: 1` at once instead of a long wait |
| `--cache-ram` | `256` MiB | Default is 8192 MiB, too much on a small VPS |
| `--cache-type-k/v` | `f16` | Keeps answer quality; `LLAMACPP_KV_TYPE=q8_0` is lossy and only for very low RAM |
| `--no-webui` | on | Only the gateway UI is public; llama-server exposes only `/v1` on loopback |
| gateway workers | one | Cache and admission limits live in process memory; extra workers would multiply real concurrency |
| uvicorn `--keep-alive` | `30` s | Longer than a proxy idle timeout, so nginx reuses one upstream connection |
| `--backlog` / `--shutdown-timeout` | `2048` / `30` s | Absorbs connection bursts; lets active streams finish on restart |
| gzip (`minimum_size=1024`, level `5`) | on | Compresses UI and JSON only; Starlette never gzips `text/event-stream` |
| upstream `keepalive_expiry` | `60` s | Reuses loopback sockets between chat turns that are seconds apart |
| nginx `proxy_buffering off` | on | SSE tokens reach the browser as they are generated |

## Measured on local hardware (no VPS was available)

All numbers below come from this repository's scripts on a local machine
emulating a CPU-only server. **No real VPS or Linux host was used**, and the
systemd and nginx files were not started here (this machine is Windows). Treat
the absolute speeds as an order of magnitude, not a guarantee.

Test machine: Intel Core i5-12400 (6 physical cores, 12 threads), 32 GB RAM,
Windows 11. Model: Qwen2.5 3B Q4_K_M (GGUF), CPU only (`--n-gpu-layers 0`),
6 threads, llama-server 0.5.0-dev from the installed Ollama bundle. Gateway:
`configs/gateway-vps.yaml`, server mode defaults.

### Real CPU model through the gateway

`scripts/bench_gateway.py --model persian --runs 3 --max-tokens 64`:

| Metric | Value |
|---|---|
| TTFT p50 / p95 | 0.349 s / 0.646 s |
| Total reply p50 | 4.574 s |
| Decode speed p50 | 7.51 tokens/s |
| Cache miss → hit | 0.644 s → 0.0075 s (about 86× faster) |
| Burst: 12 concurrent, 8 tokens each | 10 × `200`, 2 × `429` |
| Burst wall time | 5.034 s |
| Burst TTFT (accepted) min / p50 / max | 0.385 s / 2.703 s / 4.885 s |

The burst result confirms admission control: the gateway admitted 2 running
requests plus 8 queued ones and rejected 2 with `429` immediately. Raising
`--parallel` and `max_concurrency` together, or lowering `max_queue`, changes
this trade-off.

A direct request to llama-server and a request through the gateway showed no
repeatable TTFT difference at this token rate (0.36–0.60 s direct vs
0.32–0.35 s via gateway for 32 tokens, within run-to-run noise).

### Gateway relay and gzip (fake instant backend)

`python scripts/bench_vps_gateway.py` (raw data:
[`docs/vps-benchmark-results.json`](vps-benchmark-results.json)), 64 tokens per
request, 128 requests per level:

| Concurrency | Direct TTFT p50 | Via gateway p50 | Gateway relay | Direct relay |
|---:|---:|---:|---:|---:|
| 1 | 1.9 ms | 4.2 ms | 13,039 tok/s | 25,706 tok/s |
| 8 | 13.3 ms | 23.1 ms | 19,616 tok/s | 28,454 tok/s |
| 32 | 64.2 ms | 102.6 ms | 17,783 tok/s | 26,910 tok/s |
| 64 | 105.7 ms | 201.2 ms | 16,165 tok/s | 29,241 tok/s |

These numbers were measured with the Rust relay (`relay_process`, see
[optimization.md](optimization.md)) active. At the 7.5 tokens/s the CPU model
generates, the gateway relay (13,000–20,000 tokens/s here, without uvloop on
Windows) has hundreds of times more capacity than needed. The added TTFT grows
with concurrency (about 2 ms at 1 client, 95 ms at 64 on this machine); on a
Linux VPS with uvloop expect a lower relay cost. Loopback timing on a shared
Windows desktop varies between runs, so compare direct and gateway from the
same run.

UI transfer size (`GET /`, `ui/dist/index.html`):

| Encoding | Bytes |
|---|---:|
| Identity | 173,407 |
| gzip | 41,075 |

That is **76.3% smaller** on first load. SSE chunks stay uncompressed, verified
by `services/gateway/tests/test_server_mode.py`.

## Reproduce

```bash
# Gateway relay and gzip numbers (starts its own fake backend and gateway):
python scripts/bench_vps_gateway.py --output docs/vps-benchmark-results.json

# Gateway unit tests, including server mode flags, gzip and SSE exclusion:
PYTHONPATH="services/gateway/src:packages/llm-bench/src:packages/llm-agent/src" \
  python -m pytest services/gateway/tests/test_server_mode.py

# Real CPU model on a machine that has a GGUF and llama-server:
LLAMACPP_MODEL=/path/qwen2.5-3b-instruct-q4_k_m.gguf inference/scripts/serve-llamacpp-vps.sh &
PYTHONPATH="services/gateway/src:packages/llm-bench/src:packages/llm-agent/src" \
  python -m llm_gateway -c configs/gateway-vps.yaml --port 8000 --ui-dir ui/dist &
python scripts/bench_gateway.py --model persian --runs 3 --max-tokens 64
```

## Limits

- A 3B Q4_K_M model needs about 2.3–2.6 GB RAM for weights, KV cache and
  buffers. A 2 GB VPS will not run it; use a ~1.1 GB Q4 model or a larger instance.
- KV quantized to `q8_0` cuts KV memory but changes output slightly; compare
  quality before using it in production.
- The `deploy/vps/` unit and nginx files are templates. Run `nginx -t` and check
  `systemctl status` after installing them on the real VPS.
