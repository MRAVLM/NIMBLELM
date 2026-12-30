"""Metadata-driven inference planning, independent of model names and downloads.

This plans existing weights, not imaginary lossless compression. Unknown memory
terms are reported. Mobile memory is an explicit *application* budget, not total
phone RAM; an offload/mmap recommendation is never called a memory-fit guarantee.
"""

from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, BinaryIO
from urllib.request import Request, urlopen

GIB = 1024**3
MIB = 1024**2
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def _unpack(stream: BinaryIO, fmt: str) -> Any:
    size = struct.calcsize("<" + fmt)
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated GGUF header")
    return struct.unpack("<" + fmt, data)[0]


def _string(stream: BinaryIO, *, keep: bool = True) -> str:
    length = _unpack(stream, "Q")
    if length > 16 * MIB:
        raise ValueError("GGUF metadata string exceeds the safe header limit")
    if not keep:
        stream.seek(length, 1)
        return ""
    data = stream.read(length)
    if len(data) != length:
        raise ValueError("truncated GGUF metadata string")
    return data.decode("utf-8")


def _value(stream: BinaryIO, kind: int, *, keep: bool = True) -> Any:
    if kind in _SCALAR:
        return _unpack(stream, _SCALAR[kind])
    if kind == 8:
        return _string(stream, keep=keep)
    if kind != 9:
        raise ValueError(f"unsupported GGUF metadata type: {kind}")
    element, count = _unpack(stream, "I"), _unpack(stream, "Q")
    if count > 10_000_000 or element == 9:
        raise ValueError("invalid or excessive GGUF metadata array")
    if not keep and element in _SCALAR:
        stream.seek(struct.calcsize("<" + _SCALAR[element]) * count, 1)
        return None
    if keep and count > 65536:
        raise ValueError("excessive architecture metadata array")
    values = []
    for _ in range(count):
        value = _value(stream, element, keep=keep)
        if keep:
            values.append(value)
    return values if keep else None


def gguf_metadata(path: Path) -> dict[str, Any]:
    """Read headers only; skip tokenizer arrays and never load tensor weights."""
    with path.open("rb") as stream:
        if stream.read(4) != b"GGUF" or _unpack(stream, "I") not in (2, 3):
            raise ValueError("expected a GGUF v2/v3 model")
        tensors, entries = _unpack(stream, "Q"), _unpack(stream, "Q")
        if entries > 100000 or tensors > 1_000_000:
            raise ValueError("excessive GGUF header counts")
        metadata: dict[str, Any] = {}
        for _ in range(entries):
            key, kind = _string(stream), _unpack(stream, "I")
            keep = not key.startswith("tokenizer.")
            value = _value(stream, kind, keep=keep)
            if keep:
                metadata[key] = value
        parameters = 0
        for _ in range(tensors):
            _string(stream, keep=False)
            dimensions = _unpack(stream, "I")
            if dimensions < 1 or dimensions > 4:
                raise ValueError("invalid GGUF tensor dimensions")
            parameters += math.prod(_unpack(stream, "Q") for _ in range(dimensions))
            _unpack(stream, "I")  # tensor type
            _unpack(stream, "Q")  # tensor offset
        if stream.tell() > path.stat().st_size:
            raise ValueError("GGUF header extends past end of file")
        metadata.setdefault("general.parameter_count", parameters)
        metadata["_tensor_parameter_count"] = parameters
        return metadata


@dataclass(slots=True)
class ModelProfile:
    model_id: str
    architecture: str
    parameters: int
    weights_bytes: int
    context_limit: int = 0
    layers: int = 0
    attention_layers: int = 0
    kv_heads: int = 0
    key_dim: int = 0
    value_dim: int = 0
    recurrent_bytes_per_slot: int = 0
    projector_bytes: int = 0
    experts: int = 0
    experts_used: int = 0
    quantization: str = "unknown"
    capabilities: list[str] = field(default_factory=list)
    weight_path: str | None = None
    projector_path: str | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_metadata(cls, model_id: str, metadata: dict[str, Any], weights_bytes: int, **extra: Any) -> ModelProfile:
        arch = metadata.get("general.architecture", "unknown")

        def get(suffix: str, default: Any = 0) -> Any:
            return metadata.get(f"{arch}.{suffix}", default)

        warnings: list[str] = []

        def number(suffix: str, default: int = 0) -> int:
            value = get(suffix, default)
            if isinstance(value, list):
                warnings.append(f"Variable per-layer {suffix}: using maximum; allocation estimate incomplete.")
                value = max(value, default=default)
            return int(value)

        layers = int(get("block_count"))
        recurrent = get("attention.recurrent_layers", [])
        interval = int(get("full_attention_interval"))
        recurrent_count = (
            sum(bool(v) for v in recurrent) if recurrent else (layers - layers // interval if interval else 0)
        )
        if recurrent_count > layers:
            raise ValueError("recurrent layer count exceeds model layers")
        heads = number("attention.head_count")
        head_dim = int(get("embedding_length")) // heads if heads else 0
        state_bytes = 0
        if recurrent_count:
            # Gated DeltaNet state: per value head, key_dim * value_dim in fp32.
            # Other recurrent architectures need their engine's measured footprint.
            if arch in ("qwen35", "qwen35moe", "qwen3next"):
                inner = int(get("ssm.inner_size"))
                rank, state = int(get("ssm.time_step_rank")), int(get("ssm.state_size"))
                groups, kernel = int(get("ssm.group_count")), int(get("ssm.conv_kernel"))
                if all(v > 0 for v in (inner, rank, state, groups, kernel)):
                    state_bytes = recurrent_count * 4 * (inner * state + (kernel - 1) * (inner + 2 * groups * state))
                else:
                    warnings.append("Recurrent state metadata incomplete; measured engine memory is required.")
            else:
                warnings.append("Unknown recurrent-state allocation; memory estimate is incomplete.")
            warnings.append("Recurrent checkpoint copies and graph buffers depend on engine settings.")
        attention_layers = layers - recurrent_count
        key = number("attention.key_length", head_dim)
        value = number("attention.value_length", head_dim)
        kv_heads = number("attention.head_count_kv", heads)
        if not all((layers, kv_heads, key, value)):
            warnings.append("Attention geometry incomplete: KV estimate is unavailable, not zero.")
        if arch in ("mamba", "mamba2", "rwkv6", "rwkv6qwen2", "rwkv7"):
            warnings.append("Pure recurrent architecture: allocation estimate incomplete; measure with the engine.")
        if int(get("expert_count", get("num_experts", 0))) > 0 and not int(get("expert_used_count", get("num_experts_per_tok", 0))):
            warnings.append("MoE routing metadata incomplete: expert cache cannot be sized.")
        return cls(
            model_id=model_id, architecture=arch, parameters=int(metadata.get("general.parameter_count", 0)),
            weights_bytes=weights_bytes, context_limit=int(get("context_length")), layers=layers,
            attention_layers=attention_layers, kv_heads=kv_heads, key_dim=key, value_dim=value,
            experts=int(get("expert_count", get("num_experts", 0))),
            experts_used=int(get("expert_used_count", get("num_experts_per_tok", 0))),
            recurrent_bytes_per_slot=state_bytes, warnings=warnings, **extra,
        )

    @classmethod
    def from_gguf(cls, path: Path) -> ModelProfile:
        metadata = gguf_metadata(path)
        count = int(metadata.get("split.count", 1))
        size = path.stat().st_size
        if count > 1:
            match = re.fullmatch(r"(.+)-(\d{5})-of-(\d{5})\.gguf", path.name)
            if not match or int(match[3]) != count:
                raise ValueError("Split GGUF requires all named -00001-of-000NN.gguf shards to count total weights.")
            shards = [path.with_name(f"{match[1]}-{i:05d}-of-{count:05d}.gguf") for i in range(1, count + 1)]
            if not all(shard.is_file() for shard in shards):
                raise ValueError("Missing GGUF shards; cannot estimate a large model from just one shard.")
            size = sum(shard.stat().st_size for shard in shards)
            parameters = sum(int(gguf_metadata(shard)["_tensor_parameter_count"]) for shard in shards)
            metadata["general.parameter_count"] = parameters
        return cls.from_metadata(path.name, metadata, size, weight_path=str(path.resolve()))


def _api(base_url: str, path: str, body: dict[str, Any] | None = None) -> Any:
    request = Request(base_url.rstrip("/") + path, data=json.dumps(body).encode() if body is not None else None,
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def installed_models(base_url: str = "http://127.0.0.1:11434") -> list[ModelProfile]:
    """Inventory pulled Ollama models via metadata only; no load, pull or conversion."""
    profiles = []
    for tag in _api(base_url, "/api/tags").get("models", []):
        name = tag["name"]
        show = _api(base_url, "/api/show", {"model": name})
        paths = [
            line.strip().strip('"') for line in re.findall(r"^FROM\s+(.+)$", show.get("modelfile", ""), re.MULTILINE)
        ]
        local = [Path(path) for path in paths]
        # Never substitute a different known blob when a model path is missing.
        size = local[0].stat().st_size if local and local[0].is_file() else int(tag["size"])
        projector = local[1].stat().st_size if len(local) > 1 and local[1].is_file() else 0
        profile = ModelProfile.from_metadata(
            name, show.get("model_info", {}), size, projector_bytes=projector,
            quantization=show.get("details", {}).get("quantization_level", "unknown"),
            capabilities=show.get("capabilities", []), weight_path=str(local[0]) if local else None,
            projector_path=str(local[1]) if len(local) > 1 else None,
        )
        if not local or not local[0].is_file():
            profile.warnings.append("Local text weight size unavailable; bundled model size used conservatively.")
        profiles.append(profile)
    return profiles


def plan_inference(
    model: ModelProfile, *, memory_gib: float, context: int = 8192, slots: int = 1,
    target: str = "desktop", kv_type: str = "f16", threads: int = 4, vision: bool = False,
    draft_model: str | None = None, draft_tokens: int = 0,
) -> dict[str, Any]:
    """Plan unchanged local weights under an explicit working-set budget.

    f16 is the quality-preserving baseline; q8 is an opt-in *lossy* candidate.
    Fit is provisional even with known geometry: runtime/graphs need measurement.
    No context shortening, requantizing, pruning or thinking suppression occurs.
    """
    if not math.isfinite(memory_gib) or memory_gib <= 0 or min(context, slots, threads) < 1:
        raise ValueError("memory, context, slots and threads must be positive")
    if target not in ("desktop", "android", "ios") or kv_type not in ("f16", "q8_0"):
        raise ValueError("unsupported target or KV type")
    mobile = target != "desktop"
    warnings = list(model.warnings)
    geometry_known = all((model.layers, model.kv_heads, model.key_dim, model.value_dim))
    def kv_for(ctx: int, slots_n: int, kv: str) -> int | None:
        if not geometry_known:
            return None
        if kv == "f16":
            per_head = 2 * (model.key_dim + model.value_dim)
        else:
            per_head = (math.ceil(model.key_dim / 32) + math.ceil(model.value_dim / 32)) * 34
        return math.ceil(model.attention_layers * model.kv_heads * per_head * math.ceil(ctx / 256) * 256 * slots_n)

    kv_bytes = kv_for(context, slots, kv_type)
    kv_bytes = 0 if kv_bytes is None else kv_bytes
    state_bytes = model.recurrent_bytes_per_slot * slots
    checkpoint_bytes = state_bytes * 4
    prompt_cache = 256 * MIB
    # Conservative fixed reserves; never present as measured device memory.
    runtime = (384 if mobile else 512) * MIB
    scratch = (128 if mobile else 256) * MIB
    projector = model.projector_bytes if vision else 0
    total = (
        model.weights_bytes + projector + kv_bytes + state_bytes + checkpoint_bytes + prompt_cache + runtime + scratch
    )

    # Options that reduce resource use while keeping weights unchanged.
    reduction_options: list[dict[str, Any]] = []
    if geometry_known:
        def option_total(ctx: int, slots_n: int, kv: str) -> float:
            kvb = kv_for(ctx, slots_n, kv) or 0
            st = model.recurrent_bytes_per_slot * slots_n
            cp = st * 4
            return (model.weights_bytes + projector + kvb + st + cp + prompt_cache + runtime + scratch) / GIB
        if context > 2048:
            reduction_options.append({"action": "reduce context to 2048", "new_total_gib": round(option_total(2048, slots, kv_type), 3),
                                     "savings_gib": round(total / GIB - option_total(2048, slots, kv_type), 3)})
        if context > 1024:
            reduction_options.append({"action": "reduce context to 1024", "new_total_gib": round(option_total(1024, slots, kv_type), 3),
                                     "savings_gib": round(total / GIB - option_total(1024, slots, kv_type), 3)})
        if kv_type == "f16":
            reduction_options.append({"action": "quantize KV to q8_0", "new_total_gib": round(option_total(context, slots, "q8_0"), 3),
                                     "savings_gib": round(total / GIB - option_total(context, slots, "q8_0"), 3)})
        if slots > 1:
            reduction_options.append({"action": "use one slot", "new_total_gib": round(option_total(context, 1, kv_type), 3),
                                     "savings_gib": round(total / GIB - option_total(context, 1, kv_type), 3)})
        if context > 2048 and kv_type == "f16":
            reduction_options.append({"action": "context 2048 + q8_0 KV", "new_total_gib": round(option_total(2048, slots, "q8_0"), 3),
                                     "savings_gib": round(total / GIB - option_total(2048, slots, "q8_0"), 3)})
        # Fixed reserves that can be trimmed on tight budgets.
        reduction_options.append({"action": "disable checkpoints", "new_total_gib": round((total - checkpoint_bytes) / GIB, 3),
                                 "savings_gib": round(checkpoint_bytes / GIB, 3)})
        reduction_options.append({"action": "reduce prompt cache to 64 MiB", "new_total_gib": round((total - (prompt_cache - 64 * MIB)) / GIB, 3),
                                 "savings_gib": round((prompt_cache - 64 * MIB) / GIB, 3)})
        reduction_options.append({"action": "reduce scratch to 64 MiB", "new_total_gib": round((total - (scratch - 64 * MIB)) / GIB, 3),
                                 "savings_gib": round((scratch - 64 * MIB) / GIB, 3)})
    incomplete = not geometry_known or any("incomplete" in w or "Unknown recurrent" in w for w in warnings)
    context_limit_exceeded = bool(model.context_limit and context > model.context_limit)
    blocked = total > memory_gib * GIB or context_limit_exceeded
    auto_reduced = False
    # When the plan does not fit and geometry is known, automatically apply the
    # compact settings instead of only listing them as options.
    if blocked and not context_limit_exceeded and geometry_known:
        context = min(context, 2048)
        kv_type = "q8_0"
        slots = 1
        checkpoint_bytes = 0
        prompt_cache = 64 * MIB
        scratch = min(scratch, 64 * MIB)
        kv_bytes = kv_for(context, slots, kv_type)
        kv_bytes = 0 if kv_bytes is None else kv_bytes
        state_bytes = model.recurrent_bytes_per_slot * slots
        total = (
            model.weights_bytes + projector + kv_bytes + state_bytes + checkpoint_bytes
            + prompt_cache + runtime + scratch
        )
        auto_reduced = True
        reduction_options = []
        warnings.append("Automatically applied compact settings (context, q8_0 KV, one slot, lower reserves) to reduce resource use.")
        context_limit_exceeded = bool(model.context_limit and context > model.context_limit)
        blocked = total > memory_gib * GIB or context_limit_exceeded
    if model.context_limit and context > model.context_limit:
        warnings.append("Requested context exceeds model metadata. No automatic RoPE scaling or truncation is applied.")
    if mobile and slots > 1:
        warnings.append("Mobile concurrency multiplies KV/state; one slot is normally preferable.")
    if kv_type != "f16":
        warnings.append("Quantized KV changes numerics: approval requires a quality comparison against f16.")
    if "vision" in model.capabilities and not vision:
        warnings.append("Text-only plan excludes the vision projector; image requests need a vision-capable backend.")
    if model.experts:
        warnings.append("MoE model: inactive experts can be streamed from storage; quality and speed must be measured.")
    if vision and not projector:
        warnings.append("Matching vision-projector size unavailable; vision fit cannot be certified.")
        incomplete = True
    if blocked:
        warnings.append("Does not fit this budget. mmap/offload is not model compression and can be very slow.")
    batch, ubatch = (256, 128) if mobile else (512, 256)
    flags = ["--ctx-size", str(context * slots), "--parallel", str(slots), "--threads", str(threads),
             "--threads-batch", str(threads), "--batch-size", str(batch), "--ubatch-size", str(ubatch), "--cache-type-k", kv_type,
             "--cache-type-v", kv_type, "--poll", "0", "--cache-ram", "256", "--cache-reuse", "256",
             "--ctx-checkpoints", "4", "--offline"]
    if draft_model:
        flags += ["--model-draft", draft_model, "--draft", str(draft_tokens or 4)]
    # No generic --flash-attn on/--gpu-layers all claim on mobile: backend support varies.
    if not mobile:
        flags += ["--flash-attn", "on", "--n-gpu-layers", "auto"]
    warnings.append("Engine architecture/kernel support and peak memory must be checked on the actual device.")
    lower_bounds = {
        f"{bits}bit": round(model.parameters * bits / 8 / GIB, 3)
        for bits in (16, 8, 4, 3, 2) if model.parameters
    }
    return {
        "model": model.to_dict(), "target": target, "application_memory_budget_gib": memory_gib,
        "context_per_slot": context, "slots": slots, "kv_type": kv_type,
        "status": "blocked" if blocked else "needs_measurement" if incomplete else "estimated_fit",
        "memory_gib": {"existing_weights": round(model.weights_bytes / GIB, 3), "projector": round(projector / GIB, 3),
                       "kv": round(kv_bytes / GIB, 3) if geometry_known else None,
                       "recurrent_state": round(state_bytes / GIB, 3), "runtime_reserve": runtime / GIB,
                       "checkpoint_reserve": round(checkpoint_bytes / GIB, 3),
                       "prompt_cache_limit": prompt_cache / GIB,
                       "scratch_reserve": scratch / GIB, "total_estimate": round(total / GIB, 3)},
        "theoretical_weight_only_lower_bounds_gib": lower_bounds,
        "lower_bound_caveat": (
            "Not deliverable sizes: excludes scales, metadata, KV, activations and runtime; low bits can lose quality."
        ),
        "llama_cpp_flags": flags,
        "ollama_options": {"num_ctx": context, "num_batch": batch, "num_thread": threads},
        "changes_weights": False, "changes_thinking": False, "changes_sampling": False,
        "draft_model": draft_model, "draft_tokens": draft_tokens if draft_model else 0,
        "quality_gate_required": kv_type != "f16", "warnings": warnings,
        "reduction_options": reduction_options,
        "auto_reduced": auto_reduced,
        "mobile_runtimes": [
            "llama.cpp Android/Termux", "MLC LLM Android/iOS (requires supported model conversion/compilation)",
        ] if mobile else [],
    }
