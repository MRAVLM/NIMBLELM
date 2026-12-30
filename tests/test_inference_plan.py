from __future__ import annotations

import struct
from pathlib import Path

import pytest

from nimblelm.cli import build_parser
from nimblelm.inference import GIB, ModelProfile, gguf_metadata, plan_inference


def dense_profile(parameters: int = 8_000_000_000) -> ModelProfile:
    return ModelProfile.from_metadata("not-a-hardcoded-model-name", {
        "general.architecture": "test", "general.parameter_count": parameters,
        "test.block_count": 32, "test.attention.head_count": 32,
        "test.attention.head_count_kv": 8, "test.embedding_length": 4096,
        "test.context_length": 32768,
    }, weights_bytes=int(parameters * 0.6))


def test_dense_gqa_kv_is_counted_from_architecture() -> None:
    plan = plan_inference(dense_profile(), memory_gib=8, context=4096)
    assert plan["memory_gib"]["kv"] == 0.5
    assert plan["status"] == "estimated_fit"
    assert plan["changes_weights"] is False
    assert plan["changes_sampling"] is False
    assert plan["changes_thinking"] is False


def test_slots_multiply_context_not_context_quality_loss() -> None:
    one = plan_inference(dense_profile(), memory_gib=12, context=4096, slots=1)
    two = plan_inference(dense_profile(), memory_gib=12, context=4096, slots=2)
    assert two["memory_gib"]["kv"] == 2 * one["memory_gib"]["kv"]
    flags = two["llama_cpp_flags"]
    assert flags[flags.index("--ctx-size") + 1] == "8192"
    assert two["context_per_slot"] == 4096


def test_hybrid_recurrent_and_attention_memory_are_separate() -> None:
    profile = ModelProfile.from_metadata("hybrid", {
        "general.architecture": "qwen35", "qwen35.block_count": 32,
        "qwen35.full_attention_interval": 4, "qwen35.attention.head_count": 16,
        "qwen35.attention.head_count_kv": 4, "qwen35.attention.key_length": 256,
        "qwen35.attention.value_length": 256, "qwen35.ssm.inner_size": 4096,
        "qwen35.ssm.time_step_rank": 32, "qwen35.ssm.state_size": 128,
        "qwen35.ssm.group_count": 16, "qwen35.ssm.conv_kernel": 4,
    }, weights_bytes=3 * GIB)
    assert profile.attention_layers == 8
    assert profile.recurrent_bytes_per_slot == 52690944
    assert plan_inference(profile, memory_gib=6)["memory_gib"]["kv"] == 0.25


def test_mobile_does_not_claim_a_70b_model_fits() -> None:
    plan = plan_inference(dense_profile(70_000_000_000), memory_gib=4, context=2048, target="android")
    assert plan["status"] == "blocked"
    assert plan["memory_gib"]["existing_weights"] > 39
    assert plan["theoretical_weight_only_lower_bounds_gib"]["2bit"] > 16
    assert "--n-gpu-layers" not in plan["llama_cpp_flags"]


def test_quantized_kv_requires_quality_gate_and_accounts_for_scales() -> None:
    plan = plan_inference(dense_profile(), memory_gib=8, context=4096, kv_type="q8_0")
    assert plan["quality_gate_required"] is True
    assert plan["memory_gib"]["kv"] == 0.266


def test_unknown_geometry_is_not_claimed_as_zero_or_certified() -> None:
    model = ModelProfile.from_metadata("unknown", {}, GIB)
    plan = plan_inference(model, memory_gib=4)
    assert plan["status"] == "needs_measurement"
    assert plan["memory_gib"]["kv"] is None


def test_variable_head_models_are_not_misreported_as_certified() -> None:
    model = ModelProfile.from_metadata("variable", {
        "general.architecture": "test", "test.block_count": 2,
        "test.attention.head_count": [8, 16], "test.attention.head_count_kv": [2, 4],
        "test.attention.key_length": 128, "test.attention.value_length": 128,
    }, weights_bytes=GIB)
    assert model.kv_heads == 4
    assert plan_inference(model, memory_gib=4)["status"] == "needs_measurement"


def test_context_limit_is_not_silently_extended() -> None:
    assert plan_inference(dense_profile(), memory_gib=100, context=65536)["status"] == "blocked"


def test_plan_speculative_decoding_emits_draft_flags() -> None:
    plan = plan_inference(dense_profile(), memory_gib=8, context=4096, draft_model="qwen2.5:0.5b", draft_tokens=4)
    flags = plan["llama_cpp_flags"]
    assert plan["draft_model"] == "qwen2.5:0.5b"
    assert "--model-draft" in flags
    assert "qwen2.5:0.5b" in flags
    assert "--draft" in flags


def test_memory_blocked_plan_auto_reduces_and_reports_status() -> None:
    plan = plan_inference(dense_profile(), memory_gib=4, context=8192)
    assert plan["auto_reduced"] is True
    assert plan["status"] in ("blocked", "estimated_fit", "needs_measurement")
    assert plan["context_per_slot"] == 2048
    assert plan["kv_type"] == "q8_0"
    assert plan["slots"] == 1


def test_memory_tight_unknown_geometry_does_not_auto_reduce() -> None:
    model = ModelProfile.from_metadata("unknown", {}, GIB)
    plan = plan_inference(model, memory_gib=0.5)
    assert plan["auto_reduced"] is False
    assert plan["status"] == "blocked"
    assert plan["context_per_slot"] == 8192
    assert plan["kv_type"] == "f16"
    assert plan["slots"] == 1


def test_context_over_limit_does_not_auto_reduce() -> None:
    plan = plan_inference(dense_profile(), memory_gib=100, context=65536)
    assert plan["auto_reduced"] is False
    assert plan["status"] == "blocked"
    assert plan["context_per_slot"] == 65536
    assert plan["kv_type"] == "f16"
    assert plan["slots"] == 1


def test_moe_metadata_is_preserved_and_reported() -> None:
    profile = ModelProfile.from_metadata("moe", {
        "general.architecture": "test", "general.parameter_count": 8_000_000_000,
        "test.block_count": 32, "test.attention.head_count": 32,
        "test.attention.head_count_kv": 8, "test.embedding_length": 4096,
        "test.context_length": 32768, "test.expert_count": 8,
        "test.expert_used_count": 2,
    }, weights_bytes=int(8e9 * 0.6))
    assert profile.experts == 8
    assert profile.experts_used == 2
    plan = plan_inference(profile, memory_gib=8, context=4096)
    assert any("MoE model" in w for w in plan["warnings"])


def test_incomplete_moe_routing_warns() -> None:
    profile = ModelProfile.from_metadata("moe", {
        "general.architecture": "test", "general.parameter_count": 8_000_000_000,
        "test.block_count": 32, "test.attention.head_count": 32,
        "test.attention.head_count_kv": 8, "test.embedding_length": 4096,
        "test.context_length": 32768, "test.expert_count": 8,
    }, weights_bytes=int(8e9 * 0.6))
    assert profile.experts == 8
    assert profile.experts_used == 0
    assert any("MoE routing metadata incomplete" in w for w in profile.warnings)


@pytest.mark.parametrize("budget", [0, -1, float("nan"), float("inf")])
def test_invalid_budgets_are_rejected(budget: float) -> None:
    with pytest.raises(ValueError, match="must be positive"):
        plan_inference(dense_profile(), memory_gib=budget)


def _gguf_string(text: str) -> bytes:
    value = text.encode()
    return struct.pack("<Q", len(value)) + value


def test_gguf_reads_headers_and_skips_tokenizer(tmp_path: Path) -> None:
    metadata = _gguf_string("general.architecture") + struct.pack("<I", 8) + _gguf_string("llama")
    metadata += _gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2)
    metadata += _gguf_string("token1") + _gguf_string("token2")
    metadata += _gguf_string("llama.block_count") + struct.pack("<II", 4, 2)
    tensor = _gguf_string("weight") + struct.pack("<IQQIQ", 2, 16, 32, 1, 0)
    path = tmp_path / "model.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 3) + metadata + tensor)
    result = gguf_metadata(path)
    assert result["general.parameter_count"] == 512
    assert result["llama.block_count"] == 2
    assert "tokenizer.ggml.tokens" not in result


def test_truncated_gguf_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.gguf"
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1))
    with pytest.raises(ValueError, match="truncated"):
        gguf_metadata(path)


def test_split_gguf_requires_every_shard_and_sums_the_real_tensor_count(tmp_path: Path) -> None:
    def shard(number: int) -> Path:
        path = tmp_path / f"large-{number:05d}-of-00002.gguf"
        metadata = _gguf_string("split.count") + struct.pack("<II", 4, 2)
        # A global count repeated in each shard must not be counted twice.
        metadata += _gguf_string("general.parameter_count") + struct.pack("<IQ", 10, 1024)
        tensor = _gguf_string("weight") + struct.pack("<IQQIQ", 2, 16, 32, 1, 0)
        path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 1, 2) + metadata + tensor)
        return path

    first = shard(1)
    with pytest.raises(ValueError, match="Missing GGUF shards"):
        ModelProfile.from_gguf(first)
    second = shard(2)
    profile = ModelProfile.from_gguf(first)
    assert profile.parameters == 1024
    assert profile.weights_bytes == first.stat().st_size + second.stat().st_size


def test_planner_cli_accepts_explicit_phone_app_budget() -> None:
    args = build_parser().parse_args(["plan", "--gguf", "model.gguf", "--target", "android",
                                      "--memory-gib", "4", "--context", "2048"])
    assert args.memory_gib == 4
    assert args.context == 2048
