"""Static and local checks for the VPS deployment files (no VPS needed).

These tests do not start systemd or nginx. They check that the unit files,
nginx config, launcher script and gateway profile agree with each other, and
run the launcher with a stub llama-server to verify the exact arguments.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from llm_gateway.config import EngineKind, GatewayConfig

ROOT = Path(__file__).resolve().parents[1]
VPS = ROOT / "deploy" / "vps"
SCRIPT = ROOT / "inference" / "scripts" / "serve-llamacpp-vps.sh"
CONFIG = ROOT / "configs" / "gateway-vps.yaml"
INSTALL_DIR = "/opt/nimblelm"


def _parse_unit(path: Path) -> dict[str, dict[str, list[str]]]:
    sections: dict[str, dict[str, list[str]]] = {}
    current: dict[str, list[str]] | None = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith(("#", ";")):
            continue
        if line.startswith("[") and line.endswith("]"):
            current = sections.setdefault(line[1:-1], {})
            continue
        key, sep, value = line.partition("=")
        assert sep, f"bad unit line: {line}"
        assert current is not None, f"key outside a section: {line}"
        current.setdefault(key.strip(), []).append(value.strip())
    return sections


def _unit_value(unit: dict[str, dict[str, list[str]]], section: str, key: str) -> str:
    values = unit[section][key]
    return values[-1]


def _env_values(environment: list[str]) -> dict[str, str]:
    return {key: value for item in environment for key, _, value in [item.partition("=")]}


def _shell_default(text: str, name: str) -> str:
    match = re.search(rf'^[A-Z_]+="\$\{{{name}:-([^}}]*)\}}"', text, re.MULTILINE)
    assert match is not None, f"default for {name} not found"
    return match.group(1)


def test_launcher_script_is_executable_and_valid_bash() -> None:
    assert SCRIPT.read_bytes().startswith(b"#!/usr/bin/env bash\n")
    if shutil.which("git") and (ROOT / ".git").exists():
        result = subprocess.run(
            ["git", "ls-files", "-s", str(SCRIPT.relative_to(ROOT))],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            assert result.stdout.startswith("100755"), result.stdout
    bash = shutil.which("bash")
    if bash is not None:
        # Relative path: MSYS bash cannot open a Windows absolute path here.
        subprocess.run([bash, "-n", str(SCRIPT.relative_to(ROOT))], cwd=ROOT, check=True)


def test_llama_server_unit_matches_launcher() -> None:
    unit = _parse_unit(VPS / "llama-server.service")
    service = unit["Service"]
    assert _unit_value(unit, "Service", "ExecStart") == f"{INSTALL_DIR}/inference/scripts/serve-llamacpp-vps.sh"
    assert service["WorkingDirectory"] == [INSTALL_DIR]
    assert service["User"] == ["nimblelm"]
    assert service["Restart"] == ["always"]
    assert service["KillSignal"] == ["SIGINT"]
    env = _env_values(service["Environment"])
    assert env["LLAMACPP_MODEL"].endswith(".gguf")
    assert service["EnvironmentFile"] == ["-/etc/nimblelm/llama-server.env"]


def test_gateway_unit_matches_vps_profile() -> None:
    config = GatewayConfig.load(CONFIG)
    assert config.default_backend == "persian"
    assert config.warmup is True
    backend = config.backends["persian"]
    assert backend.engine is EngineKind.LLAMACPP
    assert backend.model == "qwen2.5-3b"
    assert backend.base_url == "http://127.0.0.1:8080/v1"
    assert backend.context_tokens == 4096
    assert backend.max_concurrency == 2
    assert backend.max_queue == 8
    assert backend.fallbacks == []

    unit = _parse_unit(VPS / "llm-gateway.service")
    service = unit["Service"]
    exec_start = _unit_value(unit, "Service", "ExecStart")
    assert exec_start.startswith(f"{INSTALL_DIR}/.venv/bin/python -m llm_gateway ")
    assert "-c configs/gateway-vps.yaml" in exec_start
    assert "--host 127.0.0.1" in exec_start
    assert "--port 8000" in exec_start
    assert "--ui-dir ui/dist" in exec_start
    assert service["WorkingDirectory"] == [INSTALL_DIR]
    assert service["EnvironmentFile"] == ["-/etc/nimblelm/gateway.env"]
    pythonpath = _env_values(service["Environment"])["PYTHONPATH"].split(":")
    assert f"{INSTALL_DIR}/services/gateway/src" in pythonpath
    assert f"{INSTALL_DIR}/packages/llm-bench/src" in pythonpath
    assert f"{INSTALL_DIR}/packages/llm-agent/src" in pythonpath
    assert "llama-server.service" in _unit_value(unit, "Unit", "After").split()
    assert "llama-server.service" in _unit_value(unit, "Unit", "Wants").split()


def test_nginx_config_matches_gateway() -> None:
    text = (VPS / "nginx-nimblelm.conf").read_text(encoding="utf-8")
    without_comments = "\n".join(line.split("#", 1)[0] for line in text.splitlines())
    assert without_comments.count("{") == without_comments.count("}")
    for raw in without_comments.splitlines():
        line = raw.strip()
        if not line or line in ("{", "}"):
            continue
        assert line.endswith((";", "{", "}")), f"missing semicolon: {line}"

    gateway_unit = _parse_unit(VPS / "llm-gateway.service")
    exec_start = _unit_value(gateway_unit, "Service", "ExecStart")
    port = re.search(r"--port (\d+)", exec_start)
    assert port is not None
    assert f"server 127.0.0.1:{port.group(1)};" in without_comments
    assert "proxy_pass http://nimblelm_gateway;" in without_comments
    assert "proxy_http_version 1.1;" in without_comments
    assert 'proxy_set_header Connection "";' in without_comments
    assert "proxy_buffering off;" in without_comments
    assert "proxy_cache off;" in without_comments
    assert "gzip off;" in without_comments
    assert "keepalive 32;" in without_comments
    assert "listen 80;" in without_comments
    assert "client_max_body_size 25m;" in without_comments


def test_script_defaults_match_gateway_profile() -> None:
    text = SCRIPT.read_text(encoding="utf-8")
    config = GatewayConfig.load(CONFIG)
    backend = config.backends[config.default_backend]
    assert _shell_default(text, "LLAMACPP_ALIAS") == backend.model
    assert _shell_default(text, "LLAMACPP_HOST") == "127.0.0.1"
    port = _shell_default(text, "LLAMACPP_PORT")
    assert backend.base_url == f"http://127.0.0.1:{port}/v1"
    ctx = int(_shell_default(text, "LLAMACPP_CTX"))
    parallel = int(_shell_default(text, "LLAMACPP_PARALLEL"))
    assert parallel == backend.max_concurrency
    assert ctx // parallel == backend.context_tokens
    assert _shell_default(text, "LLAMACPP_NGL") == "0"
    assert _shell_default(text, "LLAMACPP_CACHE_RAM") == "256"


@pytest.mark.skipif(sys.platform == "win32", reason="needs a POSIX PATH for the stub")
def test_launcher_passes_vps_arguments_to_llama_server(tmp_path: Path) -> None:
    stub_dir = tmp_path / "bin"
    stub_dir.mkdir()
    args_file = tmp_path / "args.txt"
    stub = stub_dir / "llama-server"
    stub.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$@" > "$LLAMA_ARGS_OUT"\n', encoding="utf-8")
    stub.chmod(stub.stat().st_mode | stat.S_IXUSR)
    model = tmp_path / "model.gguf"
    model.write_bytes(b"GGUF")
    env = {
        **os.environ,
        "PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}",
        "LLAMACPP_MODEL": str(model),
        "LLAMA_ARGS_OUT": str(args_file),
        "LLAMACPP_THREADS": "3",
    }
    subprocess.run([str(SCRIPT), "--extra-flag", "value"], env=env, check=True, timeout=30)
    args = args_file.read_text(encoding="utf-8").splitlines()

    def value(flag: str) -> str:
        return args[args.index(flag) + 1]

    assert value("--model") == str(model)
    assert value("--alias") == "qwen2.5-3b"
    assert value("--host") == "127.0.0.1"
    assert value("--port") == "8080"
    assert value("--n-gpu-layers") == "0"
    assert value("--threads") == "3"
    assert value("--ctx-size") == "8192"
    assert value("--parallel") == "2"
    assert value("--cache-ram") == "256"
    assert value("--cache-type-k") == "f16"
    assert {"--jinja", "--metrics", "--no-webui"} <= set(args)
    assert args[-2:] == ["--extra-flag", "value"]
