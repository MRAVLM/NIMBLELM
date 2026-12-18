# Threat model

## Assets
- Workspace files
- Memory store
- API keys and local tokens
- Audit log

## Threats
- Model output tries to read secrets or run unsafe commands.
- A file or web page contains prompt injection text.
- A tool call escapes the workspace through `..` or a symlink.
- A skill or MCP server tries to run code without permission.
- A secret is written to memory, logs, or the audit file.

## Controls
- Workspace-bound paths. Symlink targets are resolved before checks.
- Ask and Plan modes block writes and terminal runs.
- Dangerous commands need approval. No `shell=True` in the agent terminal runner.
- Secrets are blocked in memory and redacted in the audit log.
- File and web text is labeled untrusted in prompts.
- Skills and MCP tools need explicit permission.

## Limits
- This is a local tool, not a public server. Do not expose it to the internet without auth and TLS.
