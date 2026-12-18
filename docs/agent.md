# Agent

The local agent lives in `packages/llm-agent`.

Tools:
- `fs.list_dir`, `fs.read_file`, `fs.search_text`, `fs.search_files`
- `fs.write_file`, `fs.patch_file`, `code.apply_patch`
- `terminal.run`, `memory.*` through the API

Modes:
- Ask and Plan: read only.
- Agent: writes and commands need approval policy checks.
- Auto: only inside the workspace and only for safe commands by policy.

Safety:
- Every tool call goes through `PermissionPolicy`.
- Every call is written to the audit log with secrets redacted.
- Undo uses snapshots in `.nimblelm-snapshots/`.
