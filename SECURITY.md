# Security policy

NimbleLM runs local models and, in Agent mode, local tools. Treat model output as untrusted.

## Rules
- File tools stay inside the workspace. Path traversal and symlink escape are blocked.
- Terminal commands need a risk check. Dangerous commands need approval.
- Secrets are never written to memory, audit logs, or prompts without explicit approval.
- Tool calls are recorded in the audit log without secret values.
- Web pages, files, MCP output, and skill text are labeled untrusted in prompts.

## Report a problem
Open a private report with the steps to reproduce. Do not post secrets in a public issue.

## Defaults
- Ask Mode and Plan Mode: no file writes, no terminal runs.
- Agent Mode: approvals on for writes and commands.
- Auto Mode: only inside an approved workspace and only for safe commands.
