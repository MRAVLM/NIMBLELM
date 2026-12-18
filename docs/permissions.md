# Permissions

Modes:
- Ask: read only.
- Plan: read only.
- Agent: writes and commands pass policy checks.
- Auto: safe commands only inside the workspace.

Risk levels:
- Safe: read files, list folders, search text.
- Write: create, edit, move, copy, or trash files.
- Command: run a terminal command.
- Dangerous: recursive delete, force push, remote script pipes, admin commands.

Dangerous commands need approval and are blocked by default in Ask and Plan modes.
