# Changelog

## 2026-12-09
- Added Phase 0 audit and implementation plan.
- Added brand source of truth in `assets/brand/` and `public/`.
- Added `packages/llm-agent` with workspace tools, permissions, audit, memory, skills, MCP types, prompt improver, and undo snapshots.
- Added gateway Agent, memory, skills, MCP, settings, and audit routes.
- Improved the memory fit estimator with real architecture fields.
- Added model registry data in `configs/models.yaml`.
- Removed the old proxy server and its test. The gateway is now the single entry point.
