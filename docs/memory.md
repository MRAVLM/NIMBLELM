# Memory

Memory is stored in `.nimblelm/memory.jsonl` by default.

Rules:
- Secrets are blocked before save.
- Users can add, edit, delete, search, and export memory.
- AI suggestions must be approved by the user before save.
- Retrieval is scoped and limited.

API:
- `GET /v1/memory`
- `POST /v1/memory`
- `PATCH /v1/memory/{id}`
- `DELETE /v1/memory/{id}`
