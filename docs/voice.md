# Voice

Voice input is local first. The gateway does not send audio to a cloud service.

## Backends, in order

1. **faster-whisper** — `pip install faster-whisper`. Runs on the CPU with
   `compute_type="int8"` and `vad_filter=True`.
2. **whisper.cpp** — set two environment variables:
   - `NIMBLELM_WHISPER_BIN` — path to `whisper-cli` (or a binary on `PATH`
     named `whisper-cli`, `whisper` or `main`).
   - `NIMBLELM_WHISPER_MODEL` — path to a `.bin` model file.
3. **Browser Web Speech** — UI fallback only. It may use the vendor cloud, so
   the UI shows a privacy note.

If no local backend is ready, `POST /v1/audio/transcribe` answers 501 with a
message that names what to install. The chat still works.

## Route

`POST /v1/audio/transcribe`

Multipart fields:

| Field | Values | Default |
| --- | --- | --- |
| `file` | audio file | required |
| `language` | `auto`, `fa`, `en`, `ar`, `tr`, ... | `auto` |
| `model` | faster-whisper model size, e.g. `base`, `small` | `base` |

JSON body also works, with `{"path": "audio/note.wav"}` inside the workspace.

Response: `{"text": "...", "language": "fa", "backend": "faster-whisper", "model": "base"}`.

Limits: 25 MB, formats wav, mp3, m4a, ogg, flac, webm, opus.

## Current state on this machine

No faster-whisper package and no whisper.cpp binary were found, so the route
answers 501 and the UI falls back to the browser speech API. Install one of the
two local backends and restart the gateway to switch it on.
