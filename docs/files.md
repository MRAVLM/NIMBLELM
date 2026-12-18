# Files

NimbleLM reads files by content, not by name. A `.txt` that starts with `%PDF`
is treated as a PDF. A `.pdf` that holds plain text is treated as text.

## Accepted types

| Group | Types |
| --- | --- |
| Text | txt, md, json, jsonl, yaml, xml, csv, tsv, html, css, log, toml |
| Code | py, rs, go, java, c, h, cpp, cs, js, ts, jsx, tsx, sh, ps1, sql |
| Office | pdf, docx, xlsx, pptx |
| Media | png, jpg, webp, gif, wav, mp3, m4a, ogg, flac, webm, mp4 |
| Archives | zip, tar, tar.gz |

## Routes

- `POST /v1/files` — multipart upload. The file goes to
  `.nimblelm/uploads/` and text is returned in the response.
- `POST /v1/files/extract` — `{"path": "docs/readme.md"}`. Paths must stay
  inside the workspace.
- `POST /v1/files/quarantine` — `{"path": "bundle.zip"}`. Entries are copied
  into `.nimblelm/quarantine/<id>/`. Entry names with `..` or a root path are
  blocked. Entry size and count are capped.
- `GET /v1/files?path=.` — list a folder.

## Limits

- File size: 8 MB.
- Extracted text: 200,000 characters.
- Archive entries: 200. Entry size: 2 MB.

## Secrets

A file with a likely secret (API key, private key, JWT, bot token) gets
`security.blocked: true` and no text. The text is not sent to the model.

## Missing parsers

PDF text needs PyMuPDF (`fitz`) or `pypdf`. XLSX text needs `openpyxl`.
When a parser is missing, the response says so in `notes` and does not fail.
