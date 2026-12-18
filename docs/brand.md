# Brand assets

Source of truth: `assets/brand/logo-mark.png` (610 x 420, transparent PNG).
It is the original NimbleLM mark. Every copy must match it byte for byte:

- `assets/brand/logo-mark.png`
- `public/logo-mark.png`
- `ui/logo-mark.png`
- `ui/dist/logo-mark.png`

Use:
- Header brand, empty state, assistant avatar and favicon: `logo-mark.png`.

The files `logo-mark.svg` and `logo-square.svg` are an older stand-in drawing.
The UI does not use them. Keep them only as spare files.

`tests/test_brand_logo.py` fails if a UI copy differs from the brand source, or
if the HTML points at an SVG again.

Do not redesign the logo. Do not swap it for emoji or a generated image.

If the original asset is missing, the UI must say:
`Original logo asset missing. Waiting for supplied original.`
