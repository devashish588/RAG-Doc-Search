from pathlib import Path

FRONTEND_DIR = Path(__file__).resolve().parents[1] / "frontend"

FALLBACK_HTML = """<!doctype html>
<html lang="en">
<head><meta charset="utf-8" /><title>RAG Document Search</title></head>
<body>
  <h1>RAG Document Search</h1>
  <p>Frontend files not found. Run the static frontend from the <code>frontend/</code>
  directory, or serve it separately.</p>
</body>
</html>"""


def build_index_html() -> str:
    index = FRONTEND_DIR / "index.html"
    if index.exists():
        html = index.read_text(encoding="utf-8")
        # Served by this backend -> same-origin API, whatever port it runs on.
        html = html.replace(
            '<script src="config.js"></script>',
            '<script>window.API_BASE = "";</script>\n  <script src="config.js"></script>',
            1,
        )
        # Asset URLs change with the files so an already-open local browser
        # receives updated controls and notices after a repair/restart.
        for name in ("app.js", "config.js", "styles.css"):
            asset = FRONTEND_DIR / name
            if asset.exists():
                html = html.replace(f'"{name}"', f'"{name}?v={asset.stat().st_mtime_ns}"')
        return html
    return FALLBACK_HTML
