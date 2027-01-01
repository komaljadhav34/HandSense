"""Assemble the static live-demo site into ./_site (used locally and by GitHub Pages CI).

    python web/build_site.py            # build
    python web/build_site.py --serve    # build and serve at http://localhost:8000
"""
from __future__ import annotations

import argparse
import functools
import http.server
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
OUT = ROOT / "_site"
STATIC = ["index.html", "app.js", "worker.js", "style.css"]
# Only the pure-vision modules: no GUI, camera or TensorFlow code is shipped.
PY_MODULES = ["__init__.py", "config.py", "vision.py", "pipeline.py"]


def build(out: Path = OUT) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "py" / "handsense").mkdir(parents=True)
    for f in STATIC:
        shutil.copy2(WEB / f, out / f)
    shutil.copy2(WEB / "web_bridge.py", out / "py" / "web_bridge.py")
    for f in PY_MODULES:
        shutil.copy2(ROOT / "src" / "handsense" / f, out / "py" / "handsense" / f)
    (out / ".nojekyll").touch()     # serve files as-is on GitHub Pages
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    out = build()
    print(f"Built {out}")
    if args.serve:
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(out))
        with http.server.ThreadingHTTPServer(("127.0.0.1", args.port), handler) as srv:
            print(f"Serving at http://localhost:{args.port}  (Ctrl+C to stop)")
            srv.serve_forever()


if __name__ == "__main__":
    main()
