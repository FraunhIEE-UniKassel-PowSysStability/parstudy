"""Build the parstudy documentation website.

Mirrors the relevant part of powfacpy's `meta/main.qmd` pipeline (pdoc -> quarto render), as a plain script since parstudy does not (yet) need the rest of that notebook (test/build/publish automation, notebook syncing).

Usage (from the repo root, with parstudy installed - `pip install -e .`):
    python meta/build_docs.py            # pdoc + quarto render
    python meta/build_docs.py --serve    # ... and serve ./_site at http://localhost:8000
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def create_api_docs() -> None:
    """Generate docs/api/*.html from the package docstrings with pdoc."""
    subprocess.run(
        [sys.executable, "-m", "pdoc", "src/parstudy", "-o", "docs/api"],
        cwd=ROOT,
        check=True,
    )


def render_quarto() -> None:
    """Render the quarto website (_quarto.yml) to ./_site."""
    subprocess.run(["quarto", "render"], cwd=ROOT, check=True)


def serve() -> None:
    """Serve ./_site locally so client-side search works."""
    subprocess.run(
        [sys.executable, "-m", "http.server", "8000"], cwd=ROOT / "_site", check=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve", action="store_true", help="serve ./_site afterwards")
    args = parser.parse_args()

    create_api_docs()
    render_quarto()
    if args.serve:
        serve()
