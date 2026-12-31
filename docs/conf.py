from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

author = "pyCCC contributors"
copyright = "2026–2027, pyCCC contributors"
_version_match = re.search(
    r'^version\s*=\s*"([^"]+)"',
    (ROOT / "pyproject.toml").read_text(encoding="utf-8"),
    flags=re.MULTILINE,
)
if _version_match is None:
    raise RuntimeError("Could not resolve the pyccc version from pyproject.toml")
release = _version_match.group(1)

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
]

source_suffix = {
    ".rst": "restructuredtext",
    ".md": "markdown",
}
master_doc = "index"

html_static_path = ["_static"]

autosummary_generate = True
napoleon_google_docstring = True
napoleon_numpy_docstring = True
myst_enable_extensions = ["colon_fence"]

exclude_patterns = [
    "_build",
    "paper/**",
    "paper_cellgenomics/**",
    "ccc_discovery/**",
    "Thumbs.db",
    ".DS_Store",
]

project = "pyCCC"
html_theme = "basic"
html_title = f"pyCCC {release} documentation"
html_favicon = "_static/icon.svg"
html_css_files = ["site.css", "gallery.css"]
html_js_files = ["site.js"]
templates_path = ["_templates"]
# Sphinx wraps search hits in SVG text spans. Its highlighter cannot measure
# <title> or <desc>, and it would also obscure the diagram's numeric labels.
_mif = (ROOT / "docs/_static/mif.svg").read_text(encoding="utf-8")
html_context = {"mif_art": re.sub(r"<(title|desc|text) ", r'<\1 class="nohighlight" ', _mif)}
html_show_sourcelink = False
html_copy_source = False
autodoc_typehints = "none"
autodoc_preserve_defaults = True
pygments_style = "friendly"
myst_heading_anchors = 3
