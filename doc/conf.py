"""Configuration for the documentation generation of pyvista-vector."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pyvista
from pyvista.plotting.utilities.sphinx_gallery import DynamicScraper

import pyvista_vector

DOC_DIR = Path(__file__).resolve().parent
ROOT_DIR = DOC_DIR.parent

# Rewrite repo-root ``doc/images/...`` figure paths from README.rst so Sphinx
# resolves them relative to ``doc/`` and copies every asset into ``_build/html/_images/``.
_readme_src = (ROOT_DIR / "README.rst").read_text(encoding="utf-8")
(DOC_DIR / "_readme_sphinx.rst").write_text(
    _readme_src.replace(".. figure:: doc/images/", ".. figure:: images/"),
    encoding="utf-8",
)

pyvista.set_error_output_file("errors.txt")
pyvista.OFF_SCREEN = True
pyvista.set_plot_theme("document")
pyvista.global_theme.window_size = [1024, 768]

pth = Path("./images/")
pyvista.FIGURE_PATH = str(pth)
pth.mkdir(exist_ok=True)
pyvista.BUILDING_GALLERY = True

project = "pyvista-vector"
year = dt.date.today().year  # noqa: DTZ011
copyright = f"2026-{year}, The PyVista Developers"  # noqa: A001
author = "Alex Kaszynski"
version = release = pyvista_vector.__version__

html_logo = "./_static/pyvista_logo_sm.png"

extensions = [
    "sphinx.ext.autodoc",
    "numpydoc",
    "sphinx.ext.doctest",
    "sphinx.ext.autosummary",
    "notfound.extension",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
    "sphinx.ext.extlinks",
    "sphinx.ext.intersphinx",
]

html_static_path = ["_static"]
templates_path = ["_templates"]
source_suffix = ".rst"
master_doc = "index"
language = "en"
exclude_patterns = ["_build", "_readme_sphinx.rst", "paper", "paper/**"]
pygments_style = "sphinx"

copybutton_prompt_text = r">>> ?|\.\.\. "
copybutton_prompt_is_regexp = True

html_theme = "sphinx_book_theme"
html_context = {
    "display_github": True,
    "github_user": "pyvista",
    "github_repo": "pyvista-vector",
    "github_version": "main/doc/",
}

html_theme_options = {
    "show_prev_next": False,
    "github_url": "https://github.com/pyvista/pyvista-vector",
    "logo": {
        "image_light": "pyvista_logo_sm.png",
        "image_dark": "pyvista_logo_sm.png",
    },
}


def _reset_pyvista(_gallery_conf: object, _fname: str) -> None:
    pyvista.close_all()


sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "auto_examples",
    "filename_pattern": r"/\d+.*\.py$",
    "image_scrapers": (DynamicScraper(), "matplotlib"),
    "reset_modules": ("matplotlib", _reset_pyvista),
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3.11", None),
    "pyvista": ("https://docs.pyvista.org", None),
}

notfound_urls_prefix = "/pyvista-vector/"
