"""
Basic Pure-Vector SVG & PDF Export
----------------------------------

Export 3D PyVista surfaces and volumetric meshes to compact, standalone
pure-vector ``.svg`` and ``.pdf`` files using :func:`pyvista_vector.render`.
"""

from __future__ import annotations

from pathlib import Path

from pyvista import examples

import pyvista_vector as pvvec

###############################################################################
# Load the built-in random hills dataset and render a 12-band pure-vector
# contour plot directly from the zero-dependency C++ core:

hills = examples.load_random_hills()
graphic = pvvec.render(
    hills,
    cmap="viridis",
    n_bands=12,
    title="Random Hills Elevation",
    scalar_bar_title="Elevation",
)
print(graphic.summary)

###############################################################################
# Save both ``.svg`` and ``.pdf`` vector files without Matplotlib or GL2PS:

svg_path = graphic.save(Path("random_hills.svg"))
pdf_path = graphic.save(Path("random_hills.pdf"))
print(f"SVG size: {svg_path.stat().st_size / 1024:.1f} KB")
print(f"PDF size: {pdf_path.stat().st_size / 1024:.1f} KB")

###############################################################################
# In Jupyter notebooks or Sphinx-Gallery, evaluating ``graphic`` renders inline
# via ``_repr_svg_()``:

graphic
