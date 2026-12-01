"""
Real-Time Vector Graphics in PyVista Plotter
============================================

Enable ``pyvista-vector``'s real-time WYSIWYG vector graphics on any
:class:`pyvista.Plotter` (via ``pl.enable_vector_graphics(...)``) or directly in
:meth:`pyvista.DataSet.plot` (via ``enable_vector_graphics=True`` and
``vector_graphics_options={...}``) to preview crisp publication contour bands,
3D studio-lighting glazes, silhouettes, and sharp CAD creases interactively as
you orbit, pan, and zoom.

Interactive hotkeys inside ``pl.show()``:

- ``m``: Toggle vector graphics overlay ON / OFF (instant A/B comparison with OpenGL)
- ``[`` / ``]``: Decrease / increase the number of discrete contour bands live
- ``l``: Toggle pure-vector 3D studio lighting glazes ON / OFF
- ``i``: Toggle contour isolines ON / OFF
- ``k``: Toggle sharp dihedral CAD creases ON / OFF
- ``E`` (Shift+E): Export ``pyvista_vector_figure.pdf`` and ``.svg`` of the exact view
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
from pyvista import examples

import pyvista_vector as pvvec

pvvec.register()

gears = examples.download_gears()
gears.point_data["Radius"] = np.hypot(gears.points[:, 0], gears.points[:, 1])

pl = pv.Plotter(window_size=(880, 660))
pl.add_mesh(gears, scalars="Radius", cmap="viridis", scalar_bar_args={"title": "r (mm)"})
pl.view_isometric()
pl.enable_vector_graphics(preset="paper", n_bands=12)

# Export the exact WYSIWYG vector figure to PDF or SVG at any camera angle:
graphic = pl.vector_graphics.render()
pl.show()

graphic
