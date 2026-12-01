"""
Real-Time Vectorized Plotter Mode
=================================

Enable ``pyvista-vector``'s real-time WYSIWYG vectorized mode so any
:class:`pyvista.Plotter` or :meth:`pyvista.DataSet.plot` session renders crisp
publication contour bands, 3D studio-lighting glazes, silhouettes, and sharp
CAD creases interactively as you orbit, pan, and zoom.

Interactive hotkeys inside ``pl.show()``:

- ``m``: Toggle vectorized overlay ON / OFF (instant A/B comparison with OpenGL)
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

gears = examples.download_gears()
gears.point_data["Radius"] = np.hypot(gears.points[:, 0], gears.points[:, 1])

# Enable global publication vector mode (registers plotter component, accessor,
# interactor style, themes, writers, and Jupyter backend automatically).
with pvvec.vector_mode(theme="vector_paper", n_bands=12):
    pl = pv.Plotter(window_size=(880, 660))
    pl.add_mesh(gears, scalars="Radius", cmap="viridis", scalar_bar_args={"title": "r (mm)"})
    pl.view_isometric()

    # Export the exact WYSIWYG vector figure to PDF or SVG at any camera angle:
    graphic = pl.vector.render()
    pl.show()

graphic
