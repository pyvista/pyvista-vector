"""
Size & Seam Comparison Against VTK GL2PS
----------------------------------------

Compare output vector file sizes and export times between ``pyvista-vector``
and VTK's ``GL2PS`` exporter (``Plotter.save_graphic``) as mesh density grows.
"""

from __future__ import annotations

from pathlib import Path
import tempfile
import time

import numpy as np
import pyvista as pv

import pyvista_vector as pvvec

###############################################################################
# VTK's ``GL2PS`` splits every visible 3D mesh face into individual 2D vector
# triangles, causing file sizes to grow linearly with ``n_triangles`` and
# introducing hairline conflation seams. ``pyvista-vector`` decouples 3D
# hidden-surface removal from 2D iso-banding so file size stays ``O(n_bands)``:

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    for res in (40, 100, 220):
        torus = pv.ParametricTorus(u_res=res, v_res=res)
        torus.point_data["mode"] = np.cos(3.0 * torus.points[:, 0]) + torus.points[:, 2]

        t0 = time.perf_counter()
        pvvec_pdf = pvvec.save_pdf(torus, tmp_dir / f"pvvec_{res}.pdf", scalars="mode", cmap="turbo", n_bands=11)
        dt_pvvec = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        pl = pv.Plotter(off_screen=True, window_size=(800, 600))
        pl.add_mesh(torus, scalars="mode", cmap="turbo", n_colors=11, smooth_shading=False)
        gl2ps_pdf = tmp_dir / f"gl2ps_{res}.pdf"
        pl.save_graphic(gl2ps_pdf)
        pl.close()
        dt_gl2ps = (time.perf_counter() - t1) * 1000.0

        ratio = gl2ps_pdf.stat().st_size / max(1, pvvec_pdf.stat().st_size)
        print(
            f"{torus.n_cells:7d} cells | "
            f"pyvista-vector: {pvvec_pdf.stat().st_size / 1024:6.1f} KB ({dt_pvvec:5.1f} ms) | "
            f"VTK GL2PS: {gl2ps_pdf.stat().st_size / 1024:7.1f} KB ({dt_gl2ps:6.1f} ms) | "
            f"{ratio:5.1f}x smaller"
        )
