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

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv

import pyvista_vector as pvvec

###############################################################################
# VTK's ``GL2PS`` splits every visible 3D mesh face into individual 2D vector
# triangles (or falls back to an embedded raster bitmap under OpenGL2), causing
# file sizes to scale with mesh density or viewport pixel area.
# ``pyvista-vector`` decouples 3D hidden-surface removal from 2D iso-banding so
# pure-vector output stays ``O(n_bands)``:

cell_counts: list[int] = []
pvvec_kbs: list[float] = []
gl2ps_kbs: list[float] = []
finest_torus: pv.PolyData | None = None

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    for res in (40, 100, 220):
        torus = pv.ParametricTorus(u_res=res, v_res=res)
        torus.point_data["mode"] = np.cos(3.0 * torus.points[:, 0]) + torus.points[:, 2]
        finest_torus = torus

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

        pv_kb = pvvec_pdf.stat().st_size / 1024.0
        gl_kb = gl2ps_pdf.stat().st_size / 1024.0
        cell_counts.append(int(torus.n_cells))
        pvvec_kbs.append(pv_kb)
        gl2ps_kbs.append(gl_kb)

        ratio = gl_kb / max(0.1, pv_kb)
        print(
            f"{torus.n_cells:7d} cells | "
            f"pyvista-vector: {pv_kb:6.1f} KB ({dt_pvvec:5.1f} ms) | "
            f"VTK GL2PS: {gl_kb:7.1f} KB ({dt_gl2ps:6.1f} ms) | "
            f"{ratio:5.1f}x smaller"
        )
    pv.close_all()

###############################################################################
# Visualize the ``O(n_bands)`` vector PDF size scaling alongside the rendered
# 96,800-triangle finest torus:

fig, (ax_bar, ax_mesh) = plt.subplots(1, 2, figsize=(8.8, 3.8))
x = np.arange(len(cell_counts))
w = 0.36
ax_bar.bar(x - 0.5 * w, gl2ps_kbs, width=w, color="#d95f02", edgecolor="black", lw=0.6, label="VTK save_graphic")
ax_bar.bar(x + 0.5 * w, pvvec_kbs, width=w, color="#1b9e77", edgecolor="black", lw=0.6, label="pyvista-vector")
ax_bar.set_yscale("log")
ax_bar.set_xticks(x)
ax_bar.set_xticklabels([f"{n:,}\ncells" for n in cell_counts])
ax_bar.set_ylabel("Output PDF Size (KB)")
ax_bar.set_title("PDF Size vs. Mesh Density", fontsize=10, fontweight="bold")
ax_bar.grid(axis="y", ls=":", alpha=0.5)
ax_bar.legend(fontsize=8.5)

if finest_torus is None:
    msg = "Expected finest torus mesh from benchmark loop"
    raise RuntimeError(msg)
mappable = pvvec.add_to_axes(ax_mesh, finest_torus, scalars="mode", cmap="turbo", n_bands=11, camera_position="iso")
ax_mesh.set_title(f"pyvista-vector ({pvvec_kbs[-1]:.0f} KB PDF)", fontsize=10, fontweight="bold")
fig.colorbar(mappable, ax=ax_mesh, fraction=0.045, pad=0.02)
fig.tight_layout(w_pad=1.2)
plt.show()
