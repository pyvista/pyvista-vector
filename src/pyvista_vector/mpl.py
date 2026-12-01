"""Optional helper for dropping ``VectorGraphic`` contours onto Matplotlib Axes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyvista_vector import _capi
from pyvista_vector.render import VectorGraphic
from pyvista_vector.render import render

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MplPath
    from numpy.typing import NDArray


def _rings_to_mpl_path(rings: list[NDArray[np.float64]]) -> MplPath | None:
    from matplotlib.path import Path as MplPathRuntime  # noqa: PLC0415

    verts_list: list[NDArray[np.float64]] = []
    codes_list: list[NDArray[np.uint8]] = []
    for r in rings:
        if r.shape[0] < 3:  # noqa: PLR2004
            continue
        closed = np.vstack([r, r[0]])
        codes = np.full(closed.shape[0], MplPathRuntime.LINETO, dtype=np.uint8)
        codes[0] = MplPathRuntime.MOVETO
        codes[-1] = MplPathRuntime.CLOSEPOLY
        verts_list.append(closed)
        codes_list.append(codes)
    if not verts_list:
        return None
    return MplPathRuntime(np.vstack(verts_list), np.concatenate(codes_list))


def _polylines_to_mpl_path(lines: list[NDArray[np.float64]]) -> MplPath | None:
    from matplotlib.path import Path as MplPathRuntime  # noqa: PLC0415

    verts_list: list[NDArray[np.float64]] = []
    codes_list: list[NDArray[np.uint8]] = []
    for ln in lines:
        if ln.shape[0] < 2:  # noqa: PLR2004
            continue
        codes = np.full(ln.shape[0], MplPathRuntime.LINETO, dtype=np.uint8)
        codes[0] = MplPathRuntime.MOVETO
        verts_list.append(ln)
        codes_list.append(codes)
    if not verts_list:
        return None
    return MplPathRuntime(np.vstack(verts_list), np.concatenate(codes_list))


def _add_clipped_patch(ax: Axes, patch: PathPatch, clip_patch: PathPatch | None) -> None:
    ax.add_patch(patch)
    if clip_patch is not None:
        patch.set_clip_path(clip_patch)


def _draw_strokes(ax: Axes, graphic: VectorGraphic, clip_patch: PathPatch | None) -> None:
    from matplotlib.patches import PathPatch as PathPatchRuntime  # noqa: PLC0415

    iso_ln = _polylines_to_mpl_path(graphic.polylines(_capi.LINE_ISOLINE))
    if iso_ln is not None:
        lp = PathPatchRuntime(iso_ln, facecolor="none", edgecolor="black", lw=0.22, alpha=0.25, zorder=3)
        _add_clipped_patch(ax, lp, clip_patch)

    patch_ln = _polylines_to_mpl_path(graphic.polylines(_capi.LINE_PATCH_BORDER))
    if patch_ln is not None:
        ax.add_patch(
            PathPatchRuntime(
                patch_ln,
                facecolor="none",
                edgecolor="#111111",
                lw=0.55,
                ls=(0, (3.0, 2.0)),
                zorder=4,
            )
        )

    crease_ln = _polylines_to_mpl_path(graphic.polylines(_capi.LINE_CREASE))
    if crease_ln is not None:
        ax.add_patch(PathPatchRuntime(crease_ln, facecolor="none", edgecolor="#111111", lw=0.45, alpha=0.8, zorder=4))

    sil_ln = _polylines_to_mpl_path(graphic.polylines(_capi.LINE_SILHOUETTE))
    if sil_ln is not None:
        ax.add_patch(PathPatchRuntime(sil_ln, facecolor="none", edgecolor="black", lw=0.72, zorder=5))


def add_to_axes(  # noqa: C901
    ax: Axes,
    source: Any,  # noqa: ANN401
    *,
    clean_axes: bool = True,
    **render_kwargs: Any,  # noqa: ANN401
) -> ScalarMappable:
    """
    Add pure-vector 3D contour bands, clip silhouettes, and creases to *ax*.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target 2D Matplotlib axes (for multi-panel publication figures).
    source : VectorGraphic | pyvista.DataSet | pyvista.MultiBlock
        Pre-rendered :class:`VectorGraphic` or any PyVista dataset.
    clean_axes : bool, default: True
        Set equal aspect ratio, fit limits to silhouette bounds, and hide axes.
    **render_kwargs
        Forwarded to :func:`pyvista_vector.render` when *source* is a dataset.

    Returns
    -------
    matplotlib.cm.ScalarMappable

    """
    from matplotlib.cm import ScalarMappable as ScalarMappableRuntime  # noqa: PLC0415
    from matplotlib.colors import BoundaryNorm  # noqa: PLC0415
    from matplotlib.colors import ListedColormap  # noqa: PLC0415
    from matplotlib.patches import PathPatch as PathPatchRuntime  # noqa: PLC0415

    if isinstance(source, VectorGraphic):
        graphic = source
    else:
        render_kwargs.setdefault("draw_scalar_bar", False)
        graphic = render(source, **render_kwargs)

    clip_patch: PathPatch | None = None
    sil_path = _rings_to_mpl_path(graphic.silhouette_rings())
    if sil_path is not None:
        clip_patch = PathPatchRuntime(sil_path, facecolor="none", edgecolor="none", transform=ax.transData)
        ax.add_patch(clip_patch)

    inact_path = _rings_to_mpl_path(graphic.inactive_rings())
    if inact_path is not None:
        ip = PathPatchRuntime(
            inact_path,
            facecolor="#e6e8eb",
            edgecolor="#e6e8eb",
            lw=0.15,
            joinstyle="round",
            zorder=1,
        )
        _add_clipped_patch(ax, ip, clip_patch)

    all_iso = graphic.iso_rings()
    bands = graphic.bands
    colors_norm: list[tuple[float, float, float, float]] = []
    for b in bands:
        c = (b.rgba[0] / 255.0, b.rgba[1] / 255.0, b.rgba[2] / 255.0, b.rgba[3] / 255.0)
        colors_norm.append(c)
        if b.ring_count > 0:
            b_path = _rings_to_mpl_path(all_iso[b.first_ring : b.first_ring + b.ring_count])
            if b_path is not None:
                pp = PathPatchRuntime(b_path, facecolor=c, edgecolor=c, lw=0.12, joinstyle="round", zorder=2)
                _add_clipped_patch(ax, pp, clip_patch)

    all_shade = graphic.shade_rings()
    for sb in graphic.shade_bands:
        if sb.ring_count > 0 and sb.rgba[3] > 0:
            sc = (sb.rgba[0] / 255.0, sb.rgba[1] / 255.0, sb.rgba[2] / 255.0, sb.rgba[3] / 255.0)
            s_path = _rings_to_mpl_path(all_shade[sb.first_ring : sb.first_ring + sb.ring_count])
            if s_path is not None:
                sp = PathPatchRuntime(s_path, facecolor=sc, edgecolor="none", zorder=2.5)
                _add_clipped_patch(ax, sp, clip_patch)

    _draw_strokes(ax, graphic, clip_patch)

    summary = graphic.summary
    if clean_axes:
        x0, y0, x1, y1 = summary.plot_bounds
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect("equal")
        ax.axis("off")

    bounds = np.linspace(summary.clim_min, summary.clim_max, len(bands) + 1)
    return ScalarMappableRuntime(norm=BoundaryNorm(bounds, len(bands)), cmap=ListedColormap(colors_norm))
