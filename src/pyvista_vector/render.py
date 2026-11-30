"""High-level Python rendering API backed by the ``pvvec`` C++ core."""

from __future__ import annotations

from ctypes import POINTER
from ctypes import c_uint8
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import pyvista as pv

from pyvista_vector import _capi
from pyvista_vector.colormaps import resolve_cmap_spec
from pyvista_vector.datasets import prepare_surface

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_PRESET_CAMERA_DIRS: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
    "iso": ((1.0, 1.0, 0.85), (0.0, 0.0, 1.0)),
    "xy": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "yx": ((0.0, 0.0, -1.0), (1.0, 0.0, 0.0)),
    "xz": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "zx": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "yz": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "zy": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
}


def _parse_rgba(color: str | Sequence[float] | None, *, transparent_default: bool = False) -> tuple[int, int, int, int]:
    if color is None:
        return (255, 255, 255, 0 if transparent_default else 255)
    if isinstance(color, str):
        key = color.strip().lower()
        if key in ("none", "transparent"):
            return (255, 255, 255, 0)
        r, g, b, a = pv.Color(color).int_rgba
        return (int(r), int(g), int(b), int(a))
    vals = list(color)
    if len(vals) not in (3, 4):
        msg = f"RGBA color must have 3 or 4 entries, got {color!r}"
        raise ValueError(msg)
    scale = 255.0 if all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in vals) else 1.0
    r = round(vals[0] * scale)
    g = round(vals[1] * scale)
    b = round(vals[2] * scale)
    a = round(vals[3] * scale) if len(vals) == 4 else 255  # noqa: PLR2004
    return (r, g, b, a)


def _apply_pv_camera(opts: _capi.Options, camera: pv.Camera) -> None:
    opts.auto_camera = 0
    for i in range(3):
        opts.eye[i] = float(camera.position[i])
        opts.focal[i] = float(camera.focal_point[i])
        opts.view_up[i] = float(camera.up[i])
    if camera.parallel_projection:
        opts.projection = _capi.PROJ_ORTHOGRAPHIC
        opts.ortho_half_height = float(camera.parallel_scale)
    else:
        opts.projection = _capi.PROJ_PERSPECTIVE
        opts.fov_deg = float(camera.view_angle)


def _apply_camera(
    opts: _capi.Options,
    camera_position: str | Sequence[Any] | pv.Camera | None,
) -> None:
    if camera_position is None:
        return
    if isinstance(camera_position, pv.Camera):
        _apply_pv_camera(opts, camera_position)
        return

    if isinstance(camera_position, str):
        key = camera_position.strip().lower()
        if key not in _PRESET_CAMERA_DIRS:
            msg = f"unknown camera preset {camera_position!r}; choose from {sorted(_PRESET_CAMERA_DIRS)}"
            raise ValueError(msg)
        vdir, vup = _PRESET_CAMERA_DIRS[key]
        opts.auto_camera = 1
        for i in range(3):
            opts.view_dir[i] = vdir[i]
            opts.view_up[i] = vup[i]
        return

    seq = list(camera_position)
    if len(seq) == 3 and all(isinstance(x, (int, float, np.number)) for x in seq):  # noqa: PLR2004
        opts.auto_camera = 1
        for i in range(3):
            opts.view_dir[i] = float(seq[i])
        return

    if len(seq) == 3 and all(len(tuple(item)) == 3 for item in seq):  # noqa: PLR2004
        eye, focal, vup = (tuple(seq[0]), tuple(seq[1]), tuple(seq[2]))
        opts.auto_camera = 0
        for i in range(3):
            opts.eye[i] = float(eye[i])
            opts.focal[i] = float(focal[i])
            opts.view_up[i] = float(vup[i])
        return

    msg = "camera_position must be a preset ('iso', 'xy', ...), 3-vector, (eye, focal, up), or pyvista.Camera"
    raise ValueError(msg)


class VectorGraphic:
    """
    Rendered 2D pure-vector contour scene backed by the C++ ``pvvec`` core.

    Holds the extracted iso-band polygons, silhouette clip rings, feature
    polylines, and lazy SVG/PDF serializers. Implements ``_repr_svg_`` so
    instances display inline as crisp scalable vector graphics in Jupyter and
    Sphinx-Gallery.
    """

    def __init__(self, core: _capi.CoreResult) -> None:
        """Wrap an owned :class:`pyvista_vector._capi.CoreResult`."""
        self._core = core

    @property
    def summary(self) -> _capi.CoreSummary:
        """Summary counts and scalar limits of the vector scene."""
        return self._core.summary()

    @property
    def bands(self) -> list[_capi.BandInfo]:
        """Discrete contour band levels, RGBA colors, and ring spans."""
        return self._core.bands()

    def iso_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D iso-band polygon rings in canvas points (origin bottom-left)."""
        return self._core.iso_rings()

    def inactive_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D polygon rings for masked-out neutral mesh context."""
        return self._core.inactive_rings()

    def silhouette_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D outer and interior-hole silhouette clip rings."""
        return self._core.silhouette_rings()

    def polylines(self, kind: int = _capi.LINE_SILHOUETTE) -> list[NDArray[np.float64]]:
        """Return stroke polylines for *kind* (``LINE_ISOLINE``, ``LINE_SILHOUETTE``, etc.)."""
        return self._core.polylines(kind)

    def to_svg(self) -> str:
        """Return standalone UTF-8 SVG 1.1 text."""
        return self._core.svg_text()

    def to_pdf(self) -> bytes:
        """Return standalone single-page PDF 1.4 vector bytes."""
        return self._core.pdf_bytes()

    def save(self, path: Path | str) -> Path:
        """
        Write the vector graphic to ``.svg`` or ``.pdf`` based on file suffix.

        Parameters
        ----------
        path : pathlib.Path | str
            Destination path ending in ``.svg`` or ``.pdf``.

        Returns
        -------
        pathlib.Path

        """
        out = Path(path)
        suffix = out.suffix.lower()
        if suffix == ".svg":
            return self._core.write_svg(out)
        if suffix == ".pdf":
            return self._core.write_pdf(out)
        msg = f"unsupported output extension {out.suffix!r}; expected '.svg' or '.pdf'"
        raise ValueError(msg)

    def _repr_svg_(self) -> str:
        """Render inline as scalable SVG in Jupyter notebooks and Sphinx."""
        return self.to_svg()


def render(
    dataset: pv.DataSet | pv.MultiBlock,
    *,
    scalars: str | NDArray[Any] | None = None,
    preference: str = "point",
    component: int | None = None,
    mask: str | NDArray[Any] | None = None,
    cmap: str | Sequence[Any] | NDArray[Any] = "viridis",
    n_bands: int = 12,
    clim: tuple[float, float] | None = None,
    camera_position: str | Sequence[Any] | pv.Camera | None = "iso",
    projection: str = "orthographic",
    fov_deg: float = 30.0,
    width_pt: float = 540.0,
    height_pt: float = 405.0,
    grid_size: tuple[int, int] = (640, 480),
    smooth_sigma: float = 0.65,
    simplify_tol_pt: float = 0.22,
    shade_bands: bool = False,
    draw_isolines: bool = True,
    draw_silhouette: bool = True,
    draw_creases: bool = True,
    crease_angle_deg: float = 32.0,
    draw_mesh_edges: bool = False,
    draw_scalar_bar: bool = True,
    scalar_bar_title: str | None = None,
    title: str | None = None,
    background: str | Sequence[float] | None = "white",
    n_threads: int = _capi.THREADS_AUTO,
    decimals: int = 2,
) -> VectorGraphic:
    """
    Render a 3D PyVista dataset into a pure-vector 2D contour scene.

    Parameters
    ----------
    dataset : pyvista.DataSet | pyvista.MultiBlock
        Input 3D surface, volumetric mesh, or composite dataset.
    scalars : str | numpy.ndarray, optional
        Point or cell array name or explicit NumPy array.
    preference : {"point", "cell"}, default: "point"
        Association preference when *scalars* exists on both points and cells.
    component : int, optional
        Component index for vector/tensor arrays (defaults to Euclidean norm).
    mask : str | numpy.ndarray, optional
        Optional boolean/uint8 mask separating active contoured regions from
        neutral mesh silhouette context.
    cmap : str | Sequence | numpy.ndarray, default: "viridis"
        Built-in colormap name, custom color sequence, or Matplotlib colormap.
    n_bands : int, default: 12
        Number of discrete iso-contour bands in ``[2, 256]``.
    clim : tuple[float, float], optional
        Explicit ``(min, max)`` scalar range.
    camera_position : str | Sequence | pyvista.Camera, default: "iso"
        Preset name, 3-vector direction, ``(eye, focal, up)``, or ``pyvista.Camera``.
    projection : {"orthographic", "perspective"}, default: "orthographic"
        Camera projection model.
    fov_deg : float, default: 30.0
        Vertical field-of-view angle in degrees when ``projection="perspective"``.
    width_pt, height_pt : float, default: (540.0, 405.0)
        Output canvas dimensions in PostScript points (``72 pt == 1 inch``).
    grid_size : tuple[int, int], default: (640, 480)
        Screen-space scalar Z-buffer resolution ``(width, height)``.
    smooth_sigma : float, default: 0.65
        Depth-jump-aware Gaussian smoothing radius in grid cells.
    simplify_tol_pt : float, default: 0.22
        Ramer-Douglas-Peucker simplification tolerance in canvas points.
    shade_bands : bool, default: False
        Modulate scalars subtly by Lambertian surface orientation.
    draw_isolines : bool, default: True
        Draw thin contour lines between adjacent iso-bands.
    draw_silhouette : bool, default: True
        Draw crisp outer and occlusion-horizon silhouette strokes.
    draw_creases : bool, default: True
        Draw sharp dihedral feature edges exceeding *crease_angle_deg*.
    crease_angle_deg : float, default: 32.0
        Dihedral angle threshold in degrees for feature creases.
    draw_mesh_edges : bool, default: False
        Overlay visible triangle wireframe edges.
    draw_scalar_bar : bool, default: True
        Include a vector scalar bar with formatted ticks.
    scalar_bar_title : str, optional
        Label above the scalar bar (defaults to the active array name).
    title : str, optional
        Centered figure title.
    background : str | Sequence[float], optional
        Canvas background color (``"transparent"`` or ``None`` for alpha=0).
    n_threads : int, default: THREADS_AUTO
        Worker thread count for C++ Z-buffer rasterization.
    decimals : int, default: 2
        Coordinate decimal precision in serialized SVG/PDF paths.

    Returns
    -------
    VectorGraphic

    """
    surf = prepare_surface(
        dataset,
        scalars=scalars,
        preference=preference,
        component=component,
        mask=mask,
    )

    opts = _capi.default_options()
    opts.width_pt = float(width_pt)
    opts.height_pt = float(height_pt)
    opts.grid_width = int(grid_size[0])
    opts.grid_height = int(grid_size[1])
    opts.n_threads = int(n_threads)
    opts.n_bands = int(n_bands)

    cmap_id, custom_rgba = resolve_cmap_spec(cmap, int(n_bands))
    opts.cmap = int(cmap_id)
    if custom_rgba is not None:
        opts.custom_rgba = custom_rgba.ctypes.data_as(POINTER(c_uint8))

    if clim is not None:
        opts.has_clim = 1
        opts.clim_min = float(clim[0])
        opts.clim_max = float(clim[1])

    _apply_camera(opts, camera_position)

    proj_key = projection.strip().lower()
    if proj_key in ("orthographic", "ortho", "parallel"):
        opts.projection = _capi.PROJ_ORTHOGRAPHIC
    elif proj_key in ("perspective", "persp"):
        opts.projection = _capi.PROJ_PERSPECTIVE
    else:
        msg = f"projection must be 'orthographic' or 'perspective', got {projection!r}"
        raise ValueError(msg)
    opts.fov_deg = float(fov_deg)

    opts.smooth_sigma = float(smooth_sigma)
    opts.simplify_tol_pt = float(simplify_tol_pt)
    opts.shade_bands = 1 if shade_bands else 0
    opts.draw_isolines = 1 if draw_isolines else 0
    opts.draw_silhouette = 1 if draw_silhouette else 0
    opts.draw_creases = 1 if draw_creases else 0
    opts.crease_angle_deg = float(crease_angle_deg)
    opts.draw_mesh_edges = 1 if draw_mesh_edges else 0
    opts.draw_scalar_bar = 1 if draw_scalar_bar else 0
    opts.decimals = int(decimals)

    bg_rgba = _parse_rgba(background, transparent_default=True)
    for i in range(4):
        opts.background_rgba[i] = bg_rgba[i]

    cbar_lbl = scalar_bar_title if scalar_bar_title is not None else surf.scalar_name
    cbar_bytes = cbar_lbl.encode("utf-8") if cbar_lbl else None
    title_bytes = title.encode("utf-8") if title else None
    opts.scalar_bar_title = cbar_bytes
    opts.title = title_bytes

    core = _capi.CoreResult(
        surf.points,
        surf.triangles,
        opts,
        point_scalars=surf.point_scalars,
        tri_scalars=surf.tri_scalars,
        tri_mask=surf.tri_mask,
    )
    return VectorGraphic(core)


def render_svg(dataset: pv.DataSet | pv.MultiBlock, **kwargs: Any) -> str:  # noqa: ANN401
    """Render *dataset* and return standalone UTF-8 SVG 1.1 text."""
    return render(dataset, **kwargs).to_svg()


def render_pdf(dataset: pv.DataSet | pv.MultiBlock, **kwargs: Any) -> bytes:  # noqa: ANN401
    """Render *dataset* and return standalone single-page PDF 1.4 vector bytes."""
    return render(dataset, **kwargs).to_pdf()


def save_svg(dataset: pv.DataSet | pv.MultiBlock, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* and write a pure-vector ``.svg`` file to *path*."""
    return render(dataset, **kwargs)._core.write_svg(path)  # noqa: SLF001


def save_pdf(dataset: pv.DataSet | pv.MultiBlock, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* and write a pure-vector ``.pdf`` file to *path*."""
    return render(dataset, **kwargs)._core.write_pdf(path)  # noqa: SLF001


def save_vector(dataset: pv.DataSet | pv.MultiBlock, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* and write ``.svg`` or ``.pdf`` based on *path* suffix."""
    return render(dataset, **kwargs).save(path)
