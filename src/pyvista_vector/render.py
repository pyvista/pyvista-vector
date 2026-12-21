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
from pyvista_vector.datasets import ActorLayer
from pyvista_vector.datasets import PreparedSurface
from pyvista_vector.datasets import extract_plotter_scene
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

_FONT_FAMILIES: dict[str, int] = {
    "sans": _capi.FONT_SANS,
    "sans-serif": _capi.FONT_SANS,
    "arial": _capi.FONT_SANS,
    "helvetica": _capi.FONT_SANS,
    "serif": _capi.FONT_SERIF,
    "times": _capi.FONT_SERIF,
    "paper": _capi.FONT_SERIF,
    "mono": _capi.FONT_MONO,
    "monospace": _capi.FONT_MONO,
    "courier": _capi.FONT_MONO,
}

_STYLE_PRESETS: dict[str, dict[str, Any]] = {
    "paper": {
        "font_family": "serif",
        "shade_bands": True,
        "shade_strength": 0.28,
        "draw_isolines": True,
        "draw_silhouette": True,
        "draw_creases": True,
        "background": "white",
    },
    "cad": {
        "font_family": "sans",
        "shade_bands": True,
        "shade_strength": 0.34,
        "draw_isolines": False,
        "draw_silhouette": True,
        "draw_creases": True,
        "crease_angle_deg": 26.0,
        "background": "white",
    },
    "flat": {
        "shade_bands": False,
        "draw_isolines": True,
        "draw_silhouette": True,
        "draw_creases": True,
    },
    "presentation": {
        "font_family": "sans",
        "shade_bands": True,
        "shade_strength": 0.32,
        "width_pt": 640.0,
        "height_pt": 420.0,
        "background": "white",
    },
}


def _parse_rgba(
    color: str | Sequence[float] | None,
    *,
    transparent_default: bool = False,
) -> tuple[int, int, int, int]:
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
) -> bool:
    """Apply camera specification; returns True when *camera_position* was a ``pv.Camera``."""
    if camera_position is None:
        return False
    if isinstance(camera_position, pv.Camera):
        _apply_pv_camera(opts, camera_position)
        return True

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
        return False

    seq = list(camera_position)
    if len(seq) == 3 and all(isinstance(x, (int, float, np.number)) for x in seq):  # noqa: PLR2004
        opts.auto_camera = 1
        for i in range(3):
            opts.view_dir[i] = float(seq[i])
        return False

    if len(seq) == 3 and all(len(tuple(item)) == 3 for item in seq):  # noqa: PLR2004
        eye, focal, vup = (tuple(seq[0]), tuple(seq[1]), tuple(seq[2]))
        opts.auto_camera = 0
        for i in range(3):
            opts.eye[i] = float(eye[i])
            opts.focal[i] = float(focal[i])
            opts.view_up[i] = float(vup[i])
        return False

    msg = "camera_position must be a preset ('iso', 'xy', ...), 3-vector, (eye, focal, up), or pyvista.Camera"
    raise ValueError(msg)


def _resolve_font_family(font_family: str) -> int:
    key = font_family.strip().lower()
    if key not in _FONT_FAMILIES:
        msg = f"unknown font_family {font_family!r}; choose from ('sans', 'serif', 'mono')"
        raise ValueError(msg)
    return _FONT_FAMILIES[key]


class VectorGraphic:
    """
    Rendered 2D pure-vector contour scene backed by the C++ ``pvvec`` core.

    Holds the extracted iso-band polygons, 3D studio-lighting glazes, silhouette
    clip rings, feature polylines, lazy SVG/PDF serializers, and a fast C++ RGBA
    preview rasterizer. Implements ``_repr_svg_`` so instances display inline as
    crisp scalable vector graphics in Jupyter and Sphinx-Gallery.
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

    @property
    def shade_bands(self) -> list[_capi.BandInfo]:
        """Translucent 3D studio-lighting glaze band metadata."""
        return self._core.shade_bands()

    def iso_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D iso-band polygon rings in canvas points (origin bottom-left)."""
        return self._core.iso_rings()

    def shade_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D polygon rings for 3D studio-lighting glazes."""
        return self._core.shade_rings()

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

    def to_rgba(
        self,
        width_px: int = 800,
        height_px: int = 600,
        *,
        flip_y: bool = False,
        n_threads: int = _capi.THREADS_AUTO,
    ) -> NDArray[np.uint8]:
        """Rasterize into an anti-aliased ``(height_px, width_px, 4)`` RGBA uint8 image."""
        return self._core.render_rgba(width_px, height_px, flip_y=flip_y, n_threads=n_threads)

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


def render_prepared_surface(
    surf: PreparedSurface,
    *,
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    n_bands: int = 12,
    clim: tuple[float, float] | None = None,
    camera_position: str | Sequence[Any] | pv.Camera | None = "iso",
    projection: str | None = None,
    fov_deg: float = 30.0,
    exact_frustum: bool = False,
    width_pt: float = 540.0,
    height_pt: float = 405.0,
    grid_size: tuple[int, int] = (640, 480),
    smooth_sigma: float = 0.65,
    simplify_tol_pt: float = 0.22,
    shade_bands: bool = True,
    shade_strength: float = 0.28,
    draw_isolines: bool = True,
    draw_silhouette: bool = True,
    draw_creases: bool = True,
    crease_angle_deg: float = 32.0,
    draw_mesh_edges: bool | None = None,
    draw_scalar_bar: bool = True,
    scalar_bar_title: str | None = None,
    title: str | None = None,
    font_family: str = "sans",
    background: str | Sequence[float] | None = "white",
    n_threads: int = _capi.THREADS_AUTO,
    decimals: int = 2,
) -> VectorGraphic:
    """Render an already-extracted :class:`PreparedSurface` through the C++ core."""
    opts = _capi.default_options()
    opts.width_pt = float(width_pt)
    opts.height_pt = float(height_pt)
    opts.grid_width = int(grid_size[0])
    opts.grid_height = int(grid_size[1])
    opts.n_threads = int(n_threads)
    opts.n_bands = int(n_bands)

    from_pv_cam = _apply_camera(opts, camera_position)

    if projection is not None:
        proj_key = projection.strip().lower()
        if proj_key in ("orthographic", "ortho", "parallel"):
            opts.projection = _capi.PROJ_ORTHOGRAPHIC
        elif proj_key in ("perspective", "persp"):
            opts.projection = _capi.PROJ_PERSPECTIVE
        else:
            msg = f"projection must be 'orthographic' or 'perspective', got {projection!r}"
            raise ValueError(msg)
    if not from_pv_cam:
        opts.fov_deg = float(fov_deg)
    if exact_frustum:
        opts.pad_fraction = -1.0

    opts.smooth_sigma = float(smooth_sigma)
    opts.simplify_tol_pt = float(simplify_tol_pt)
    opts.shade_bands = 1 if shade_bands else 0
    opts.shade_strength = float(shade_strength)
    opts.draw_isolines = 1 if draw_isolines else 0
    opts.draw_silhouette = 1 if draw_silhouette else 0
    opts.draw_creases = 1 if draw_creases else 0
    opts.crease_angle_deg = float(crease_angle_deg)
    opts.draw_scalar_bar = 1 if draw_scalar_bar else 0
    opts.font_family = _resolve_font_family(font_family)
    opts.decimals = int(decimals)

    bg_rgba = _parse_rgba(background, transparent_default=True)
    for i in range(4):
        opts.background_rgba[i] = bg_rgba[i]

    cbar_lbl = scalar_bar_title if scalar_bar_title is not None else surf.scalar_name
    cbar_bytes = cbar_lbl.encode("utf-8") if cbar_lbl else None
    title_bytes = title.encode("utf-8") if title else None
    opts.scalar_bar_title = cbar_bytes
    opts.title = title_bytes

    return _render_layers(surf, opts, cmap=cmap, clim=clim, draw_mesh_edges=draw_mesh_edges)


def _render_layers(
    surf: PreparedSurface,
    opts: _capi.Options,
    *,
    cmap: str | Sequence[Any] | NDArray[Any] | None,
    clim: tuple[float, float] | None,
    draw_mesh_edges: bool | None,
) -> VectorGraphic:
    """Keep the layer buffers and palettes alive until the native call returns."""
    layers = surf.layers or (ActorLayer(surf, None, None, 1.0, show_edges=False),)
    primary = next((i for i, layer in enumerate(layers) if not layer.solid), 0)
    views = []
    styles = []
    palettes = []
    for layer in layers:
        mesh = layer.surface
        style = _capi.Options.from_buffer_copy(opts)
        style.draw_mesh_edges = int(layer.show_edges if draw_mesh_edges is None else draw_mesh_edges)
        palette = layer.lut_rgba if cmap is None or (surf.layers and layer.solid) else cmap
        limits = clim if clim is not None else layer.clim
        if surf.layers and layer.solid:
            style.draw_isolines = 0
            style.shade_bands = 0
            limits = None
        if limits is not None:
            style.has_clim = 1
            style.clim_min, style.clim_max = limits
        style.cmap, rgba = resolve_cmap_spec("viridis" if palette is None else palette, opts.n_bands)
        if rgba is not None:
            palettes.append(rgba)
            style.custom_rgba = rgba.ctypes.data_as(POINTER(c_uint8))
        styles.append(style)
        views.append(
            _capi.mesh_view(
                mesh.points,
                mesh.triangles,
                point_scalars=mesh.point_scalars,
                tri_scalars=mesh.tri_scalars,
                tri_mask=mesh.tri_mask,
            )
        )
    core = _capi.CoreResult.from_layers(views, styles, [layer.opacity for layer in layers], primary)
    return VectorGraphic(core)


def render(  # noqa: C901
    dataset: Any,  # noqa: ANN401
    *,
    preset: str | None = None,
    scalars: str | NDArray[Any] | None = None,
    preference: str = "point",
    component: int | None = None,
    mask: str | NDArray[Any] | None = None,
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    n_bands: int = 12,
    clim: tuple[float, float] | None = None,
    camera_position: str | Sequence[Any] | pv.Camera | None = None,
    projection: str | None = None,
    fov_deg: float = 30.0,
    width_pt: float | None = None,
    height_pt: float | None = None,
    grid_size: tuple[int, int] = (640, 480),
    smooth_sigma: float = 0.65,
    simplify_tol_pt: float = 0.22,
    shade_bands: bool | None = None,
    shade_strength: float | None = None,
    draw_isolines: bool | None = None,
    draw_silhouette: bool | None = None,
    draw_creases: bool | None = None,
    crease_angle_deg: float | None = None,
    draw_mesh_edges: bool | None = None,
    draw_scalar_bar: bool | None = None,
    scalar_bar_title: str | None = None,
    title: str | None = None,
    font_family: str | None = None,
    background: str | Sequence[float] | None = "white",
    n_threads: int = _capi.THREADS_AUTO,
    decimals: int = 2,
) -> VectorGraphic:
    """
    Render a 3D PyVista dataset or live ``Plotter`` into a pure-vector 2D scene.

    Parameters
    ----------
    dataset : pyvista.DataSet | pyvista.MultiBlock | pyvista.BasePlotter
        Input 3D surface, volumetric mesh, composite dataset, or live ``Plotter``.
    preset : {"paper", "cad", "flat", "presentation"}, optional
        Named publication styling preset.
    scalars : str | numpy.ndarray, optional
        Point or cell array name or explicit NumPy array.
    preference : {"point", "cell"}, default: "point"
        Association preference when *scalars* exists on both points and cells.
    component : int, optional
        Component index for vector/tensor arrays (defaults to Euclidean norm).
    mask : str | numpy.ndarray, optional
        Optional boolean/uint8 mask separating active contoured regions from
        neutral mesh silhouette context.
    cmap : str | Sequence | numpy.ndarray, optional
        Built-in colormap name, custom color sequence, or Matplotlib colormap.
        Defaults to the plotter's lookup table (when *dataset* is a ``Plotter``)
        or ``"viridis"``.
    n_bands : int, default: 12
        Number of discrete iso-contour bands in ``[2, 256]``.
    clim : tuple[float, float], optional
        Explicit ``(min, max)`` scalar range.
    camera_position : str | Sequence | pyvista.Camera, optional
        Preset name, 3-vector direction, ``(eye, focal, up)``, or ``pyvista.Camera``.
    projection : {"orthographic", "perspective"}, optional
        Camera projection model.
    fov_deg : float, default: 30.0
        Vertical field-of-view angle in degrees when ``projection="perspective"``.
    width_pt, height_pt : float, optional
        Output canvas dimensions in PostScript points (``72 pt == 1 inch``).
    grid_size : tuple[int, int], default: (640, 480)
        Screen-space scalar Z-buffer resolution ``(width, height)``.
    smooth_sigma : float, default: 0.65
        Depth-jump-aware Gaussian smoothing radius in grid cells.
    simplify_tol_pt : float, default: 0.22
        Ramer-Douglas-Peucker simplification tolerance in canvas points.
    shade_bands : bool, optional
        Overlay pure-vector 3D studio-lighting glazes (default ``True``).
    shade_strength : float, optional
        Opacity strength of 3D studio-lighting glazes in ``[0, 1]`` (default ``0.28``).
    draw_isolines : bool, optional
        Draw thin contour lines between adjacent iso-bands (default ``True``).
    draw_silhouette : bool, optional
        Draw crisp outer and occlusion silhouette strokes (default ``True``).
    draw_creases : bool, optional
        Draw sharp dihedral feature edges exceeding *crease_angle_deg*.
    crease_angle_deg : float, optional
        Dihedral angle threshold in degrees for feature creases (default ``32.0``).
    draw_mesh_edges : bool, optional
        Overlay visible triangle wireframe edges.
    draw_scalar_bar : bool, optional
        Include a vector scalar bar with formatted ticks.
    scalar_bar_title : str, optional
        Label above the scalar bar (defaults to the active array name).
    title : str, optional
        Centered figure title.
    font_family : {"sans", "serif", "mono"}, optional
        Typography family for labels and titles.
    background : str | Sequence[float] | None, default: "white"
        Canvas background color (``"transparent"`` or ``None`` for alpha=0).
    n_threads : int, default: THREADS_AUTO
        Worker thread count for C++ Z-buffer rasterization.
    decimals : int, default: 2
        Coordinate decimal precision in serialized SVG/PDF paths.

    Returns
    -------
    VectorGraphic

    """
    p_cfg: dict[str, Any] = {}
    if preset is not None:
        pkey = preset.strip().lower()
        if pkey not in _STYLE_PRESETS:
            msg = f"unknown preset {preset!r}; choose from {sorted(_STYLE_PRESETS)}"
            raise ValueError(msg)
        p_cfg = dict(_STYLE_PRESETS[pkey])

    exact_frustum = False
    if hasattr(dataset, "renderer") and hasattr(dataset, "render_window"):
        if getattr(dataset, "_first_time", False) and hasattr(dataset, "reset_camera"):
            dataset.reset_camera()
        scene = extract_plotter_scene(dataset)
        if scene is None:
            msg = "Plotter contains no visible surface geometry to vectorize"
            raise ValueError(msg)
        surf = scene.surface
        if camera_position is None:
            camera_position = dataset.camera
            exact_frustum = bool(getattr(dataset, "camera_set", False) or getattr(dataset, "_rendered", False))
        if draw_scalar_bar is None:
            draw_scalar_bar = scene.has_scalar_bar
        if scalar_bar_title is None:
            scalar_bar_title = scene.scalar_bar_title
        if title is None:
            title = scene.title
        if background == "white" and "background" not in p_cfg:
            background = scene.background_rgba
        w_sz = getattr(dataset, "window_size", None)
        if width_pt is None and height_pt is None and w_sz is not None and w_sz[1] > 0:
            width_pt = 540.0
            height_pt = round(540.0 * float(w_sz[1]) / float(w_sz[0]), 2)
    else:
        surf = prepare_surface(
            dataset,
            scalars=scalars,
            preference=preference,
            component=component,
            mask=mask,
        )

    return render_prepared_surface(
        surf,
        cmap=cmap,
        n_bands=n_bands,
        clim=clim,
        camera_position=camera_position if camera_position is not None else "iso",
        projection=projection
        if projection is not None
        else ("orthographic" if not isinstance(camera_position, pv.Camera) else None),
        fov_deg=fov_deg,
        exact_frustum=exact_frustum,
        width_pt=width_pt if width_pt is not None else float(p_cfg.get("width_pt", 540.0)),
        height_pt=height_pt if height_pt is not None else float(p_cfg.get("height_pt", 405.0)),
        grid_size=grid_size,
        smooth_sigma=smooth_sigma,
        simplify_tol_pt=simplify_tol_pt,
        shade_bands=shade_bands if shade_bands is not None else bool(p_cfg.get("shade_bands", True)),
        shade_strength=shade_strength if shade_strength is not None else float(p_cfg.get("shade_strength", 0.28)),
        draw_isolines=draw_isolines if draw_isolines is not None else bool(p_cfg.get("draw_isolines", True)),
        draw_silhouette=draw_silhouette if draw_silhouette is not None else bool(p_cfg.get("draw_silhouette", True)),
        draw_creases=draw_creases if draw_creases is not None else bool(p_cfg.get("draw_creases", True)),
        crease_angle_deg=crease_angle_deg
        if crease_angle_deg is not None
        else float(p_cfg.get("crease_angle_deg", 32.0)),
        draw_mesh_edges=draw_mesh_edges,
        draw_scalar_bar=draw_scalar_bar if draw_scalar_bar is not None else True,
        scalar_bar_title=scalar_bar_title,
        title=title,
        font_family=font_family if font_family is not None else str(p_cfg.get("font_family", "sans")),
        background=p_cfg.get("background", background)
        if background == "white" and "background" in p_cfg
        else background,
        n_threads=n_threads,
        decimals=decimals,
    )


def render_svg(dataset: Any, **kwargs: Any) -> str:  # noqa: ANN401
    """Render *dataset* or ``Plotter`` and return standalone UTF-8 SVG 1.1 text."""
    return render(dataset, **kwargs).to_svg()


def render_pdf(dataset: Any, **kwargs: Any) -> bytes:  # noqa: ANN401
    """Render *dataset* or ``Plotter`` and return standalone PDF 1.4 vector bytes."""
    return render(dataset, **kwargs).to_pdf()


def save_svg(dataset: Any, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* or ``Plotter`` and write a pure-vector ``.svg`` file to *path*."""
    return render(dataset, **kwargs)._core.write_svg(path)  # noqa: SLF001


def save_pdf(dataset: Any, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* or ``Plotter`` and write a pure-vector ``.pdf`` file to *path*."""
    return render(dataset, **kwargs)._core.write_pdf(path)  # noqa: SLF001


def save_vector(dataset: Any, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *dataset* or ``Plotter`` and write ``.svg`` or ``.pdf`` based on *path* suffix."""
    return render(dataset, **kwargs).save(path)
