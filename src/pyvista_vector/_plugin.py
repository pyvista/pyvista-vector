"""
PyVista plugin registrations and real-time vectorized ``Plotter`` rendering.

Integrates ``pyvista-vector`` with PyVista 0.48+ plugin extension points:

- ``pyvista.plotter_components`` (``plotter.enable_vector_graphics``,
  ``plotter.disable_vector_graphics``, and ``plotter.vector_graphics`` via
  :func:`pyvista.register_plotter_component`)
- ``pyvista.accessors`` (``dataset.vector_graphics`` via
  :func:`pyvista.register_dataset_accessor`)
- ``pyvista.interactor_styles`` (``"vector_graphics_style"`` via
  :func:`pyvista.register_interactor_style`)
- ``pyvista.themes`` (``"vector_graphics"`` and ``"vector_graphics_paper"``
  :class:`~pyvista.plotting.themes.Theme` subclasses)
- ``pyvista.jupyter_backends`` (``"vector_graphics"`` via
  :func:`pyvista.register_jupyter_backend`)
- ``pyvista.writers`` (``".svg"`` and ``".pdf"`` via :func:`pyvista.register_writer`)
- ``mesh.plot(enable_vector_graphics=True, vector_graphics_options={...})`` support
"""

from __future__ import annotations

from collections.abc import Mapping
import contextlib
from contextvars import ContextVar
import functools
import inspect
from types import MappingProxyType
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy as np
import pyvista as pv
from pyvista import _vtk
from pyvista.plotting.themes import Theme

from pyvista_vector.animation import AnimatedVectorGraphic
from pyvista_vector.animation import animate_mode_shape
from pyvista_vector.animation import save_mode_animation
from pyvista_vector.datasets import PreparedSurface
from pyvista_vector.datasets import extract_plotter_scene
from pyvista_vector.mpl import add_to_axes
from pyvista_vector.render import VectorGraphic
from pyvista_vector.render import render
from pyvista_vector.render import render_prepared_surface
from pyvista_vector.render import save_pdf
from pyvista_vector.render import save_svg
from pyvista_vector.render import save_vector

if TYPE_CHECKING:
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable

_DEFAULT_OPTIONS: Mapping[str, Any] = MappingProxyType(
    {
        "preset": "paper",
        "n_bands": 12,
        "shade_bands": True,
        "shade_strength": 0.28,
        "draw_isolines": True,
        "draw_silhouette": True,
        "draw_creases": True,
    }
)
_PENDING_PLOT_OPTIONS: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "_pvvec_pending_plot_options",
    default=None,
)
_REGISTERED: bool = False
_ORIG_PLOT: Any = None


class VectorGraphicsTheme(Theme):
    """
    Real-time pure-vector plotting theme (sans-serif typography).

    Pass ``theme="vector_graphics"`` to :class:`pyvista.Plotter` or
    :meth:`pyvista.DataSet.plot` to render live vector contour bands,
    silhouettes, studio lighting, and crisp creases on that plotter.
    """

    _default_name: ClassVar[str] = "vector_graphics"

    def __init__(self) -> None:
        """Initialize vector graphics theme defaults."""
        super().__init__()
        self.background = "white"
        self.cmap = "viridis"
        self.window_size = [880, 660]
        self.font.family = "arial"
        self.font.color = "black"
        if _REGISTERED and hasattr(self, "interactor_style"):
            self.interactor_style = "vector_graphics_style"


class VectorGraphicsPaperTheme(VectorGraphicsTheme):
    """
    Journal-publication pure-vector plotting theme (serif ``Times`` typography).

    Tailored for ASME, AIAA, IEEE, and LaTeX manuscripts with crisp discrete
    iso-bands, 3D studio-lighting glazes, and serif scalar-bar labels.
    """

    _default_name: ClassVar[str] = "vector_graphics_paper"

    def __init__(self) -> None:
        """Initialize publication serif vector graphics theme defaults."""
        super().__init__()
        self.font.family = "times"


class VectorGraphicsPlotterComponent:
    """
    Plotter component attached at ``plotter.vector_graphics``.

    Manages real-time WYSIWYG vector graphics inside a :class:`pyvista.Plotter`
    window (activated via ``plotter.enable_vector_graphics(...)`` and disabled
    via ``plotter.disable_vector_graphics()``) and provides one-call publication
    ``.pdf`` / ``.svg`` export of the active camera view.
    """

    def __init__(self, plotter: Any) -> None:  # noqa: ANN401
        """Attach component state to *plotter*."""
        self._plotter = plotter
        self._enabled: bool = False
        self._visible: bool = True
        self._interacting: bool = False
        self._in_sync: bool = False
        self._revision: int = 0

        self._options: dict[str, Any] = dict(_DEFAULT_OPTIONS)
        self._actor_cache: dict[int, tuple[tuple[int, int, str | None, str], PreparedSurface]] = {}
        self._last_state_key: tuple[Any, ...] | None = None
        self._last_graphic: VectorGraphic | None = None

        self._overlay_ren: Any = None
        self._image_actor: Any = None
        self._image_grid: pv.ImageData | None = None
        self._rgba_buf: np.ndarray | None = None

        self._ren_win_obs: int | None = None
        self._iren_obs: list[int] = []
        self._hotkeys_installed: bool = False

    @property
    def enabled(self) -> bool:
        """Whether real-time vector graphics rendering is active on this plotter."""
        return self._enabled

    @property
    def visible(self) -> bool:
        """Whether the live vector graphics layer is currently shown (toggled via ``'m'``)."""
        return self._visible

    @property
    def options(self) -> dict[str, Any]:
        """Copy of the active vector graphics options on this plotter."""
        return dict(self._options)

    @property
    def last_graphic(self) -> VectorGraphic | None:
        """Most recently computed :class:`VectorGraphic` frame, if any."""
        return self._last_graphic

    def configure(self, **options: Any) -> VectorGraphicsPlotterComponent:  # noqa: ANN401
        """Update vector graphics parameters and trigger a live refresh if enabled."""
        self._options.update(options)
        self._revision += 1
        if self._enabled:
            self.refresh()
        return self

    def _enable(self, **options: Any) -> None:  # noqa: ANN401
        """Activate real-time WYSIWYG vector graphics inside this ``Plotter``."""
        if options:
            self._options.update(options)

        # Inherit serif font when plotter uses a serif theme unless explicitly set.
        theme = getattr(self._plotter, "theme", None)
        if (
            "font_family" not in options
            and "preset" not in options
            and theme is not None
            and getattr(getattr(theme, "font", None), "family", "") == "times"
        ):
            self._options["font_family"] = "serif"

        self._enabled = True
        self._visible = True
        self._revision += 1
        self._attach_observers()
        self._install_hotkeys()

        if getattr(self._plotter, "_rendered", False):
            self.refresh()

    def _disable(self) -> None:
        """Disable live vector graphics rendering and restore the standard OpenGL view."""
        self._enabled = False
        self._last_state_key = None
        if self._overlay_ren is not None:
            self._overlay_ren.DrawOff()
        self._detach_observers()
        if getattr(self._plotter, "_rendered", False) and self._plotter.render_window is not None:
            self._plotter.render()

    def toggle(self) -> bool:
        """Toggle visibility of the live vector graphics overlay for instant A/B inspection."""
        if not self._enabled:
            self._enable()
            return True
        self._visible = not self._visible
        self._revision += 1
        if self._overlay_ren is not None:
            if self._visible:
                self._overlay_ren.DrawOn()
            else:
                self._overlay_ren.DrawOff()
        self.refresh()
        return self._visible

    def refresh(self) -> None:
        """Force an immediate re-render of the live vector graphics overlay."""
        self._last_state_key = None
        ren_win = getattr(self._plotter, "render_window", None)
        if ren_win is not None and not getattr(self._plotter, "_first_time", True):
            self._sync_frame()
            ren_win.Render()

    def render(self, **overrides: Any) -> VectorGraphic:  # noqa: ANN401
        """Render the plotter's current camera and scene to a publication :class:`VectorGraphic`."""
        merged = {**self._options, **overrides}
        return render(self._plotter, **merged)

    def save(self, path: Path | str, **overrides: Any) -> Path:  # noqa: ANN401
        """Save the exact current plotter view as pure-vector ``.pdf`` or ``.svg``."""
        merged = {**self._options, **overrides}
        return save_vector(self._plotter, path, **merged)

    def save_pdf(self, path: Path | str, **overrides: Any) -> Path:  # noqa: ANN401
        """Save the exact current plotter view as a standalone PDF 1.4 vector figure."""
        merged = {**self._options, **overrides}
        return save_pdf(self._plotter, path, **merged)

    def save_svg(self, path: Path | str, **overrides: Any) -> Path:  # noqa: ANN401
        """Save the exact current plotter view as a standalone SVG 1.1 vector figure."""
        merged = {**self._options, **overrides}
        return save_svg(self._plotter, path, **merged)

    def to_axes(self, ax: Axes, **overrides: Any) -> ScalarMappable:  # noqa: ANN401
        """Add the current plotter view as pure-vector contours onto a Matplotlib ``Axes``."""
        merged = {**self._options, **overrides}
        return add_to_axes(ax, self._plotter, **merged)

    def _attach_observers(self) -> None:
        ren_win = getattr(self._plotter, "render_window", None)
        if ren_win is not None and self._ren_win_obs is None:
            self._ren_win_obs = int(ren_win.AddObserver("StartEvent", self._on_render_start))

        iren = getattr(self._plotter, "iren", None)
        vtk_iren = getattr(iren, "interactor", None) if iren is not None else None
        if vtk_iren is not None and not self._iren_obs:
            self._iren_obs.append(int(vtk_iren.AddObserver("StartInteractionEvent", self._on_interaction_start)))
            self._iren_obs.append(int(vtk_iren.AddObserver("EndInteractionEvent", self._on_interaction_end)))

    def _detach_observers(self) -> None:
        ren_win = getattr(self._plotter, "render_window", None)
        if ren_win is not None and self._ren_win_obs is not None:
            with contextlib.suppress(Exception):
                ren_win.RemoveObserver(self._ren_win_obs)
        self._ren_win_obs = None

        iren = getattr(self._plotter, "iren", None)
        vtk_iren = getattr(iren, "interactor", None) if iren is not None else None
        if vtk_iren is not None:
            for obs in self._iren_obs:
                with contextlib.suppress(Exception):
                    vtk_iren.RemoveObserver(obs)
        self._iren_obs.clear()

    def _install_hotkeys(self) -> None:
        if self._hotkeys_installed or getattr(self._plotter, "iren", None) is None:
            return
        if not hasattr(self._plotter, "add_key_event"):
            return
        self._hotkeys_installed = True

        def _dec_bands() -> None:
            cur = int(self._options.get("n_bands", 12))
            self.configure(n_bands=max(2, cur - 2))

        def _inc_bands() -> None:
            cur = int(self._options.get("n_bands", 12))
            self.configure(n_bands=min(64, cur + 2))

        def _toggle_shade() -> None:
            self.configure(shade_bands=not bool(self._options.get("shade_bands", True)))

        def _toggle_iso() -> None:
            self.configure(draw_isolines=not bool(self._options.get("draw_isolines", True)))

        def _toggle_creases() -> None:
            self.configure(draw_creases=not bool(self._options.get("draw_creases", True)))

        def _quick_export() -> None:
            self.save_pdf("pyvista_vector_figure.pdf")
            self.save_svg("pyvista_vector_figure.svg")

        with contextlib.suppress(Exception):
            self._plotter.add_key_event("m", self.toggle)
            self._plotter.add_key_event("bracketleft", _dec_bands)
            self._plotter.add_key_event("bracketright", _inc_bands)
            self._plotter.add_key_event("l", _toggle_shade)
            self._plotter.add_key_event("i", _toggle_iso)
            self._plotter.add_key_event("k", _toggle_creases)
            self._plotter.add_key_event("E", _quick_export)

    def _ensure_overlay(self, w_px: int, h_px: int) -> None:
        ren_win = self._plotter.render_window
        if self._overlay_ren is None:
            self._image_grid = pv.ImageData(dimensions=(w_px, h_px, 1))
            self._rgba_buf = np.zeros((h_px, w_px, 4), dtype=np.uint8)
            self._image_grid.point_data["RGBA"] = self._rgba_buf.reshape(-1, 4)
            self._image_grid.point_data.active_scalars_name = "RGBA"

            self._image_actor = _vtk.vtkImageActor()
            self._image_actor.SetInputData(self._image_grid)
            self._image_actor.InterpolateOff()

            self._overlay_ren = _vtk.vtkRenderer()
            n_layers = int(ren_win.GetNumberOfLayers())
            ren_win.SetNumberOfLayers(n_layers + 1)
            self._overlay_ren.SetLayer(n_layers)
            self._overlay_ren.InteractiveOff()
            self._overlay_ren.AddActor(self._image_actor)
            ren_win.AddRenderer(self._overlay_ren)
        elif self._rgba_buf is None or self._rgba_buf.shape[:2] != (h_px, w_px):
            self._image_grid = pv.ImageData(dimensions=(w_px, h_px, 1))
            self._rgba_buf = np.zeros((h_px, w_px, 4), dtype=np.uint8)
            self._image_grid.point_data["RGBA"] = self._rgba_buf.reshape(-1, 4)
            self._image_grid.point_data.active_scalars_name = "RGBA"
            self._image_actor.SetInputData(self._image_grid)

        # Keep overlay pinned at the topmost layer in case background/border layers were added.
        top_layer = int(ren_win.GetNumberOfLayers()) - 1
        if int(self._overlay_ren.GetLayer()) != top_layer:
            self._overlay_ren.SetLayer(top_layer)

        cam = self._overlay_ren.GetActiveCamera()
        cam.ParallelProjectionOn()
        xc = 0.5 * float(w_px - 1)
        yc = 0.5 * float(h_px - 1)
        cam.SetFocalPoint(xc, yc, 0.0)
        cam.SetPosition(xc, yc, 100.0)
        cam.SetViewUp(0.0, 1.0, 0.0)
        cam.SetParallelScale(0.5 * float(max(1, h_px - 1)))

    def _on_interaction_start(self, *_args: object) -> None:
        self._interacting = True

    def _on_interaction_end(self, *_args: object) -> None:
        if self._interacting:
            self._interacting = False
            self.refresh()

    def _on_render_start(self, *_args: object) -> None:
        if self._enabled and not self._in_sync:
            self._sync_frame()

    def _sync_frame(self) -> None:  # noqa: C901, PLR0912, PLR0915
        if not self._enabled or self._in_sync:
            return
        ren_win = getattr(self._plotter, "render_window", None)
        if ren_win is None:
            return
        if not self._visible:
            if self._overlay_ren is not None:
                self._overlay_ren.DrawOff()
            return

        w_px, h_px = ren_win.GetSize()
        if w_px < 16 or h_px < 16:  # noqa: PLR2004
            w_px, h_px = self._plotter.window_size
        if w_px < 16 or h_px < 16:  # noqa: PLR2004
            return

        self._in_sync = True
        try:
            scene = extract_plotter_scene(self._plotter, actor_cache=self._actor_cache)
            if scene is None:
                if self._overlay_ren is not None:
                    self._overlay_ren.DrawOff()
                return

            cam = self._plotter.camera
            cam_key = (
                tuple(round(float(v), 7) for v in cam.position),
                tuple(round(float(v), 7) for v in cam.focal_point),
                tuple(round(float(v), 7) for v in cam.up),
                bool(cam.parallel_projection),
                round(float(cam.parallel_scale), 7),
                round(float(cam.view_angle), 5),
            )
            state_key = (w_px, h_px, self._interacting, self._revision, cam_key, scene.scene_token)
            if state_key == self._last_state_key and self._overlay_ren is not None:
                self._overlay_ren.DrawOn()
                return

            self._ensure_overlay(w_px, h_px)

            opts = dict(self._options)
            preset = opts.pop("preset", None)
            if preset == "paper":
                opts.setdefault("font_family", "serif")
                opts.setdefault("shade_bands", True)
                opts.setdefault("shade_strength", 0.28)
            elif preset == "cad":
                opts.setdefault("shade_bands", True)
                opts.setdefault("shade_strength", 0.34)
                opts.setdefault("draw_isolines", False)
                opts.setdefault("crease_angle_deg", 26.0)
            elif preset == "flat":
                opts.setdefault("shade_bands", False)

            aspect = float(w_px) / float(h_px)
            height_pt = float(opts.pop("height_pt", 405.0))
            width_pt = float(opts.pop("width_pt", round(height_pt * aspect, 2)))

            # Progressive grid resolution: responsive while dragging, full fidelity at rest.
            if "grid_size" in opts:
                grid_size = tuple(opts.pop("grid_size"))
            elif self._interacting:
                gh = min(280, max(160, h_px // 2))
                grid_size = (max(160, round(gh * aspect)), gh)
            else:
                gh = min(720, max(420, round(h_px * 0.85)))
                grid_size = (max(240, round(gh * aspect)), gh)

            cmap = opts.pop("cmap", scene.lut_rgba if scene.lut_rgba is not None else "viridis")
            clim = opts.pop("clim", scene.clim)
            draw_cbar = opts.pop("draw_scalar_bar", scene.has_scalar_bar)
            cbar_title = opts.pop("scalar_bar_title", scene.scalar_bar_title)
            draw_edges = opts.pop("draw_mesh_edges", scene.show_edges)
            title = opts.pop("title", scene.title)
            bg = opts.pop("background", scene.background_rgba)

            for unused in ("scalars", "preference", "component", "mask", "camera_position", "projection"):
                opts.pop(unused, None)

            graphic = render_prepared_surface(
                scene.surface,
                cmap=cmap,
                clim=clim,
                camera_position=cam,
                exact_frustum=True,
                width_pt=width_pt,
                height_pt=height_pt,
                grid_size=(int(grid_size[0]), int(grid_size[1])),
                draw_scalar_bar=bool(draw_cbar),
                scalar_bar_title=cbar_title,
                draw_mesh_edges=bool(draw_edges),
                title=title,
                background=bg,
                **opts,
            )

            assert self._image_grid is not None  # noqa: S101
            arr_2d = self._image_grid.point_data["RGBA"]
            arr_3d = arr_2d.reshape((h_px, w_px, 4))
            graphic._core.render_rgba_into(arr_3d, flip_y=True)  # noqa: SLF001
            self._image_grid.GetPointData().GetScalars().Modified()
            self._image_grid.Modified()

            self._overlay_ren.DrawOn()
            self._last_graphic = graphic
            self._last_state_key = state_key
        finally:
            self._in_sync = False

    def __plotter_deep_clean__(self) -> None:
        """Clear cached meshes when ``plotter.deep_clean()`` runs."""
        self._actor_cache.clear()
        self._last_state_key = None
        self._last_graphic = None

    def __plotter_close__(self) -> None:
        """Release VTK observers, overlay renderer, and cached arrays on close."""
        self._enabled = False
        self._detach_observers()
        ren_win = getattr(self._plotter, "render_window", None)
        if ren_win is not None and self._overlay_ren is not None:
            with contextlib.suppress(Exception):
                ren_win.RemoveRenderer(self._overlay_ren)
        self._overlay_ren = None
        self._image_actor = None
        self._image_grid = None
        self._rgba_buf = None
        self._actor_cache.clear()
        self._last_graphic = None
        self._last_state_key = None


class EnableVectorGraphicsMethod:
    """
    Callable plotter component attached at ``plotter.enable_vector_graphics``.

    Matches PyVista's ``plotter.enable_ssao()``, ``plotter.enable_anti_aliasing()``,
    and ``plotter.enable_eye_dome_lighting()`` conventions through
    :func:`pyvista.register_plotter_component`.
    """

    def __init__(self, plotter: Any) -> None:  # noqa: ANN401
        """Bind method wrapper to *plotter*."""
        self._plotter = plotter

    def __call__(self, **options: Any) -> None:  # noqa: ANN401
        """
        Enable real-time WYSIWYG vector graphics inside this ``Plotter``.

        Parameters
        ----------
        **options
            Optional overrides such as ``preset="paper"``, ``n_bands=12``,
            ``shade_bands=True``, ``font_family="serif"``, ``cmap="turbo"``,
            ``draw_isolines=True``, or ``draw_creases=True``.

        """
        self._plotter.vector_graphics._enable(**options)  # noqa: SLF001


class DisableVectorGraphicsMethod:
    """
    Callable plotter component attached at ``plotter.disable_vector_graphics``.

    Matches PyVista's ``plotter.disable_ssao()`` and ``plotter.disable_anti_aliasing()``
    conventions through :func:`pyvista.register_plotter_component`.
    """

    def __init__(self, plotter: Any) -> None:  # noqa: ANN401
        """Bind method wrapper to *plotter*."""
        self._plotter = plotter

    def __call__(self) -> None:
        """Disable live vector graphics rendering and restore the standard OpenGL view."""
        self._plotter.vector_graphics._disable()  # noqa: SLF001


class VectorGraphicsAccessor:
    """Dataset accessor attached at ``dataset.vector_graphics`` on every PyVista data object."""

    def __init__(self, dataset: Any) -> None:  # noqa: ANN401
        """Bind accessor to *dataset*."""
        self._dataset = dataset

    def render(self, **kwargs: Any) -> VectorGraphic:  # noqa: ANN401
        """Render this dataset into a pure-vector :class:`VectorGraphic`."""
        return render(self._dataset, **kwargs)

    def save(self, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
        """Export this dataset to ``.pdf`` or ``.svg`` based on *path* suffix."""
        return save_vector(self._dataset, path, **kwargs)

    def save_pdf(self, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
        """Export this dataset to a standalone PDF 1.4 vector file."""
        return save_pdf(self._dataset, path, **kwargs)

    def save_svg(self, path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
        """Export this dataset to a standalone SVG 1.1 vector file."""
        return save_svg(self._dataset, path, **kwargs)

    def to_axes(self, ax: Axes, **kwargs: Any) -> ScalarMappable:  # noqa: ANN401
        """Add pure-vector contours of this dataset onto a Matplotlib ``Axes``."""
        return add_to_axes(ax, self._dataset, **kwargs)

    def animate_mode(
        self,
        mode: str | Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> AnimatedVectorGraphic:
        """Render a 3D vibration mode shape into a compact pure-SMIL animated SVG."""
        return animate_mode_shape(self._dataset, mode, **kwargs)

    def save_mode_animation(
        self,
        path: Path | str,
        mode: str | Any,  # noqa: ANN401
        **kwargs: Any,  # noqa: ANN401
    ) -> Path:
        """Write a compact pure-SMIL animated SVG of *mode* to *path*."""
        return save_mode_animation(self._dataset, path, mode, **kwargs)

    def plot(
        self,
        *,
        vector_graphics_options: Mapping[str, Any] | None = None,
        **plot_kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Plot this dataset with ``enable_vector_graphics=True`` via :func:`pyvista.plot`."""
        register()
        return pv.plot(
            self._dataset,
            enable_vector_graphics=True,
            vector_graphics_options=vector_graphics_options,
            **plot_kwargs,
        )


def vector_graphics_interactor_style(interactor: Any) -> Any:  # noqa: ANN401
    """
    Build the ``"vector_graphics_style"`` interactor style and enable live vector graphics.

    Installs standard trackball camera interaction while automatically enabling
    the live ``plotter.vector_graphics`` WYSIWYG overlay on the owning ``Plotter``.
    """
    from pyvista.plotting.interactor_style_registry import _BUILTIN_INTERACTOR_STYLE_METHODS  # noqa: PLC0415

    method_name = _BUILTIN_INTERACTOR_STYLE_METHODS["trackball_style"]
    getattr(interactor, method_name)()
    style = interactor.style

    plotter = getattr(interactor, "_plotter", None)
    if plotter is not None:
        register()
        pending_box = _PENDING_PLOT_OPTIONS.get()
        opts = pending_box.pop(0) if pending_box else {}
        plotter.enable_vector_graphics(**opts)
    return style


def show_vector_graphics_jupyter(plotter: Any, **kwargs: Any) -> VectorGraphic:  # noqa: ANN401
    """Render *plotter* to an inline scalable SVG for the ``"vector_graphics"`` Jupyter backend."""
    merged = {**_DEFAULT_OPTIONS, **kwargs}
    return render(plotter, **merged)


def write_dataset_vector_graphics(dataset: Any, path: str, /, **kwargs: Any) -> None:  # noqa: ANN401
    """Write *dataset* to ``.svg`` or ``.pdf`` via PyVista's writer registry."""
    save_vector(dataset, path, **kwargs)


def _build_wrapped_plot(orig_plot: Any) -> Any:  # noqa: ANN401
    """Wrap :func:`pyvista.plot` with ``enable_vector_graphics`` and ``vector_graphics_options``."""

    @functools.wraps(orig_plot)
    def _plot_with_vector_graphics(
        var_item: Any,  # noqa: ANN401
        *args: Any,  # noqa: ANN401
        enable_vector_graphics: bool = False,
        vector_graphics_options: Mapping[str, Any] | None = None,
        **kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        if vector_graphics_options is not None and not isinstance(vector_graphics_options, Mapping):
            msg = f"vector_graphics_options must be a mapping, got {type(vector_graphics_options).__name__}"
            raise TypeError(msg)

        if not enable_vector_graphics:
            return orig_plot(var_item, *args, **kwargs)

        from pyvista.plotting.theme_registry import _resolve_theme  # noqa: PLC0415

        user_theme = kwargs.get("theme")
        local_theme = Theme()
        if user_theme is None:
            local_theme.load_theme(pv.global_theme)
        elif isinstance(user_theme, str):
            resolved = _resolve_theme(user_theme)
            if resolved is None:
                msg = f"Unknown PyVista theme {user_theme!r}"
                raise ValueError(msg)
            local_theme.load_theme(resolved)
        else:
            local_theme.load_theme(user_theme)
        local_theme.interactor_style = "vector_graphics_style"
        kwargs["theme"] = local_theme

        token = _PENDING_PLOT_OPTIONS.set([dict(vector_graphics_options or {})])
        try:
            return orig_plot(var_item, *args, **kwargs)
        finally:
            _PENDING_PLOT_OPTIONS.reset(token)

    with contextlib.suppress(ValueError, TypeError):
        sig = inspect.signature(orig_plot)
        params = list(sig.parameters.values())
        extra = [
            inspect.Parameter(
                "enable_vector_graphics",
                inspect.Parameter.KEYWORD_ONLY,
                default=False,
                annotation="bool",
            ),
            inspect.Parameter(
                "vector_graphics_options",
                inspect.Parameter.KEYWORD_ONLY,
                default=None,
                annotation="Mapping[str, Any] | None",
            ),
        ]
        if params and params[-1].kind is inspect.Parameter.VAR_KEYWORD:
            params = [*params[:-1], *extra, params[-1]]
        else:
            params.extend(extra)
        _plot_with_vector_graphics.__signature__ = sig.replace(parameters=params)  # type: ignore[attr-defined]

    return _plot_with_vector_graphics


def _install_plot_wrapper() -> None:
    """Attach ``enable_vector_graphics`` / ``vector_graphics_options`` to ``mesh.plot`` & ``pv.plot``."""
    global _ORIG_PLOT  # noqa: PLW0603
    if _ORIG_PLOT is None:
        _ORIG_PLOT = pv._plot.plot  # noqa: SLF001
    wrapped = _build_wrapped_plot(_ORIG_PLOT)
    pv._plot.plot = wrapped  # noqa: SLF001
    pv.plot = wrapped
    for cls_name in ("DataSet", "MultiBlock", "PartitionedDataSet"):
        cls = getattr(pv, cls_name, None)
        if cls is not None:
            cls.plot = wrapped


def _uninstall_plot_wrapper() -> None:
    """Restore original :func:`pyvista.plot` bindings."""
    if _ORIG_PLOT is None:
        return
    pv._plot.plot = _ORIG_PLOT  # noqa: SLF001
    pv.plot = _ORIG_PLOT
    for cls_name in ("DataSet", "MultiBlock", "PartitionedDataSet"):
        cls = getattr(pv, cls_name, None)
        if cls is not None:
            cls.plot = _ORIG_PLOT


def register(*, override: bool = True, force: bool = False) -> None:
    """
    Register ``pyvista-vector`` with all PyVista plugin registries idempotently.

    Registers:

    - ``plotter.enable_vector_graphics`` (:func:`pyvista.register_plotter_component`)
    - ``plotter.disable_vector_graphics`` (:func:`pyvista.register_plotter_component`)
    - ``plotter.vector_graphics`` (:func:`pyvista.register_plotter_component`)
    - ``dataset.vector_graphics`` (:func:`pyvista.register_dataset_accessor`)
    - ``"vector_graphics_style"`` (:func:`pyvista.register_interactor_style`)
    - ``"vector_graphics"`` Jupyter backend (:func:`pyvista.register_jupyter_backend`)
    - ``".svg"`` and ``".pdf"`` dataset writers (:func:`pyvista.register_writer`)
    - ``mesh.plot(enable_vector_graphics=True, vector_graphics_options={...})``

    Parameters
    ----------
    override : bool, default: True
        Silence duplicate-registration warnings when re-registering.
    force : bool, default: False
        Force re-registration even when already registered.

    """
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED and not force:
        return

    if hasattr(pv, "register_plotter_component"):
        pv.register_plotter_component("vector_graphics", override=override)(VectorGraphicsPlotterComponent)
        pv.register_plotter_component("enable_vector_graphics", override=override)(EnableVectorGraphicsMethod)
        pv.register_plotter_component("disable_vector_graphics", override=override)(DisableVectorGraphicsMethod)

    if hasattr(pv, "register_dataset_accessor"):
        pv.register_dataset_accessor("vector_graphics", pv.DataObject, override=override)(VectorGraphicsAccessor)

    if hasattr(pv, "register_interactor_style"):
        pv.register_interactor_style(
            "vector_graphics_style",
            vector_graphics_interactor_style,
            override=override,
        )

    if hasattr(pv, "register_jupyter_backend"):
        pv.register_jupyter_backend(
            "vector_graphics",
            show_vector_graphics_jupyter,
            override=override,
        )

    if hasattr(pv, "register_writer"):
        pv.register_writer(".svg", write_dataset_vector_graphics, override=override)
        pv.register_writer(".pdf", write_dataset_vector_graphics, override=override)

    _install_plot_wrapper()
    _REGISTERED = True


def unregister() -> None:
    """Remove ``pyvista-vector`` component, accessor, and ``plot`` bindings for test isolation."""
    global _REGISTERED  # noqa: PLW0603
    _uninstall_plot_wrapper()
    if hasattr(pv, "unregister_plotter_component"):
        for name in ("vector_graphics", "enable_vector_graphics", "disable_vector_graphics"):
            with contextlib.suppress(ValueError):
                pv.unregister_plotter_component(name)
    if hasattr(pv, "unregister_dataset_accessor"):
        with contextlib.suppress(ValueError):
            pv.unregister_dataset_accessor("vector_graphics", pv.DataObject)
    _REGISTERED = False


# Importing this module (either directly or via PyVista's lazy entry-point loader)
# attaches the components, accessor, interactor style, jupyter backend, writers, and plot kwargs.
register(override=True)
