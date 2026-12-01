"""
PyVista plugin registrations and real-time live vectorized plotter mode.

Integrates ``pyvista-vector`` with every PyVista 0.48+ plugin extension point:

- ``pyvista.plotter_components`` (``plotter.vector`` via :func:`pyvista.register_plotter_component`)
- ``pyvista.accessors`` (``dataset.vector`` via :func:`pyvista.register_dataset_accessor`)
- ``pyvista.interactor_styles`` (``"vector_style"`` via :func:`pyvista.register_interactor_style`)
- ``pyvista.themes`` (``"vector"`` and ``"vector_paper"`` :class:`~pyvista.plotting.themes.Theme` subclasses)
- ``pyvista.jupyter_backends`` (``"vector"`` via :func:`pyvista.register_jupyter_backend`)
- ``pyvista.writers`` (``".svg"`` and ``".pdf"`` via :func:`pyvista.register_writer`)
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar

import numpy as np
import pyvista as pv
from pyvista import _vtk
from pyvista.plotting.themes import Theme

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
    from collections.abc import Iterator
    from pathlib import Path

    from matplotlib.axes import Axes
    from matplotlib.cm import ScalarMappable

_GLOBAL_DEFAULTS: dict[str, Any] = {
    "preset": "paper",
    "n_bands": 12,
    "shade_bands": True,
    "shade_strength": 0.28,
    "draw_isolines": True,
    "draw_silhouette": True,
    "draw_creases": True,
}
_VECTOR_MODE_ACTIVE: bool = False
_SAVED_THEME_STATE: dict[str, Any] | None = None
_REGISTERED: bool = False


class VectorTheme(Theme):
    """
    Real-time pure-vector plotting theme (sans-serif typography).

    Activates ``"vector_style"`` so every new :class:`pyvista.Plotter` and
    :meth:`pyvista.DataSet.plot` session automatically renders live vector
    contour bands, silhouettes, studio lighting, and crisp creases.
    """

    _default_name: ClassVar[str] = "vector"

    def __init__(self) -> None:
        """Initialize vector theme defaults."""
        super().__init__()
        self.background = "white"
        self.cmap = "viridis"
        self.window_size = [880, 660]
        self.font.family = "arial"
        self.font.color = "black"
        if _REGISTERED and hasattr(self, "interactor_style"):
            self.interactor_style = "vector_style"


class VectorPaperTheme(VectorTheme):
    """
    Journal-publication pure-vector plotting theme (serif ``Times`` typography).

    Tailored for ASME, AIAA, IEEE, and LaTeX manuscripts with crisp discrete
    iso-bands, 3D studio-lighting glazes, and serif scalar-bar labels.
    """

    _default_name: ClassVar[str] = "vector_paper"

    def __init__(self) -> None:
        """Initialize publication serif vector theme defaults."""
        super().__init__()
        self.font.family = "times"


class VectorPlotterComponent:
    """
    Plotter component attached at ``plotter.vector``.

    Provides real-time WYSIWYG vector visualization directly inside a live
    :class:`pyvista.Plotter` window (updating interactively on mouse orbit, pan,
    zoom, and hotkeys) and one-call publication ``.pdf`` / ``.svg`` export.
    """

    def __init__(self, plotter: Any) -> None:  # noqa: ANN401
        """Attach component state to *plotter*."""
        self._plotter = plotter
        self._enabled: bool = False
        self._visible: bool = True
        self._interacting: bool = False
        self._in_sync: bool = False
        self._revision: int = 0

        self._options: dict[str, Any] = dict(_GLOBAL_DEFAULTS)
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
        """Whether real-time vectorized rendering is active on this plotter."""
        return self._enabled

    @property
    def visible(self) -> bool:
        """Whether the live vector layer is currently shown (toggled via ``'m'``)."""
        return self._visible

    @property
    def options(self) -> dict[str, Any]:
        """Copy of the active vector rendering options on this plotter."""
        return dict(self._options)

    @property
    def last_graphic(self) -> VectorGraphic | None:
        """Most recently computed :class:`VectorGraphic` frame, if any."""
        return self._last_graphic

    def configure(self, **options: Any) -> VectorPlotterComponent:  # noqa: ANN401
        """Update vector rendering parameters and trigger a live refresh if enabled."""
        self._options.update(options)
        self._revision += 1
        if self._enabled:
            self.refresh()
        return self

    def enable(self, **options: Any) -> VectorPlotterComponent:  # noqa: ANN401
        """
        Enable real-time WYSIWYG vectorized rendering inside this ``Plotter``.

        Parameters
        ----------
        **options
            Optional overrides such as ``preset="paper"``, ``n_bands=12``,
            ``shade_bands=True``, ``font_family="serif"``, ``cmap="turbo"``,
            ``draw_isolines=True``, or ``draw_creases=True``.

        Returns
        -------
        VectorPlotterComponent

        """
        if options:
            self._options.update(options)
        elif not self._enabled and _VECTOR_MODE_ACTIVE:
            self._options = dict(_GLOBAL_DEFAULTS)

        # Inherit serif font when plotter uses the paper theme unless explicitly set.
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
        return self

    def disable(self) -> VectorPlotterComponent:
        """Disable live vectorized rendering and restore the standard OpenGL view."""
        self._enabled = False
        self._last_state_key = None
        if self._overlay_ren is not None:
            self._overlay_ren.DrawOff()
        self._detach_observers()
        if getattr(self._plotter, "_rendered", False) and self._plotter.render_window is not None:
            self._plotter.render()
        return self

    def toggle(self) -> bool:
        """Toggle visibility of the live vector overlay (for instant A/B inspection)."""
        if not self._enabled:
            self.enable()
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
        """Force an immediate re-render of the live vector overlay."""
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

            # Progressive level-of-detail: fast grid while dragging, crisp grid at rest.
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


class VectorDataSetAccessor:
    """Dataset accessor attached at ``dataset.vector`` on every PyVista data object."""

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

    def plot(
        self,
        *,
        off_screen: bool | None = None,
        window_size: tuple[int, int] | None = None,
        vector_options: dict[str, Any] | None = None,
        show_kwargs: dict[str, Any] | None = None,
        **add_mesh_kwargs: Any,  # noqa: ANN401
    ) -> Any:  # noqa: ANN401
        """Open a live vectorized :class:`pyvista.Plotter` for this dataset and call ``show()``."""
        register()
        pl = pv.Plotter(off_screen=off_screen, window_size=list(window_size) if window_size else None)
        pl.add_mesh(self._dataset, **add_mesh_kwargs)
        v_opts = dict(_GLOBAL_DEFAULTS)
        if vector_options:
            v_opts.update(vector_options)
        pl.vector.enable(**v_opts)
        return pl.show(**(show_kwargs or {}))


def vector_interactor_style(interactor: Any) -> Any:  # noqa: ANN401
    """
    Build the ``"vector_style"`` interactor style and activate ``plotter.vector``.

    Installs standard trackball camera interaction while automatically enabling
    the live ``plotter.vector`` WYSIWYG overlay on the owning ``Plotter``.
    """
    from pyvista.plotting.interactor_style_registry import _BUILTIN_INTERACTOR_STYLE_METHODS  # noqa: PLC0415

    # Activate standard trackball camera style without recursing into enable_interactor_style.
    method_name = _BUILTIN_INTERACTOR_STYLE_METHODS["trackball_style"]
    getattr(interactor, method_name)()
    style = interactor.style

    plotter = getattr(interactor, "_plotter", None)
    if plotter is not None:
        register()
        plotter.vector.enable(**_GLOBAL_DEFAULTS)
    return style


def show_vector_jupyter(plotter: Any, **kwargs: Any) -> VectorGraphic:  # noqa: ANN401
    """Render *plotter* to an inline scalable SVG for the ``"vector"`` Jupyter backend."""
    merged = {**_GLOBAL_DEFAULTS, **kwargs}
    return render(plotter, **merged)


def write_dataset_vector(dataset: Any, path: str, /, **kwargs: Any) -> None:  # noqa: ANN401
    """Write *dataset* to ``.svg`` or ``.pdf`` via PyVista's writer registry."""
    save_vector(dataset, path, **kwargs)


def register(*, override: bool = True) -> None:
    """
    Register ``pyvista-vector`` with all PyVista plugin registries idempotently.

    Registers:

    - ``plotter.vector`` (:func:`pyvista.register_plotter_component`)
    - ``dataset.vector`` (:func:`pyvista.register_dataset_accessor`)
    - ``"vector_style"`` (:func:`pyvista.register_interactor_style`)
    - ``"vector"`` Jupyter backend (:func:`pyvista.register_jupyter_backend`)
    - ``".svg"`` and ``".pdf"`` dataset writers (:func:`pyvista.register_writer`)

    Parameters
    ----------
    override : bool, default: True
        Silence duplicate-registration warnings when re-registering.

    """
    global _REGISTERED  # noqa: PLW0603
    if _REGISTERED and not override:
        return

    if hasattr(pv, "register_plotter_component"):
        pv.register_plotter_component("vector", override=override)(VectorPlotterComponent)

    if hasattr(pv, "register_dataset_accessor"):
        pv.register_dataset_accessor("vector", pv.DataObject, override=override)(VectorDataSetAccessor)

    if hasattr(pv, "register_interactor_style"):
        pv.register_interactor_style("vector_style", vector_interactor_style, override=override)

    if hasattr(pv, "register_jupyter_backend"):
        pv.register_jupyter_backend("vector", show_vector_jupyter, override=override)

    if hasattr(pv, "register_writer"):
        pv.register_writer(".svg", write_dataset_vector, override=override)
        pv.register_writer(".pdf", write_dataset_vector, override=override)

    _REGISTERED = True


def unregister() -> None:
    """Remove ``plotter.vector`` and ``dataset.vector`` registrations for test isolation."""
    global _REGISTERED  # noqa: PLW0603
    if _VECTOR_MODE_ACTIVE:
        disable_vector_mode()
    if hasattr(pv, "unregister_plotter_component"):
        with contextlib.suppress(ValueError):
            pv.unregister_plotter_component("vector")
    if hasattr(pv, "unregister_dataset_accessor"):
        with contextlib.suppress(ValueError):
            pv.unregister_dataset_accessor("vector", pv.DataObject)
    _REGISTERED = False


def enable_vector_mode(*, theme: str = "vector_paper", **defaults: Any) -> None:  # noqa: ANN401
    """
    Enable global real-time vectorized plotting mode across PyVista.

    Registers all ``pyvista-vector`` plugins and activates the ``"vector_paper"``
    (or ``"vector"``) theme with ``interactor_style="vector_style"`` so every
    subsequent ``pv.Plotter()`` and ``mesh.plot()`` renders live WYSIWYG
    publication vector graphics in real time.

    Parameters
    ----------
    theme : {"vector_paper", "vector"}, default: "vector_paper"
        Registered vector theme to apply globally.
    **defaults
        Default vector rendering options (e.g., ``n_bands=12``, ``preset="paper"``,
        ``shade_bands=True``, ``draw_isolines=True``).

    """
    global _VECTOR_MODE_ACTIVE, _SAVED_THEME_STATE  # noqa: PLW0603
    register(override=True)

    if not _VECTOR_MODE_ACTIVE:
        _SAVED_THEME_STATE = {
            "theme_snapshot": Theme._from_theme(pv.global_theme),  # noqa: SLF001
        }

    if defaults:
        _GLOBAL_DEFAULTS.update(defaults)
    elif theme == "vector_paper":
        _GLOBAL_DEFAULTS["preset"] = "paper"
    else:
        _GLOBAL_DEFAULTS.pop("preset", None)

    pv.set_plot_theme(theme)
    pv.global_theme.interactor_style = "vector_style"
    with contextlib.suppress(ImportError, ValueError):
        pv.set_jupyter_backend("vector")
    _VECTOR_MODE_ACTIVE = True


def disable_vector_mode() -> None:
    """Disable global vectorized plotting mode and restore the prior ``pv.global_theme``."""
    global _VECTOR_MODE_ACTIVE, _SAVED_THEME_STATE  # noqa: PLW0603
    if _SAVED_THEME_STATE is not None and "theme_snapshot" in _SAVED_THEME_STATE:
        pv.global_theme.load_theme(_SAVED_THEME_STATE["theme_snapshot"])
    elif getattr(pv.global_theme, "interactor_style", None) == "vector_style":
        pv.global_theme.interactor_style = "trackball_style"
    _SAVED_THEME_STATE = None
    _VECTOR_MODE_ACTIVE = False


def is_vector_mode_enabled() -> bool:
    """Return ``True`` when global real-time vectorized plotting mode is active."""
    return _VECTOR_MODE_ACTIVE


@contextlib.contextmanager
def vector_mode(*, theme: str = "vector_paper", **defaults: Any) -> Iterator[None]:  # noqa: ANN401
    """Context manager temporarily enabling global real-time vectorized plotting mode."""
    was_active = _VECTOR_MODE_ACTIVE
    prior_defaults = dict(_GLOBAL_DEFAULTS)
    enable_vector_mode(theme=theme, **defaults)
    try:
        yield
    finally:
        _GLOBAL_DEFAULTS.clear()
        _GLOBAL_DEFAULTS.update(prior_defaults)
        if not was_active:
            disable_vector_mode()


# Importing this module (either directly or via PyVista's lazy entry-point loader)
# attaches the component, accessor, interactor style, jupyter backend, and writers.
register(override=True)
