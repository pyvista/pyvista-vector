"""Convert PyVista datasets and MultiBlocks into triangulated surface arrays."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import pyvista as pv

if TYPE_CHECKING:
    from numpy.typing import NDArray

_EXPLICIT_SCALARS = "__pvvec_explicit_scalars__"
_EXPLICIT_MASK = "__pvvec_explicit_mask__"


@dataclass(frozen=True)
class PreparedSurface:
    """Contiguous triangle surface extracted from a PyVista dataset."""

    points: NDArray[np.float64]
    triangles: NDArray[np.int32]
    point_scalars: NDArray[np.float64] | None
    tri_scalars: NDArray[np.float64] | None
    tri_mask: NDArray[np.uint8] | None
    scalar_name: str | None


@dataclass(frozen=True)
class PlotterScene:
    """Extracted surface, colormap, scalar range, and camera from a live ``Plotter``."""

    surface: PreparedSurface
    lut_rgba: NDArray[np.uint8] | None
    clim: tuple[float, float] | None
    scalar_bar_title: str | None
    has_scalar_bar: bool
    show_edges: bool
    title: str | None
    background_rgba: tuple[int, int, int, int]
    scene_token: tuple[int, ...]


def _reduce_components(arr: NDArray[Any], component: int | None) -> NDArray[np.float64]:
    data = np.asarray(arr, dtype=np.float64)
    if data.ndim == 1:
        return np.ascontiguousarray(data)
    if data.ndim == 2:  # noqa: PLR2004
        if data.shape[1] == 1:
            return np.ascontiguousarray(data[:, 0])
        if component is not None:
            if not (0 <= component < data.shape[1]):
                msg = f"component {component} out of bounds for {data.shape[1]}-component array"
                raise ValueError(msg)
            return np.ascontiguousarray(data[:, component])
        return np.ascontiguousarray(np.linalg.norm(data, axis=1))
    msg = f"scalars must be 1D or 2D, got shape {data.shape}"
    raise ValueError(msg)


def _to_triangulated_polydata(dataset: pv.DataSet | pv.MultiBlock) -> pv.PolyData:
    if isinstance(dataset, pv.MultiBlock):
        blocks = [_to_triangulated_polydata(blk) for i in range(len(dataset)) if (blk := dataset[i]) is not None]
        blocks = [b for b in blocks if b.n_cells > 0]
        if not blocks:
            msg = "MultiBlock contains no renderable surface geometry"
            raise ValueError(msg)
        return pv.merge(blocks, merge_points=False).triangulate()

    if isinstance(dataset, pv.PolyData):
        surf = dataset
    else:
        try:
            surf = dataset.extract_surface(algorithm="dataset_surface", nonlinear_subdivision=2)
        except TypeError:  # pragma: no cover
            surf = dataset.extract_surface(nonlinear_subdivision=2)

    if surf.n_points == 0 or surf.n_cells == 0:
        msg = "dataset has no surface cells to render"
        raise ValueError(msg)

    return surf if surf.is_all_triangles else surf.triangulate()


def _attach_explicit_arrays(
    dataset: pv.DataSet | pv.MultiBlock,
    scalars: str | NDArray[Any] | None,
    mask: str | NDArray[Any] | None,
    preference: str,
    component: int | None,
) -> tuple[pv.DataSet | pv.MultiBlock, str | None, str | None]:
    work = dataset.copy(deep=False) if isinstance(dataset, pv.DataSet) else dataset
    scal_key = scalars if isinstance(scalars, str) else None
    mask_key = mask if isinstance(mask, str) else None

    if scalars is not None and not isinstance(scalars, str):
        if not isinstance(work, pv.DataSet):
            msg = "explicit NumPy `scalars` requires a single DataSet, not MultiBlock"
            raise TypeError(msg)
        reduced = _reduce_components(np.asarray(scalars), component)
        if reduced.shape[0] == work.n_points and (preference == "point" or reduced.shape[0] != work.n_cells):
            work.point_data[_EXPLICIT_SCALARS] = reduced
        elif reduced.shape[0] == work.n_cells:
            work.cell_data[_EXPLICIT_SCALARS] = reduced
        else:
            msg = (
                f"scalars length {reduced.shape[0]} matches neither "
                f"n_points ({work.n_points}) nor n_cells ({work.n_cells})"
            )
            raise ValueError(msg)
        scal_key = _EXPLICIT_SCALARS

    if mask is not None and not isinstance(mask, str):
        if not isinstance(work, pv.DataSet):
            msg = "explicit NumPy `mask` requires a single DataSet, not MultiBlock"
            raise TypeError(msg)
        m_arr = (np.asarray(mask).ravel() != 0).astype(np.uint8)
        if m_arr.shape[0] == work.n_cells:
            work.cell_data[_EXPLICIT_MASK] = m_arr
        elif m_arr.shape[0] == work.n_points:
            work.point_data[_EXPLICIT_MASK] = m_arr
        else:
            msg = (
                f"mask length {m_arr.shape[0]} matches neither n_cells ({work.n_cells}) nor n_points ({work.n_points})"
            )
            raise ValueError(msg)
        mask_key = _EXPLICIT_MASK

    return work, scal_key, mask_key


def prepare_surface(
    dataset: pv.DataSet | pv.MultiBlock,
    scalars: str | NDArray[Any] | None = None,
    *,
    preference: str = "point",
    component: int | None = None,
    mask: str | NDArray[Any] | None = None,
) -> PreparedSurface:
    """
    Extract a contiguous triangulated surface and scalar/mask arrays from *dataset*.

    Parameters
    ----------
    dataset : pyvista.DataSet | pyvista.MultiBlock
        Input 3D mesh, volumetric grid, or composite dataset.
    scalars : str | numpy.ndarray, optional
        Point/cell scalar or vector array name, or explicit NumPy array.
    preference : {"point", "cell"}, default: "point"
        Association preference when *scalars* exists on both points and cells.
    component : int, optional
        Component index for multi-component arrays (defaults to Euclidean norm).
    mask : str | numpy.ndarray, optional
        Optional boolean/integer mask marking active contour regions.

    Returns
    -------
    PreparedSurface

    """
    work, scal_key, mask_key = _attach_explicit_arrays(dataset, scalars, mask, preference, component)
    surf = _to_triangulated_polydata(work)
    points = np.ascontiguousarray(surf.points, dtype=np.float64)

    faces_raw = np.asarray(surf.faces)
    if faces_raw.size == 0 or faces_raw.size % 4 != 0:
        msg = "triangulated PolyData contains non-triangle faces"
        raise ValueError(msg)
    triangles = np.ascontiguousarray(faces_raw.reshape(-1, 4)[:, 1:], dtype=np.int32)

    target_name = scal_key if scal_key is not None else surf.active_scalars_name
    point_scalars: NDArray[np.float64] | None = None
    tri_scalars: NDArray[np.float64] | None = None
    scalar_label: str | None = None

    if target_name is not None:
        in_pt = target_name in surf.point_data
        in_cell = target_name in surf.cell_data
        if not in_pt and not in_cell:
            msg = f"scalar array {target_name!r} not found on surface points or cells"
            raise KeyError(msg)
        if in_pt and (preference == "point" or not in_cell):
            point_scalars = _reduce_components(surf.point_data[target_name], component)
        else:
            tri_scalars = _reduce_components(surf.cell_data[target_name], component)
        if target_name != _EXPLICIT_SCALARS:
            scalar_label = target_name

    tri_mask: NDArray[np.uint8] | None = None
    if mask_key is not None:
        if mask_key in surf.cell_data:
            tri_mask = np.ascontiguousarray((np.asarray(surf.cell_data[mask_key]).ravel() != 0).astype(np.uint8))
        elif mask_key in surf.point_data:
            pt_m = np.asarray(surf.point_data[mask_key]).ravel() != 0
            tri_mask = np.ascontiguousarray(np.all(pt_m[triangles], axis=1).astype(np.uint8))
        else:
            msg = f"mask array {mask_key!r} not found on surface"
            raise KeyError(msg)

    return PreparedSurface(
        points=points,
        triangles=triangles,
        point_scalars=point_scalars,
        tri_scalars=tri_scalars,
        tri_mask=tri_mask,
        scalar_name=scalar_label,
    )


def _apply_matrix(points: NDArray[np.float64], matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    if np.allclose(matrix, np.eye(4)):
        return points
    rot = matrix[:3, :3]
    trans = matrix[:3, 3]
    return np.ascontiguousarray(points @ rot.T + trans, dtype=np.float64)


def extract_plotter_scene(  # noqa: C901, PLR0912, PLR0915
    plotter: Any,  # noqa: ANN401
    *,
    actor_cache: dict[int, tuple[tuple[int, int, str | None, str], PreparedSurface]] | None = None,
) -> PlotterScene | None:
    """
    Extract visible surface actors and styling from a live :class:`pyvista.BasePlotter`.

    Parameters
    ----------
    plotter : pyvista.BasePlotter
        Active PyVista plotter instance.
    actor_cache : dict, optional
        Optional per-actor ``MTime`` cache avoiding repeated VTK surface extraction
        during real-time interactive camera orbiting.

    Returns
    -------
    PlotterScene | None
        Extracted scene, or ``None`` when the plotter holds no visible surface meshes.

    """
    renderer = getattr(plotter, "renderer", None)
    if renderer is None:
        return None

    surfaces: list[PreparedSurface] = []
    lut_rgba: NDArray[np.uint8] | None = None
    clim: tuple[float, float] | None = None
    show_edges = False
    tokens: list[int] = []

    for actor in renderer.actors.values():
        if not getattr(actor, "GetVisibility", lambda: 0)():
            continue
        mapper = getattr(actor, "mapper", None)
        dataset = getattr(mapper, "dataset", None) if mapper is not None else None
        if not isinstance(dataset, (pv.DataSet, pv.MultiBlock)):
            continue
        if isinstance(dataset, pv.DataSet) and (dataset.n_points == 0 or dataset.n_cells == 0):
            continue

        ds_mtime = int(getattr(dataset, "GetMTime", lambda: 0)())
        mp_mtime = int(getattr(mapper, "GetMTime", lambda: 0)())
        scalar_vis = bool(getattr(mapper, "scalar_visibility", True))
        arr_name: str | None = getattr(mapper, "array_name", None) if scalar_vis else None
        mode_str = str(getattr(mapper, "GetScalarModeAsString", lambda: "UsePointData")())
        pref = "cell" if "Cell" in mode_str else "point"
        cache_key = (ds_mtime, mp_mtime, arr_name, pref)

        actor_id = id(actor)
        cached = actor_cache.get(actor_id) if actor_cache is not None else None
        if cached is not None and cached[0] == cache_key:
            surf = cached[1]
        else:
            try:
                surf = prepare_surface(dataset, scalars=arr_name, preference=pref)
            except (ValueError, KeyError, TypeError):
                continue
            if not scalar_vis:
                surf = PreparedSurface(
                    points=surf.points,
                    triangles=surf.triangles,
                    point_scalars=None,
                    tri_scalars=None,
                    tri_mask=surf.tri_mask,
                    scalar_name=None,
                )
            if actor_cache is not None:
                actor_cache[actor_id] = (cache_key, surf)

        user_mat = getattr(actor, "user_matrix", None)
        if user_mat is not None:
            pts_xform = _apply_matrix(surf.points, np.asarray(user_mat, dtype=np.float64))
            if pts_xform is not surf.points:
                surf = PreparedSurface(
                    points=pts_xform,
                    triangles=surf.triangles,
                    point_scalars=surf.point_scalars,
                    tri_scalars=surf.tri_scalars,
                    tri_mask=surf.tri_mask,
                    scalar_name=surf.scalar_name,
                )

        surfaces.append(surf)
        tokens.extend((actor_id, ds_mtime, mp_mtime, int(getattr(actor, "GetMTime", lambda: 0)())))

        prop = getattr(actor, "prop", None)
        if prop is not None and bool(getattr(prop, "show_edges", False)):
            show_edges = True

        if lut_rgba is None:
            if scalar_vis:
                lut = getattr(mapper, "lookup_table", None)
                vals = getattr(lut, "values", None) if lut is not None else None
                if vals is not None and len(vals) >= 2:  # noqa: PLR2004
                    lut_rgba = np.ascontiguousarray(vals, dtype=np.uint8)
                srange = getattr(mapper, "scalar_range", None)
                if srange is not None and len(srange) == 2 and srange[1] > srange[0]:  # noqa: PLR2004
                    clim = (float(srange[0]), float(srange[1]))
            elif prop is not None and hasattr(prop, "color"):
                r, g, b, a = prop.color.int_rgba
                lut_rgba = np.tile(np.array([[r, g, b, a]], dtype=np.uint8), (8, 1))

    if not surfaces:
        return None

    if len(surfaces) == 1:
        merged = surfaces[0]
    else:
        pts_list: list[NDArray[np.float64]] = []
        tri_list: list[NDArray[np.int32]] = []
        ps_list: list[NDArray[np.float64]] = []
        has_all_ps = all(s.point_scalars is not None for s in surfaces)
        pt_offset = 0
        for s in surfaces:
            pts_list.append(s.points)
            tri_list.append(s.triangles + pt_offset)
            pt_offset += s.points.shape[0]
            if has_all_ps and s.point_scalars is not None:
                ps_list.append(s.point_scalars)
        merged = PreparedSurface(
            points=np.ascontiguousarray(np.vstack(pts_list), dtype=np.float64),
            triangles=np.ascontiguousarray(np.vstack(tri_list), dtype=np.int32),
            point_scalars=np.ascontiguousarray(np.concatenate(ps_list), dtype=np.float64) if has_all_ps else None,
            tri_scalars=None,
            tri_mask=None,
            scalar_name=surfaces[0].scalar_name,
        )

    sbars = getattr(plotter, "scalar_bars", None)
    sbar_keys = list(sbars.keys()) if sbars is not None else []
    has_sbar = bool(sbar_keys) or (merged.point_scalars is not None or merged.tri_scalars is not None)
    cbar_title = sbar_keys[0] if sbar_keys else merged.scalar_name

    bg_rgba = (255, 255, 255, 255)
    if getattr(plotter, "image_transparent_background", False):
        bg_rgba = (255, 255, 255, 0)
    elif hasattr(plotter, "background_color"):
        br, bg_c, bb, ba = plotter.background_color.int_rgba
        bg_rgba = (int(br), int(bg_c), int(bb), int(ba))

    raw_title = getattr(plotter, "title", None)
    clean_title = raw_title if raw_title and raw_title != "PyVista" else None

    return PlotterScene(
        surface=merged,
        lut_rgba=lut_rgba,
        clim=clim,
        scalar_bar_title=cbar_title,
        has_scalar_bar=has_sbar,
        show_edges=show_edges,
        title=clean_title,
        background_rgba=bg_rgba,
        scene_token=tuple(tokens),
    )
