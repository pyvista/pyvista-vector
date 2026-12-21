"""
``ctypes`` binding to the ``pvvec`` C ABI.

The C++ core is a zero-dependency shared library exposing a C89 ABI, loaded here
with :mod:`ctypes` on demand. An install without a loadable library of the exact
ABI version fails with :class:`CoreUnavailableError` naming every candidate it
tried.
"""

from __future__ import annotations

import contextlib
import ctypes
from ctypes import POINTER
from ctypes import Structure
from ctypes import byref
from ctypes import c_char_p
from ctypes import c_double
from ctypes import c_int
from ctypes import c_int32
from ctypes import c_uint8
from ctypes import c_uint32
from ctypes import c_uint64
from ctypes import c_void_p
from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import Self

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterator

    from numpy.typing import NDArray

__all__ = [
    "ABI_VERSION",
    "CMAP_CIVIDIS",
    "CMAP_COOLWARM",
    "CMAP_CUSTOM",
    "CMAP_GREYS",
    "CMAP_INFERNO",
    "CMAP_JET",
    "CMAP_MAGMA",
    "CMAP_PLASMA",
    "CMAP_RDBU",
    "CMAP_TURBO",
    "CMAP_VIRIDIS",
    "FONT_MONO",
    "FONT_SANS",
    "FONT_SERIF",
    "LINE_CREASE",
    "LINE_ISOLINE",
    "LINE_MESH_EDGE",
    "LINE_PATCH_BORDER",
    "LINE_SILHOUETTE",
    "PROJ_ORTHOGRAPHIC",
    "PROJ_PERSPECTIVE",
    "THREADS_AUTO",
    "BandInfo",
    "CoreResult",
    "CoreSummary",
    "CoreUnavailableError",
    "EmptyViewportError",
    "Options",
    "PvvecError",
    "library_path",
]

ABI_VERSION = 3
"""ABI version spoken by this binding; compared for exact equality."""

THREADS_AUTO = -2

VECTORIZE_AUTO = 0
VECTORIZE_COLORMAP = 1
VECTORIZE_CAD = 2
CMAP_AUTO = -1
TRISTATE_AUTO = -1
UNMIX_SCALAR = 0
UNMIX_DIFFUSE = 1
UNMIX_SPECULAR = 2
UNMIX_ALPHA = 3

CMAP_VIRIDIS = 0
CMAP_PLASMA = 1
CMAP_INFERNO = 2
CMAP_MAGMA = 3
CMAP_CIVIDIS = 4
CMAP_COOLWARM = 5
CMAP_TURBO = 6
CMAP_JET = 7
CMAP_RDBU = 8
CMAP_GREYS = 9
CMAP_CUSTOM = 100

PROJ_ORTHOGRAPHIC = 0
PROJ_PERSPECTIVE = 1

FONT_SANS = 0
FONT_SERIF = 1
FONT_MONO = 2

LINE_ISOLINE = 0
LINE_SILHOUETTE = 1
LINE_CREASE = 2
LINE_PATCH_BORDER = 3
LINE_MESH_EDGE = 4

_LIBRARY_ENV_VAR = "PVVEC_LIBRARY"

_STATUS_OK = 0
_STATUS_IO = 1
_STATUS_RANGE = 2
_STATUS_NOMEM = 3
_STATUS_INVALID = 4
_STATUS_EMPTY = 5


class PvvecError(RuntimeError):
    """The C++ ``pvvec`` library reported an error."""

    def __init__(self, status: int, detail: str = "", message: str | None = None) -> None:
        if message is None:
            desc = _status_text(status)
            message = f"{desc} ({detail})" if detail else desc
        super().__init__(message)
        self.status = status


class EmptyViewportError(PvvecError, ValueError):
    """No visible triangles landed inside the configured camera viewport."""


class CoreUnavailableError(RuntimeError):
    """The C++ ``pvvec`` shared library could not be loaded."""


class MeshView(Structure):
    """Mirrors ``pvvec_mesh_view``."""

    _fields_ = (
        ("points", POINTER(c_double)),
        ("n_points", c_uint64),
        ("triangles", POINTER(c_int32)),
        ("n_triangles", c_uint64),
        ("point_scalars", POINTER(c_double)),
        ("tri_scalars", POINTER(c_double)),
        ("tri_mask", POINTER(c_uint8)),
    )


class Options(Structure):
    """Mirrors ``pvvec_options``."""

    _fields_ = (
        ("width_pt", c_double),
        ("height_pt", c_double),
        ("margin_pt", c_double),
        ("grid_width", c_int32),
        ("grid_height", c_int32),
        ("n_threads", c_int32),
        ("auto_camera", c_int32),
        ("view_dir", c_double * 3),
        ("eye", c_double * 3),
        ("focal", c_double * 3),
        ("view_up", c_double * 3),
        ("projection", c_int32),
        ("fov_deg", c_double),
        ("ortho_half_height", c_double),
        ("pad_fraction", c_double),
        ("cull_backfaces", c_int32),
        ("n_bands", c_int32),
        ("cmap", c_int32),
        ("custom_rgba", POINTER(c_uint8)),
        ("has_clim", c_int32),
        ("clim_min", c_double),
        ("clim_max", c_double),
        ("smooth_sigma", c_double),
        ("halo_cells", c_int32),
        ("simplify_tol_pt", c_double),
        ("shade_bands", c_int32),
        ("shade_strength", c_double),
        ("draw_isolines", c_int32),
        ("isoline_width_pt", c_double),
        ("isoline_opacity", c_double),
        ("draw_silhouette", c_int32),
        ("silhouette_width_pt", c_double),
        ("draw_creases", c_int32),
        ("crease_angle_deg", c_double),
        ("crease_width_pt", c_double),
        ("draw_patch_border", c_int32),
        ("patch_border_width_pt", c_double),
        ("draw_mesh_edges", c_int32),
        ("mesh_edge_width_pt", c_double),
        ("mesh_edge_opacity", c_double),
        ("inactive_fill_rgba", c_uint8 * 4),
        ("background_rgba", c_uint8 * 4),
        ("draw_scalar_bar", c_int32),
        ("scalar_bar_title", c_char_p),
        ("title", c_char_p),
        ("font_family", c_int32),
        ("decimals", c_int32),
    )


class _SummaryStruct(Structure):
    """Mirrors ``pvvec_summary``."""

    _fields_ = (
        ("clim_min", c_double),
        ("clim_max", c_double),
        ("plot_bounds", c_double * 4),
        ("n_bands", c_uint32),
        ("n_iso_rings", c_uint32),
        ("n_shade_bands", c_uint32),
        ("n_shade_rings", c_uint32),
        ("n_inactive_rings", c_uint32),
        ("n_silhouette_rings", c_uint32),
        ("n_polylines", c_uint32 * 5),
        ("n_visible_triangles", c_uint64),
        ("total_output_vertices", c_uint64),
    )


class _BandInfoStruct(Structure):
    """Mirrors ``pvvec_band_info``."""

    _fields_ = (
        ("level_lo", c_double),
        ("level_hi", c_double),
        ("rgba", c_uint8 * 4),
        ("first_ring", c_uint32),
        ("ring_count", c_uint32),
    )


@dataclass(frozen=True)
class CoreSummary:
    """Summary geometry and scalar statistics returned by the C++ core."""

    clim_min: float
    clim_max: float
    plot_bounds: tuple[float, float, float, float]
    n_bands: int
    n_iso_rings: int
    n_shade_bands: int
    n_shade_rings: int
    n_inactive_rings: int
    n_silhouette_rings: int
    n_polylines: tuple[int, int, int, int, int]
    n_visible_triangles: int
    total_output_vertices: int


@dataclass(frozen=True)
class BandInfo:
    """Metadata and ring span for one discrete scalar contour band."""

    level_lo: float
    level_hi: float
    rgba: tuple[int, int, int, int]
    first_ring: int
    ring_count: int


class VectorizeOptions(Structure):
    """Mirrors ``pvvec_vectorize_options``."""

    _fields_ = (
        ("mode", c_int32),
        ("cmap", c_int32),
        ("custom_lut_rgba", POINTER(c_uint8)),
        ("custom_lut_size", c_int32),
        ("n_bands", c_int32),
        ("shade_bands", c_int32),
        ("draw_isolines", c_int32),
        ("draw_creases", c_int32),
        ("draw_silhouette", c_int32),
        ("detect_background", c_int32),
        ("keep_background", c_int32),
        ("merge_tol", c_double),
        ("min_region_px", c_int32),
        ("simplify_tol_px", c_double),
    )


class _VectorizeSummaryStruct(Structure):
    """Mirrors ``pvvec_vectorize_summary``."""

    _fields_ = (
        ("width_px", c_int32),
        ("height_px", c_int32),
        ("mode_used", c_int32),
        ("cmap_used", c_int32),
        ("n_regions", c_uint32),
        ("residual_rmse", c_double),
    )


@dataclass(frozen=True)
class VectorizeOutput:
    """SVG text and summary returned by ``pvvec_vectorize_image``."""

    svg: str
    width_px: int
    height_px: int
    mode_used: int
    cmap_used: int
    n_regions: int
    residual_rmse: float


@dataclass(frozen=True)
class UnmixOutput:
    """Fields returned by ``pvvec_unmix_colormap`` (row-major ``(H, W)`` float32)."""

    scalar: NDArray[np.float32]
    diffuse: NDArray[np.float32]
    specular: NDArray[np.float32]
    alpha: NDArray[np.float32]
    cmap_used: int
    residual_rmse: float


def _rgba_u8(rgba: NDArray[np.uint8]) -> NDArray[np.uint8]:
    arr = np.ascontiguousarray(rgba, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[2] != 4:  # noqa: PLR2004
        msg = f"expected an (H, W, 4) uint8 RGBA image, got shape {arr.shape}"
        raise ValueError(msg)
    return arr


def _lut_u8(lut: NDArray[np.uint8] | None) -> tuple[NDArray[np.uint8] | None, int]:
    if lut is None:
        return None, 0
    arr = np.ascontiguousarray(lut, dtype=np.uint8)
    if arr.ndim != 2 or arr.shape[1] != 4 or arr.shape[0] < 2:  # noqa: PLR2004
        msg = f"custom colormap LUT must have shape (N >= 2, 4), got {arr.shape}"
        raise ValueError(msg)
    return arr, int(arr.shape[0])


def default_vectorize_options() -> VectorizeOptions:
    """Return a :class:`VectorizeOptions` populated by ``pvvec_vectorize_options_init``."""
    lib = _load()
    opts = VectorizeOptions()
    _check(lib.pvvec_vectorize_options_init(byref(opts)))
    return opts


def vectorize_rgba(
    rgba: NDArray[np.uint8],
    opts: VectorizeOptions,
    custom_lut: NDArray[np.uint8] | None = None,
) -> VectorizeOutput:
    """Run ``pvvec_vectorize_image`` on an ``(H, W, 4)`` uint8 image."""
    lib = _load()
    img = _rgba_u8(rgba)
    lut, n_lut = _lut_u8(custom_lut)
    if lut is not None:
        opts.custom_lut_rgba = lut.ctypes.data_as(POINTER(c_uint8))
        opts.custom_lut_size = n_lut
    handle = c_void_p()
    status = lib.pvvec_vectorize_image(
        img.ctypes.data_as(POINTER(c_uint8)), img.shape[1], img.shape[0], byref(opts), byref(handle)
    )
    _check(status, "pvvec_vectorize_image")
    try:
        summ = _VectorizeSummaryStruct()
        _check(lib.pvvec_vectorize_result_summary(handle, byref(summ)))
        data = c_void_p()
        size = c_uint64()
        _check(lib.pvvec_vectorize_result_svg_bytes(handle, byref(data), byref(size)))
        svg = ctypes.string_at(data, size.value).decode("utf-8")
    finally:
        lib.pvvec_vectorize_result_free(handle)
    return VectorizeOutput(
        svg=svg,
        width_px=int(summ.width_px),
        height_px=int(summ.height_px),
        mode_used=int(summ.mode_used),
        cmap_used=int(summ.cmap_used),
        n_regions=int(summ.n_regions),
        residual_rmse=float(summ.residual_rmse),
    )


def unmix_rgba(
    rgba: NDArray[np.uint8],
    cmap: int,
    custom_lut: NDArray[np.uint8] | None = None,
    *,
    detect_background: bool = True,
) -> UnmixOutput:
    """Run ``pvvec_unmix_colormap`` on an ``(H, W, 4)`` uint8 image."""
    lib = _load()
    img = _rgba_u8(rgba)
    lut, n_lut = _lut_u8(custom_lut)
    lut_ptr = lut.ctypes.data_as(POINTER(c_uint8)) if lut is not None else None
    handle = c_void_p()
    status = lib.pvvec_unmix_colormap(
        img.ctypes.data_as(POINTER(c_uint8)),
        img.shape[1],
        img.shape[0],
        cmap,
        lut_ptr,
        n_lut,
        1 if detect_background else 0,
        byref(handle),
    )
    _check(status, "pvvec_unmix_colormap")
    h, w = img.shape[0], img.shape[1]
    try:
        cmap_used = c_int32()
        rmse = c_double()
        _check(lib.pvvec_unmix_result_info(handle, byref(cmap_used), byref(rmse)))
        fields = []
        for field in (UNMIX_SCALAR, UNMIX_DIFFUSE, UNMIX_SPECULAR, UNMIX_ALPHA):
            ptr = POINTER(ctypes.c_float)()
            _check(lib.pvvec_unmix_result_field(handle, field, byref(ptr)))
            fields.append(np.ctypeslib.as_array(ptr, shape=(h * w,)).reshape(h, w).copy())
    finally:
        lib.pvvec_unmix_result_free(handle)
    return UnmixOutput(
        scalar=fields[0],
        diffuse=fields[1],
        specular=fields[2],
        alpha=fields[3],
        cmap_used=int(cmap_used.value),
        residual_rmse=float(rmse.value),
    )


def _candidate_names() -> list[str]:
    if sys.platform == "win32":
        return ["pvvec.dll", "libpvvec.dll"]
    if sys.platform == "darwin":
        return ["libpvvec.dylib"]
    return ["libpvvec.so"]


def _candidate_paths() -> Iterator[tuple[str, bool]]:
    override = os.environ.get(_LIBRARY_ENV_VAR)
    if override:
        yield override, True

    here = Path(__file__).parent
    for directory in (here / "lib", here):
        for name in _candidate_names():
            candidate = directory / name
            if candidate.exists():
                yield str(candidate), False

    for name in _candidate_names():
        yield name, False


_lib: ctypes.CDLL | None = None
_lib_path: str | None = None
_load_error: str | None = None


def _bind(lib: ctypes.CDLL) -> None:
    lib.pvvec_abi_version.restype = c_uint32
    lib.pvvec_abi_version.argtypes = []

    lib.pvvec_status_message.restype = c_char_p
    lib.pvvec_status_message.argtypes = [c_int]

    lib.pvvec_options_init.restype = c_int
    lib.pvvec_options_init.argtypes = [POINTER(Options)]

    lib.pvvec_render_layers.restype = c_int
    lib.pvvec_render_layers.argtypes = [
        POINTER(MeshView),
        POINTER(Options),
        POINTER(c_double),
        c_uint32,
        c_uint32,
        POINTER(c_void_p),
    ]
    lib.pvvec_render.restype = c_int
    lib.pvvec_render.argtypes = [POINTER(MeshView), POINTER(Options), POINTER(c_void_p)]

    lib.pvvec_result_free.restype = None
    lib.pvvec_result_free.argtypes = [c_void_p]

    lib.pvvec_result_summary.restype = c_int
    lib.pvvec_result_summary.argtypes = [c_void_p, POINTER(_SummaryStruct)]

    lib.pvvec_result_band_info.restype = c_int
    lib.pvvec_result_band_info.argtypes = [c_void_p, c_uint32, POINTER(_BandInfoStruct)]

    lib.pvvec_result_iso_ring.restype = c_int
    lib.pvvec_result_iso_ring.argtypes = [c_void_p, c_uint32, POINTER(POINTER(c_double)), POINTER(c_uint32)]

    lib.pvvec_result_shade_band_info.restype = c_int
    lib.pvvec_result_shade_band_info.argtypes = [c_void_p, c_uint32, POINTER(_BandInfoStruct)]

    lib.pvvec_result_shade_ring.restype = c_int
    lib.pvvec_result_shade_ring.argtypes = [c_void_p, c_uint32, POINTER(POINTER(c_double)), POINTER(c_uint32)]

    lib.pvvec_result_inactive_ring.restype = c_int
    lib.pvvec_result_inactive_ring.argtypes = [c_void_p, c_uint32, POINTER(POINTER(c_double)), POINTER(c_uint32)]

    lib.pvvec_result_silhouette_ring.restype = c_int
    lib.pvvec_result_silhouette_ring.argtypes = [c_void_p, c_uint32, POINTER(POINTER(c_double)), POINTER(c_uint32)]

    lib.pvvec_result_polyline.restype = c_int
    lib.pvvec_result_polyline.argtypes = [c_void_p, c_int32, c_uint32, POINTER(POINTER(c_double)), POINTER(c_uint32)]

    lib.pvvec_result_svg_bytes.restype = c_int
    lib.pvvec_result_svg_bytes.argtypes = [c_void_p, POINTER(c_void_p), POINTER(c_uint64)]

    lib.pvvec_result_pdf_bytes.restype = c_int
    lib.pvvec_result_pdf_bytes.argtypes = [c_void_p, POINTER(c_void_p), POINTER(c_uint64)]

    lib.pvvec_result_write_svg_file.restype = c_int
    lib.pvvec_result_write_svg_file.argtypes = [c_void_p, c_char_p]

    lib.pvvec_result_write_pdf_file.restype = c_int
    lib.pvvec_result_write_pdf_file.argtypes = [c_void_p, c_char_p]

    lib.pvvec_result_render_rgba.restype = c_int
    lib.pvvec_result_render_rgba.argtypes = [c_void_p, c_int32, c_int32, c_int32, c_int32, POINTER(c_uint8)]

    _bind_vectorize(lib)


def _bind_vectorize(lib: ctypes.CDLL) -> None:
    lib.pvvec_vectorize_options_init.restype = c_int
    lib.pvvec_vectorize_options_init.argtypes = [POINTER(VectorizeOptions)]

    lib.pvvec_vectorize_image.restype = c_int
    lib.pvvec_vectorize_image.argtypes = [
        POINTER(c_uint8),
        c_int32,
        c_int32,
        POINTER(VectorizeOptions),
        POINTER(c_void_p),
    ]

    lib.pvvec_vectorize_result_free.restype = None
    lib.pvvec_vectorize_result_free.argtypes = [c_void_p]

    lib.pvvec_vectorize_result_summary.restype = c_int
    lib.pvvec_vectorize_result_summary.argtypes = [c_void_p, POINTER(_VectorizeSummaryStruct)]

    lib.pvvec_vectorize_result_svg_bytes.restype = c_int
    lib.pvvec_vectorize_result_svg_bytes.argtypes = [c_void_p, POINTER(c_void_p), POINTER(c_uint64)]

    lib.pvvec_vectorize_result_write_svg_file.restype = c_int
    lib.pvvec_vectorize_result_write_svg_file.argtypes = [c_void_p, c_char_p]

    lib.pvvec_unmix_colormap.restype = c_int
    lib.pvvec_unmix_colormap.argtypes = [
        POINTER(c_uint8),
        c_int32,
        c_int32,
        c_int32,
        POINTER(c_uint8),
        c_int32,
        c_int32,
        POINTER(c_void_p),
    ]

    lib.pvvec_unmix_result_free.restype = None
    lib.pvvec_unmix_result_free.argtypes = [c_void_p]

    lib.pvvec_unmix_result_info.restype = c_int
    lib.pvvec_unmix_result_info.argtypes = [c_void_p, POINTER(c_int32), POINTER(c_double)]

    lib.pvvec_unmix_result_field.restype = c_int
    lib.pvvec_unmix_result_field.argtypes = [c_void_p, c_int32, POINTER(POINTER(ctypes.c_float))]


def _try_candidate(candidate: str) -> tuple[ctypes.CDLL | None, str]:
    try:
        lib = ctypes.CDLL(candidate)
        lib.pvvec_abi_version.restype = c_uint32
        lib.pvvec_abi_version.argtypes = []
        found = int(lib.pvvec_abi_version())
    except (OSError, AttributeError) as exc:
        return None, str(exc)

    if found != ABI_VERSION:
        return None, f"ABI version {found}, expected {ABI_VERSION}"

    try:
        _bind(lib)
    except AttributeError as exc:
        return None, f"reports ABI {found} but is missing a symbol: {exc}"

    return lib, ""


def _load() -> ctypes.CDLL:
    global _lib, _lib_path, _load_error  # noqa: PLW0603

    if _lib is not None:
        return _lib
    if _load_error is not None:
        raise CoreUnavailableError(_load_error)

    attempts: list[str] = []
    for candidate, chosen in _candidate_paths():
        lib, reason = _try_candidate(candidate)
        if lib is not None:
            _lib = lib
            _lib_path = candidate
            return lib
        if chosen:
            _load_error = (
                f"{_LIBRARY_ENV_VAR} names {candidate}, which cannot be used: {reason}. "
                f"Unset {_LIBRARY_ENV_VAR} to fall back to the bundled library."
            )
            raise CoreUnavailableError(_load_error)
        attempts.append(f"{candidate}: {reason}")

    _load_error = "could not load the pvvec shared library. Tried:\n  " + "\n  ".join(attempts)
    raise CoreUnavailableError(_load_error)


def _status_text(status: int) -> str:
    if _lib is not None:
        raw = _lib.pvvec_status_message(status)
        if raw is not None:
            return raw.decode("utf-8")
    fallback = {
        _STATUS_IO: "I/O error",
        _STATUS_RANGE: "range error",
        _STATUS_NOMEM: "out of memory",
        _STATUS_INVALID: "invalid argument",
        _STATUS_EMPTY: "empty viewport",
    }
    return fallback.get(status, f"unknown status {status}")


def _check(status: int, detail: str = "") -> None:
    if status == _STATUS_OK:
        return
    if status == _STATUS_EMPTY:
        raise EmptyViewportError(status, detail)
    if status == _STATUS_INVALID:
        raise ValueError(_status_text(status) + (f" ({detail})" if detail else ""))
    raise PvvecError(status, detail)


def library_path() -> str:
    """
    Return the filesystem path of the loaded ``pvvec`` shared library.

    Returns
    -------
    str

    """
    _load()
    if _lib_path is None:  # pragma: no cover
        msg = "pvvec library path was not recorded"
        raise CoreUnavailableError(msg)
    return _lib_path


def default_options() -> Options:
    """Return an :class:`Options` struct populated by ``pvvec_options_init``."""
    lib = _load()
    opts = Options()
    _check(lib.pvvec_options_init(byref(opts)))
    return opts


def mesh_view(
    points: NDArray[np.float64],
    triangles: NDArray[np.int32],
    *,
    point_scalars: NDArray[np.float64] | None = None,
    tri_scalars: NDArray[np.float64] | None = None,
    tri_mask: NDArray[np.uint8] | None = None,
) -> MeshView:
    """Validate array shapes and retain the buffers borrowed by the C view."""
    pts_c = np.ascontiguousarray(points, dtype=np.float64)
    tris_c = np.ascontiguousarray(triangles, dtype=np.int32)
    if pts_c.ndim != 2 or pts_c.shape[1] != 3:  # noqa: PLR2004
        msg = f"points must have shape (N, 3), got {pts_c.shape}"
        raise ValueError(msg)
    if tris_c.ndim != 2 or tris_c.shape[1] != 3:  # noqa: PLR2004
        msg = f"triangles must have shape (M, 3), got {tris_c.shape}"
        raise ValueError(msg)

    view = MeshView()
    view.points = pts_c.ctypes.data_as(POINTER(c_double))
    view.n_points = c_uint64(pts_c.shape[0])
    view.triangles = tris_c.ctypes.data_as(POINTER(c_int32))
    view.n_triangles = c_uint64(tris_c.shape[0])

    ps_c: NDArray[np.float64] | None = None
    ts_c: NDArray[np.float64] | None = None
    tm_c: NDArray[np.uint8] | None = None

    if point_scalars is not None:
        ps_c = np.ascontiguousarray(point_scalars, dtype=np.float64).ravel()
        if ps_c.shape[0] != pts_c.shape[0]:
            msg = f"point_scalars length {ps_c.shape[0]} != n_points {pts_c.shape[0]}"
            raise ValueError(msg)
        view.point_scalars = ps_c.ctypes.data_as(POINTER(c_double))

    if tri_scalars is not None:
        ts_c = np.ascontiguousarray(tri_scalars, dtype=np.float64).ravel()
        if ts_c.shape[0] != tris_c.shape[0]:
            msg = f"tri_scalars length {ts_c.shape[0]} != n_triangles {tris_c.shape[0]}"
            raise ValueError(msg)
        view.tri_scalars = ts_c.ctypes.data_as(POINTER(c_double))

    if tri_mask is not None:
        tm_c = np.ascontiguousarray(tri_mask, dtype=np.uint8).ravel()
        if tm_c.shape[0] != tris_c.shape[0]:
            msg = f"tri_mask length {tm_c.shape[0]} != n_triangles {tris_c.shape[0]}"
            raise ValueError(msg)
        view.tri_mask = tm_c.ctypes.data_as(POINTER(c_uint8))

    # ctypes arrays copy pointers. Retain the contiguous owners through the call.
    view.owners = (pts_c, tris_c, ps_c, ts_c, tm_c)
    return view


class CoreResult:
    """RAII wrapper around an owned ``pvvec_result *`` handle."""

    def __init__(
        self,
        points: NDArray[np.float64],
        triangles: NDArray[np.int32],
        opts: Options,
        *,
        point_scalars: NDArray[np.float64] | None = None,
        tri_scalars: NDArray[np.float64] | None = None,
        tri_mask: NDArray[np.uint8] | None = None,
    ) -> None:
        view = mesh_view(points, triangles, point_scalars=point_scalars, tri_scalars=tri_scalars, tri_mask=tri_mask)
        self._render([view], [opts], [1.0], 0)

    @classmethod
    def from_layers(cls, views: list[MeshView], options: list[Options], opacity: list[float], primary: int) -> Self:
        """Render actor-local buffers within a shared viewport."""
        result = cls.__new__(cls)
        result._render(views, options, opacity, primary)  # noqa: SLF001
        return result

    def _render(self, views: list[MeshView], options: list[Options], opacity: list[float], primary: int) -> None:
        lib = _load()
        self._lib = lib
        self._handle: c_void_p | None = None
        handle = c_void_p()
        count = len(views)
        if count != len(options) or count != len(opacity):
            msg = "Expected one style and opacity per mesh"
            raise ValueError(msg)
        if count == 1 and opacity[0] == 1.0:
            status = lib.pvvec_render(byref(views[0]), byref(options[0]), byref(handle))
        else:
            status = lib.pvvec_render_layers(
                (MeshView * count)(*views),
                (Options * count)(*options),
                (c_double * count)(*opacity),
                count,
                primary,
                byref(handle),
            )
        _check(status)
        self._handle = handle

    def __enter__(self) -> Self:
        """Return self."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Free the native handle."""
        self.close()

    def close(self) -> None:
        """Release the underlying ``pvvec_result`` handle. Idempotent."""
        if self._handle is not None:
            self._lib.pvvec_result_free(self._handle)
            self._handle = None

    def __del__(self) -> None:
        """Ensure native handle is freed on garbage collection."""
        with contextlib.suppress(Exception):
            self.close()

    @property
    def _live(self) -> c_void_p:
        if self._handle is None:
            msg = "operation on a closed CoreResult"
            raise ValueError(msg)
        return self._handle

    def summary(self) -> CoreSummary:
        """Return summary statistics and geometry counts."""
        raw = _SummaryStruct()
        _check(self._lib.pvvec_result_summary(self._live, byref(raw)))
        return CoreSummary(
            clim_min=float(raw.clim_min),
            clim_max=float(raw.clim_max),
            plot_bounds=(
                float(raw.plot_bounds[0]),
                float(raw.plot_bounds[1]),
                float(raw.plot_bounds[2]),
                float(raw.plot_bounds[3]),
            ),
            n_bands=int(raw.n_bands),
            n_iso_rings=int(raw.n_iso_rings),
            n_shade_bands=int(raw.n_shade_bands),
            n_shade_rings=int(raw.n_shade_rings),
            n_inactive_rings=int(raw.n_inactive_rings),
            n_silhouette_rings=int(raw.n_silhouette_rings),
            n_polylines=(
                int(raw.n_polylines[0]),
                int(raw.n_polylines[1]),
                int(raw.n_polylines[2]),
                int(raw.n_polylines[3]),
                int(raw.n_polylines[4]),
            ),
            n_visible_triangles=int(raw.n_visible_triangles),
            total_output_vertices=int(raw.total_output_vertices),
        )

    def bands(self) -> list[BandInfo]:
        """Return metadata for every discrete contour band."""
        n_bands = self.summary().n_bands
        out: list[BandInfo] = []
        for idx in range(n_bands):
            raw = _BandInfoStruct()
            _check(self._lib.pvvec_result_band_info(self._live, c_uint32(idx), byref(raw)))
            out.append(
                BandInfo(
                    level_lo=float(raw.level_lo),
                    level_hi=float(raw.level_hi),
                    rgba=(int(raw.rgba[0]), int(raw.rgba[1]), int(raw.rgba[2]), int(raw.rgba[3])),
                    first_ring=int(raw.first_ring),
                    ring_count=int(raw.ring_count),
                )
            )
        return out

    def _copy_xy(self, ptr: ctypes._Pointer[c_double], n_verts: int) -> NDArray[np.float64]:
        arr = np.ctypeslib.as_array(ptr, shape=(n_verts * 2,)).copy()
        return arr.reshape((n_verts, 2))

    def iso_rings(self) -> list[NDArray[np.float64]]:
        """Return all closed 2D iso-band rings as ``(K, 2)`` point arrays in canvas points."""
        count = self.summary().n_iso_rings
        rings: list[NDArray[np.float64]] = []
        for idx in range(count):
            ptr = POINTER(c_double)()
            n_verts = c_uint32(0)
            _check(self._lib.pvvec_result_iso_ring(self._live, c_uint32(idx), byref(ptr), byref(n_verts)))
            rings.append(self._copy_xy(ptr, int(n_verts.value)))
        return rings

    def shade_bands(self) -> list[BandInfo]:
        """Return metadata for every translucent 3D studio-lighting glaze band."""
        n_sb = self.summary().n_shade_bands
        out: list[BandInfo] = []
        for idx in range(n_sb):
            raw = _BandInfoStruct()
            _check(self._lib.pvvec_result_shade_band_info(self._live, c_uint32(idx), byref(raw)))
            out.append(
                BandInfo(
                    level_lo=float(raw.level_lo),
                    level_hi=float(raw.level_hi),
                    rgba=(int(raw.rgba[0]), int(raw.rgba[1]), int(raw.rgba[2]), int(raw.rgba[3])),
                    first_ring=int(raw.first_ring),
                    ring_count=int(raw.ring_count),
                )
            )
        return out

    def shade_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D polygon rings for 3D studio-lighting glazes."""
        count = self.summary().n_shade_rings
        rings: list[NDArray[np.float64]] = []
        for idx in range(count):
            ptr = POINTER(c_double)()
            n_verts = c_uint32(0)
            _check(self._lib.pvvec_result_shade_ring(self._live, c_uint32(idx), byref(ptr), byref(n_verts)))
            rings.append(self._copy_xy(ptr, int(n_verts.value)))
        return rings

    def inactive_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D rings for ``tri_mask == 0`` neutral mesh regions."""
        count = self.summary().n_inactive_rings
        rings: list[NDArray[np.float64]] = []
        for idx in range(count):
            ptr = POINTER(c_double)()
            n_verts = c_uint32(0)
            _check(self._lib.pvvec_result_inactive_ring(self._live, c_uint32(idx), byref(ptr), byref(n_verts)))
            rings.append(self._copy_xy(ptr, int(n_verts.value)))
        return rings

    def silhouette_rings(self) -> list[NDArray[np.float64]]:
        """Return closed 2D outer/hole silhouette clip rings in canvas points."""
        count = self.summary().n_silhouette_rings
        rings: list[NDArray[np.float64]] = []
        for idx in range(count):
            ptr = POINTER(c_double)()
            n_verts = c_uint32(0)
            _check(self._lib.pvvec_result_silhouette_ring(self._live, c_uint32(idx), byref(ptr), byref(n_verts)))
            rings.append(self._copy_xy(ptr, int(n_verts.value)))
        return rings

    def polylines(self, kind: int) -> list[NDArray[np.float64]]:
        """Return stroke polylines for *kind* (``LINE_*`` constant)."""
        counts = self.summary().n_polylines
        if kind < 0 or kind >= len(counts):
            msg = f"invalid polyline kind {kind}"
            raise ValueError(msg)
        lines: list[NDArray[np.float64]] = []
        for idx in range(counts[kind]):
            ptr = POINTER(c_double)()
            n_verts = c_uint32(0)
            _check(
                self._lib.pvvec_result_polyline(
                    self._live,
                    c_int32(kind),
                    c_uint32(idx),
                    byref(ptr),
                    byref(n_verts),
                )
            )
            lines.append(self._copy_xy(ptr, int(n_verts.value)))
        return lines

    def svg_text(self) -> str:
        """Serialize as standalone UTF-8 SVG 1.1 text."""
        ptr = c_void_p()
        size = c_uint64(0)
        _check(self._lib.pvvec_result_svg_bytes(self._live, byref(ptr), byref(size)))
        raw = ctypes.string_at(ptr, int(size.value))
        return raw.decode("utf-8")

    def pdf_bytes(self) -> bytes:
        """Serialize as standalone PDF 1.4 vector bytes."""
        ptr = c_void_p()
        size = c_uint64(0)
        _check(self._lib.pvvec_result_pdf_bytes(self._live, byref(ptr), byref(size)))
        return ctypes.string_at(ptr, int(size.value))

    def write_svg(self, path: Path | str) -> Path:
        """Write standalone SVG directly via the C++ file writer."""
        out = Path(path)
        _check(self._lib.pvvec_result_write_svg_file(self._live, str(out).encode("utf-8")), str(out))
        return out

    def write_pdf(self, path: Path | str) -> Path:
        """Write standalone PDF 1.4 directly via the C++ file writer."""
        out = Path(path)
        _check(self._lib.pvvec_result_write_pdf_file(self._live, str(out).encode("utf-8")), str(out))
        return out

    def render_rgba_into(
        self,
        out: NDArray[np.uint8],
        *,
        flip_y: bool = False,
        n_threads: int = THREADS_AUTO,
    ) -> NDArray[np.uint8]:
        """Rasterize into an existing C-contiguous ``(H, W, 4)`` uint8 array."""
        if out.dtype != np.uint8 or not out.flags.c_contiguous or out.ndim != 3 or out.shape[2] != 4:  # noqa: PLR2004
            msg = f"out must be a C-contiguous (H, W, 4) uint8 array, got shape={out.shape} dtype={out.dtype}"
            raise ValueError(msg)
        h_px, w_px, _ = out.shape
        _check(
            self._lib.pvvec_result_render_rgba(
                self._live,
                c_int32(w_px),
                c_int32(h_px),
                c_int32(1 if flip_y else 0),
                c_int32(n_threads),
                out.ctypes.data_as(POINTER(c_uint8)),
            )
        )
        return out

    def render_rgba(
        self,
        width_px: int,
        height_px: int,
        *,
        flip_y: bool = False,
        n_threads: int = THREADS_AUTO,
    ) -> NDArray[np.uint8]:
        """Rasterize this vector graphic into a ``(height_px, width_px, 4)`` RGBA uint8 image."""
        buf = np.empty((int(height_px), int(width_px), 4), dtype=np.uint8)
        return self.render_rgba_into(buf, flip_y=flip_y, n_threads=n_threads)
