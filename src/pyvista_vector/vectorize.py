"""
Raster-to-SVG vectorization for engineering, CAD, and simulation imagery.

All image analysis runs in the C++ core behind the C ABI
(``pvvec_vectorize_image`` and ``pvvec_unmix_colormap`` in ``pvvec.h``). This
module decodes image files, resolves colormap names, and wraps the results.

Two pipelines sit behind :func:`vectorize_image`:

1. **Colormap + shading unmixing** (``mode="colormap"``) inverts the
   display-space shading model ``c(x, y) ~= k_d(x, y) * cmap(s(x, y)) + k_s(x, y)``
   by closed-form regularized 2x2 least squares against each colormap sample,
   separating the scalar field ``s`` from diffuse shading ``k_d`` and white
   specular highlights ``k_s``. The fields are contoured by the same C++
   marching-triangles engine used for 3D meshes.
2. **Piecewise-affine OKLab segmentation** (``mode="cad"``) merges OKLab
   regions on a region adjacency graph whenever their union fits an affine
   colour ramp, fits each shared crack-edge boundary once with Taubin fairing
   and cubic Beziers (so neighbouring regions stay watertight), and fills the
   regions with SVG 1.1 ``<linearGradient>`` ramps.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyvista_vector import _capi
from pyvista_vector.colormaps import BUILTIN_CMAPS
from pyvista_vector.colormaps import resolve_cmap_spec

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_CMAP_NAMES: dict[int, str] = {
    _capi.CMAP_VIRIDIS: "viridis",
    _capi.CMAP_PLASMA: "plasma",
    _capi.CMAP_INFERNO: "inferno",
    _capi.CMAP_MAGMA: "magma",
    _capi.CMAP_CIVIDIS: "cividis",
    _capi.CMAP_COOLWARM: "coolwarm",
    _capi.CMAP_TURBO: "turbo",
    _capi.CMAP_JET: "jet",
    _capi.CMAP_RDBU: "RdBu",
    _capi.CMAP_GREYS: "greys",
    _capi.CMAP_CUSTOM: "custom",
}

_MODES = {"auto": _capi.VECTORIZE_AUTO, "colormap": _capi.VECTORIZE_COLORMAP, "cad": _capi.VECTORIZE_CAD}
_MODE_NAMES = {v: k for k, v in _MODES.items()}


def _load_rgba_u8(image: Path | str | NDArray[Any] | Any) -> NDArray[np.uint8]:  # noqa: ANN401
    """Load an image path, PIL image, or array into a contiguous ``(H, W, 4)`` uint8 array."""
    if isinstance(image, (str, Path)):
        p = Path(image)
        if not p.is_file():
            msg = f"image file not found: {p}"
            raise FileNotFoundError(msg)
        import matplotlib.image as mpimg  # noqa: PLC0415

        arr = np.asarray(mpimg.imread(p))
    elif hasattr(image, "__array_interface__") or isinstance(image, np.ndarray):
        arr = np.asarray(image)
    else:
        msg = f"unsupported image input type {type(image).__name__}"
        raise TypeError(msg)

    if arr.ndim == 2:  # noqa: PLR2004
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):  # noqa: PLR2004
        msg = f"expected (H, W, 3) or (H, W, 4) image array, got shape {arr.shape}"
        raise ValueError(msg)

    if arr.dtype == np.uint8:
        u8 = arr
    else:
        f = np.nan_to_num(arr.astype(np.float64), nan=1.0)
        if np.issubdtype(arr.dtype, np.integer) or float(f.max(initial=0.0)) > 1.5:  # noqa: PLR2004
            f = f / 255.0
        u8 = np.clip(np.rint(f * 255.0), 0, 255).astype(np.uint8)
    if u8.shape[2] == 3:  # noqa: PLR2004
        u8 = np.concatenate([u8, np.full((*u8.shape[:2], 1), 255, dtype=np.uint8)], axis=-1)
    return np.ascontiguousarray(u8)


def _resolve_cmap(
    cmap: str | Sequence[Any] | NDArray[Any] | None,
) -> tuple[int, NDArray[np.uint8] | None, str | None]:
    """Map a user colormap spec to ``(cmap_id, custom_lut, display_name)``."""
    if cmap is None or (isinstance(cmap, str) and cmap.strip().lower() == "auto"):
        return _capi.CMAP_AUTO, None, None
    if isinstance(cmap, str):
        key = cmap.strip().lower()
        if key in BUILTIN_CMAPS and BUILTIN_CMAPS[key] >= 0:
            return BUILTIN_CMAPS[key], None, cmap.strip()
    cid, lut = resolve_cmap_spec(cmap, 256)
    name = cmap.strip() if isinstance(cmap, str) else "custom"
    if lut is None:
        return cid, None, name
    return _capi.CMAP_CUSTOM, lut, name


@dataclass(frozen=True)
class ColormapUnmixResult:
    """Recovered scalar and lighting fields from a shaded colormap render."""

    scalar: NDArray[np.float64]  # (H, W) normalized scalar in [0, 1]
    diffuse: NDArray[np.float64]  # (H, W) diffuse shading multiplier k_d
    specular: NDArray[np.float64]  # (H, W) additive white specular k_s
    alpha: NDArray[np.float64]  # (H, W) foreground coverage
    cmap_name: str
    residual_rmse: float


def unmix_colormap_image(
    image: Path | str | NDArray[Any],
    *,
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    detect_background: bool = True,
) -> ColormapUnmixResult:
    """
    Invert a shaded 3D colormap render into scalar, diffuse, and specular fields.

    Parameters
    ----------
    image : path-like or numpy.ndarray
        RGB/RGBA raster image (file path or ``(H, W, 3|4)`` array).
    cmap : str | Sequence | numpy.ndarray, optional
        Colormap used by the render. ``None`` or ``"auto"`` identifies it among
        ``turbo``, ``jet``, ``viridis``, ``coolwarm``, ``plasma``, ``inferno``,
        ``magma``, ``cividis``, and ``RdBu``.
    detect_background : bool, default: True
        Model the border-connected backdrop and unmix anti-aliased edges.

    Returns
    -------
    ColormapUnmixResult

    """
    rgba = _load_rgba_u8(image)
    cid, lut, name = _resolve_cmap(cmap)
    out = _capi.unmix_rgba(rgba, cid, lut, detect_background=detect_background)
    return ColormapUnmixResult(
        scalar=out.scalar.astype(np.float64),
        diffuse=out.diffuse.astype(np.float64),
        specular=out.specular.astype(np.float64),
        alpha=out.alpha.astype(np.float64),
        cmap_name=name if name is not None else _CMAP_NAMES.get(out.cmap_used, "custom"),
        residual_rmse=out.residual_rmse,
    )


@dataclass(frozen=True)
class VectorizedImage:
    """
    Standalone pure-vector SVG reconstructed from a raster image.

    Displays inline in IPython/Jupyter (``_repr_svg_``) and Sphinx-Gallery
    (``_repr_html_``).
    """

    svg: str = field(repr=False)
    mode_used: str
    width_px: int
    height_px: int
    n_regions: int
    detected_cmap: str | None = None

    @property
    def size_bytes(self) -> int:
        """UTF-8 byte length of the serialized SVG."""
        return len(self.svg.encode("utf-8"))

    @property
    def size_kb(self) -> float:
        """UTF-8 size in KiB (``bytes / 1024``)."""
        return self.size_bytes / 1024.0

    def to_svg(self) -> str:
        """Return standalone UTF-8 SVG text."""
        return self.svg

    def save(self, path: Path | str) -> Path:
        """Write the vectorized SVG to *path*."""
        out = Path(path)
        if out.suffix.lower() != ".svg":
            msg = f"VectorizedImage.save expects a '.svg' path, got {out.suffix!r}"
            raise ValueError(msg)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.svg, encoding="utf-8")
        return out

    def _repr_svg_(self) -> str:
        return self.svg

    def _repr_html_(self) -> str:
        body = self.svg
        if body.startswith("<?xml"):
            _, _, body = body.partition("?>")
        return (
            '<div class="pvvec-vectorized-svg" style="text-align:center;max-width:100%;overflow-x:auto;">'
            f"{body.lstrip()}</div>"
        )


def _tristate(value: bool | None) -> int:  # noqa: FBT001
    return _capi.TRISTATE_AUTO if value is None else int(bool(value))


def vectorize_image(
    image: Path | str | NDArray[Any],
    *,
    mode: str = "auto",
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    n_bands: int = 16,
    shade_bands: bool = True,
    draw_isolines: bool = True,
    draw_creases: bool | None = None,
    draw_silhouette: bool | None = None,
    detect_background: bool = True,
    keep_background: bool = True,
    merge_tol: float = 0.022,
    min_region_px: int = 28,
    simplify_tol_px: float = 0.60,
) -> VectorizedImage:
    """
    Convert an engineering, CAD, or simulation raster image into a pure-vector SVG.

    Parameters
    ----------
    image : path-like or numpy.ndarray
        Input RGB/RGBA raster image (file path or ``(H, W, 3|4)`` array).
    mode : {"auto", "colormap", "cad"}, default: "auto"
        - ``"colormap"``: invert diffuse + specular shading over a scientific
          colormap and redraw clean iso-bands with translucent lighting glazes.
        - ``"cad"``: segment shaded parts into shared cubic-Bezier regions
          filled with SVG ``<linearGradient>`` ramps.
        - ``"auto"``: choose ``"colormap"`` when foreground colours fit a
          colormap continuously (or *cmap* is given), else ``"cad"``.
    cmap : str | Sequence | numpy.ndarray, optional
        Colormap for ``"colormap"`` mode; ``None``/``"auto"`` identifies it.
    n_bands : int, default: 16
        Number of contour bands in ``"colormap"`` mode.
    shade_bands : bool, default: True
        Emit separated translucent shadow and specular glazes (``"colormap"``).
    draw_isolines : bool, default: True
        Draw faint band dividers (``"colormap"``).
    draw_creases : bool, optional
        Redraw narrow dark feature creases. Defaults to on in ``"cad"`` mode.
    draw_silhouette : bool, optional
        Stroke the outline. Defaults to on only when the image has a dark ink rim.
    detect_background : bool, default: True
        Model the border-connected backdrop and unmix anti-aliased edges.
    keep_background : bool, default: True
        Emit the detected backdrop as a vector ``<rect>``.
    merge_tol : float, default: 0.022
        Maximum affine OKLab RMSE for merging regions (``"cad"``).
    min_region_px : int, default: 28
        Regions smaller than this are absorbed (``"cad"``).
    simplify_tol_px : float, default: 0.60
        Cubic Bezier fitting tolerance in pixels.

    Returns
    -------
    VectorizedImage

    """
    m_key = mode.strip().lower()
    if m_key not in _MODES:
        msg = f"mode must be 'auto', 'colormap', or 'cad', got {mode!r}"
        raise ValueError(msg)
    rgba = _load_rgba_u8(image)
    cid, lut, name = _resolve_cmap(cmap)

    opts = _capi.default_vectorize_options()
    opts.mode = _MODES[m_key]
    opts.cmap = cid
    opts.n_bands = int(n_bands)
    opts.shade_bands = int(bool(shade_bands))
    opts.draw_isolines = int(bool(draw_isolines))
    opts.draw_creases = _tristate(draw_creases)
    opts.draw_silhouette = _tristate(draw_silhouette)
    opts.detect_background = int(bool(detect_background))
    opts.keep_background = int(bool(keep_background))
    opts.merge_tol = float(merge_tol)
    opts.min_region_px = int(min_region_px)
    opts.simplify_tol_px = float(simplify_tol_px)

    out = _capi.vectorize_rgba(rgba, opts, lut)
    detected: str | None = None
    if out.mode_used == _capi.VECTORIZE_COLORMAP:
        detected = name if name is not None else _CMAP_NAMES.get(out.cmap_used, "custom")
    return VectorizedImage(
        svg=out.svg,
        mode_used=_MODE_NAMES[out.mode_used],
        width_px=out.width_px,
        height_px=out.height_px,
        n_regions=out.n_regions,
        detected_cmap=detected,
    )


def save_vectorized_image(image: Path | str | NDArray[Any], path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Vectorize raster *image* into a pure-vector SVG and write it to *path*."""
    return vectorize_image(image, **kwargs).save(path)


__all__ = [
    "ColormapUnmixResult",
    "VectorizedImage",
    "save_vectorized_image",
    "unmix_colormap_image",
    "vectorize_image",
]
