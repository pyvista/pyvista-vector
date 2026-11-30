"""Colormap resolution for built-in, custom, and optional Matplotlib palettes."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyvista_vector import _capi

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from numpy.typing import NDArray

BUILTIN_CMAPS: dict[str, int] = {
    "viridis": _capi.CMAP_VIRIDIS,
    "plasma": _capi.CMAP_PLASMA,
    "inferno": _capi.CMAP_INFERNO,
    "magma": _capi.CMAP_MAGMA,
    "cividis": _capi.CMAP_CIVIDIS,
    "coolwarm": _capi.CMAP_COOLWARM,
    "turbo": _capi.CMAP_TURBO,
    "jet": _capi.CMAP_JET,
    "rdbu": _capi.CMAP_RDBU,
    "rdbu_r": -1,
    "greys": _capi.CMAP_GREYS,
    "gray": _capi.CMAP_GREYS,
}


def _hex_to_rgba(color: str) -> tuple[int, int, int, int]:
    s = color.strip().lstrip("#")
    if len(s) == 6:  # noqa: PLR2004
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), 255
    if len(s) == 8:  # noqa: PLR2004
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16), int(s[6:8], 16)
    msg = f"invalid hex color {color!r}"
    raise ValueError(msg)


def _sample_callable_cmap(fn: Callable[[NDArray[np.float64]], Any], n_bands: int) -> NDArray[np.uint8]:
    ts = np.linspace(0.0, 1.0, n_bands)
    rgba_f = np.asarray(fn(ts), dtype=np.float64)
    return np.ascontiguousarray(np.clip(np.rint(rgba_f * 255.0), 0, 255).astype(np.uint8))


def _array_from_sequence(cmap: Sequence[Any] | NDArray[Any]) -> NDArray[np.uint8]:
    if isinstance(cmap, np.ndarray):
        arr = np.asarray(cmap)
        if arr.ndim != 2 or arr.shape[1] not in (3, 4):  # noqa: PLR2004
            msg = f"colormap array must have shape (K, 3) or (K, 4), got {arr.shape}"
            raise ValueError(msg)
        if np.issubdtype(arr.dtype, np.floating):
            arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.shape[1] == 3:  # noqa: PLR2004
            arr = np.hstack([arr, np.full((arr.shape[0], 1), 255, dtype=np.uint8)])
        return arr

    rows: list[tuple[int, int, int, int]] = []
    for item in cmap:
        if isinstance(item, str):
            rows.append(_hex_to_rgba(item))
        else:
            vals = list(item)
            if len(vals) not in (3, 4):
                msg = f"color entry must have 3 or 4 channels, got {item!r}"
                raise ValueError(msg)
            scale = 255.0 if all(isinstance(x, float) and 0.0 <= x <= 1.0 for x in vals) else 1.0
            r = round(vals[0] * scale)
            g = round(vals[1] * scale)
            b = round(vals[2] * scale)
            a = round(vals[3] * scale) if len(vals) == 4 else 255  # noqa: PLR2004
            rows.append((r, g, b, a))
    return np.asarray(rows, dtype=np.uint8)


def resolve_cmap_spec(
    cmap: str | Sequence[Any] | NDArray[Any] | Callable[[NDArray[np.float64]], Any],
    n_bands: int,
) -> tuple[int, NDArray[np.uint8] | None]:
    """
    Resolve *cmap* into ``(cmap_id, optional_custom_rgba_uint8)``.

    Parameters
    ----------
    cmap : str | Sequence | numpy.ndarray | Callable
        Colormap name, list of hex/RGB colors, or Matplotlib ``Colormap``.
    n_bands : int
        Number of discrete contour bands.

    Returns
    -------
    tuple[int, numpy.ndarray | None]

    """
    if isinstance(cmap, str):
        key = cmap.strip().lower()
        if key in BUILTIN_CMAPS and BUILTIN_CMAPS[key] >= 0:
            return BUILTIN_CMAPS[key], None

        try:
            import matplotlib as mpl  # noqa: PLC0415
        except ImportError as exc:  # pragma: no cover
            known = sorted(k for k, v in BUILTIN_CMAPS.items() if v >= 0)
            msg = f"unknown built-in colormap {cmap!r} (available without matplotlib: {known})"
            raise ValueError(msg) from exc

        return _capi.CMAP_CUSTOM, _sample_callable_cmap(mpl.colormaps[cmap], n_bands)

    if callable(cmap):
        return _capi.CMAP_CUSTOM, _sample_callable_cmap(cmap, n_bands)

    arr = _array_from_sequence(cmap)
    if arr.shape[0] == 0:
        msg = "custom colormap cannot be empty"
        raise ValueError(msg)
    if arr.shape[0] != n_bands:
        src_x = np.linspace(0.0, 1.0, arr.shape[0])
        dst_x = np.linspace(0.0, 1.0, n_bands)
        resampled = np.column_stack([np.interp(dst_x, src_x, arr[:, c]) for c in range(4)])
        arr = np.clip(np.rint(resampled), 0, 255).astype(np.uint8)

    return _capi.CMAP_CUSTOM, np.ascontiguousarray(arr)
