"""
Raster-to-SVG vectorization for engineering, CAD, and simulation imagery.

Implements two complementary, physics- and topology-aware vectorization pipelines
unified behind :func:`vectorize_image`:

1. **Intrinsic Colormap + Shading Unmixing** (``mode="colormap"``):
   Inverts the linear-light 3D studio rendering equation
   ``c_lin(x, y) ≈ k_d(x, y) * cmap(s(x, y)) + k_s(x, y) * 1`` via closed-form
   regularized 2x2 projection over colormap manifolds (with automatic colormap
   detection and silhouette alpha de-fringing) to separate the underlying
   continuous physical scalar field ``s(x, y)``, diffuse shading ``k_d(x, y)``,
   and white specular highlights ``k_s(x, y)``. Feeds the recovered fields into
   ``libpvvec``'s C++17 marching-triangles + shared-chain Taubin contour engine
   to reconstruct clean iso-bands, translucent vector lighting glazes, and
   crisp feature strokes from a flat raster screenshot.

2. **Piecewise-Affine OKLab RAG + Shared Cubic-Bezier Linear-Gradient Tracing**
   (``mode="cad"``):
   De-fringes anti-aliased silhouettes, separates narrow dark feature creases
   via morphological black-hat inpainting, segments foreground surfaces in
   perceptual ``OKLab`` space, and greedily merges regions on a Region Adjacency
   Graph (RAG) using O(1) sufficient statistics whenever their union is well-fit
   by an affine color ramp ``L(x, y) ≈ a + b*x + d*y``. Extracts the exact
   planar crack-edge boundary graph once, applies zero-shrinkage Taubin fairing
   and least-squares cubic Bezier fitting (``M ... C ... Z``) per shared chain
   so adjacent regions are point-for-point watertight, and emits native SVG 1.1
   ``<linearGradient>`` fills plus crisp vector crease strokes.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import heapq
import math
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np

from pyvista_vector import _capi
from pyvista_vector.colormaps import resolve_cmap_spec
from pyvista_vector.datasets import PreparedSurface
from pyvista_vector.render import render_prepared_surface

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_CANDIDATE_CMAPS: tuple[str, ...] = (
    "turbo",
    "jet",
    "viridis",
    "coolwarm",
    "plasma",
    "inferno",
    "magma",
    "cividis",
    "RdBu",
)


# -----------------------------------------------------------------------------
# Perceptual color-space conversions (sRGB <-> Linear RGB <-> OKLab)
# -----------------------------------------------------------------------------


def _srgb_to_linear(srgb: NDArray[np.float64]) -> NDArray[np.float64]:
    x = np.clip(srgb, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)  # noqa: PLR2004


def _linear_to_srgb(lin: NDArray[np.float64]) -> NDArray[np.float64]:
    x = np.clip(lin, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * (np.maximum(x, 1e-12) ** (1.0 / 2.4)) - 0.055)  # noqa: PLR2004


def _srgb_to_oklab(srgb: NDArray[np.float64]) -> NDArray[np.float64]:
    lin = _srgb_to_linear(srgb)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    l_lms = 0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b
    m_lms = 0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b
    s_lms = 0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b

    l_c = np.cbrt(np.maximum(l_lms, 0.0))
    m_c = np.cbrt(np.maximum(m_lms, 0.0))
    s_c = np.cbrt(np.maximum(s_lms, 0.0))

    lum = 0.2104542553 * l_c + 0.7936177850 * m_c - 0.0040720468 * s_c
    a = 1.9779984951 * l_c - 2.4285922050 * m_c + 0.4505937099 * s_c
    b_out = 0.0259040371 * l_c + 0.7827717662 * m_c - 0.8086757660 * s_c
    return np.stack([lum, a, b_out], axis=-1)


def _oklab_to_srgb(lab: NDArray[np.float64]) -> NDArray[np.float64]:
    lum, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    l_c = lum + 0.3963377774 * a + 0.2158037573 * b
    m_c = lum - 0.1055613458 * a - 0.0638541728 * b
    s_c = lum - 0.0894841775 * a - 1.2914855480 * b

    l_lms = l_c * l_c * l_c
    m_lms = m_c * m_c * m_c
    s_lms = s_c * s_c * s_c

    r = +4.0767416621 * l_lms - 3.3077115913 * m_lms + 0.2309699292 * s_lms
    g = -1.2684380046 * l_lms + 2.6097574011 * m_lms - 0.3413193965 * s_lms
    bl = -0.0041960863 * l_lms - 0.7034186147 * m_lms + 1.7076147010 * s_lms
    return _linear_to_srgb(np.stack([r, g, bl], axis=-1))


def _srgb_hex(rgb01: Sequence[float] | NDArray[np.float64]) -> str:
    r = round(float(np.clip(rgb01[0], 0.0, 1.0)) * 255.0)
    g = round(float(np.clip(rgb01[1], 0.0, 1.0)) * 255.0)
    b = round(float(np.clip(rgb01[2], 0.0, 1.0)) * 255.0)
    return f"#{r:02x}{g:02x}{b:02x}"


# -----------------------------------------------------------------------------
# Pure-NumPy image morphology, bilateral filtering, and connected components
# -----------------------------------------------------------------------------


def _load_rgba_float(image: Path | str | NDArray[Any] | Any) -> NDArray[np.float64]:  # noqa: ANN401
    """Load an image path, PIL Image, or ndarray into ``(H, W, 4)`` float64 in ``[0, 1]``."""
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

    if np.issubdtype(arr.dtype, np.integer):
        arr_f = arr.astype(np.float64) / 255.0
    else:
        arr_f = arr.astype(np.float64)
        if float(np.nanmax(arr_f)) > 1.5:  # noqa: PLR2004
            arr_f = arr_f / 255.0
    arr_f = np.clip(np.nan_to_num(arr_f, nan=1.0), 0.0, 1.0)
    if arr_f.shape[2] == 3:  # noqa: PLR2004
        alpha = np.ones((arr_f.shape[0], arr_f.shape[1], 1), dtype=np.float64)
        arr_f = np.concatenate([arr_f, alpha], axis=-1)
    return arr_f


def _box_max2d(field2d: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    out = field2d
    for axis in (0, 1):
        pad = [(0, 0), (0, 0)]
        pad[axis] = (radius, radius)
        p = np.pad(out, pad, mode="edge")
        n = out.shape[axis]
        acc = p[0:n, :] if axis == 0 else p[:, 0:n]
        for k in range(1, 2 * radius + 1):
            sl = p[k : k + n, :] if axis == 0 else p[:, k : k + n]
            acc = np.maximum(acc, sl)
        out = acc
    return out


def _box_min2d(field2d: NDArray[np.float64], radius: int) -> NDArray[np.float64]:
    return -_box_max2d(-field2d, radius)


def _dilate_bool(mask: NDArray[np.bool_], radius: int = 1) -> NDArray[np.bool_]:
    return _box_max2d(mask.astype(np.float64), radius) > 0.5  # noqa: PLR2004


def _erode_bool(mask: NDArray[np.bool_], radius: int = 1) -> NDArray[np.bool_]:
    return _box_min2d(mask.astype(np.float64), radius) > 0.5  # noqa: PLR2004


def _bilateral_filter_oklab(
    lab: NDArray[np.float64],
    mask: NDArray[np.bool_],
    *,
    radius: int = 2,
    sigma_spatial: float = 1.6,
    sigma_color: float = 0.038,
    n_passes: int = 2,
) -> NDArray[np.float64]:
    """Edge-preserving bilateral filter in perceptual OKLab space confined to *mask*."""
    h, w, _ = lab.shape
    cur = lab.copy()
    inv_2ss = 0.5 / max(sigma_spatial * sigma_spatial, 1e-6)
    inv_2sc = 0.5 / max(sigma_color * sigma_color, 1e-8)

    for _ in range(n_passes):
        padded = np.pad(cur, ((radius, radius), (radius, radius), (0, 0)), mode="edge")
        pmask = np.pad(mask, ((radius, radius), (radius, radius)), mode="constant", constant_values=False)
        acc = np.zeros_like(cur)
        wsum = np.zeros((h, w), dtype=np.float64)

        for dy in range(-radius, radius + 1):
            for dx in range(-radius, radius + 1):
                w_sp = math.exp(-(dx * dx + dy * dy) * inv_2ss)
                nb = padded[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
                nb_m = pmask[radius + dy : radius + dy + h, radius + dx : radius + dx + w]
                diff2 = np.sum((nb - cur) ** 2, axis=-1)
                wt = w_sp * np.exp(-diff2 * inv_2sc) * nb_m.astype(np.float64)
                acc += nb * wt[..., None]
                wsum += wt

        valid = mask & (wsum > 1e-12)  # noqa: PLR2004
        cur[valid] = acc[valid] / wsum[valid, None]
    return cur


def _connected_components_4(labels_grid: NDArray[np.int32]) -> tuple[NDArray[np.int32], int]:
    """Label 4-connected components sharing identical integer values in *labels_grid*."""
    h, w = labels_grid.shape
    n = h * w
    parent = np.arange(n, dtype=np.int32)

    # Vectorized horizontal & vertical same-label edges
    same_h = labels_grid[:, :-1] == labels_grid[:, 1:]
    same_v = labels_grid[:-1, :] == labels_grid[1:, :]
    idx_grid = np.arange(n, dtype=np.int32).reshape(h, w)

    u_h = idx_grid[:, :-1][same_h].ravel()
    v_h = idx_grid[:, 1:][same_h].ravel()
    u_v = idx_grid[:-1, :][same_v].ravel()
    v_v = idx_grid[1:, :][same_v].ravel()

    # Fast iterative pointer-jumping union-find in C-speed NumPy
    u_all = np.concatenate([u_h, u_v])
    v_all = np.concatenate([v_h, v_v])
    for _ in range(24):
        pu = parent[u_all]
        pv = parent[v_all]
        diff = pu != pv
        if not np.any(diff):
            break
        lo = np.minimum(pu[diff], pv[diff])
        hi = np.maximum(pu[diff], pv[diff])
        np.minimum.at(parent, hi, lo)
        parent = parent[parent]

    while True:
        nxt = parent[parent]
        if np.array_equal(nxt, parent):
            break
        parent = nxt

    _, inv = np.unique(parent, return_inverse=True)
    comp = inv.astype(np.int32).reshape(h, w)
    return comp, int(comp.max()) + 1


# -----------------------------------------------------------------------------
# Stage 0: Background Modeling, Silhouette Alpha Unmixing & Crease Inpainting
# -----------------------------------------------------------------------------


@dataclass
class _DeFringedScene:
    fg_srgb: NDArray[np.float64]  # (H, W, 3) unmixed & crease-inpainted foreground sRGB
    bg_srgb: NDArray[np.float64]  # (H, W, 3) fitted smooth background model
    alpha: NDArray[np.float64]  # (H, W) sub-pixel foreground coverage in [0, 1]
    fg_mask: NDArray[np.bool_]  # (H, W) foreground boolean mask (alpha >= 0.5)
    crease_mask: NDArray[np.bool_]  # (H, W) narrow dark feature ridges inside interior
    has_solid_bg: bool
    bg_hex: str


def _unmix_background_and_creases(  # noqa: C901, PLR0912, PLR0915
    rgba: NDArray[np.float64],
    *,
    detect_background: bool = True,
    bg_tol_oklab: float = 0.042,
    extract_creases: bool = True,
    crease_contrast: float = 0.075,
) -> _DeFringedScene:
    """Estimate studio background, unmix anti-aliased boundary pixels, and separate dark creases."""
    h, w, _ = rgba.shape
    srgb = rgba[..., :3].copy()
    src_alpha = rgba[..., 3]
    lab = _srgb_to_oklab(srgb)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    yn = yy / max(h - 1, 1)
    xn = xx / max(w - 1, 1)

    if np.any(src_alpha < 0.98):  # noqa: PLR2004
        # Explicit alpha channel provided by caller
        alpha = src_alpha.copy()
        fg_mask = alpha >= 0.5  # noqa: PLR2004
        bg_srgb = np.ones_like(srgb)
        has_bg = False
        bg_hex = "#ffffff"
    elif not detect_background:
        alpha = np.ones((h, w), dtype=np.float64)
        fg_mask = np.ones((h, w), dtype=bool)
        bg_srgb = np.ones_like(srgb)
        has_bg = False
        bg_hex = "#ffffff"
    else:
        # Sample outer 2-pixel border to test whether a studio background surrounds the object
        border = np.zeros((h, w), dtype=bool)
        border[:2, :] = True
        border[-2:, :] = True
        border[:, :2] = True
        border[:, -2:] = True

        # Fit robust affine OKLab plane to border pixels (handles both flat & gradient CAD skies)
        mat_b = np.column_stack([np.ones(int(border.sum())), xn[border], yn[border]])
        y_b = lab[border]
        coef, _, _, _ = np.linalg.lstsq(mat_b, y_b, rcond=None)
        pred_b = mat_b @ coef
        res_b = np.linalg.norm(y_b - pred_b, axis=-1)
        inliers = res_b <= max(np.percentile(res_b, 75) * 1.6, 0.025)
        if int(inliers.sum()) >= max(16, int(0.35 * border.sum())):
            coef, _, _, _ = np.linalg.lstsq(mat_b[inliers], y_b[inliers], rcond=None)

        bg_lab = coef[0] + xn[..., None] * coef[1] + yn[..., None] * coef[2]
        bg_dist = np.linalg.norm(lab - bg_lab, axis=-1)

        # Flood-fill background connected to image border
        cand_bg = (bg_dist <= bg_tol_oklab).astype(np.int32)
        comp, _ = _connected_components_4(cand_bg)
        border_bg_ids = np.unique(comp[border & (cand_bg == 1)])
        is_bg = np.isin(comp, border_bg_ids) & (cand_bg == 1)

        bg_frac = float(is_bg.mean())
        if bg_frac < 0.03 or bg_frac > 0.995:  # noqa: PLR2004
            alpha = np.ones((h, w), dtype=np.float64)
            fg_mask = np.ones((h, w), dtype=bool)
            bg_srgb = np.ones_like(srgb)
            has_bg = False
            bg_hex = "#ffffff"
        else:
            bg_srgb = _oklab_to_srgb(bg_lab)
            med_bg = np.median(srgb[is_bg], axis=0)
            bg_hex = _srgb_hex(med_bg)
            has_bg = True

            raw_fg = ~is_bg
            core_fg = _erode_bool(raw_fg, radius=2)
            if not np.any(core_fg):
                core_fg = raw_fg

            # Propagate pure interior foreground colors outward 4 px across the AA halo ring
            in_srgb = srgb.copy()
            known = core_fg.copy()
            for _ in range(5):
                padded_c = np.pad(in_srgb, ((1, 1), (1, 1), (0, 0)), mode="edge")
                padded_k = np.pad(known, ((1, 1), (1, 1)), mode="constant", constant_values=False)
                acc_c = np.zeros_like(in_srgb)
                cnt_k = np.zeros((h, w), dtype=np.float64)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nb_k = padded_k[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype(np.float64)
                    acc_c += padded_c[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nb_k[..., None]
                    cnt_k += nb_k
                fill_zone = (~known) & (cnt_k > 0)
                in_srgb[fill_zone] = acc_c[fill_zone] / cnt_k[fill_zone, None]
                known |= fill_zone

            # Linear alpha unmixing on the 3-px silhouette transition band
            fringe = _dilate_bool(raw_fg, radius=1) & (~core_fg)
            alpha = raw_fg.astype(np.float64)
            diff_fb = in_srgb - bg_srgb
            denom = np.sum(diff_fb * diff_fb, axis=-1)
            num_val = np.sum((srgb - bg_srgb) * diff_fb, axis=-1)
            est_a = np.clip(num_val / np.maximum(denom, 1e-4), 0.0, 1.0)
            use_a = fringe & (denom > 2.5e-3)  # noqa: PLR2004
            alpha[use_a] = est_a[use_a]
            fg_mask = alpha >= 0.45  # noqa: PLR2004

            # Restore unmixed foreground RGB on fringe pixels
            unmix_zone = fringe & (alpha > 0.15)  # noqa: PLR2004
            denom_a = np.maximum(alpha[unmix_zone, None], 0.30)
            srgb[unmix_zone] = np.clip(
                (srgb[unmix_zone] - (1.0 - alpha[unmix_zone, None]) * bg_srgb[unmix_zone]) / denom_a,
                0.0,
                1.0,
            )
            # Outside foreground, copy nearest interior color so contour halo never bleeds background
            srgb[~fg_mask] = in_srgb[~fg_mask]

    # Separate narrow achromatic dark CAD/FEA feature creases inside interior & inpaint across them
    crease_mask = np.zeros((h, w), dtype=bool)
    if extract_creases and int(fg_mask.sum()) > 64:  # noqa: PLR2004
        interior = _erode_bool(fg_mask, radius=3)
        ok_fg = _srgb_to_oklab(srgb)
        lum = ok_fg[..., 0]
        chroma = np.hypot(ok_fg[..., 1], ok_fg[..., 2])
        closed_lum = _box_min2d(_box_max2d(lum, radius=2), radius=2)
        black_hat = closed_lum - lum
        # Narrow dark CAD/FEA feature strokes sit in sharp 1-3 px luminance valleys;
        # allow moderate chroma (0.10) for anti-aliased dark lines over saturated parts.
        crease_mask = (
            interior
            & (black_hat >= max(crease_contrast, 0.075))
            & (lum < 0.46)  # noqa: PLR2004
            & (chroma < 0.105)  # noqa: PLR2004
        )

        if np.any(crease_mask):
            # Inpaint crease pixels from adjacent non-crease foreground pixels
            clean = fg_mask & (~_dilate_bool(crease_mask, radius=1))
            inp = srgb.copy()
            k_mask = clean.copy()
            for _ in range(4):
                pc = np.pad(inp, ((1, 1), (1, 1), (0, 0)), mode="edge")
                pk = np.pad(k_mask, ((1, 1), (1, 1)), mode="constant", constant_values=False)
                ac = np.zeros_like(inp)
                ck = np.zeros((h, w), dtype=np.float64)
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
                    nk = pk[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype(np.float64)
                    ac += pc[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nk[..., None]
                    ck += nk
                upd = (~k_mask) & fg_mask & (ck > 0)
                inp[upd] = ac[upd] / ck[upd, None]
                k_mask |= upd
            srgb[_dilate_bool(crease_mask, radius=1) & fg_mask] = inp[_dilate_bool(crease_mask, radius=1) & fg_mask]

    return _DeFringedScene(
        fg_srgb=srgb,
        bg_srgb=bg_srgb,
        alpha=alpha,
        fg_mask=fg_mask,
        crease_mask=crease_mask,
        has_solid_bg=has_bg,
        bg_hex=bg_hex,
    )


# -----------------------------------------------------------------------------
# Shared-Arrangement Curve Geometry: Taubin Fairing & Least-Squares Cubic Beziers
# -----------------------------------------------------------------------------


def _taubin_smooth_chain(
    pts: NDArray[np.float64],
    *,
    closed: bool,
    n_iters: int = 8,
    lam: float = 0.50,
    mu: float = -0.53,
) -> NDArray[np.float64]:
    """Zero-shrinkage Taubin lambda|mu fairing preserving endpoints of open chains."""
    n = pts.shape[0]
    if n < (4 if closed else 3):
        return pts.copy()
    cur = pts.copy()
    for _ in range(n_iters):
        for step in (lam, mu):
            if closed:
                lap = 0.5 * (np.roll(cur, -1, axis=0) + np.roll(cur, 1, axis=0)) - cur
                cur = cur + step * lap
            else:
                lap = 0.5 * (cur[:-2] + cur[2:]) - cur[1:-1]
                cur[1:-1] = cur[1:-1] + step * lap
    return cur


def _rdp_indices(pts: NDArray[np.float64], tol: float) -> list[int]:
    """Select Ramer-Douglas-Peucker vertex indices iteratively."""
    n = pts.shape[0]
    if n <= 2:  # noqa: PLR2004
        return list(range(n))
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    stack: list[tuple[int, int]] = [(0, n - 1)]
    tol2 = tol * tol

    while stack:
        i0, i1 = stack.pop()
        if i1 - i0 <= 1:
            continue
        p0 = pts[i0]
        seg = pts[i1] - p0
        seg_len2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        sub = pts[i0 + 1 : i1] - p0
        if seg_len2 < 1e-12:  # noqa: PLR2004
            d2 = sub[:, 0] ** 2 + sub[:, 1] ** 2
        else:
            cross = sub[:, 0] * seg[1] - sub[:, 1] * seg[0]
            d2 = (cross * cross) / seg_len2
        rel = int(np.argmax(d2))
        if float(d2[rel]) > tol2:
            mid = i0 + 1 + rel
            keep[mid] = True
            stack.append((i0, mid))
            stack.append((mid, i1))
    return [int(k) for k in np.flatnonzero(keep)]


def _fit_single_cubic_bezier(
    pts: NDArray[np.float64],
    t_hat1: NDArray[np.float64],
    t_hat2: NDArray[np.float64],
) -> tuple[NDArray[np.float64], float, int]:
    """Fit one cubic Bezier ``[P0, C1, C2, P3]`` along unit end tangents ``(t_hat1, t_hat2)``."""
    p0 = pts[0]
    p3 = pts[-1]
    n = pts.shape[0]
    chord = float(np.linalg.norm(p3 - p0))
    if n == 2:  # noqa: PLR2004
        c1 = p0 + (chord / 3.0) * t_hat1
        c2 = p3 + (chord / 3.0) * t_hat2
        return np.array([p0, c1, c2, p3], dtype=np.float64), 0.0, 0

    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    u = np.concatenate([[0.0], np.cumsum(diffs)])
    total = float(u[-1])
    if total < 1e-12:  # noqa: PLR2004
        return np.array([p0, p0, p3, p3], dtype=np.float64), 0.0, n // 2
    u /= total

    om = 1.0 - u
    b0 = om * om * om
    b1 = 3.0 * u * om * om
    b2 = 3.0 * u * u * om
    b3 = u * u * u

    a1 = b1[:, None] * t_hat1[None, :]
    a2 = b2[:, None] * t_hat2[None, :]
    rhs = pts - ((b0 + b1)[:, None] * p0[None, :] + (b2 + b3)[:, None] * p3[None, :])

    c11 = float(np.sum(a1 * a1))
    c12 = float(np.sum(a1 * a2))
    c22 = float(np.sum(a2 * a2))
    x1 = float(np.sum(rhs * a1))
    x2 = float(np.sum(rhs * a2))

    det = c11 * c22 - c12 * c12
    fallback = min(chord / 3.0, 0.35 * total) if chord > 1e-6 else 0.25 * total  # noqa: PLR2004
    min_alpha = 1e-3 * total
    max_alpha = min(0.75 * max(chord, 0.25 * total), 0.50 * total)
    if abs(det) > 1e-10:  # noqa: PLR2004
        alpha_l = (c22 * x1 - c12 * x2) / det
        alpha_r = (c11 * x2 - c12 * x1) / det
    else:
        alpha_l = fallback
        alpha_r = fallback

    if not math.isfinite(alpha_l) or alpha_l < min_alpha or alpha_l > max_alpha:
        alpha_l = fallback
    if not math.isfinite(alpha_r) or alpha_r < min_alpha or alpha_r > max_alpha:
        alpha_r = fallback

    c1 = p0 + alpha_l * t_hat1
    c2 = p3 + alpha_r * t_hat2
    eval_pts = (
        b0[:, None] * p0[None, :] + b1[:, None] * c1[None, :] + b2[:, None] * c2[None, :] + b3[:, None] * p3[None, :]
    )
    err2 = np.sum((pts - eval_pts) ** 2, axis=1)
    split_idx = int(np.argmax(err2))
    return np.array([p0, c1, c2, p3], dtype=np.float64), float(err2[split_idx]), split_idx


def _unit_vec(v: NDArray[np.float64]) -> NDArray[np.float64]:
    nrm = float(np.linalg.norm(v))
    return v / nrm if nrm > 1e-12 else np.array([1.0, 0.0], dtype=np.float64)  # noqa: PLR2004


def _fit_cubic_bezier_chain(
    pts: NDArray[np.float64],
    tol_px: float = 0.55,
    corner_deg: float = 58.0,
) -> list[NDArray[np.float64]]:
    """
    Fit a sequence of cubic Bezier segments ``[P0, C1, C2, P3]`` to polyline *pts*.

    Reversing the fitted segment list as ``[P3, C2, C1, P0]`` yields the exact
    same parametric curve in reverse, keeping shared region borders 100% watertight.
    """
    n = pts.shape[0]
    if n < 2:  # noqa: PLR2004
        return []
    if n == 2:  # noqa: PLR2004
        p0, p1 = pts[0], pts[1]
        return [np.array([p0, p0 + (p1 - p0) / 3.0, p0 + 2.0 * (p1 - p0) / 3.0, p1], dtype=np.float64)]

    # Split at sharp geometric corners first
    cos_thresh = math.cos(math.radians(corner_deg))
    corners = [0]
    for i in range(1, n - 1):
        v_in = _unit_vec(pts[i] - pts[max(0, i - 2)])
        v_out = _unit_vec(pts[min(n - 1, i + 2)] - pts[i])
        if float(np.dot(v_in, v_out)) < cos_thresh:
            corners.append(i)
    if len(corners) == 1 and n >= 6 and float(np.linalg.norm(pts[-1] - pts[0])) < 1e-3:  # noqa: PLR2004
        corners.append((n - 1) // 2)
    corners.append(n - 1)

    max_err2 = tol_px * tol_px
    segments: list[NDArray[np.float64]] = []

    def _fit_rec(sub: NDArray[np.float64], t1: NDArray[np.float64], t2: NDArray[np.float64], depth: int) -> None:
        ctrl, err2, split_i = _fit_single_cubic_bezier(sub, t1, t2)
        if err2 <= max_err2 or sub.shape[0] <= 4 or depth >= 8:  # noqa: PLR2004
            segments.append(ctrl)
            return
        mid = max(1, min(sub.shape[0] - 2, split_i))
        t_center = _unit_vec(sub[min(sub.shape[0] - 1, mid + 1)] - sub[max(0, mid - 1)])
        _fit_rec(sub[: mid + 1], t1, -t_center, depth + 1)
        _fit_rec(sub[mid:], t_center, t2, depth + 1)

    for c_i in range(len(corners) - 1):
        i0, i1 = corners[c_i], corners[c_i + 1]
        sub = pts[i0 : i1 + 1]
        if sub.shape[0] < 2:  # noqa: PLR2004
            continue
        k_step = min(3, sub.shape[0] - 1)
        t_left = _unit_vec(sub[k_step] - sub[0])
        t_right = _unit_vec(sub[-1 - k_step] - sub[-1])
        _fit_rec(sub, t_left, t_right, 0)
    return segments


def _zhang_suen_thin(mask: NDArray[np.bool_], max_iters: int = 12) -> NDArray[np.bool_]:
    """Pure-NumPy vectorized Zhang-Suen 8-connected topological thinning to 1-px centerlines."""
    img = np.pad(mask.astype(np.uint8), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    for _ in range(max_iters):
        changed = False
        for step in (0, 1):
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]
            nb_sum = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            tr_cnt = (
                ((p2 == 0) & (p3 == 1)).astype(np.uint8)
                + ((p3 == 0) & (p4 == 1)).astype(np.uint8)
                + ((p4 == 0) & (p5 == 1)).astype(np.uint8)
                + ((p5 == 0) & (p6 == 1)).astype(np.uint8)
                + ((p6 == 0) & (p7 == 1)).astype(np.uint8)
                + ((p7 == 0) & (p8 == 1)).astype(np.uint8)
                + ((p8 == 0) & (p9 == 1)).astype(np.uint8)
                + ((p9 == 0) & (p2 == 1)).astype(np.uint8)
            )
            if step == 0:
                m1 = p2 * p4 * p6
                m2 = p4 * p6 * p8
            else:
                m1 = p2 * p4 * p8
                m2 = p2 * p6 * p8
            rem = (img[1:-1, 1:-1] == 1) & (tr_cnt == 1) & (nb_sum >= 2) & (nb_sum <= 6) & (m1 == 0) & (m2 == 0)  # noqa: PLR2004
            if np.any(rem):
                img[1:-1, 1:-1][rem] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1] > 0


def _extract_crease_polylines(crease_mask: NDArray[np.bool_]) -> list[list[NDArray[np.float64]]]:  # noqa: C901
    """Trace connected dark feature ridges into smooth cubic Bezier stroke paths."""
    if not np.any(crease_mask):
        return []
    # Bridge 1-px anti-aliased gaps along thin strokes, then Zhang-Suen thin to 1-px centerlines
    bridged = _erode_bool(_dilate_bool(crease_mask, radius=1), radius=1) | crease_mask
    skel = _zhang_suen_thin(bridged)
    h, w = skel.shape

    visited = np.zeros((h, w), dtype=bool)
    ys, xs = np.nonzero(skel)
    strokes: list[list[NDArray[np.float64]]] = []
    # Prefer orthogonal 4-neighbors before diagonals so 1-px skeletons never cut corners prematurely
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    deg_map = np.zeros((h, w), dtype=np.int32)
    p_sk = np.pad(skel.astype(np.int32), ((1, 1), (1, 1)), mode="constant", constant_values=0)
    for dy, dx in nbrs:
        deg_map += p_sk[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
    seeds = sorted(
        zip(ys.tolist(), xs.tolist(), strict=False),
        key=lambda yx: (deg_map[yx[0], yx[1]] != 1, yx[0], yx[1]),
    )

    for sy, sx in seeds:
        if visited[sy, sx]:
            continue
        chain: list[tuple[float, float]] = [(sx + 0.5, sy + 0.5)]
        visited[sy, sx] = True
        cy, cx = sy, sx
        while True:
            nxt: tuple[int, int] | None = None
            for dy, dx in nbrs:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < h and 0 <= nx < w and skel[ny, nx] and not visited[ny, nx]:
                    nxt = (ny, nx)
                    break
            if nxt is None:
                break
            cy, cx = nxt
            visited[cy, cx] = True
            chain.append((cx + 0.5, cy + 0.5))
        if len(chain) >= 6:  # noqa: PLR2004
            closed_loop = len(chain) >= 12 and math.hypot(chain[-1][0] - chain[0][0], chain[-1][1] - chain[0][1]) <= 2.5  # noqa: PLR2004
            arr = _taubin_smooth_chain(np.asarray(chain, dtype=np.float64), closed=closed_loop, n_iters=8)
            if closed_loop:
                arr = np.vstack([arr, arr[0:1]])
            strokes.append(_fit_cubic_bezier_chain(arr, tol_px=0.55))
    return strokes


# -----------------------------------------------------------------------------
# Direction A: Intrinsic Colormap + Diffuse/Specular Shading Unmixing
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class ColormapUnmixResult:
    """Recovered physical scalar and 3D lighting fields from a shaded simulation image."""

    scalar: NDArray[np.float64]  # (H, W) normalized scalar field in [0, 1]
    diffuse: NDArray[np.float64]  # (H, W) diffuse shading multiplier k_d
    specular: NDArray[np.float64]  # (H, W) additive specular highlight k_s
    alpha: NDArray[np.float64]  # (H, W) sub-pixel foreground coverage
    cmap_name: str
    residual_rmse: float


def _project_pixels_onto_cmap_lut(
    fg_srgb: NDArray[np.float64],
    lut_srgb: NDArray[np.float64],
    *,
    lam_d: float = 0.0015,
    lam_s: float = 0.015,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Closed-form regularized 2x2 projection ``c_srgb ≈ k_d * m(s) + k_s * 1`` across *lut_srgb*.

    Matches standard OpenGL/VTK scientific visualization fragment shaders directly in
    display sRGB space so shadowed royal-blue hues stay on their true colormap entry
    without gamma hue twist. Returns ``(s_norm, k_d, k_s, per_channel_mse)``.
    """
    m_rgb = np.clip(lut_srgb[:, :3], 0.0, 1.0)  # (K, 3)
    k_len = m_rgb.shape[0]

    a11 = np.sum(m_rgb * m_rgb, axis=1) + lam_d  # (K,)
    a12 = np.sum(m_rgb, axis=1)  # (K,)
    a22 = 3.0 + lam_s
    det = np.maximum(a11 * a22 - a12 * a12, 1e-9)
    m_norm2 = np.sum(m_rgb * m_rgb, axis=1)[None, :]  # (1, K)

    n_px = fg_srgb.shape[0]
    best_s = np.zeros(n_px, dtype=np.float64)
    best_kd = np.ones(n_px, dtype=np.float64)
    best_ks = np.zeros(n_px, dtype=np.float64)
    best_err2 = np.full(n_px, np.inf, dtype=np.float64)
    s_grid = np.linspace(0.0, 1.0, k_len, dtype=np.float64)

    chunk = 32768
    for i0 in range(0, n_px, chunk):
        c = np.clip(fg_srgb[i0 : i0 + chunk], 0.0, 1.0)  # (B, 3)
        cm_raw = c @ m_rgb.T  # (B, K)
        dot_cm = cm_raw + lam_d
        dot_c1 = np.sum(c, axis=1, keepdims=True)  # (B, 1)

        kd = (a22 * dot_cm - a12[None, :] * dot_c1) / det[None, :]
        ks = (a11[None, :] * dot_c1 - a12[None, :] * dot_cm) / det[None, :]
        kd = np.clip(kd, 0.14, 1.22)
        ks = np.clip(ks, 0.0, 0.72)

        c_norm2 = np.sum(c * c, axis=1, keepdims=True)
        rss = np.maximum(
            c_norm2
            + (kd * kd) * m_norm2
            + 3.0 * (ks * ks)
            + 2.0 * kd * ks * a12[None, :]
            - 2.0 * kd * cm_raw
            - 2.0 * ks * dot_c1,
            0.0,
        )
        color_mse = rss / 3.0
        score2 = color_mse + 5e-4 * ((kd - 1.0) ** 2) + 5e-3 * (ks * ks)

        j_best = np.argmin(score2, axis=1)
        rows = np.arange(c.shape[0])
        best_s[i0 : i0 + chunk] = s_grid[j_best]
        best_kd[i0 : i0 + chunk] = kd[rows, j_best]
        best_ks[i0 : i0 + chunk] = ks[rows, j_best]
        best_err2[i0 : i0 + chunk] = color_mse[rows, j_best]

    return best_s, best_kd, best_ks, best_err2


def unmix_colormap_image(  # noqa: PLR0915
    image: Path | str | NDArray[Any],
    *,
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    detect_background: bool = True,
) -> ColormapUnmixResult:
    """
    Invert a shaded 3D simulation raster image into scalar, diffuse, and specular fields.

    When ``cmap=None`` or ``"auto"``, evaluates projection residuals across standard
    scientific colormaps (``turbo``, ``jet``, ``viridis``, ``coolwarm``, ``plasma``,
    ``inferno``, ``magma``, ``cividis``, ``RdBu``) and selects the best-fitting manifold.
    """
    rgba = _load_rgba_float(image)
    scene = _unmix_background_and_creases(rgba, detect_background=detect_background)
    h, w, _ = scene.fg_srgb.shape

    # Smooth de-fringed foreground slightly in OKLab before colormap projection
    lab_smooth = _bilateral_filter_oklab(
        _srgb_to_oklab(scene.fg_srgb),
        scene.fg_mask,
        radius=2,
        sigma_color=0.035,
        n_passes=2,
    )
    fg_clean_srgb = _oklab_to_srgb(lab_smooth)
    fg_idx = np.flatnonzero(scene.fg_mask.ravel())
    if fg_idx.size == 0:
        fg_idx = np.arange(h * w)
    fg_rgb = fg_clean_srgb.reshape(-1, 3)[fg_idx]

    if cmap is None or (isinstance(cmap, str) and cmap.strip().lower() == "auto"):
        # Subsample up to 6,000 interior pixels to identify the true colormap in ~2 ms
        rng = np.random.default_rng(0)
        sub = fg_rgb[rng.choice(fg_rgb.shape[0], size=min(6000, fg_rgb.shape[0]), replace=False)]
        best_name = "turbo"
        best_score = float("inf")
        for cand in _CANDIDATE_CMAPS:
            import matplotlib as mpl  # noqa: PLC0415

            lut_f = np.asarray(mpl.colormaps[cand](np.linspace(0.0, 1.0, 256)), dtype=np.float64)
            s_sub, _, _, e2_sub = _project_pixels_onto_cmap_lut(sub, lut_f)
            s_span = float(np.percentile(s_sub, 95) - np.percentile(s_sub, 5))
            score = float(np.sqrt(np.mean(e2_sub))) / min(max(s_span, 0.22), 0.65)
            if score < best_score:
                best_score = score
                best_name = cand
        chosen_name = best_name
        import matplotlib as mpl  # noqa: PLC0415

        lut_full = np.asarray(mpl.colormaps[chosen_name](np.linspace(0.0, 1.0, 256)), dtype=np.float64)
    elif isinstance(cmap, str):
        chosen_name = cmap.strip()
        import matplotlib as mpl  # noqa: PLC0415

        lut_full = np.asarray(mpl.colormaps[chosen_name](np.linspace(0.0, 1.0, 256)), dtype=np.float64)
    else:
        chosen_name = "custom"
        _, lut_u8 = resolve_cmap_spec(cmap, 256)
        if lut_u8 is None:
            msg = f"failed to resolve custom colormap specification {cmap!r}"
            raise ValueError(msg)
        lut_full = lut_u8.astype(np.float64) / 255.0

    s_fg, kd_fg, ks_fg, err2_fg = _project_pixels_onto_cmap_lut(fg_rgb, lut_full)
    rmse = float(np.sqrt(np.mean(err2_fg)))

    s_map = np.zeros(h * w, dtype=np.float64)
    kd_map = np.ones(h * w, dtype=np.float64)
    ks_map = np.zeros(h * w, dtype=np.float64)
    s_map[fg_idx] = s_fg
    kd_map[fg_idx] = kd_fg
    ks_map[fg_idx] = ks_fg
    s_2d = s_map.reshape(h, w)
    kd_2d = kd_map.reshape(h, w)
    ks_2d = ks_map.reshape(h, w)

    # Guided spatial smoothing of recovered scalar field inside fg_mask first
    guide_lab = _srgb_to_oklab(fg_clean_srgb)
    s_lab = np.stack([s_2d, guide_lab[..., 1], guide_lab[..., 2]], axis=-1)
    s_2d = _bilateral_filter_oklab(s_lab, scene.fg_mask, radius=2, sigma_spatial=1.8, sigma_color=0.06, n_passes=2)[
        ..., 0
    ]

    # Propagate boundary scalar, diffuse, and specular outward 4 px so dilated contour meshes have zero boundary drop
    known = scene.fg_mask.copy()
    for _ in range(5):
        ps = np.pad(s_2d, ((1, 1), (1, 1)), mode="edge")
        pkd = np.pad(kd_2d, ((1, 1), (1, 1)), mode="edge")
        pks = np.pad(ks_2d, ((1, 1), (1, 1)), mode="edge")
        pk = np.pad(known, ((1, 1), (1, 1)), mode="constant", constant_values=False)
        acc_s = np.zeros_like(s_2d)
        acc_kd = np.zeros_like(kd_2d)
        acc_ks = np.zeros_like(ks_2d)
        cnt = np.zeros_like(s_2d)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nk = pk[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w].astype(np.float64)
            acc_s += ps[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nk
            acc_kd += pkd[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nk
            acc_ks += pks[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] * nk
            cnt += nk
        upd = (~known) & (cnt > 0)
        s_2d[upd] = acc_s[upd] / cnt[upd]
        kd_2d[upd] = acc_kd[upd] / cnt[upd]
        ks_2d[upd] = acc_ks[upd] / cnt[upd]
        known |= upd

    return ColormapUnmixResult(
        scalar=np.clip(s_2d, 0.0, 1.0),
        diffuse=kd_2d,
        specular=ks_2d,
        alpha=scene.alpha,
        cmap_name=chosen_name,
        residual_rmse=rmse,
    )


def _build_planar_surface_for_pvvec(
    field_2d: NDArray[np.float64],
    fg_mask: NDArray[np.bool_],
    width_pt: float,
    height_pt: float,
    *,
    max_mesh_dim: int = 420,
) -> PreparedSurface:
    """Build a planar ``(x, y, 0)`` triangulated surface over *fg_mask* for ``libpvvec``."""
    h, w = field_2d.shape
    step = max(1, math.ceil(max(h, w) / max_mesh_dim))
    iy_idx = np.arange(0, h, step, dtype=np.int64)
    if iy_idx[-1] != h - 1:
        iy_idx = np.append(iy_idx, h - 1)
    ix_idx = np.arange(0, w, step, dtype=np.int64)
    if ix_idx[-1] != w - 1:
        ix_idx = np.append(ix_idx, w - 1)

    f_sub = field_2d[np.ix_(iy_idx, ix_idx)]
    m_sub = fg_mask[np.ix_(iy_idx, ix_idx)]
    hs, ws = f_sub.shape

    xs = (ix_idx.astype(np.float64) + 0.5) * (width_pt / max(w, 1))
    ys = height_pt - (iy_idx.astype(np.float64) + 0.5) * (height_pt / max(h, 1))
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(hs * ws, dtype=np.float64)])

    v_idx = np.arange(hs * ws, dtype=np.int32).reshape(hs, ws)
    v00 = v_idx[:-1, :-1]
    v10 = v_idx[:-1, 1:]
    v01 = v_idx[1:, :-1]
    v11 = v_idx[1:, 1:]

    m00, m10, m01, m11 = m_sub[:-1, :-1], m_sub[:-1, 1:], m_sub[1:, :-1], m_sub[1:, 1:]
    t1_keep = m00 & m10 & m11
    t2_keep = m00 & m11 & m01

    tris_1 = (
        np.column_stack([v00[t1_keep], v01[t1_keep], v11[t1_keep]]) if np.any(t1_keep) else np.zeros((0, 3), np.int32)
    )
    tris_2 = (
        np.column_stack([v00[t2_keep], v11[t2_keep], v10[t2_keep]]) if np.any(t2_keep) else np.zeros((0, 3), np.int32)
    )
    tris = np.ascontiguousarray(np.vstack([tris_1, tris_2]), dtype=np.int32)

    return PreparedSurface(
        points=np.ascontiguousarray(pts, dtype=np.float64),
        triangles=tris,
        point_scalars=np.ascontiguousarray(f_sub.ravel(), dtype=np.float64),
        tri_scalars=None,
        tri_mask=None,
        scalar_name=None,
    )


# -----------------------------------------------------------------------------
# Direction B: Piecewise-Affine OKLab RAG + Shared Cubic-Bezier Linear Gradients
# -----------------------------------------------------------------------------


class _AffineRegionStats:
    """Exact O(1)-mergeable sufficient statistics for fitting ``L(x, y) = a + b*x + d*y`` in OKLab."""

    __slots__ = ("alive", "m_c", "m_c2", "m_g", "m_xc", "m_yc", "n")

    def __init__(
        self,
        *,
        n: float,
        m_g: NDArray[np.float64],  # (5,): [sum x, sum y, sum x^2, sum xy, sum y^2]
        m_c: NDArray[np.float64],  # (3,)
        m_xc: NDArray[np.float64],  # (3,)
        m_yc: NDArray[np.float64],  # (3,)
        m_c2: float,
    ) -> None:
        self.n = n
        self.m_g = m_g
        self.m_c = m_c
        self.m_xc = m_xc
        self.m_yc = m_yc
        self.m_c2 = m_c2
        self.alive = True

    def combined_fit(self, other: _AffineRegionStats | None = None) -> tuple[NDArray[np.float64], float]:
        """Solve regularized 3x3 affine OKLab plane ``[a; b; d]`` (shape ``(3, 3)``) and return ``(coef, rmse)``."""
        if other is None:
            n = self.n
            sx, sy, sxx, sxy, syy = self.m_g
            mc, mxc, myc, mc2 = self.m_c, self.m_xc, self.m_yc, self.m_c2
        else:
            n = self.n + other.n
            sx, sy, sxx, sxy, syy = self.m_g + other.m_g
            mc = self.m_c + other.m_c
            mxc = self.m_xc + other.m_xc
            myc = self.m_yc + other.m_yc
            mc2 = self.m_c2 + other.m_c2

        reg = 1e-4 * max(n, 1.0)
        gram = np.array(
            [
                [n, sx, sy],
                [sx, sxx + reg, sxy],
                [sy, sxy, syy + reg],
            ],
            dtype=np.float64,
        )
        rhs = np.vstack([mc, mxc, myc])  # (3, 3)
        coef = np.linalg.solve(gram, rhs)  # rows: [a, b, d], cols: [L, a_ok, b_ok]
        rss = max(0.0, mc2 - float(np.sum(coef * rhs)))
        rmse = math.sqrt(rss / max(3.0 * n, 1.0))
        return coef, rmse

    def merge_inplace(self, other: _AffineRegionStats) -> None:
        self.n += other.n
        self.m_g = self.m_g + other.m_g
        self.m_c = self.m_c + other.m_c
        self.m_xc = self.m_xc + other.m_xc
        self.m_yc = self.m_yc + other.m_yc
        self.m_c2 += other.m_c2
        other.alive = False


def _segment_piecewise_affine_oklab(  # noqa: C901, PLR0912, PLR0915
    lab: NDArray[np.float64],
    fg_mask: NDArray[np.bool_],
    *,
    quant_step: float = 0.022,
    merge_rmse_tol: float = 0.022,
    min_region_px: int = 28,
) -> tuple[NDArray[np.int32], dict[int, NDArray[np.float64]]]:
    """
    Segment *fg_mask* into piecewise-linear OKLab color regions via O(1) RAG merging.

    Seeds 4-connected superpixels purely along perceptual OKLab iso-color contours
    (zero Cartesian block seams!) and greedily merges adjacent bands whenever their
    union fits a smooth affine plane ``L_hat(xn, yn) = coef[0] + xn * coef[1] + yn * coef[2]``.
    """
    h, w, _ = lab.shape
    if not np.any(fg_mask):
        return np.zeros((h, w), dtype=np.int32), {}

    q_l = np.rint(lab[..., 0] / quant_step).astype(np.int64)
    q_a = np.rint((lab[..., 1] + 0.5) / (quant_step * 0.75)).astype(np.int64)
    q_b = np.rint((lab[..., 2] + 0.5) / (quant_step * 0.75)).astype(np.int64)

    seed_key = np.where(
        fg_mask,
        1 + (q_l * 65536 + q_a * 256 + q_b),
        0,
    )
    _, inv_seed = np.unique(seed_key, return_inverse=True)
    comp_raw, _ = _connected_components_4(inv_seed.astype(np.int32))

    # Map background components to 0 and foreground components to 1..R
    bg_flag = ~fg_mask
    labels = comp_raw + 1
    labels[bg_flag] = 0
    uniq_fg = np.unique(labels[fg_mask])
    remap = np.zeros(int(labels.max()) + 1, dtype=np.int32)
    remap[uniq_fg] = np.arange(1, uniq_fg.size + 1, dtype=np.int32)
    labels = remap[labels]
    n_reg = int(uniq_fg.size)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    xn = xx / max(w, 1)
    yn = yy / max(h, 1)

    fg_r = labels[fg_mask]
    fg_x = xn[fg_mask]
    fg_y = yn[fg_mask]
    fg_c = lab[fg_mask]

    counts = np.bincount(fg_r, minlength=n_reg + 1).astype(np.float64)
    sx = np.bincount(fg_r, weights=fg_x, minlength=n_reg + 1)
    sy = np.bincount(fg_r, weights=fg_y, minlength=n_reg + 1)
    sxx = np.bincount(fg_r, weights=fg_x * fg_x, minlength=n_reg + 1)
    sxy = np.bincount(fg_r, weights=fg_x * fg_y, minlength=n_reg + 1)
    syy = np.bincount(fg_r, weights=fg_y * fg_y, minlength=n_reg + 1)
    mc2 = np.bincount(fg_r, weights=np.sum(fg_c * fg_c, axis=-1), minlength=n_reg + 1)

    mc = np.column_stack([np.bincount(fg_r, weights=fg_c[:, ch], minlength=n_reg + 1) for ch in range(3)])
    mxc = np.column_stack([np.bincount(fg_r, weights=fg_x * fg_c[:, ch], minlength=n_reg + 1) for ch in range(3)])
    myc = np.column_stack([np.bincount(fg_r, weights=fg_y * fg_c[:, ch], minlength=n_reg + 1) for ch in range(3)])

    stats: list[_AffineRegionStats | None] = [None]
    stats.extend(
        _AffineRegionStats(
            n=float(counts[r]),
            m_g=np.array([sx[r], sy[r], sxx[r], sxy[r], syy[r]], dtype=np.float64),
            m_c=mc[r].copy(),
            m_xc=mxc[r].copy(),
            m_yc=myc[r].copy(),
            m_c2=float(mc2[r]),
        )
        for r in range(1, n_reg + 1)
    )

    # Build initial Region Adjacency Graph + boundary color jump weights
    adj: list[dict[int, tuple[float, int]]] = [{} for _ in range(n_reg + 1)]
    for r_a, r_b, c_a, c_b in (
        (labels[:, :-1], labels[:, 1:], lab[:, :-1], lab[:, 1:]),
        (labels[:-1, :], labels[1:, :], lab[:-1, :], lab[1:, :]),
    ):
        diff_mask = (r_a != r_b) & (r_a > 0) & (r_b > 0)
        if not np.any(diff_mask):
            continue
        ra_v = r_a[diff_mask]
        rb_v = r_b[diff_mask]
        lo = np.minimum(ra_v, rb_v)
        hi = np.maximum(ra_v, rb_v)
        d_col = np.linalg.norm(c_a[diff_mask] - c_b[diff_mask], axis=-1)

        pair_keys = lo.astype(np.int64) * (n_reg + 2) + hi.astype(np.int64)
        u_keys, inv_p = np.unique(pair_keys, return_inverse=True)
        sum_d = np.bincount(inv_p, weights=d_col)
        cnt_d = np.bincount(inv_p)
        for pk, sd, cd in zip(u_keys.tolist(), sum_d.tolist(), cnt_d.tolist(), strict=False):
            u_id = int(pk // (n_reg + 2))
            v_id = int(pk % (n_reg + 2))
            prev_s, prev_c = adj[u_id].get(v_id, (0.0, 0))
            tot_s, tot_c = prev_s + sd, prev_c + int(cd)
            adj[u_id][v_id] = (tot_s, tot_c)
            adj[v_id][u_id] = (tot_s, tot_c)

    parent = list(range(n_reg + 1))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _pair_cost(u: int, v: int, b_sum: float, b_cnt: int) -> float | None:
        su, sv = stats[u], stats[v]
        if su is None or sv is None:
            return None
        mean_jump = b_sum / max(b_cnt, 1)
        _, rmse = su.combined_fit(sv)
        small = min(su.n, sv.n) < min_region_px
        # Absorb tiny speckle islands if boundary jump is moderate; otherwise require smooth affine plane
        if small and mean_jump < merge_rmse_tol * 4.2:
            return rmse * 0.25 + 0.15 * mean_jump
        if mean_jump > merge_rmse_tol * 2.5 or rmse > merge_rmse_tol:
            return None
        return rmse + 0.38 * mean_jump

    heap: list[tuple[float, int, int, float]] = []
    for u in range(1, n_reg + 1):
        su = stats[u]
        if su is None:
            continue
        for v, (bs, bc) in adj[u].items():
            if u < v:
                cost = _pair_cost(u, v, bs, bc)
                sv = stats[v]
                if cost is not None and sv is not None:
                    heapq.heappush(heap, (cost, u, v, su.n + sv.n))

    while heap:
        cost, u_raw, v_raw, expected_n = heapq.heappop(heap)
        u, v = _find(u_raw), _find(v_raw)
        if u == v:
            continue
        su, sv = stats[u], stats[v]
        if su is None or sv is None:
            continue
        if not su.alive or not sv.alive or abs((su.n + sv.n) - expected_n) > 0.5:  # noqa: PLR2004
            continue
        bs, bc = adj[u].get(v, (0.0, 0))
        re_cost = _pair_cost(u, v, bs, bc)
        if re_cost is None:
            continue

        # Merge v into u in O(deg(v)) time
        if sv.n > su.n:
            u, v = v, u
            su, sv = sv, su
        su.merge_inplace(sv)
        parent[v] = u
        adj[u].pop(v, None)
        for nb, (nbs, nbc) in list(adj[v].items()):
            adj[nb].pop(v, None)
            if nb == u:
                continue
            ps, pc = adj[u].get(nb, (0.0, 0))
            ns, nc = ps + nbs, pc + nbc
            adj[u][nb] = (ns, nc)
            adj[nb][u] = (ns, nc)
            s_nb = stats[nb]
            if s_nb is not None and s_nb.alive:
                ncost = _pair_cost(u, nb, ns, nc)
                if ncost is not None:
                    heapq.heappush(heap, (ncost, min(u, nb), max(u, nb), su.n + s_nb.n))
        adj[v].clear()

    # Final pass: absorb any remaining tiny 1-20 px orphan islands into lowest-jump neighbor
    for u in range(1, n_reg + 1):
        su = stats[u]
        if su is None or not su.alive or su.n >= min_region_px or not adj[u]:
            continue
        best_nb = min(adj[u].items(), key=lambda kv: kv[1][0] / max(kv[1][1], 1))[0]
        s_nb = stats[best_nb]
        if s_nb is not None and s_nb.alive:
            s_nb.merge_inplace(su)
            parent[u] = best_nb
            adj[best_nb].pop(u, None)
            for nb, (nbs, nbc) in list(adj[u].items()):
                adj[nb].pop(u, None)
                if nb != best_nb:
                    ps, pc = adj[best_nb].get(nb, (0.0, 0))
                    adj[best_nb][nb] = (ps + nbs, pc + nbc)
                    adj[nb][best_nb] = (ps + nbs, pc + nbc)
            adj[u].clear()

    lut_parent = np.array([_find(r) if r > 0 else 0 for r in range(n_reg + 1)], dtype=np.int32)
    merged_labels = lut_parent[labels]

    # Split any accidentally non-contiguous label IDs and fit final affine planes
    comp_final, _ = _connected_components_4(merged_labels)
    comp_final[~fg_mask] = -1
    uniq_c = np.unique(comp_final[fg_mask])
    final_map = np.zeros(int(comp_final.max()) + 2, dtype=np.int32)
    for idx_out, cid in enumerate(uniq_c.tolist(), start=1):
        final_map[cid] = idx_out
    out_labels = np.where(fg_mask, final_map[np.maximum(comp_final, 0)], 0).astype(np.int32)

    n_final = int(uniq_c.size)
    fr = out_labels[fg_mask]
    region_coefs: dict[int, NDArray[np.float64]] = {}
    cnt_f = np.bincount(fr, minlength=n_final + 1).astype(np.float64)
    sx_f = np.bincount(fr, weights=fg_x, minlength=n_final + 1)
    sy_f = np.bincount(fr, weights=fg_y, minlength=n_final + 1)
    sxx_f = np.bincount(fr, weights=fg_x * fg_x, minlength=n_final + 1)
    sxy_f = np.bincount(fr, weights=fg_x * fg_y, minlength=n_final + 1)
    syy_f = np.bincount(fr, weights=fg_y * fg_y, minlength=n_final + 1)
    mc2_f = np.bincount(fr, weights=np.sum(fg_c * fg_c, axis=-1), minlength=n_final + 1)
    mc_f = np.column_stack([np.bincount(fr, weights=fg_c[:, ch], minlength=n_final + 1) for ch in range(3)])
    mxc_f = np.column_stack([np.bincount(fr, weights=fg_x * fg_c[:, ch], minlength=n_final + 1) for ch in range(3)])
    myc_f = np.column_stack([np.bincount(fr, weights=fg_y * fg_c[:, ch], minlength=n_final + 1) for ch in range(3)])

    for r in range(1, n_final + 1):
        st = _AffineRegionStats(
            n=float(cnt_f[r]),
            m_g=np.array([sx_f[r], sy_f[r], sxx_f[r], sxy_f[r], syy_f[r]], dtype=np.float64),
            m_c=mc_f[r],
            m_xc=mxc_f[r],
            m_yc=myc_f[r],
            m_c2=float(mc2_f[r]),
        )
        coef, _ = st.combined_fit()
        region_coefs[r] = coef

    return out_labels, region_coefs


def _extract_shared_bezier_region_paths(  # noqa: C901, PLR0912, PLR0915
    labels: NDArray[np.int32],
    *,
    bezier_tol_px: float = 0.52,
) -> dict[int, str]:
    """
    Extract exact shared crack-edge topology for all regions ``r > 0`` and fit shared cubic Beziers.

    Every shared boundary chain between region *A* and region *B* is smoothed and
    Bezier-fitted ONCE, then traversed forward for *A* and in exact reverse
    ``[P3, C2, C1, P0]`` for *B*, guaranteeing 100% watertight region joins.
    """
    _, w = labels.shape
    pad_lbl = np.pad(labels, ((1, 1), (1, 1)), mode="constant", constant_values=0)

    # Directed half-edges on pixel corners (x in [0..w], y in [0..h]) with region `left > 0` on their interior left
    # In top-down SVG coordinates (x right, y down), clockwise around an outer boundary has interior on the RIGHT,
    # or equivalently counter-clockwise has interior on the LEFT. Let's orient half-edges with `region` on the RIGHT
    # (clockwise outer boundary, counter-clockwise holes):
    # - East  (x, y) -> (x+1, y): pixel above is pad_lbl[y, x+1], pixel below is pad_lbl[y+1, x+1] => right is below!
    # - South (x, y) -> (x, y+1): pixel right is pad_lbl[y+1, x+1], pixel left is pad_lbl[y+1, x]  => right is left!
    # - West  (x+1, y) -> (x, y): right is above (pad_lbl[y, x+1])
    # - North (x, y+1) -> (x, y): right is right (pad_lbl[y+1, x+1])
    stride = w + 1

    def _vid(vx: int, vy: int) -> int:
        return vy * stride + vx

    # Collect undirected boundary cracks and directed region half-edges
    vertex_deg: dict[int, int] = {}
    # Key: (min_v, max_v) -> (v0, v1, right_label_of_v0_to_v1, left_label_of_v0_to_v1)
    # Horizontal cracks along y in 0..h, x in 0..w-1: separates above=pad_lbl[y, x+1] and below=pad_lbl[y+1, x+1]
    h_above = pad_lbl[:-1, 1:-1]
    h_below = pad_lbl[1:, 1:-1]
    hy, hx = np.nonzero(h_above != h_below)

    # Vertical cracks along y in 0..h-1, x in 0..w: separates left=pad_lbl[y+1, x] and right=pad_lbl[y+1, x+1]
    v_left = pad_lbl[1:-1, :-1]
    v_right = pad_lbl[1:-1, 1:]
    vy_arr, vx_arr = np.nonzero(v_left != v_right)

    # Directed half-edge adjacency per region: region_id -> dict[u_vid, list[v_vid]]
    reg_next: dict[int, dict[int, list[int]]] = {}
    undir_adj: dict[int, list[int]] = {}

    def _add_crack(u: int, v: int, r_right: int, r_left: int) -> None:
        undir_adj.setdefault(u, []).append(v)
        undir_adj.setdefault(v, []).append(u)
        vertex_deg[u] = vertex_deg.get(u, 0) + 1
        vertex_deg[v] = vertex_deg.get(v, 0) + 1
        if r_right > 0:
            reg_next.setdefault(r_right, {}).setdefault(u, []).append(v)
        if r_left > 0:
            reg_next.setdefault(r_left, {}).setdefault(v, []).append(u)

    for y_i, x_i in zip(hy.tolist(), hx.tolist(), strict=False):
        u = _vid(x_i, y_i)
        v = _vid(x_i + 1, y_i)
        _add_crack(u, v, int(h_below[y_i, x_i]), int(h_above[y_i, x_i]))

    for y_i, x_i in zip(vy_arr.tolist(), vx_arr.tolist(), strict=False):
        u = _vid(x_i, y_i)
        v = _vid(x_i, y_i + 1)
        _add_crack(u, v, int(v_left[y_i, x_i]), int(v_right[y_i, x_i]))

    # Decompose undirected graph into maximal degree-2 chains between junctions (deg != 2)
    junctions = {v for v, d in vertex_deg.items() if d != 2}  # noqa: PLR2004
    visited_edges: set[tuple[int, int]] = set()
    # Map directed chain key (start_vid, second_vid) -> list of fitted Bezier segments [P0, C1, C2, P3]
    chain_lookup: dict[tuple[int, int], tuple[int, list[NDArray[np.float64]]]] = {}

    def _vxy(v: int) -> tuple[float, float]:
        return float(v % stride), float(v // stride)

    # 1. Open chains starting at junctions
    for j_start in junctions:
        for nb in undir_adj[j_start]:
            ekey = (min(j_start, nb), max(j_start, nb))
            if ekey in visited_edges:
                continue
            verts = [j_start, nb]
            visited_edges.add(ekey)
            prev, cur = j_start, nb
            while cur not in junctions:
                nbs = undir_adj[cur]
                nxt = nbs[0] if nbs[0] != prev else nbs[1]
                ek2 = (min(cur, nxt), max(cur, nxt))
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                verts.append(nxt)
                prev, cur = cur, nxt

            pts = np.array([_vxy(v) for v in verts], dtype=np.float64)
            smoothed = _taubin_smooth_chain(pts, closed=False, n_iters=14)
            fwd_segs = _fit_cubic_bezier_chain(smoothed, tol_px=bezier_tol_px)
            rev_segs = [seg[::-1].copy() for seg in reversed(fwd_segs)]
            chain_lookup[(verts[0], verts[1])] = (verts[-1], fwd_segs)
            chain_lookup[(verts[-1], verts[-2])] = (verts[0], rev_segs)

    # 2. Pure closed loops (isolated islands/holes with zero degree-!=2 junctions)
    for v0, nbs0 in undir_adj.items():
        for nb in nbs0:
            ekey = (min(v0, nb), max(v0, nb))
            if ekey in visited_edges:
                continue
            # Canonicalize start vertex to minimum vid so both sides share exact anchor
            loop_verts = [v0, nb]
            visited_edges.add(ekey)
            prev, cur = v0, nb
            while True:
                nbs = undir_adj[cur]
                nxt = nbs[0] if nbs[0] != prev else nbs[1]
                if nxt == v0:
                    visited_edges.add((min(cur, nxt), max(cur, nxt)))
                    break
                ek2 = (min(cur, nxt), max(cur, nxt))
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                loop_verts.append(nxt)
                prev, cur = cur, nxt

            pts = np.array([_vxy(v) for v in loop_verts], dtype=np.float64)
            smoothed = _taubin_smooth_chain(pts, closed=True, n_iters=16)
            closed_pts = np.vstack([smoothed, smoothed[0:1]])
            fwd_segs = _fit_cubic_bezier_chain(closed_pts, tol_px=bezier_tol_px)
            rev_segs = [seg[::-1].copy() for seg in reversed(fwd_segs)]
            chain_lookup[(loop_verts[0], loop_verts[1])] = (loop_verts[0], fwd_segs)
            chain_lookup[(loop_verts[0], loop_verts[-1])] = (loop_verts[0], rev_segs)
            # Mark loop start as pseudo-junction for cycle assembly
            junctions.add(loop_verts[0])

    # Assemble closed SVG path `d` for each region from its directed half-edges
    region_paths: dict[int, str] = {}
    for rid, next_map in reg_next.items():
        # Copy mutable outgoing lists for cycle tracing
        avail: dict[int, list[int]] = {u: list(vs) for u, vs in next_map.items()}
        d_parts: list[str] = []

        # Start cycles at junctions first
        start_candidates = [u for u in avail if u in junctions] + list(avail.keys())
        for u0 in start_candidates:
            while avail.get(u0):
                if u0 not in junctions:
                    break
                v1 = avail[u0].pop()
                # Walk along full chain in `avail` to consume all internal half-edges too
                chain_info = chain_lookup.get((u0, v1))
                if chain_info is None:
                    continue
                # Consume internal degree-2 steps along this chain
                c_walk = v1
                while c_walk != u0 and c_walk not in junctions:
                    outs = avail.get(c_walk, [])
                    if not outs:
                        break
                    c_walk = outs.pop(0)

                end_v, segs = chain_info
                ring_segs: list[NDArray[np.float64]] = list(segs)
                cur_j = end_v
                guard = 0
                while cur_j != u0 and guard < 4096:  # noqa: PLR2004
                    guard += 1
                    outs_j = avail.get(cur_j, [])
                    if not outs_j:
                        break
                    vn = outs_j.pop()
                    ci2 = chain_lookup.get((cur_j, vn))
                    if ci2 is None:
                        break
                    cw2 = vn
                    while cw2 != cur_j and cw2 not in junctions:
                        o2 = avail.get(cw2, [])
                        if not o2:
                            break
                        cw2 = o2.pop(0)
                    cur_j = ci2[0]
                    ring_segs.extend(ci2[1])

                if ring_segs:
                    p_start = ring_segs[0][0]
                    d_parts.append(f"M{p_start[0]:.1f} {p_start[1]:.1f}")
                    for seg in ring_segs:
                        c1, c2, p3 = seg[1], seg[2], seg[3]
                        d_parts.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p3[0]:.1f} {p3[1]:.1f}")
                    d_parts.append("Z")

        if d_parts:
            region_paths[rid] = "".join(d_parts)

    return region_paths


# -----------------------------------------------------------------------------
# Public Result Type & Unified Entry Points
# -----------------------------------------------------------------------------


@dataclass(frozen=True)
class VectorizedImage:
    """
    Standalone pure-vector SVG reconstructed from a raster image.

    Supports inline display in IPython/Jupyter (``_repr_svg_``) and
    Sphinx-Gallery (``_repr_html_``).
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


def _make_pixel_ortho_camera(w: int, h: int) -> Any:  # noqa: ANN401
    """Build an exact orthographic ``pyvista.Camera`` spanning ``[0, w] x [0, h]``."""
    import pyvista as pv  # noqa: PLC0415

    cam = pv.Camera()
    cam.parallel_projection = True
    cam.position = (0.5 * w, 0.5 * h, 10.0)
    cam.focal_point = (0.5 * w, 0.5 * h, 0.0)
    cam.up = (0.0, 1.0, 0.0)
    cam.parallel_scale = 0.5 * h
    return cam


def _rings_from_pvvec_to_d(
    rings: list[NDArray[np.float64]],
    *,
    first: int,
    count: int,
    plot_bounds: Sequence[float],
    w: int,
    h: int,
    simplify_tol_px: float,
) -> str:
    px0, py0, px1, py1 = float(plot_bounds[0]), float(plot_bounds[1]), float(plot_bounds[2]), float(plot_bounds[3])
    # Isotropic orthographic camera scale anchored at viewport center (exact for all w:h aspect ratios)
    inv_scale = float(h) / max(py1 - py0, 1e-6)
    p_cx = 0.5 * (px0 + px1)
    p_cy = 0.5 * (py0 + py1)
    parts: list[str] = []
    for idx in range(first, min(len(rings), first + count)):
        ring_pt = rings[idx]
        if ring_pt.shape[0] < 3:  # noqa: PLR2004
            continue
        xy = np.column_stack(
            [
                0.5 * float(w) + (ring_pt[:, 0] - p_cx) * inv_scale,
                0.5 * float(h) - (ring_pt[:, 1] - p_cy) * inv_scale,
            ]
        )
        closed_xy = xy if float(np.linalg.norm(xy[-1] - xy[0])) < 1e-4 else np.vstack([xy, xy[0:1]])  # noqa: PLR2004
        segs = _fit_cubic_bezier_chain(closed_xy, tol_px=simplify_tol_px)
        if not segs:
            continue
        p0 = segs[0][0]
        parts.append(f"M{p0[0]:.1f} {p0[1]:.1f}")
        for seg in segs:
            c1, c2, p3 = seg[1], seg[2], seg[3]
            parts.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p3[0]:.1f} {p3[1]:.1f}")
        parts.append("Z")
    return "".join(parts)


def _extract_subpixel_alpha_silhouette_d(fg_mask: NDArray[np.bool_], simplify_tol_px: float) -> str:
    """Trace smooth Taubin-faired cubic-Bezier silhouette path preserving exact image-border contact."""
    if np.all(fg_mask) or not np.any(fg_mask):
        return ""
    paths = _extract_shared_bezier_region_paths(fg_mask.astype(np.int32), bezier_tol_px=simplify_tol_px * 0.80)
    return paths.get(1, "")


def _render_colormap_mode_svg(  # noqa: C901, PLR0912, PLR0915
    rgba: NDArray[np.float64],
    scene: _DeFringedScene,
    *,
    cmap: str | Sequence[Any] | NDArray[Any] | None,
    n_bands: int,
    shade_bands: bool,
    draw_isolines: bool,
    draw_creases: bool,
    draw_silhouette: bool,
    keep_background: bool,
    simplify_tol_px: float,
) -> VectorizedImage:
    """Reconstruct a simulation screenshot via colormap + diffuse/specular unmixing and C++ ``libpvvec``."""
    h, w, _ = rgba.shape
    unmix = unmix_colormap_image(rgba, cmap=cmap, detect_background=scene.has_solid_bg)

    dil_mask = _dilate_bool(scene.fg_mask, radius=3)
    cam = _make_pixel_ortho_camera(w, h)
    surf_s = _build_planar_surface_for_pvvec(
        np.clip(unmix.scalar, 0.002, 0.998),
        dil_mask,
        float(w),
        float(h),
        max_mesh_dim=min(720, max(420, h, w)),
    )
    grid_nx = min(960, max(400, w))
    grid_ny = min(960, max(400, h))
    g_s = render_prepared_surface(
        surf_s,
        cmap=unmix.cmap_name if cmap is None or cmap == "auto" else cmap,
        n_bands=n_bands,
        clim=(0.0, 1.0),
        camera_position=cam,
        exact_frustum=True,
        width_pt=float(w),
        height_pt=float(h),
        grid_size=(grid_nx, grid_ny),
        smooth_sigma=0.75,
        simplify_tol_pt=simplify_tol_px,
        shade_bands=False,
        draw_isolines=draw_isolines,
        draw_silhouette=False,
        draw_creases=False,
        draw_mesh_edges=False,
        draw_scalar_bar=False,
        background="transparent",
        decimals=2,
    )
    pb = g_s.summary.plot_bounds
    px0, py0, px1, py1 = float(pb[0]), float(pb[1]), float(pb[2]), float(pb[3])
    inv_scale = float(h) / max(py1 - py0, 1e-6)
    p_cx = 0.5 * (px0 + px1)
    p_cy = 0.5 * (py0 + py1)

    def _to_img_xy(ring_pt: NDArray[np.float64]) -> NDArray[np.float64]:
        return np.column_stack(
            [
                0.5 * float(w) + (ring_pt[:, 0] - p_cx) * inv_scale,
                0.5 * float(h) - (ring_pt[:, 1] - p_cy) * inv_scale,
            ]
        )

    def _rings_to_d(rings: list[NDArray[np.float64]], first: int, count: int) -> str:
        return _rings_from_pvvec_to_d(
            rings,
            first=first,
            count=count,
            plot_bounds=pb,
            w=w,
            h=h,
            simplify_tol_px=simplify_tol_px,
        )

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{w}px" height="{h}px" viewBox="0 0 {w} {h}" '
            f'shape-rendering="geometricPrecision" text-rendering="geometricPrecision">'
        ),
    ]
    if keep_background and scene.has_solid_bg:
        lines.append(f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{scene.bg_hex}"/>')

    sil_d = _extract_subpixel_alpha_silhouette_d(scene.fg_mask, simplify_tol_px)
    clip_attr = ""
    if sil_d:
        lines.append(f'  <defs><clipPath id="pvvec-r2v-sil"><path fill-rule="evenodd" d="{sil_d}"/></clipPath></defs>')
        clip_attr = ' clip-path="url(#pvvec-r2v-sil)"'

    lines.append(f"  <g{clip_attr}>")
    # Solid base fill in lowest colormap band guarantees zero subpixel pinhole dropout inside clip
    if g_s.bands:
        b0_col = f"#{g_s.bands[0].rgba[0]:02x}{g_s.bands[0].rgba[1]:02x}{g_s.bands[0].rgba[2]:02x}"
        lines.append(f'    <rect x="0" y="0" width="{w}" height="{h}" fill="{b0_col}"/>')
    iso_rings = g_s.iso_rings()
    n_out_regions = 0
    for b in g_s.bands:
        if b.ring_count <= 0:
            continue
        bd = _rings_to_d(iso_rings, b.first_ring, b.ring_count)
        if not bd:
            continue
        col = f"#{b.rgba[0]:02x}{b.rgba[1]:02x}{b.rgba[2]:02x}"
        lines.append(
            f'    <path fill="{col}" stroke="{col}" stroke-width="0.40" stroke-linejoin="round" '
            f'fill-rule="evenodd" d="{bd}"/>'
        )
        n_out_regions += int(b.ring_count)

    # Extract separated 3D diffuse shadow glazes & white Phong specular glazes!
    if shade_bands:
        shadow_field = np.clip(1.0 - unmix.diffuse, 0.0, 0.92)
        if float(np.percentile(shadow_field[scene.fg_mask], 90)) > 0.04:  # noqa: PLR2004
            surf_sh = _build_planar_surface_for_pvvec(shadow_field, dil_mask, float(w), float(h))
            g_sh = render_prepared_surface(
                surf_sh,
                cmap="greys",
                n_bands=8,
                clim=(0.0, 1.0),
                camera_position=cam,
                exact_frustum=True,
                width_pt=float(w),
                height_pt=float(h),
                grid_size=(grid_nx, grid_ny),
                smooth_sigma=1.1,
                simplify_tol_pt=simplify_tol_px * 1.25,
                shade_bands=False,
                draw_isolines=False,
                draw_silhouette=False,
                draw_creases=False,
                draw_scalar_bar=False,
                background="transparent",
            )
            sh_rings = g_sh.iso_rings()
            for idx_b, b_sh in enumerate(g_sh.bands):
                if idx_b == 0 or b_sh.ring_count <= 0:
                    continue
                sh_d = _rings_to_d(sh_rings, b_sh.first_ring, b_sh.ring_count)
                if sh_d:
                    op = round(min(0.88, 0.5 * (b_sh.level_lo + b_sh.level_hi)), 3)
                    lines.append(f'    <path fill="#000000" fill-opacity="{op:g}" fill-rule="evenodd" d="{sh_d}"/>')

        spec_field = np.clip(unmix.specular, 0.0, 0.85)
        if float(np.percentile(spec_field[scene.fg_mask], 97)) > 0.05:  # noqa: PLR2004
            surf_sp = _build_planar_surface_for_pvvec(spec_field, dil_mask, float(w), float(h))
            g_sp = render_prepared_surface(
                surf_sp,
                cmap="greys",
                n_bands=6,
                clim=(0.0, 1.0),
                camera_position=cam,
                exact_frustum=True,
                width_pt=float(w),
                height_pt=float(h),
                grid_size=(grid_nx, grid_ny),
                smooth_sigma=1.0,
                simplify_tol_pt=simplify_tol_px * 1.25,
                shade_bands=False,
                draw_isolines=False,
                draw_silhouette=False,
                draw_creases=False,
                draw_scalar_bar=False,
                background="transparent",
            )
            sp_rings = g_sp.iso_rings()
            for idx_b, b_sp in enumerate(g_sp.bands):
                if idx_b == 0 or b_sp.ring_count <= 0:
                    continue
                sp_d = _rings_to_d(sp_rings, b_sp.first_ring, b_sp.ring_count)
                if sp_d:
                    op = round(min(0.82, 0.5 * (b_sp.level_lo + b_sp.level_hi)), 3)
                    lines.append(f'    <path fill="#ffffff" fill-opacity="{op:g}" fill-rule="evenodd" d="{sp_d}"/>')

    if draw_isolines:
        iso_lines = g_s.polylines(_capi.LINE_ISOLINE)
        iso_parts: list[str] = []
        for pl in iso_lines:
            xy = _to_img_xy(pl)
            segs = _fit_cubic_bezier_chain(xy, tol_px=simplify_tol_px)
            if segs:
                p0 = segs[0][0]
                iso_parts.append(f"M{p0[0]:.1f} {p0[1]:.1f}")
                for seg in segs:
                    c1, c2, p3 = seg[1], seg[2], seg[3]
                    iso_parts.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p3[0]:.1f} {p3[1]:.1f}")
        if iso_parts:
            lines.append(
                f'    <path fill="none" stroke="#0f172a" stroke-width="0.45" stroke-opacity="0.14" '
                f'stroke-linecap="round" stroke-linejoin="round" d="{"".join(iso_parts)}"/>'
            )

    lines.append("  </g>")

    if draw_creases:
        strokes = _extract_crease_polylines(scene.crease_mask)
        st_parts: list[str] = []
        for segs in strokes:
            if not segs:
                continue
            p0 = segs[0][0]
            st_parts.append(f"M{p0[0]:.1f} {p0[1]:.1f}")
            for seg in segs:
                c1, c2, p3 = seg[1], seg[2], seg[3]
                st_parts.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p3[0]:.1f} {p3[1]:.1f}")
        if st_parts:
            lines.append(
                f'  <path fill="none" stroke="#18181b" stroke-width="1.05" stroke-opacity="0.82" '
                f'stroke-linecap="round" stroke-linejoin="round" d="{"".join(st_parts)}"/>'
            )

    if draw_silhouette and sil_d:
        lines.append(
            f'  <path fill="none" stroke="#0f172a" stroke-width="1.25" '
            f'stroke-linecap="round" stroke-linejoin="round" d="{sil_d}"/>'
        )

    lines.append("</svg>\n")
    return VectorizedImage(
        svg="\n".join(lines),
        mode_used="colormap",
        width_px=w,
        height_px=h,
        n_regions=n_out_regions,
        detected_cmap=unmix.cmap_name,
    )


def _render_cad_gradient_mode_svg(  # noqa: C901, PLR0912, PLR0915
    rgba: NDArray[np.float64],
    scene: _DeFringedScene,
    *,
    merge_tol: float,
    min_region_px: int,
    bezier_tol_px: float,
    draw_creases: bool,
    draw_silhouette: bool,
    keep_background: bool,
) -> VectorizedImage:
    """Reconstruct a shaded CAD / technical raster via piecewise-affine OKLab RAG + shared cubic Beziers."""
    h, w, _ = rgba.shape
    lab_raw = _srgb_to_oklab(scene.fg_srgb)
    dil_fg = _dilate_bool(scene.fg_mask, radius=1)
    lab_filt = _bilateral_filter_oklab(
        lab_raw,
        dil_fg,
        radius=2,
        sigma_spatial=1.8,
        sigma_color=0.034,
        n_passes=2,
    )

    labels, region_coefs = _segment_piecewise_affine_oklab(
        lab_filt,
        dil_fg,
        quant_step=max(0.018, merge_tol * 0.95),
        merge_rmse_tol=merge_tol,
        min_region_px=min_region_px,
    )
    region_paths = _extract_shared_bezier_region_paths(labels, bezier_tol_px=bezier_tol_px)

    # Smooth outer silhouette path preserving exact image-border contact
    fg_binary = labels > 0
    sil_d = _extract_subpixel_alpha_silhouette_d(scene.fg_mask, bezier_tol_px)

    # Precompute pixel bounding boxes per region to anchor userSpaceOnUse <linearGradient>s
    yy, xx = np.mgrid[0:h, 0:w]
    fg_r = labels[fg_binary]
    fg_x = xx[fg_binary].astype(np.float64) + 0.5
    fg_y = yy[fg_binary].astype(np.float64) + 0.5

    n_max_r = int(labels.max())
    r_xmin = np.full(n_max_r + 1, np.inf)
    r_xmax = np.full(n_max_r + 1, -np.inf)
    r_ymin = np.full(n_max_r + 1, np.inf)
    r_ymax = np.full(n_max_r + 1, -np.inf)
    np.minimum.at(r_xmin, fg_r, fg_x)
    np.maximum.at(r_xmax, fg_r, fg_x)
    np.minimum.at(r_ymin, fg_r, fg_y)
    np.maximum.at(r_ymax, fg_r, fg_y)

    grad_defs: list[str] = []
    body_paths: list[str] = []
    w_f = float(max(w, 1))
    h_f = float(max(h, 1))

    for rid, d_str in sorted(region_paths.items()):
        coef = region_coefs.get(rid)
        if coef is None or not np.isfinite(r_xmin[rid]):
            continue
        x0, x1 = float(r_xmin[rid]), float(r_xmax[rid])
        y0, y1 = float(r_ymin[rid]), float(r_ymax[rid])
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

        # Gradient direction in pixel coordinates: dL/dx_px = coef[1] / w, dL/dy_px = coef[2] / h
        gx_vec = coef[1] / w_f  # (3,) OKLab per pixel x
        gy_vec = coef[2] / h_f  # (3,) OKLab per pixel y
        # Dominant gradient axis via principal direction of 3x2 Jacobian [gx_vec, gy_vec]
        jac = np.column_stack([gx_vec, gy_vec])  # (3, 2)
        _, s_vals, vt = np.linalg.svd(jac, full_matrices=False)
        axis_px = vt[0]  # unit 2D vector (ux, uy) in pixel space

        corners = np.array([[x0, y0], [x1, y0], [x0, y1], [x1, y1]], dtype=np.float64)
        proj = (corners - np.array([cx, cy])) @ axis_px
        t_min, t_max = float(proj.min()), float(proj.max())
        color_span = float(s_vals[0]) * (t_max - t_min)

        if color_span < 0.022 or (t_max - t_min) < 2.5:  # noqa: PLR2004
            lab_mid = coef[0] + (cx / w_f) * coef[1] + (cy / h_f) * coef[2]
            col_hex = _srgb_hex(_oklab_to_srgb(lab_mid))
            body_paths.append(
                f'    <path fill="{col_hex}" stroke="{col_hex}" stroke-width="0.55" '
                f'stroke-linejoin="round" fill-rule="evenodd" d="{d_str}"/>'
            )
        else:
            p_start = np.array([cx, cy]) + t_min * axis_px
            p_end = np.array([cx, cy]) + t_max * axis_px
            gid = f"pvvec-lg-{rid}"
            stops: list[str] = []
            for frac in (0.0, 0.5, 1.0):
                pt = p_start + frac * (p_end - p_start)
                lab_pt = coef[0] + (pt[0] / w_f) * coef[1] + (pt[1] / h_f) * coef[2]
                c_hex = _srgb_hex(_oklab_to_srgb(lab_pt))
                stops.append(f'<stop offset="{int(frac * 100)}%" stop-color="{c_hex}"/>')
            grad_defs.append(
                f'    <linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
                f'x1="{p_start[0]:.1f}" y1="{p_start[1]:.1f}" x2="{p_end[0]:.1f}" y2="{p_end[1]:.1f}">'
                f"{''.join(stops)}</linearGradient>"
            )
            body_paths.append(
                f'    <path fill="url(#{gid})" stroke="url(#{gid})" stroke-width="0.55" '
                f'stroke-linejoin="round" fill-rule="evenodd" d="{d_str}"/>'
            )

    lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{w}px" height="{h}px" viewBox="0 0 {w} {h}" '
            f'shape-rendering="geometricPrecision" text-rendering="geometricPrecision">'
        ),
    ]
    if keep_background and scene.has_solid_bg:
        lines.append(f'  <rect x="0" y="0" width="{w}" height="{h}" fill="{scene.bg_hex}"/>')

    if sil_d or grad_defs:
        lines.append("  <defs>")
        if sil_d:
            lines.append(f'    <clipPath id="pvvec-cad-sil"><path fill-rule="evenodd" d="{sil_d}"/></clipPath>')
        lines.extend(grad_defs)
        lines.append("  </defs>")

    clip_attr = ' clip-path="url(#pvvec-cad-sil)"' if sil_d else ""
    lines.append(f"  <g{clip_attr}>")
    lines.extend(body_paths)
    lines.append("  </g>")

    if draw_creases:
        strokes = _extract_crease_polylines(scene.crease_mask)
        st_parts: list[str] = []
        for segs in strokes:
            if not segs:
                continue
            p0 = segs[0][0]
            st_parts.append(f"M{p0[0]:.1f} {p0[1]:.1f}")
            for seg in segs:
                c1, c2, p3 = seg[1], seg[2], seg[3]
                st_parts.append(f"C{c1[0]:.1f} {c1[1]:.1f} {c2[0]:.1f} {c2[1]:.1f} {p3[0]:.1f} {p3[1]:.1f}")
        if st_parts:
            lines.append(
                f'  <path fill="none" stroke="#18181b" stroke-width="1.05" stroke-opacity="0.84" '
                f'stroke-linecap="round" stroke-linejoin="round" d="{"".join(st_parts)}"/>'
            )

    if draw_silhouette and sil_d:
        lines.append(
            f'  <path fill="none" stroke="#0f172a" stroke-width="1.2" '
            f'stroke-linecap="round" stroke-linejoin="round" d="{sil_d}"/>'
        )

    lines.append("</svg>\n")
    return VectorizedImage(
        svg="\n".join(lines),
        mode_used="cad",
        width_px=w,
        height_px=h,
        n_regions=len(body_paths),
        detected_cmap=None,
    )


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
        - ``"colormap"``: Inverts diffuse + specular 3D lighting over a scientific
          colormap to reconstruct clean iso-bands and translucent lighting glazes.
        - ``"cad"``: Segments shaded CAD parts/diagrams into shared cubic-Bezier
          regions filled with native SVG ``<linearGradient>`` ramps.
        - ``"auto"``: Automatically selects ``"colormap"`` when foreground colors
          project tightly and continuously onto a scientific colormap manifold (or
          when *cmap* is explicitly given), and ``"cad"`` otherwise.
    cmap : str | Sequence | numpy.ndarray, optional
        Colormap name (e.g., ``"turbo"``, ``"jet"``, ``"viridis"``) or ``"auto"``
        for ``mode="colormap"``.
    n_bands : int, default: 16
        Number of discrete scalar contour bands in ``"colormap"`` mode.
    shade_bands : bool, default: True
        Reconstruct separated translucent diffuse shadow & specular glazes in
        ``"colormap"`` mode.
    draw_isolines : bool, default: True
        Toggle subtle vector contour dividers in ``"colormap"`` mode.
    draw_creases : bool, optional
        Extract and redraw narrow dark CAD feature creases. Defaults to ``True`` in
        ``"cad"`` mode and ``False`` in ``"colormap"`` mode.
    draw_silhouette : bool, optional
        Stroke the outer silhouette. When ``None`` (default), automatically enables
        a dark vector silhouette stroke only when the input image exhibits a dark
        ink boundary along its outer rim.
    detect_background : bool, default: True
        Detect border-connected background and unmix anti-aliased boundary pixels.
    keep_background : bool, default: True
        Emit a clean vector background ``<rect>`` when a background is detected.
    merge_tol : float, default: 0.022
        Maximum affine ``OKLab`` plane RMSE for merging adjacent regions in ``"cad"`` mode.
    min_region_px : int, default: 28
        Minimum foreground region area in pixels before speckle absorption.
    simplify_tol_px : float, default: 0.60
        Curve-fitting geometric tolerance in pixels.

    Returns
    -------
    VectorizedImage

    """
    rgba = _load_rgba_float(image)
    scene_probe = _unmix_background_and_creases(
        rgba,
        detect_background=detect_background,
        extract_creases=False,
    )

    m_key = mode.strip().lower()
    if m_key not in ("auto", "colormap", "cad"):
        msg = f"mode must be 'auto', 'colormap', or 'cad', got {mode!r}"
        raise ValueError(msg)

    if m_key == "auto":
        if cmap is not None and cmap != "auto":
            m_key = "colormap"
        else:
            lab_all = _srgb_to_oklab(scene_probe.fg_srgb)
            fg = scene_probe.fg_mask
            lab_fg = lab_all[fg] if np.any(fg) else lab_all.reshape(-1, 3)
            chroma = np.hypot(lab_fg[:, 1], lab_fg[:, 2])
            chrom_mask = chroma > 0.045  # noqa: PLR2004
            chrom_frac = float(chrom_mask.mean()) if chroma.size > 0 else 0.0
            if chrom_frac < 0.25:  # noqa: PLR2004
                m_key = "cad"
            else:
                probe = unmix_colormap_image(rgba, cmap="auto", detect_background=detect_background)
                s_fg = probe.scalar[fg] if np.any(fg) else probe.scalar.ravel()
                s_chrom = s_fg[chrom_mask] if s_fg.shape == chrom_mask.shape else s_fg
                p5, p95 = (
                    (float(np.percentile(s_chrom, 5)), float(np.percentile(s_chrom, 95)))
                    if s_chrom.size > 0
                    else (0.0, 0.0)
                )
                s_span = p95 - p5
                n_occ = 0
                if s_span > 0.30 and s_chrom.size >= 32:  # noqa: PLR2004
                    hist, _ = np.histogram(s_chrom, bins=8, range=(p5, p95))
                    n_occ = int(np.sum(hist >= max(1, round(0.025 * int(hist.sum())))))
                m_key = "colormap" if (probe.residual_rmse < 0.035 and s_span > 0.30 and n_occ >= 6) else "cad"  # noqa: PLR2004

    use_creases = (m_key == "cad") if draw_creases is None else bool(draw_creases)
    scene = (
        _unmix_background_and_creases(rgba, detect_background=detect_background, extract_creases=True)
        if use_creases
        else scene_probe
    )

    if draw_silhouette is None:
        rim = scene.fg_mask & (~_erode_bool(scene.fg_mask, radius=2))
        if int(rim.sum()) >= 24:  # noqa: PLR2004
            raw_lab_rim = _srgb_to_oklab(rgba[..., :3])[rim]
            dark_rim = (raw_lab_rim[:, 0] < 0.30) & (np.hypot(raw_lab_rim[:, 1], raw_lab_rim[:, 2]) < 0.075)  # noqa: PLR2004
            use_sil = float(dark_rim.mean()) >= 0.32  # noqa: PLR2004
        else:
            use_sil = False
    else:
        use_sil = bool(draw_silhouette)

    if m_key == "colormap":
        return _render_colormap_mode_svg(
            rgba,
            scene,
            cmap=cmap,
            n_bands=n_bands,
            shade_bands=shade_bands,
            draw_isolines=draw_isolines,
            draw_creases=use_creases,
            draw_silhouette=use_sil,
            keep_background=keep_background,
            simplify_tol_px=simplify_tol_px,
        )

    return _render_cad_gradient_mode_svg(
        rgba,
        scene,
        merge_tol=merge_tol,
        min_region_px=min_region_px,
        bezier_tol_px=simplify_tol_px,
        draw_creases=use_creases,
        draw_silhouette=use_sil,
        keep_background=keep_background,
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
