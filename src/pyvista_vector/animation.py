"""
Compact pure-SMIL animated SVG generation for 3D mode shapes and transient meshes.

Follows the pure-SMIL constraints of ``svg-motion-cookbook`` so animations play
natively inside GitHub READMEs, Sphinx documentation, Jupyter notebooks, and
all modern browsers with zero JavaScript and zero CSS ``@keyframes``:

- Inline child ``<animate attributeName="opacity" calcMode="discrete" .../>``
  elements with monotonic ``keyTimes="0;...;1"`` (never ``xlink:href`` targets,
  ``<script>``, or external/``@keyframes`` stylesheets stripped by GitHub's
  SVG sanitizer).
- Harmonic time-reversal state deduplication (``sin(pi - theta) == sin(theta)``),
  representing ``4 * M`` smooth oscillation frames using only ``2 * M + 1``
  unique vector geometry groups.
- Drift-free telescoping fixed-point relative SVG path encoding
  (``M x0 y0 l dx dy ... Z`` inside a scaled coordinate group), cutting path
  payloads by ~3x with zero cumulative rounding drift.
- Shared static background card, scalar bar, title, and live SMIL phase HUD.
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import math
from pathlib import Path
from typing import TYPE_CHECKING
from typing import Any

import numpy as np
import pyvista as pv

from pyvista_vector import _capi
from pyvista_vector.datasets import PreparedSurface
from pyvista_vector.datasets import prepare_surface
from pyvista_vector.render import _PRESET_CAMERA_DIRS
from pyvista_vector.render import _STYLE_PRESETS
from pyvista_vector.render import VectorGraphic
from pyvista_vector.render import _parse_rgba
from pyvista_vector.render import render
from pyvista_vector.render import render_prepared_surface

if TYPE_CHECKING:
    from collections.abc import Sequence

    from numpy.typing import NDArray

_FONT_CSS: dict[str, str] = {
    "serif": "DejaVu Serif, Liberation Serif, Georgia, Times New Roman, serif",
    "paper": "DejaVu Serif, Liberation Serif, Georgia, Times New Roman, serif",
    "times": "DejaVu Serif, Liberation Serif, Georgia, Times New Roman, serif",
    "mono": "DejaVu Sans Mono, Liberation Mono, Menlo, Consolas, monospace",
    "monospace": "DejaVu Sans Mono, Liberation Mono, Menlo, Consolas, monospace",
    "sans": "system-ui, -apple-system, Segoe UI, Roboto, DejaVu Sans, Liberation Sans, Arial, sans-serif",
    "sans-serif": "system-ui, -apple-system, Segoe UI, Roboto, DejaVu Sans, Liberation Sans, Arial, sans-serif",
}


def _xml_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def _hex_rgb(rgba: Sequence[int]) -> str:
    return f"#{int(rgba[0]):02x}{int(rgba[1]):02x}{int(rgba[2]):02x}"


def _append_compact_delta(parts: list[str], val: int, *, first_after_cmd: bool) -> None:
    s = str(val)
    if first_after_cmd or val < 0:
        parts.append(s)
    else:
        parts.append(" ")
        parts.append(s)


def _encode_rings_compact(
    rings: list[NDArray[np.float64]],
    first: int,
    count: int,
    height_pt: float,
    scale: float,
) -> str:
    """
    Encode closed 2D rings as drift-free fixed-point relative SVG path commands.

    Quantizes absolute canvas coordinates to integers ``round(coord * scale)``
    first and emits exact integer differences ``dx = qx - qx_prev``, guaranteeing
    zero cumulative drift while eliminating decimal points and redundant spaces.
    """
    parts: list[str] = []
    end = min(len(rings), first + count)
    for r_idx in range(first, end):
        xy = rings[r_idx]
        if xy.shape[0] < 3:  # noqa: PLR2004
            continue
        qx = np.rint(xy[:, 0] * scale).astype(np.int64)
        qy = np.rint((height_pt - xy[:, 1]) * scale).astype(np.int64)

        x0, y0 = int(qx[0]), int(qy[0])
        parts.append(f"M{x0} {y0}")
        px, py = x0, y0
        need_l = True
        for i in range(1, qx.shape[0]):
            xi, yi = int(qx[i]), int(qy[i])
            dx, dy = xi - px, yi - py
            if dx == 0 and dy == 0:
                continue
            if need_l:
                parts.append("l")
                _append_compact_delta(parts, dx, first_after_cmd=True)
                _append_compact_delta(parts, dy, first_after_cmd=False)
                need_l = False
            else:
                _append_compact_delta(parts, dx, first_after_cmd=False)
                _append_compact_delta(parts, dy, first_after_cmd=False)
            px, py = xi, yi
        if not need_l:
            parts.append("Z")
    return "".join(parts)


def _encode_polylines_compact(
    lines: list[NDArray[np.float64]],
    height_pt: float,
    scale: float,
) -> str:
    """Encode open 2D polylines as drift-free fixed-point relative SVG paths."""
    parts: list[str] = []
    for xy in lines:
        if xy.shape[0] < 2:  # noqa: PLR2004
            continue
        qx = np.rint(xy[:, 0] * scale).astype(np.int64)
        qy = np.rint((height_pt - xy[:, 1]) * scale).astype(np.int64)

        x0, y0 = int(qx[0]), int(qy[0])
        parts.append(f"M{x0} {y0}")
        px, py = x0, y0
        need_l = True
        for i in range(1, qx.shape[0]):
            xi, yi = int(qx[i]), int(qy[i])
            dx, dy = xi - px, yi - py
            if dx == 0 and dy == 0:
                continue
            if need_l:
                parts.append("l")
                _append_compact_delta(parts, dx, first_after_cmd=True)
                _append_compact_delta(parts, dy, first_after_cmd=False)
                need_l = False
            else:
                _append_compact_delta(parts, dx, first_after_cmd=False)
                _append_compact_delta(parts, dy, first_after_cmd=False)
            px, py = xi, yi
    return "".join(parts)


def _smil_discrete_visibility(active_slots: Sequence[int], n_slots: int, duration_s: float) -> tuple[str, str]:
    """
    Build initial ``opacity`` attribute and inline SMIL ``<animate>`` tag.

    Uses ``calcMode="discrete"`` with monotonic ``keyTimes`` starting at ``0``
    and ending at ``1`` per ``svg-motion-cookbook`` rules.
    """
    active_set = set(active_slots)
    flags = [1 if k in active_set else 0 for k in range(n_slots)]

    # Compress consecutive identical states to keep SMIL attributes tiny
    key_times: list[str] = ["0"]
    values: list[str] = [str(flags[0])]
    for k in range(1, n_slots):
        if flags[k] != flags[k - 1]:
            t_str = f"{k / n_slots:.4f}".rstrip("0").rstrip(".")
            key_times.append(t_str)
            values.append(str(flags[k]))
    key_times.append("1")
    values.append(str(flags[0]))

    init_op = "1" if flags[0] == 1 else "0"
    anim = (
        f'<animate attributeName="opacity" calcMode="discrete" '
        f'values="{";".join(values)}" keyTimes="{";".join(key_times)}" '
        f'dur="{duration_s:.3g}s" repeatCount="indefinite"/>'
    )
    return init_op, anim


_EPS_NORM = 1e-12
_EPS_TICK = 1e-9
_EPS_AMP = 1e-7


def _compute_locked_ortho_camera(  # noqa: PLR0915
    points_min: NDArray[np.float64],
    points_max: NDArray[np.float64],
    camera_position: str | Sequence[Any] | pv.Camera | None,
    aspect: float,
    *,
    reserve_hud: bool = False,
) -> pv.Camera:
    """Compute a fixed camera over the full animation bounding box to prevent frame jitter."""
    if isinstance(camera_position, pv.Camera):
        return camera_position.copy()

    center = 0.5 * (points_min + points_max)
    diag = float(np.linalg.norm(points_max - points_min))
    if diag <= 0.0:
        diag = 1.0

    cam = pv.Camera()
    if camera_position is None or isinstance(camera_position, str):
        preset = (camera_position or "iso").strip().lower()
        if preset not in _PRESET_CAMERA_DIRS:
            msg = f"unknown camera preset {camera_position!r}; choose from {sorted(_PRESET_CAMERA_DIRS)}"
            raise ValueError(msg)
        vdir_t, vup_t = _PRESET_CAMERA_DIRS[preset]
        vdir = np.asarray(vdir_t, dtype=np.float64)
        vdir /= np.linalg.norm(vdir)
        cam.focal_point = tuple(float(c) for c in center)
        cam.position = tuple(float(c) for c in (center + vdir * (2.4 * diag)))
        cam.up = vup_t
    else:
        seq = list(camera_position)
        if len(seq) == 3 and all(isinstance(x, (int, float, np.number)) for x in seq):  # noqa: PLR2004
            vdir = np.asarray(seq, dtype=np.float64)
            vdir /= np.linalg.norm(vdir)
            cam.focal_point = tuple(float(c) for c in center)
            cam.position = tuple(float(c) for c in (center + vdir * (2.4 * diag)))
            cam.up = (0.0, 0.0, 1.0)
        elif len(seq) == 3 and all(len(tuple(item)) == 3 for item in seq):  # noqa: PLR2004
            cam.position = tuple(float(x) for x in seq[0])
            cam.focal_point = tuple(float(x) for x in seq[1])
            cam.up = tuple(float(x) for x in seq[2])
            return cam
        else:
            msg = f"invalid camera_position {camera_position!r}"
            raise ValueError(msg)

    # Project all 8 corners of the envelope bounding box onto camera right/up axes
    corners = np.array(
        [
            [points_min[0], points_min[1], points_min[2]],
            [points_max[0], points_min[1], points_min[2]],
            [points_min[0], points_max[1], points_min[2]],
            [points_max[0], points_max[1], points_min[2]],
            [points_min[0], points_min[1], points_max[2]],
            [points_max[0], points_min[1], points_max[2]],
            [points_min[0], points_max[1], points_max[2]],
            [points_max[0], points_max[1], points_max[2]],
        ],
        dtype=np.float64,
    )
    eye = np.asarray(cam.position, dtype=np.float64)
    foc = np.asarray(cam.focal_point, dtype=np.float64)
    up = np.asarray(cam.up, dtype=np.float64)
    fwd = foc - eye
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, up)
    r_norm = float(np.linalg.norm(right))
    if r_norm < _EPS_NORM:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        right /= r_norm
    true_up = np.cross(right, fwd)

    rel = corners - foc
    u_ext = float(np.max(np.abs(rel @ right)))
    v_ext = float(np.max(np.abs(rel @ true_up)))
    half_h = max(v_ext * (1.20 if reserve_hud else 1.09), (u_ext / max(aspect, 0.2)) * 1.10)
    if reserve_hud:
        shift = -0.10 * half_h * right - 0.08 * half_h * true_up
        cam.focal_point = tuple(float(c) for c in (foc + shift))
        cam.position = tuple(float(c) for c in (eye + shift))
    cam.parallel_projection = True
    cam.parallel_scale = max(half_h, 1e-6)
    return cam


def _serialize_state_group(  # noqa: C901, PLR0912, PLR0915
    g: VectorGraphic,
    *,
    state_idx: int,
    active_slots: Sequence[int],
    n_slots: int,
    duration_s: float,
    height_pt: float,
    decimals: int,
) -> str:
    """Serialize one unique ``VectorGraphic`` state into an animated ``<g>`` block."""
    scale = float(10 ** max(0, int(decimals)))
    inv_scale_str = f"{1.0 / scale:.4g}"
    init_op, anim_tag = _smil_discrete_visibility(active_slots, n_slots, duration_s)

    sil_rings = g.silhouette_rings()
    iso_rings = g.iso_rings()
    shade_rings = g.shade_rings()
    inact_rings = g.inactive_rings()

    clip_id = f"pv-s{state_idx}"
    lines: list[str] = [f'  <g id="pv-f{state_idx}" opacity="{init_op}">', f"    {anim_tag}"]

    has_clip = len(sil_rings) > 0
    if has_clip:
        sil_d = _encode_rings_compact(sil_rings, 0, len(sil_rings), height_pt, scale)
        if sil_d:
            lines.append(
                f'    <defs><clipPath id="{clip_id}"><path fill-rule="evenodd" d="{sil_d}"/></clipPath></defs>'
            )
        else:
            has_clip = False

    clip_attr = f' clip-path="url(#{clip_id})"' if has_clip else ""
    lines.append(f'    <g transform="scale({inv_scale_str})"{clip_attr}>')

    if inact_rings:
        inact_d = _encode_rings_compact(inact_rings, 0, len(inact_rings), height_pt, scale)
        if inact_d:
            lines.append(f'      <path fill="#e2e5ea" fill-rule="evenodd" d="{inact_d}"/>')

    for b in g.bands:
        if b.ring_count <= 0:
            continue
        d_str = _encode_rings_compact(iso_rings, b.first_ring, b.ring_count, height_pt, scale)
        if not d_str:
            continue
        col = _hex_rgb(b.rgba)
        sw = round(0.18 * scale, 2)
        lines.append(
            f'      <path fill="{col}" stroke="{col}" stroke-width="{sw:g}" '
            f'stroke-linejoin="round" fill-rule="evenodd" d="{d_str}"/>'
        )

    for sb in g.shade_bands:
        if sb.ring_count <= 0 or sb.rgba[3] == 0:
            continue
        sd_str = _encode_rings_compact(shade_rings, sb.first_ring, sb.ring_count, height_pt, scale)
        if not sd_str:
            continue
        scol = _hex_rgb(sb.rgba)
        alpha = round(sb.rgba[3] / 255.0, 3)
        lines.append(f'      <path fill="{scol}" fill-opacity="{alpha:g}" fill-rule="evenodd" d="{sd_str}"/>')

    isolines = g.polylines(_capi.LINE_ISOLINE)
    if isolines:
        iso_d = _encode_polylines_compact(isolines, height_pt, scale)
        if iso_d:
            lines.append(
                f'      <path fill="none" stroke="#000000" stroke-width="{0.24 * scale:g}" '
                f'stroke-opacity="0.25" stroke-linecap="round" stroke-linejoin="round" d="{iso_d}"/>'
            )

    lines.append("    </g>")

    # Unclipped crisp feature & silhouette strokes
    lines.append(f'    <g transform="scale({inv_scale_str})">')
    creases = g.polylines(_capi.LINE_CREASE)
    if creases:
        cr_d = _encode_polylines_compact(creases, height_pt, scale)
        if cr_d:
            lines.append(
                f'      <path fill="none" stroke="#18181b" stroke-width="{0.52 * scale:g}" '
                f'stroke-opacity="0.78" stroke-linecap="round" stroke-linejoin="round" d="{cr_d}"/>'
            )

    sil_lines = g.polylines(_capi.LINE_SILHOUETTE)
    if sil_lines:
        sl_d = _encode_polylines_compact(sil_lines, height_pt, scale)
        if sl_d:
            lines.append(
                f'      <path fill="none" stroke="#0f172a" stroke-width="{0.82 * scale:g}" '
                f'stroke-linecap="round" stroke-linejoin="round" d="{sl_d}"/>'
            )
    lines.append("    </g>")
    lines.append("  </g>")
    return "\n".join(lines)


def _render_static_colorbar(
    ref_graphic: VectorGraphic,
    *,
    width_pt: float,
    height_pt: float,
    font_css: str,
    scalar_bar_title: str | None,
    has_title: bool,
) -> str:
    """Emit a single shared pure-vector scalar bar across all animation frames."""
    bands = ref_graphic.bands
    if not bands:
        return ""
    summary = ref_graphic.summary
    clim_min, clim_max = float(summary.clim_min), float(summary.clim_max)

    x0 = width_pt - 68.0
    cw = 11.5
    top_pad = 48.0 if has_title else 30.0
    bot_pad = 32.0
    y_top = top_pad
    ch = max(80.0, height_pt - top_pad - bot_pad)
    nb = len(bands)

    out: list[str] = [f'  <g id="pvvec-anim-cbar" font-family="{font_css}">']
    for b_idx, b in enumerate(bands):
        frac0 = b_idx / nb
        frac1 = (b_idx + 1) / nb
        ry = y_top + (1.0 - frac1) * ch
        rh = (frac1 - frac0) * ch + 0.18
        out.append(
            f'    <rect x="{x0:.2f}" y="{ry:.2f}" width="{cw:.2f}" height="{rh:.2f}" fill="{_hex_rgb(b.rgba)}"/>'
        )
    out.append(
        f'    <rect x="{x0:.2f}" y="{y_top:.2f}" width="{cw:.2f}" height="{ch:.2f}" '
        f'fill="none" stroke="#0f172a" stroke-width="0.65"/>'
    )

    n_ticks = 5
    span = clim_max - clim_min
    abs_max = max(abs(clim_min), abs(clim_max))
    exp10 = 0
    if abs_max > 0.0 and (abs_max >= 1.0e4 or abs_max < 1.0e-2):  # noqa: PLR2004
        exp10 = math.floor(math.log10(abs_max))
    scale_f = 10.0 ** (-exp10)

    for t in range(n_ticks + 1):
        frac = t / n_ticks
        sy = y_top + (1.0 - frac) * ch
        val = (clim_min + frac * span) * scale_f
        signed_ticks = clim_min < -_EPS_TICK and clim_max > _EPS_TICK and abs(val) > _EPS_TICK
        lbl = f"{val:+.2f}" if signed_ticks else f"{val:.2f}"
        out.append(
            f'    <line x1="{x0 + cw:.2f}" y1="{sy:.2f}" x2="{x0 + cw + 3.2:.2f}" y2="{sy:.2f}" '
            f'stroke="#0f172a" stroke-width="0.65"/>'
        )
        out.append(
            f'    <text x="{x0 + cw + 5.2:.2f}" y="{sy + 2.8:.2f}" font-size="8.2" fill="#0f172a">'
            f"{_xml_escape(lbl)}</text>"
        )

    hdr_y = y_top - 9.5
    if exp10 != 0:
        out.append(
            f'    <text x="{x0:.2f}" y="{hdr_y:.2f}" font-size="7.8" fill="#0f172a">'
            f'\u00d710<tspan dy="-3" font-size="6.2">{exp10}</tspan></text>'
        )
        hdr_y -= 11.5
    if scalar_bar_title:
        out.append(
            f'    <text x="{x0:.2f}" y="{max(11.0, hdr_y):.2f}" font-size="8.6" font-weight="bold" fill="#0f172a">'
            f"{_xml_escape(scalar_bar_title)}</text>"
        )
    out.append("  </g>")
    return "\n".join(out)


def _render_phase_hud(
    *,
    height_pt: float,
    duration_s: float,
    phase_values: Sequence[float],
    phase_labels: Sequence[str] | None,
    subtitle: str | None,
    font_css: str,
) -> str:
    """
    Render a compact ``svg-motion-cookbook`` pure-SMIL harmonic phase HUD.

    Combines a vector sine-wave trace with a live tracking SMIL ``<circle>``,
    a discrete phase/amplitude ticker (Pattern 4), and a live heartbeat badge
    (Pattern 8).
    """
    n_slots = len(phase_values)
    if n_slots < 2:  # noqa: PLR2004
        return ""

    box_x = 14.0
    box_y = height_pt - 54.0
    box_w = 214.0
    box_h = 40.0

    wave_x0 = box_x + 10.0
    wave_w = 74.0
    wave_yc = box_y + 23.0
    wave_amp = 10.5

    # Smooth static reference wave path
    wave_pts: list[str] = []
    for k in range(33):
        u = k / 32.0
        wx = wave_x0 + u * wave_w
        wy = wave_yc - wave_amp * math.sin(2.0 * math.pi * u)
        cmd = "M" if k == 0 else "L"
        wave_pts.append(f"{cmd}{wx:.1f} {wy:.1f}")
    wave_d = "".join(wave_pts)

    # Moving phase dot coordinates across playback cycle + endpoint wrap at keyTime=1
    cx_vals: list[str] = []
    cy_vals: list[str] = []
    kt_vals: list[str] = []
    for k in range(n_slots):
        u = k / n_slots
        kt_vals.append("0" if k == 0 else f"{u:.4f}".rstrip("0").rstrip("."))
        cx_vals.append(f"{wave_x0 + u * wave_w:.1f}")
        cy_vals.append(f"{wave_yc - wave_amp * float(phase_values[k]):.1f}")
    kt_vals.append("1")
    cx_vals.append(f"{wave_x0 + wave_w:.1f}")
    cy_vals.append(f"{wave_yc - wave_amp * float(phase_values[0]):.1f}")

    mono_css = _FONT_CSS["mono"]
    out: list[str] = [
        '  <g id="pvvec-smil-hud">',
        (
            f'    <rect x="{box_x:.1f}" y="{box_y:.1f}" width="{box_w:.1f}" height="{box_h:.1f}" '
            f'rx="6" fill="#f8fafc" fill-opacity="0.92" stroke="#cbd5e1" stroke-width="0.7"/>'
        ),
        (
            f'    <line x1="{wave_x0:.1f}" y1="{wave_yc:.1f}" x2="{wave_x0 + wave_w:.1f}" y2="{wave_yc:.1f}" '
            f'stroke="#94a3b8" stroke-width="0.6" stroke-dasharray="2 2"/>'
        ),
        f'    <path fill="none" stroke="#16385c" stroke-width="1.35" stroke-linecap="round" d="{wave_d}"/>',
        f'    <circle cx="{cx_vals[0]}" cy="{cy_vals[0]}" r="3.1" fill="#dc2626" stroke="#ffffff" stroke-width="0.9">',
        (
            f'      <animate attributeName="cx" values="{";".join(cx_vals)}" keyTimes="{";".join(kt_vals)}" '
            f'dur="{duration_s:.3g}s" repeatCount="indefinite"/>'
        ),
        (
            f'      <animate attributeName="cy" values="{";".join(cy_vals)}" keyTimes="{";".join(kt_vals)}" '
            f'dur="{duration_s:.3g}s" repeatCount="indefinite"/>'
        ),
        "    </circle>",
        f'    <circle cx="{box_x + 96.0:.1f}" cy="{box_y + 13.0:.1f}" r="2.6" fill="#16a34a">',
        f'      <animate attributeName="opacity" values="1;0.35;1" dur="{duration_s:.3g}s" repeatCount="indefinite"/>',
        "    </circle>",
        (
            f'    <text x="{box_x + 103.0:.1f}" y="{box_y + 15.8:.1f}" font-family="{font_css}" '
            f'font-size="7.4" font-weight="bold" fill="#16385c">PURE-SMIL VECTOR</text>'
        ),
    ]

    if phase_labels and len(phase_labels) == n_slots:
        # Deduplicate identical labels into compact discrete SMIL text overlays
        label_slots: dict[str, list[int]] = {}
        for idx, lbl in enumerate(phase_labels):
            label_slots.setdefault(lbl, []).append(idx)
        for lbl, slots in label_slots.items():
            init_op, anim_tag = _smil_discrete_visibility(slots, n_slots, duration_s)
            out.append(
                f'    <text xml:space="preserve" x="{box_x + 94.0:.1f}" y="{box_y + 30.5:.1f}" '
                f'font-family="{mono_css}" font-size="8.0" fill="#0f172a" opacity="{init_op}">'
                f"{_xml_escape(lbl)}{anim_tag}</text>"
            )
    elif subtitle:
        out.append(
            f'    <text x="{box_x + 94.0:.1f}" y="{box_y + 30.5:.1f}" font-family="{mono_css}" '
            f'font-size="7.8" fill="#334155">{_xml_escape(subtitle)}</text>'
        )

    out.append("  </g>")
    return "\n".join(out)


@dataclass(frozen=True)
class AnimatedVectorGraphic:
    """
    Standalone pure-SMIL animated SVG scene generated by ``pyvista-vector``.

    Plays natively in GitHub READMEs, Sphinx documentation, Jupyter notebooks,
    and modern browsers without JavaScript or CSS ``@keyframes``.
    """

    svg: str = field(repr=False)
    n_playback_frames: int
    n_unique_states: int
    duration_s: float
    width_pt: float
    height_pt: float

    @property
    def size_bytes(self) -> int:
        """UTF-8 byte length of the serialized animated SVG."""
        return len(self.svg.encode("utf-8"))

    @property
    def size_kb(self) -> float:
        """UTF-8 size in KiB (``bytes / 1024``)."""
        return self.size_bytes / 1024.0

    def to_svg(self) -> str:
        """Return standalone UTF-8 pure-SMIL SVG text."""
        return self.svg

    def save(self, path: Path | str) -> Path:
        """Write the animated SVG to *path*."""
        out = Path(path)
        if out.suffix.lower() != ".svg":
            msg = f"AnimatedVectorGraphic only writes '.svg' files, got {out.suffix!r}"
            raise ValueError(msg)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.svg, encoding="utf-8")
        return out

    def _repr_svg_(self) -> str:
        """Display inline as a live animated SVG in IPython and Jupyter."""
        return self.svg

    def _repr_html_(self) -> str:
        """Display inline as a live animated SVG in Sphinx-Gallery and HTML notebooks."""
        body = self.svg
        if body.startswith("<?xml"):
            _, _, body = body.partition("?>")
        return (
            '<div class="pvvec-animated-svg" style="text-align:center;max-width:100%;overflow-x:auto;">'
            f"{body.lstrip()}</div>"
        )


def render_animated_svg(  # noqa: C901, PLR0912, PLR0915
    frames: Sequence[Any],
    *,
    frame_schedule: Sequence[int] | None = None,
    duration: float = 1.6,
    preset: str | None = "paper",
    scalars: str | NDArray[Any] | None = None,
    preference: str = "point",
    component: int | None = None,
    mask: str | NDArray[Any] | None = None,
    cmap: str | Sequence[Any] | NDArray[Any] = "turbo",
    n_bands: int = 11,
    clim: tuple[float, float] | None = None,
    camera_position: str | Sequence[Any] | pv.Camera | None = "iso",
    width_pt: float = 540.0,
    height_pt: float = 380.0,
    grid_size: tuple[int, int] | None = None,
    smooth_sigma: float = 0.65,
    simplify_tol_pt: float | None = None,
    shade_bands: bool | None = None,
    shade_strength: float | None = None,
    draw_isolines: bool | None = None,
    draw_silhouette: bool | None = None,
    draw_creases: bool | None = None,
    crease_angle_deg: float | None = None,
    draw_scalar_bar: bool = True,
    scalar_bar_title: str | None = None,
    title: str | None = None,
    subtitle: str | None = None,
    phase_values: Sequence[float] | None = None,
    phase_labels: Sequence[str] | None = None,
    show_phase_hud: bool = True,
    font_family: str | None = None,
    background: str | Sequence[float] | None = "white",
    compact: bool = True,
    decimals: int | None = None,
    n_threads: int = _capi.THREADS_AUTO,
) -> AnimatedVectorGraphic:
    """
    Render a sequence of 3D PyVista datasets or ``VectorGraphic`` scenes into a pure-SMIL animated SVG.

    Parameters
    ----------
    frames : Sequence[pyvista.DataSet | VectorGraphic]
        Ordered unique 3D mesh states (or pre-rendered :class:`VectorGraphic` objects).
    frame_schedule : Sequence[int], optional
        Playback slot indices into *frames* (e.g., ping-pong or harmonic symmetry
        schedules reusing unique states across a longer cycle). Defaults to
        ``range(len(frames))``.
    duration : float, default: 1.6
        Full animation loop period in seconds.
    preset : {"paper", "cad", "flat", "presentation"}, optional
        Styling preset (default ``"paper"``).
    scalars : str | numpy.ndarray, optional
        Scalar array name or explicit scalar values when *frames* are datasets.
    preference : {"point", "cell"}, default: "point"
        Preferred data association when resolving *scalars* by name.
    component : int, optional
        Vector/tensor component index (defaults to Euclidean norm when ``None``).
    mask : str | numpy.ndarray, optional
        Optional active-element visibility mask rendered in neutral grey when false.
    cmap : str | Sequence | numpy.ndarray, default: "turbo"
        Colormap name or RGBA lookup table.
    n_bands : int, default: 11
        Number of discrete iso-contour color bands.
    clim : tuple[float, float], optional
        Global scalar range locked across all frames.
    camera_position : str | Sequence | pyvista.Camera, optional
        View direction preset (``"iso"``, ``"xy"``, etc.), vector, 3-tuple, or ``Camera``.
    width_pt, height_pt : float, default: (540.0, 380.0)
        Output SVG canvas dimensions in typographical points (1/72 inch).
    grid_size : tuple[int, int], optional
        Internal C++ depth/field raster resolution ``(nx, ny)``.
    smooth_sigma : float, default: 0.65
        Depth-aware Gaussian smoothing radius in grid cells.
    simplify_tol_pt : float, optional
        Topology-preserving contour simplification tolerance in points.
    shade_bands : bool, optional
        Overlay quantized 3D studio-lighting glaze polygons.
    shade_strength : float, optional
        Peak opacity of studio-lighting glazes in ``[0, 1]``.
    draw_isolines, draw_silhouette, draw_creases : bool, optional
        Toggle crisp vector contour dividers, outer silhouette, and sharp feature strokes.
    crease_angle_deg : float, optional
        Dihedral feature-edge threshold in degrees.
    draw_scalar_bar : bool, default: True
        Draw a shared static vector scalar bar on the right margin.
    scalar_bar_title : str, optional
        Scalar bar header label.
    title : str, optional
        Shared figure title centered above the scene.
    subtitle : str, optional
        Static HUD subtitle when *phase_labels* is omitted.
    phase_values : Sequence[float], optional
        Normalized ``[-1, 1]`` vertical positions for the live sine-wave HUD dot.
    phase_labels : Sequence[str], optional
        Per-slot monospace HUD readout labels.
    show_phase_hud : bool, default: True
        Render the ``svg-motion-cookbook`` pure-SMIL phase HUD in the lower-left corner.
    font_family : str, optional
        Font stack key (``"serif"``, ``"sans"``, or ``"mono"``).
    background : str | Sequence[float], optional
        Canvas background color (default ``"white"``).
    compact : bool, default: True
        Enable size-optimized defaults (``grid_size=(480, 360)``,
        ``simplify_tol_pt=0.38``, ``decimals=1`` fixed-point delta paths) to keep
        multi-frame animations well below GitHub's ~200 KB live-SVG proxy ceiling.
    decimals : int, optional
        Fixed-point decimal places for relative path encoding (``1`` when *compact*).
    n_threads : int, default: 0
        C++ worker thread count (``0`` uses hardware concurrency).

    Returns
    -------
    AnimatedVectorGraphic

    """
    if len(frames) == 0:
        msg = "frames must contain at least one dataset or VectorGraphic"
        raise ValueError(msg)
    if duration <= 0.0:
        msg = f"duration must be positive, got {duration}"
        raise ValueError(msg)

    schedule = list(frame_schedule) if frame_schedule is not None else list(range(len(frames)))
    if not schedule or any(idx < 0 or idx >= len(frames) for idx in schedule):
        msg = "frame_schedule indices must be non-empty and within [0, len(frames))"
        raise ValueError(msg)

    p_cfg: dict[str, Any] = {}
    if preset is not None:
        pkey = preset.strip().lower()
        if pkey not in _STYLE_PRESETS:
            msg = f"unknown preset {preset!r}; choose from {sorted(_STYLE_PRESETS)}"
            raise ValueError(msg)
        p_cfg = dict(_STYLE_PRESETS[pkey])

    eff_grid = grid_size if grid_size is not None else ((480, 360) if compact else (640, 480))
    eff_tol = simplify_tol_pt if simplify_tol_pt is not None else (0.38 if compact else 0.22)
    eff_dec = decimals if decimals is not None else (1 if compact else 2)
    eff_font = font_family if font_family is not None else str(p_cfg.get("font_family", "serif"))
    font_css = _FONT_CSS.get(eff_font.strip().lower(), _FONT_CSS["serif"])

    if all(isinstance(f, VectorGraphic) for f in frames):
        graphics: list[VectorGraphic] = list(frames)
        cbar_label = scalar_bar_title
    else:
        prepared: list[PreparedSurface] = [
            f
            if isinstance(f, PreparedSurface)
            else prepare_surface(f, scalars=scalars, preference=preference, component=component, mask=mask)
            for f in frames
        ]
        # Lock envelope bounding box camera and global scalar clim across all states
        pts_min = np.min([np.min(s.points, axis=0) for s in prepared], axis=0)
        pts_max = np.max([np.max(s.points, axis=0) for s in prepared], axis=0)
        plot_w = max(120.0, width_pt - (86.0 if draw_scalar_bar else 24.0))
        plot_h = max(120.0, height_pt - (46.0 if title else 24.0))
        locked_cam = _compute_locked_ortho_camera(
            pts_min,
            pts_max,
            camera_position,
            plot_w / plot_h,
            reserve_hud=show_phase_hud,
        )

        if clim is None:
            s_mins: list[float] = []
            s_maxs: list[float] = []
            for s in prepared:
                arr = s.point_scalars if s.point_scalars is not None else s.tri_scalars
                if arr is not None and arr.size > 0:
                    s_mins.append(float(np.nanmin(arr)))
                    s_maxs.append(float(np.nanmax(arr)))
            locked_clim = (min(s_mins), max(s_maxs)) if s_mins else (0.0, 1.0)
        else:
            locked_clim = (float(clim[0]), float(clim[1]))

        cbar_label = scalar_bar_title if scalar_bar_title is not None else prepared[0].scalar_name
        graphics = [
            render_prepared_surface(
                s,
                cmap=cmap,
                n_bands=n_bands,
                clim=locked_clim,
                camera_position=locked_cam,
                exact_frustum=True,
                width_pt=width_pt,
                height_pt=height_pt,
                grid_size=eff_grid,
                smooth_sigma=smooth_sigma,
                simplify_tol_pt=eff_tol,
                shade_bands=shade_bands if shade_bands is not None else bool(p_cfg.get("shade_bands", True)),
                shade_strength=shade_strength
                if shade_strength is not None
                else float(p_cfg.get("shade_strength", 0.28)),
                draw_isolines=draw_isolines if draw_isolines is not None else bool(p_cfg.get("draw_isolines", True)),
                draw_silhouette=draw_silhouette
                if draw_silhouette is not None
                else bool(p_cfg.get("draw_silhouette", True)),
                draw_creases=draw_creases if draw_creases is not None else bool(p_cfg.get("draw_creases", True)),
                crease_angle_deg=crease_angle_deg
                if crease_angle_deg is not None
                else float(p_cfg.get("crease_angle_deg", 32.0)),
                draw_mesh_edges=False,
                # Reserve exact layout margins for shared static colorbar & title without duplicating them per frame
                draw_scalar_bar=draw_scalar_bar,
                scalar_bar_title=cbar_label,
                title=title,
                font_family=eff_font,
                background="transparent",
                n_threads=n_threads,
                decimals=eff_dec,
            )
            for s in prepared
        ]

    n_slots = len(schedule)
    state_to_slots: dict[int, list[int]] = {}
    for slot_idx, state_idx in enumerate(schedule):
        state_to_slots.setdefault(int(state_idx), []).append(slot_idx)

    bg_rgba = _parse_rgba(background, transparent_default=True)
    svg_lines: list[str] = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" version="1.1" '
            f'width="{width_pt:g}pt" height="{height_pt:g}pt" viewBox="0 0 {width_pt:g} {height_pt:g}" '
            f'xml:space="preserve" text-rendering="geometricPrecision" shape-rendering="geometricPrecision">'
        ),
    ]
    if title:
        svg_lines.append(f"  <title>{_xml_escape(title)}</title>")
    if bg_rgba[3] > 0:
        alpha_attr = f' fill-opacity="{bg_rgba[3] / 255.0:.3g}"' if bg_rgba[3] < 255 else ""  # noqa: PLR2004
        svg_lines.append(
            f'  <rect x="0" y="0" width="{width_pt:g}" height="{height_pt:g}" '
            f'rx="6" fill="{_hex_rgb(bg_rgba)}"{alpha_attr}/>'
        )

    for state_idx, active_slots in state_to_slots.items():
        svg_lines.append(
            _serialize_state_group(
                graphics[state_idx],
                state_idx=state_idx,
                active_slots=active_slots,
                n_slots=n_slots,
                duration_s=duration,
                height_pt=height_pt,
                decimals=eff_dec,
            )
        )

    if draw_scalar_bar:
        cbar_svg = _render_static_colorbar(
            graphics[0],
            width_pt=width_pt,
            height_pt=height_pt,
            font_css=font_css,
            scalar_bar_title=cbar_label,
            has_title=bool(title),
        )
        if cbar_svg:
            svg_lines.append(cbar_svg)

    if title:
        tx = 0.5 * (width_pt - (62.0 if draw_scalar_bar else 0.0))
        svg_lines.append(
            f'  <text x="{tx:.1f}" y="22" text-anchor="middle" font-family="{font_css}" '
            f'font-size="11.5" font-weight="bold" fill="#0f172a">{_xml_escape(title)}</text>'
        )

    if show_phase_hud:
        p_vals = (
            list(phase_values)
            if phase_values is not None
            else [math.sin(2.0 * math.pi * k / n_slots) for k in range(n_slots)]
        )
        hud_svg = _render_phase_hud(
            height_pt=height_pt,
            duration_s=duration,
            phase_values=p_vals,
            phase_labels=phase_labels,
            subtitle=subtitle,
            font_css=font_css,
        )
        if hud_svg:
            svg_lines.append(hud_svg)

    svg_lines.append("</svg>\n")
    return AnimatedVectorGraphic(
        svg="\n".join(svg_lines),
        n_playback_frames=n_slots,
        n_unique_states=len(state_to_slots),
        duration_s=duration,
        width_pt=width_pt,
        height_pt=height_pt,
    )


def save_animated_svg(frames: Sequence[Any], path: Path | str, **kwargs: Any) -> Path:  # noqa: ANN401
    """Render *frames* into a pure-SMIL animated SVG and write it to *path*."""
    return render_animated_svg(frames, **kwargs).save(path)


def animate_mode_shape(  # noqa: C901, PLR0912, PLR0915
    dataset: Any,  # noqa: ANN401
    mode: str | NDArray[Any],
    *,
    scale: float | None = None,
    scalars: str | NDArray[Any] | None = None,
    modulate_scalars: str = "signed",
    n_frames: int = 16,
    duration: float = 1.6,
    cmap: str | Sequence[Any] | NDArray[Any] | None = None,
    n_bands: int = 11,
    clim: tuple[float, float] | None = None,
    camera_position: str | Sequence[Any] | pv.Camera | None = "iso",
    title: str | None = None,
    scalar_bar_title: str | None = None,
    frequency_hz: float | None = None,
    show_phase_hud: bool = True,
    compact: bool = True,
    **kwargs: Any,  # noqa: ANN401
) -> AnimatedVectorGraphic:
    """
    Generate a compact pure-SMIL animated SVG of a 3D structural vibration mode shape.

    Deforms *dataset* harmonically along ``x(theta) = x_0 + scale * sin(theta) * mode``
    over ``theta in [0, 2*pi)`` and exploits ``sin(pi - theta) == sin(theta)`` symmetry
    so ``4 * M`` smooth playback frames require rendering and storing only ``2 * M + 1``
    unique vector states.

    Parameters
    ----------
    dataset : pyvista.DataSet
        Input 3D surface or volumetric finite-element mesh.
    mode : str | numpy.ndarray
        Point-data vector array name or ``(n_points, 3)`` modal displacement array.
    scale : float, optional
        Peak geometric displacement scale factor. Defaults to ``12%`` of the mesh
        bounding-box diagonal divided by peak modal vector magnitude.
    scalars : str | numpy.ndarray, optional
        Base nodal scalar field (defaults to signed dominant deflection or modal
        displacement magnitude ``||mode||``).
    modulate_scalars : {"signed", "magnitude", "static"}, default: "signed"
        How scalar contours vary with harmonic phase ``sin(theta)``:
        - ``"signed"``: ``s(theta) = sin(theta) * s_0`` with symmetric ``clim``
        - ``"magnitude"``: ``s(theta) = |sin(theta)| * |s_0|``
        - ``"static"``: ``s(theta) = s_0`` (fixed mode envelope on deforming 3D mesh)
    n_frames : int, default: 16
        Playback frames per harmonic cycle (rounded to a multiple of 4 >= 8 so
        quarter-wave symmetry deduplication is exact).
    duration : float, default: 1.6
        Oscillation period in seconds.
    cmap : str | Sequence | numpy.ndarray, optional
        Colormap name or lookup table (defaults to ``"coolwarm"`` for ``"signed"``
        and ``"turbo"`` otherwise).
    n_bands : int, default: 11
        Number of discrete iso-contour color bands.
    clim : tuple[float, float], optional
        Explicit scalar color limits locked across the full cycle.
    camera_position : str | Sequence | pyvista.Camera, default: "iso"
        Camera preset, view-direction vector, 3-tuple, or ``pyvista.Camera``.
    title : str, optional
        Figure title centered above the scene.
    scalar_bar_title : str, optional
        Scalar bar header label.
    frequency_hz : float, optional
        Optional physical modal frequency displayed in the phase HUD.
    show_phase_hud : bool, default: True
        Show the pure-SMIL sine-wave phase HUD in the lower-left corner.
    compact : bool, default: True
        Enable compact path & grid settings for small file sizes (< 100 KB).
    **kwargs : Any
        Additional rendering keyword arguments forwarded to :func:`render_animated_svg`.

    Returns
    -------
    AnimatedVectorGraphic

    """
    if not isinstance(dataset, pv.DataSet):
        msg = f"animate_mode_shape expects a pyvista.DataSet, got {type(dataset).__name__}"
        raise TypeError(msg)

    work = dataset.copy(deep=False)
    if isinstance(mode, str):
        if mode not in work.point_data:
            msg = f"point_data array {mode!r} not found on dataset"
            raise KeyError(msg)
        mode_arr = np.asarray(work.point_data[mode], dtype=np.float64)
        mode_name = mode
    else:
        mode_arr = np.asarray(mode, dtype=np.float64)
        mode_name = "Modal Displacement"

    if mode_arr.ndim != 2 or mode_arr.shape != (work.n_points, 3):  # noqa: PLR2004
        msg = f"mode must have shape ({work.n_points}, 3), got {mode_arr.shape}"
        raise ValueError(msg)

    work.point_data["__pvvec_mode_vec__"] = mode_arr
    if scalars is None:
        mag = np.linalg.norm(mode_arr, axis=1)
        m_peak = float(np.max(mag)) if mag.size > 0 else 1.0
        base_s = mag / max(m_peak, 1e-15)
        work.point_data["__pvvec_base_s__"] = base_s
        s_key = "__pvvec_base_s__"
        default_cbar = r"u / u_max"
    elif isinstance(scalars, str):
        s_key = scalars
        default_cbar = scalars
    else:
        work.point_data["__pvvec_base_s__"] = np.asarray(scalars, dtype=np.float64)
        s_key = "__pvvec_base_s__"
        default_cbar = mode_name

    # Extract triangulated boundary surface ONCE so 3D UnstructuredGrids are fast
    surf_poly = work if isinstance(work, pv.PolyData) else work.extract_surface(algorithm="dataset_surface")
    tri_poly = surf_poly if surf_poly.is_all_triangles else surf_poly.triangulate()

    base_pts = np.ascontiguousarray(tri_poly.points, dtype=np.float64)
    faces = np.asarray(tri_poly.faces, dtype=np.int64).reshape(-1, 4)
    tris = np.ascontiguousarray(faces[:, 1:4], dtype=np.int32)
    surf_mode = np.ascontiguousarray(tri_poly.point_data["__pvvec_mode_vec__"], dtype=np.float64)
    surf_s0 = np.ascontiguousarray(tri_poly.point_data[s_key], dtype=np.float64)

    bmin = np.min(base_pts, axis=0)
    bmax = np.max(base_pts, axis=0)
    diag = float(np.linalg.norm(bmax - bmin))
    peak_disp = float(np.max(np.linalg.norm(surf_mode, axis=1)))
    eff_scale = float(scale) if scale is not None else (0.12 * diag / max(peak_disp, 1e-15))

    # Enforce n_frames = 4 * m_quarter >= 8 for exact sin(pi - theta) == sin(theta) deduplication
    m_quarter = max(2, round(int(n_frames) / 4))
    total_frames = 4 * m_quarter

    # Map each playback slot k in [0, 4*M) -> canonical sin(theta) state
    unique_amps: list[float] = []
    amp_to_idx: dict[float, int] = {}
    schedule: list[int] = []
    phase_vals: list[float] = []
    phase_lbls: list[str] = []

    for k in range(total_frames):
        theta = 2.0 * math.pi * k / total_frames
        s_val = round(math.sin(theta), 6)
        if abs(s_val) < _EPS_AMP:
            s_val = 0.0
        if s_val not in amp_to_idx:
            amp_to_idx[s_val] = len(unique_amps)
            unique_amps.append(s_val)
        schedule.append(amp_to_idx[s_val])
        phase_vals.append(s_val)
        deg = round(360.0 * k / total_frames)
        freq_prefix = f"{frequency_hz:,.0f}Hz " if frequency_hz is not None else ""
        phase_lbls.append(f"{freq_prefix}\u03c6={deg:3d}\u00b0 ({s_val:+.2f})")

    mod_key = modulate_scalars.strip().lower()
    s_abs_max = max(float(np.max(np.abs(surf_s0))), 1e-12)
    if mod_key == "signed":
        eff_cmap = cmap if cmap is not None else "coolwarm"
        eff_clim = clim if clim is not None else (-s_abs_max, s_abs_max)
    elif mod_key == "magnitude":
        eff_cmap = cmap if cmap is not None else "turbo"
        eff_clim = clim if clim is not None else (0.0, s_abs_max)
    elif mod_key == "static":
        eff_cmap = cmap if cmap is not None else "turbo"
        eff_clim = clim if clim is not None else (float(np.min(surf_s0)), float(np.max(surf_s0)))
    else:
        msg = f"modulate_scalars must be 'signed', 'magnitude', or 'static', got {modulate_scalars!r}"
        raise ValueError(msg)

    cbar_lbl = scalar_bar_title if scalar_bar_title is not None else default_cbar
    prepared_states: list[PreparedSurface] = []
    for amp in unique_amps:
        pts_t = np.ascontiguousarray(base_pts + (eff_scale * amp) * surf_mode, dtype=np.float64)
        if mod_key == "signed":
            sc_t = np.ascontiguousarray(amp * surf_s0, dtype=np.float64)
        elif mod_key == "magnitude":
            sc_t = np.ascontiguousarray(abs(amp) * np.abs(surf_s0), dtype=np.float64)
        else:
            sc_t = surf_s0
        prepared_states.append(
            PreparedSurface(
                points=pts_t,
                triangles=tris,
                point_scalars=sc_t,
                tri_scalars=None,
                tri_mask=None,
                scalar_name=cbar_lbl,
            )
        )

    return render_animated_svg(
        prepared_states,
        frame_schedule=schedule,
        duration=duration,
        cmap=eff_cmap,
        n_bands=n_bands,
        clim=eff_clim,
        camera_position=camera_position,
        title=title,
        scalar_bar_title=cbar_lbl,
        phase_values=phase_vals,
        phase_labels=phase_lbls,
        show_phase_hud=show_phase_hud,
        compact=compact,
        **kwargs,
    )


def save_mode_animation(
    dataset: Any,  # noqa: ANN401
    path: Path | str,
    mode: str | NDArray[Any],
    **kwargs: Any,  # noqa: ANN401
) -> Path:
    """Render a 3D vibration mode shape to a compact pure-SMIL animated SVG file at *path*."""
    return animate_mode_shape(dataset, mode, **kwargs).save(path)


__all__ = [
    "AnimatedVectorGraphic",
    "animate_mode_shape",
    "render",
    "render_animated_svg",
    "save_animated_svg",
    "save_mode_animation",
]
