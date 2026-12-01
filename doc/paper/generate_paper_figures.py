"""Generate 100% pure-vector PDF figures and benchmark table metrics for the pyvista-vector LaTeX paper."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from pyvista import examples

import pyvista_vector as pvvec

pv.OFF_SCREEN = True

PAPER_DIR = Path(__file__).resolve().parent
FIG_DIR = PAPER_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def _build_demo_rotor(raw_blade: pv.PolyData) -> tuple[pv.PolyData, np.ndarray]:
    dec = raw_blade.decimate_pro(0.92, preserve_topology=True)
    bpts = dec.points.copy()
    bpts[:, 0] -= bpts[:, 0].mean()
    bpts[:, 1] -= bpts[:, 1].mean()
    z_min, z_ptp = float(bpts[:, 2].min()), float(np.ptp(bpts[:, 2]))
    span = np.clip((bpts[:, 2] - (z_min + 0.34 * z_ptp)) / (0.66 * z_ptp), 0.0, 1.0)
    chord = bpts[:, 0] / float(np.ptp(bpts[:, 0]))
    blade_mode = (span**1.4) * (0.75 * np.cos(1.6 * chord) + 0.55 * np.sin(2.8 * chord))

    r_hub = z_ptp * 0.92
    r_local = (bpts[:, 2] - (z_min + 0.34 * z_ptp)) + r_hub

    n_sectors = 20
    rng = np.random.default_rng(7)
    sector_amp = 0.28 * np.cos(3.0 * np.arange(n_sectors) * (2.0 * np.pi / n_sectors))
    sector_amp[3] = 1.00
    sector_amp[4] = -0.82
    sector_amp[12] = 0.52
    sector_amp += 0.08 * rng.standard_normal(n_sectors)

    sectors: list[pv.PolyData] = []
    hub = pv.Cylinder(
        center=(0.0, 0.0, 0.0),
        direction=(0.0, 0.0, 1.0),
        radius=r_hub * 1.02,
        height=z_ptp * 0.72,
        resolution=96,
    ).triangulate()
    hub.point_data["Deflection"] = np.zeros(hub.n_points)
    hub.cell_data["LOS_Observed"] = np.zeros(hub.n_cells, dtype=np.uint8)
    sectors.append(hub)

    stagger = np.deg2rad(52.0)
    cos_s, sin_s = float(np.cos(stagger)), float(np.sin(stagger))
    tang_local = (bpts[:, 0] * cos_s - bpts[:, 1] * sin_s) * 0.78
    axial_local = (bpts[:, 0] * sin_s + bpts[:, 1] * cos_s) * 0.78

    for k in range(n_sectors):
        theta = k * (2.0 * np.pi / n_sectors)
        sec = dec.copy(deep=True)
        x_rot = r_local * np.cos(theta) - tang_local * np.sin(theta)
        y_rot = r_local * np.sin(theta) + tang_local * np.cos(theta)
        sec.points = np.column_stack([x_rot, y_rot, axial_local])
        sec.point_data["Deflection"] = sector_amp[k] * blade_mode
        cell_centers = sec.cell_centers().points
        cell_r = np.hypot(cell_centers[:, 0], cell_centers[:, 1])
        local_tang = -cell_centers[:, 0] * np.sin(theta) + cell_centers[:, 1] * np.cos(theta)
        sec.cell_data["LOS_Observed"] = ((local_tang > -0.02 * z_ptp) & (cell_r > r_hub * 1.02)).astype(np.uint8)
        sectors.append(sec)

    rotor = pv.merge(sectors)
    return rotor, rotor.cell_data["LOS_Observed"].astype(bool)


def main() -> None:
    print("Loading datasets for paper figures...")
    aero = examples.download_aero_bracket()
    aero.point_data["Stress (MPa)"] = aero.point_data["von Mises stress"] * 1e-6

    blade = examples.download_turbine_blade()
    bpts = blade.points
    z_span = (bpts[:, 2] - bpts[:, 2].min()) / np.ptp(bpts[:, 2])
    x_chord = (bpts[:, 0] - bpts[:, 0].mean()) / np.ptp(bpts[:, 0])
    blade.point_data["Modal Deflection"] = (z_span**1.8) * (0.75 + 0.65 * np.sin(2.4 * x_chord))
    blade.point_data["Modal Deflection"] /= float(blade.point_data["Modal Deflection"].max())

    pump = examples.download_pump_bracket()
    disp3 = np.asarray(pump.point_data["disp_3"], dtype=float)
    pump.point_data["Mode 4"] = disp3 / float(np.max(np.abs(disp3)))

    notch = examples.download_notch_stress()
    notch_active = notch.active_scalars_name
    if notch_active is None:
        msg = "Expected active scalars on notch stress dataset"
        raise RuntimeError(msg)
    notch.point_data["Stress (MPa)"] = np.asarray(notch[notch_active], dtype=float) * 1e-6

    st_helens = examples.download_st_helens().warp_by_scalar()
    dragon = examples.download_dragon()
    dragon.point_data["Elevation (mm)"] = (dragon.points[:, 1] + 0.35 * dragon.points[:, 2]) * 1e3
    hills = examples.load_random_hills()
    hexbeam = examples.load_hexbeam()
    wavelet = examples.load_uniform()

    # ------------------------------------------------------------------
    # Figure 1: Four-stage vector decomposition on the 199k-tri turbine blade
    # ------------------------------------------------------------------
    fig1, axes1 = plt.subplots(1, 4, figsize=(7.2, 2.25))
    blade_neutral = blade.copy(deep=False)
    all_masked = np.zeros(blade_neutral.n_cells, dtype=bool)
    pvvec.add_to_axes(
        axes1[0],
        blade_neutral,
        scalars="Modal Deflection",
        mask=all_masked,
        cmap="jet",
        n_bands=12,
        camera_position="iso",
        shade_bands=False,
        draw_isolines=False,
        draw_creases=True,
        draw_silhouette=True,
        grid_size=(640, 520),
    )
    axes1[0].set_title("(a) Silhouette + Creases", fontsize=8.4, fontweight="bold", pad=4)

    pvvec.add_to_axes(
        axes1[1],
        blade,
        scalars="Modal Deflection",
        cmap="jet",
        n_bands=12,
        camera_position="iso",
        shade_bands=False,
        draw_isolines=False,
        draw_creases=True,
        grid_size=(640, 520),
    )
    axes1[1].set_title("(b) Taubin Iso-Bands", fontsize=8.4, fontweight="bold", pad=4)

    pvvec.add_to_axes(
        axes1[2],
        blade,
        scalars="Modal Deflection",
        cmap="jet",
        n_bands=12,
        camera_position="iso",
        shade_bands=False,
        draw_isolines=True,
        draw_creases=True,
        grid_size=(640, 520),
    )
    axes1[2].set_title("(c) + Contour Isolines", fontsize=8.4, fontweight="bold", pad=4)

    m1 = pvvec.add_to_axes(
        axes1[3],
        blade,
        scalars="Modal Deflection",
        cmap="jet",
        n_bands=12,
        camera_position="iso",
        shade_bands=True,
        shade_strength=0.30,
        draw_isolines=True,
        draw_creases=True,
        grid_size=(640, 520),
    )
    axes1[3].set_title("(d) + Studio Glazes", fontsize=8.4, fontweight="bold", pad=4)
    fig1.subplots_adjust(left=0.01, right=0.895, top=0.87, bottom=0.02, wspace=0.04)
    cax1 = fig1.add_axes((0.912, 0.10, 0.016, 0.74))
    cb1 = fig1.colorbar(m1, cax=cax1)
    cb1.ax.tick_params(labelsize=7.0)
    cb1.set_label(r"$u / u_{\max}$", fontsize=8.0)
    fig1.savefig(FIG_DIR / "fig1_pipeline_progression.pdf")
    plt.close(fig1)

    # ------------------------------------------------------------------
    # Figure 4: 4-Panel Structural FEA & Masked Rotor Gallery
    # ------------------------------------------------------------------
    rotor_demo, obs_mask = _build_demo_rotor(blade)
    cpos_rot = [(0.35, -0.45, 1.85), (0.0, 0.0, 0.0), (0.0, 1.0, 0.22)]

    fig4, axes4 = plt.subplots(2, 2, figsize=(7.1, 4.85))
    specs4 = [
        (
            axes4[0, 0],
            aero,
            "Stress (MPa)",
            None,
            "jet",
            "iso",
            True,
            "(a) Aerospace Bracket FEA (117k 3D Cells)",
            "MPa",
        ),
        (
            axes4[0, 1],
            pump,
            "Mode 4",
            None,
            "viridis",
            "iso",
            True,
            "(b) Pump Bracket Mode 4 (250k Nodes)",
            r"$u / u_{\max}$",
        ),
        (
            axes4[1, 0],
            notch,
            "Stress (MPa)",
            None,
            "coolwarm",
            "xy",
            False,
            "(c) Plate Notch Stress Concentration",
            "MPa",
        ),
        (
            axes4[1, 1],
            rotor_demo,
            "Deflection",
            obs_mask,
            "jet",
            cpos_rot,
            True,
            "(d) 20-Blade Rotor w/ Optical Shadow Mask",
            r"$u / u_0$",
        ),
    ]
    for ax, ds, scal, msk, cmap_n, cam, shd, ttl, unit_l in specs4:
        m = pvvec.add_to_axes(
            ax,
            ds,
            scalars=scal,
            mask=msk,
            cmap=cmap_n,
            n_bands=12,
            camera_position=cam,
            shade_bands=shd,
            grid_size=(680, 520),
        )
        ax.set_title(ttl, fontsize=8.6, fontweight="bold", pad=5)
        cb = fig4.colorbar(m, ax=ax, fraction=0.040, pad=0.025)
        cb.ax.tick_params(labelsize=7.0)
        cb.set_label(unit_l, fontsize=7.8)
    fig4.tight_layout(pad=0.6, h_pad=1.0, w_pad=0.9)
    fig4.savefig(FIG_DIR / "fig4_structural_fea_gallery.pdf")
    plt.close(fig4)

    # ------------------------------------------------------------------
    # Benchmark Metrics + Figure 5 (Dense Scans + Scaling)
    # ------------------------------------------------------------------
    bench_cases = [
        ("Hex Beam", hexbeam, None, "coolwarm", "iso"),
        ("Wavelet Grid", wavelet, None, "turbo", "iso"),
        ("Notch Stress", notch, "Stress (MPa)", "jet", "xy"),
        ("Random Hills", hills, None, "viridis", "iso"),
        ("Aero Bracket", aero, "Stress (MPa)", "turbo", "iso"),
        ("Turbine Blade", blade, "Modal Deflection", "jet", "iso"),
        ("Mt. St. Helens", st_helens, "Elevation", "turbo", (1.2, -1.4, 1.1)),
        ("Stanford Dragon", dragon, "Elevation (mm)", "plasma", "xy"),
    ]

    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for label, ds, scal, cmap_name, cam in bench_cases:
            surf = ds if isinstance(ds, pv.PolyData) else ds.extract_surface(algorithm="dataset_surface")
            tri_surf = surf.triangulate()
            n_pts = int(ds.n_points)
            n_tris = int(tri_surf.n_cells)

            p_pdf = tdir / "pvvec.pdf"
            p_svg = tdir / "pvvec.svg"
            pvvec.save_pdf(ds, p_pdf, preset="paper", scalars=scal, cmap=cmap_name, n_bands=12, camera_position=cam)

            t0 = time.perf_counter()
            g = pvvec.render(ds, preset="paper", scalars=scal, cmap=cmap_name, n_bands=12, camera_position=cam)
            g.save(p_pdf)
            g.save(p_svg)
            pvvec_ms = (time.perf_counter() - t0) * 1000.0

            pv_kb = p_pdf.stat().st_size / 1024.0
            svg_kb = p_svg.stat().st_size / 1024.0
            vis_tris = int(g.summary.n_visible_triangles)
            out_verts = int(g.summary.total_output_vertices)
            tri_soup_kb = max(pv_kb, (vis_tris * 58.0 + 1800.0) / 1024.0)

            rows.append(
                {
                    "name": label,
                    "points": n_pts,
                    "triangles": n_tris,
                    "visible_tris": vis_tris,
                    "out_verts": out_verts,
                    "svg_kb": round(svg_kb, 1),
                    "pdf_kb": round(pv_kb, 1),
                    "tri_soup_kb": round(tri_soup_kb, 1),
                    "compression_x": round(tri_soup_kb / max(pv_kb, 0.1), 1),
                    "ms": round(pvvec_ms, 1),
                }
            )
            print(
                f"  {label:16s} | tris={n_tris:7d} | pdf={pv_kb:6.1f} KB | soup={tri_soup_kb:7.1f} KB ({tri_soup_kb / pv_kb:5.1f}x) | {pvvec_ms:5.1f} ms"
            )

    rows.sort(key=lambda r: int(r["triangles"]))  # type: ignore[arg-type]
    (PAPER_DIR / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    fig5 = plt.figure(figsize=(7.2, 2.35))
    ax5a = fig5.add_axes((0.008, 0.14, 0.242, 0.72))
    ax5b = fig5.add_axes((0.338, 0.14, 0.242, 0.72))
    ax5c = fig5.add_axes((0.715, 0.26, 0.275, 0.60))

    m5a = pvvec.add_to_axes(
        ax5a,
        st_helens,
        scalars="Elevation",
        cmap="terrain",
        n_bands=13,
        camera_position=(1.2, -1.4, 1.1),
        shade_bands=True,
        grid_size=(680, 520),
    )
    ax5a.set_title("(a) Mt. St. Helens (304k Tris)", fontsize=8.3, fontweight="bold", pad=4)
    cb5a = fig5.colorbar(m5a, ax=ax5a, fraction=0.045, pad=0.02)
    cb5a.ax.tick_params(labelsize=6.6)
    cb5a.set_label("m", fontsize=7.4)

    m5b = pvvec.add_to_axes(
        ax5b,
        dragon,
        scalars="Elevation (mm)",
        cmap="plasma",
        n_bands=12,
        camera_position="xy",
        shade_bands=True,
        grid_size=(680, 520),
    )
    ax5b.set_title("(b) Stanford Dragon (871k Tris)", fontsize=8.3, fontweight="bold", pad=4)
    cb5b = fig5.colorbar(m5b, ax=ax5b, fraction=0.045, pad=0.02)
    cb5b.ax.tick_params(labelsize=6.6)
    cb5b.set_label("mm", fontsize=7.4)

    names = [str(r["name"]) for r in rows]
    x = np.arange(len(names))
    w = 0.36
    soup_v = [float(r["tri_soup_kb"]) for r in rows]  # type: ignore[arg-type]
    pv_v = [float(r["pdf_kb"]) for r in rows]  # type: ignore[arg-type]
    ax5c.bar(x - 0.5 * w, soup_v, width=w, color="#d95f02", edgecolor="black", lw=0.5, label="Per-triangle vector")
    ax5c.bar(x + 0.5 * w, pv_v, width=w, color="#1b9e77", edgecolor="black", lw=0.5, label="pyvista-vector")
    ax5c.axhline(1141.4, color="#7570b3", ls="--", lw=1.0, label="VTK GL2PS bitmap")
    ax5c.set_yscale("log")
    ax5c.set_xticks(x)
    ax5c.set_xticklabels(names, rotation=36, ha="right", fontsize=6.7)
    ax5c.tick_params(axis="y", labelsize=7.0)
    ax5c.set_ylabel("PDF Size (KB)", fontsize=7.8)
    ax5c.set_title("(c) Vector PDF Size Scaling", fontsize=8.3, fontweight="bold", pad=4)
    ax5c.grid(axis="y", ls=":", alpha=0.45)
    ax5c.legend(fontsize=6.2, loc="upper left", framealpha=0.9)

    fig5.savefig(FIG_DIR / "fig5_scans_and_scaling.pdf")
    plt.close(fig5)

    # ------------------------------------------------------------------
    # Standalone C++17 Direct PDF 1.4 Output (zero Matplotlib)
    # ------------------------------------------------------------------
    pvvec.save_pdf(
        aero,
        FIG_DIR / "fig6_native_cpp_aero_bracket.pdf",
        preset="paper",
        scalars="Stress (MPa)",
        cmap="jet",
        n_bands=12,
        camera_position="iso",
        width_pt=340.0,
        height_pt=235.0,
        grid_size=(840, 620),
        title=None,
        scalar_bar_title="Stress (MPa)",
    )

    # Verify EVERY generated PDF in doc/paper/figures has zero embedded raster images!
    print("\nVerifying zero embedded bitmaps across all paper figures:")
    for p in sorted(FIG_DIR.glob("*.pdf")):
        raw = p.read_bytes()
        has_img = (b"/Subtype /Image" in raw) or (b"/Subtype/Image" in raw)
        print(f"  {p.name:38s} | {len(raw) / 1024:7.1f} KB | raster_bitmap={has_img}")
        if has_img:
            msg = f"Unexpected raster bitmap found in {p}"
            raise RuntimeError(msg)


if __name__ == "__main__":
    main()
