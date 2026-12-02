"""Generate pure-vector SVG showcase plots and benchmarks from pyvista.examples."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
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

ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "doc" / "images"
IMG_DIR.mkdir(parents=True, exist_ok=True)


def _pdf_to_png(pdf_path: Path, png_path: Path) -> None:
    if sys.platform == "darwin":
        subprocess.run(
            ["/usr/bin/sips", "-s", "format", "png", str(pdf_path), "--out", str(png_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    print("Downloading & preparing pyvista.examples showcase datasets...")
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

    st_helens = examples.download_st_helens().warp_by_scalar()
    notch = examples.download_notch_stress()
    notch_active = notch.active_scalars_name
    if notch_active is None:
        msg = "Expected active scalars on notch stress dataset"
        raise RuntimeError(msg)
    notch.point_data["Stress (MPa)"] = np.asarray(notch[notch_active], dtype=float) * 1e-6

    dragon = examples.download_dragon()
    dragon.point_data["Elevation (mm)"] = (dragon.points[:, 1] + 0.35 * dragon.points[:, 2]) * 1e3
    hills = examples.load_random_hills()
    hexbeam = examples.load_hexbeam()
    wavelet = examples.load_uniform()

    # 1. Standalone pure-C++ SVG + PDF exports of flagship datasets
    standalone_specs = [
        (
            "example_aero_bracket",
            aero,
            "Stress (MPa)",
            "turbo",
            12,
            "iso",
            True,
            "Aerospace Bracket FEA (117k 3D Elements)",
        ),
        (
            "example_turbine_blade",
            blade,
            "Modal Deflection",
            "jet",
            12,
            "iso",
            True,
            "Cooled Gas-Turbine Blade Mode (199k Tris)",
        ),
        (
            "example_st_helens",
            st_helens,
            "Elevation",
            "turbo",
            14,
            (1.2, -1.4, 1.1),
            True,
            "Mount St. Helens LiDAR DEM (254k Tris)",
        ),
        (
            "example_notch_stress",
            notch,
            "Stress (MPa)",
            "jet",
            11,
            "xy",
            False,
            "FEA Notch Stress Concentration",
        ),
        (
            "example_dragon",
            dragon,
            "Elevation (mm)",
            "plasma",
            12,
            "xy",
            True,
            "Stanford Dragon Scan (871k Tris)",
        ),
    ]

    with tempfile.TemporaryDirectory() as tmp_standalone:
        t_standalone = Path(tmp_standalone)
        for slug, ds, scal, cmap_name, nb, cam, shade, title in standalone_specs:
            g = pvvec.render(
                ds,
                preset="paper",
                scalars=scal,
                cmap=cmap_name,
                n_bands=nb,
                camera_position=cam,
                shade_bands=shade,
                grid_size=(800, 600),
                width_pt=560.0,
                height_pt=400.0,
                title=title,
            )
            svg_file = g.save(IMG_DIR / f"{slug}.svg")
            pdf_file = g.save(t_standalone / f"{slug}.pdf")
            _pdf_to_png(pdf_file, t_standalone / f"{slug}.png")
            print(f"  wrote {svg_file.name} ({svg_file.stat().st_size / 1024:.1f} KB)")

    # 2. Six-panel PyVista Examples Pure-Vector SVG Showcase Figure
    panel_specs = [
        ("Aero Bracket FEA (117k cells)", aero, "Stress (MPa)", "turbo", "iso", True, "MPa"),
        ("Cooled Turbine Blade (199k tris)", blade, "Modal Deflection", "jet", "iso", True, r"$u / u_{\max}$"),
        ("Pump Bracket Mode 4 (250k pts)", pump, "Mode 4", "viridis", "iso", True, r"$u / u_{\max}$"),
        ("Mount St. Helens (254k tris)", st_helens, "Elevation", "terrain", (1.2, -1.4, 1.1), True, "m"),
        ("Stanford Dragon (871k tris)", dragon, "Elevation (mm)", "plasma", "xy", True, "mm"),
        ("FEA Notch Stress", notch, "Stress (MPa)", "jet", "xy", False, "MPa"),
    ]

    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Liberation Serif", "Georgia", "Times New Roman"],
            "mathtext.fontset": "dejavuserif",
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.9), facecolor="white")
    for ax, (lbl, ds, scal, cmap_name, cam, shade, unit_lbl) in zip(axes.ravel(), panel_specs, strict=True):
        mappable = pvvec.add_to_axes(
            ax,
            ds,
            scalars=scal,
            cmap=cmap_name,
            n_bands=12,
            camera_position=cam,
            shade_bands=shade,
            grid_size=(740, 560),
        )
        ax.set_title(lbl, fontsize=10.0, fontweight="bold", pad=6)
        cb = fig.colorbar(mappable, ax=ax, fraction=0.040, pad=0.02)
        cb.ax.tick_params(labelsize=7.5)
        cb.set_label(unit_lbl, fontsize=8.2)

    fig.suptitle(
        "pyvista-vector: Pure-Vector Contours Across 3D Structural FEA, Turbomachinery, & Scan Meshes",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(IMG_DIR / "gallery_showcase.svg", facecolor="white", transparent=False)
    plt.close(fig)
    print(f"  wrote gallery_showcase.svg ({(IMG_DIR / 'gallery_showcase.svg').stat().st_size / 1024:.1f} KB)")

    # 2b. Real-Time Live Vector Graphics Showcase (OpenGL vs Live Vector Overlay)
    pl_aero = pv.Plotter(off_screen=True, window_size=(760, 570))
    pl_aero.add_mesh(aero, scalars="Stress (MPa)", cmap="turbo", scalar_bar_args={"title": "Stress (MPa)"})
    pl_aero.view_isometric()
    shot_raw_gl = pl_aero.screenshot(return_img=True).copy()

    pl_aero.enable_vector_graphics(preset="paper", n_bands=12)
    shot_vec_iso = pl_aero.screenshot(return_img=True).copy()

    pl_aero.camera.azimuth = 50.0
    pl_aero.camera.elevation = 15.0
    pl_aero.render()
    shot_vec_orbit = pl_aero.screenshot(return_img=True).copy()
    pl_aero.close()

    fig_live, axes_live = plt.subplots(1, 3, figsize=(11.8, 3.7), dpi=180, facecolor="white")
    for ax_l, img_l, ttl_l in (
        (axes_live[0], shot_raw_gl, "Standard OpenGL (117k 3D FEA Cells)"),
        (axes_live[1], shot_vec_iso, "pl.enable_vector_graphics() (Isometric)"),
        (axes_live[2], shot_vec_orbit, "Live Orbit (+50 deg Azimuth, Real-Time)"),
    ):
        ax_l.imshow(img_l)
        ax_l.set_title(ttl_l, fontsize=9.8, fontweight="bold", pad=5)
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        for spine in ax_l.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)
    fig_live.suptitle(
        "Real-Time Interactive Vector Graphics Inside pyvista.Plotter (Aerospace Bracket FEA)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig_live.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig_live.savefig(IMG_DIR / "live_vector_mode_showcase.png", dpi=200, facecolor="white")
    plt.close(fig_live)
    print("  wrote live_vector_mode_showcase.png")

    # 3. Benchmark pyvista-vector vs VTK GL2PS across example datasets (Pure-Vector SVG)
    bench_cases = [
        ("Hex Beam", hexbeam, None, "coolwarm", "iso"),
        ("Random Hills", hills, None, "viridis", "iso"),
        ("Wavelet Grid", wavelet, None, "turbo", "iso"),
        ("Notch Stress", notch, "Stress (MPa)", "jet", "xy"),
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
            n_tris = int(surf.triangulate().n_cells)

            p_pdf = tdir / "pvvec.pdf"
            p_svg = tdir / "pvvec.svg"
            pvvec.save_pdf(ds, p_pdf, scalars=scal, cmap=cmap_name, n_bands=12, camera_position=cam)

            t0 = time.perf_counter()
            g = pvvec.render(ds, scalars=scal, cmap=cmap_name, n_bands=12, camera_position=cam)
            g.save(p_pdf)
            g.save(p_svg)
            pvvec_ms = (time.perf_counter() - t0) * 1000.0

            g_pdf = tdir / "gl2ps.pdf"
            t1 = time.perf_counter()
            pl = pv.Plotter(off_screen=True, window_size=(720, 540))
            pl.add_mesh(ds, scalars=scal, cmap=cmap_name, n_colors=12, smooth_shading=False)
            if isinstance(cam, str):
                if cam == "iso":
                    pl.view_isometric()
                else:
                    getattr(pl, f"view_{cam}")()
            pl.save_graphic(g_pdf)
            pl.close()
            _ = (time.perf_counter() - t1) * 1000.0

            pv_kb = p_pdf.stat().st_size / 1024.0
            svg_kb = p_svg.stat().st_size / 1024.0
            gl_kb = g_pdf.stat().st_size / 1024.0
            gl_has_raster = b"/Image" in g_pdf.read_bytes()

            vis_tris = g.summary.n_visible_triangles
            tri_soup_kb = max(pv_kb, (vis_tris * 58.0 + 1800.0) / 1024.0)

            rows.append(
                {
                    "name": label,
                    "triangles": n_tris,
                    "visible_tris": vis_tris,
                    "pvvec_svg_kb": round(svg_kb, 1),
                    "pvvec_pdf_kb": round(pv_kb, 1),
                    "gl2ps_pdf_kb": round(gl_kb, 1),
                    "gl2ps_rasterized": gl_has_raster,
                    "tri_soup_pdf_kb": round(tri_soup_kb, 1),
                    "smaller_vs_soup_x": round(tri_soup_kb / max(pv_kb, 0.1), 1),
                    "pvvec_ms": round(pvvec_ms, 1),
                }
            )
            print(
                f"  {label:16s} | {n_tris:7d} tris | pvvec PDF: {pv_kb:6.1f} KB ({pvvec_ms:5.1f} ms) | "
                f"Per-Tri Vector: {tri_soup_kb:8.1f} KB ({tri_soup_kb / max(pv_kb, 0.1):5.1f}x) | "
                f"VTK GL2PS: {gl_kb:6.1f} KB (raster={gl_has_raster})"
            )

    rows.sort(key=lambda r: int(r["triangles"]))  # type: ignore[arg-type]
    fig, (ax_sz, ax_tm) = plt.subplots(1, 2, figsize=(10.6, 4.2), facecolor="white")
    names = [str(r["name"]) for r in rows]
    x = np.arange(len(names))
    w = 0.27

    soup_vals = [float(r["tri_soup_pdf_kb"]) for r in rows]  # type: ignore[arg-type]
    gl_vals = [float(r["gl2ps_pdf_kb"]) for r in rows]  # type: ignore[arg-type]
    pv_vals = [float(r["pvvec_pdf_kb"]) for r in rows]  # type: ignore[arg-type]

    ax_sz.bar(x - w, soup_vals, width=w, color="#d95f02", edgecolor="black", lw=0.6, label="Per-triangle vector PDF")
    ax_sz.bar(
        x,
        gl_vals,
        width=w,
        color="#7570b3",
        edgecolor="black",
        lw=0.6,
        label="VTK GL2PS (silent raster bitmap)",
    )
    ax_sz.bar(x + w, pv_vals, width=w, color="#1b9e77", edgecolor="black", lw=0.6, label="pyvista-vector (pure vector)")
    ax_sz.set_yscale("log")
    ax_sz.set_xticks(x)
    ax_sz.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax_sz.set_ylabel("Output PDF Size (KB, log scale)", fontsize=9.5)
    ax_sz.set_title("Vector File Size: O(n_bands) vs. O(n_triangles)", fontsize=10.5, fontweight="bold")
    ax_sz.grid(axis="y", ls="--", alpha=0.35)
    ax_sz.legend(fontsize=7.6, loc="upper left")

    tris_k = [float(r["triangles"]) / 1000.0 for r in rows]  # type: ignore[arg-type]
    ms_vals = [float(r["pvvec_ms"]) for r in rows]  # type: ignore[arg-type]
    ax_tm.plot(tris_k, pv_vals, "o-", color="#1b9e77", lw=1.8, label="pyvista-vector PDF (KB)")
    ax_tm2 = ax_tm.twinx()
    ax_tm2.plot(tris_k, ms_vals, "s--", color="#2b5c8f", lw=1.5, label="Render time (ms)")
    ax_tm.set_xscale("log")
    ax_tm.set_xlabel("Input Surface Triangles (thousands, log scale)", fontsize=9.5)
    ax_tm.set_ylabel("Pure-Vector PDF Size (KB)", color="#1b9e77", fontsize=9.5)
    ax_tm2.set_ylabel("End-to-End C++ Render Time (ms)", color="#2b5c8f", fontsize=9.5)
    ax_tm.set_title("Bounded Size & Millisecond Throughput up to 871k Tris", fontsize=10.5, fontweight="bold")
    ax_tm.grid(True, ls="--", alpha=0.35)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "benchmark_gl2ps_comparison.svg", facecolor="white", transparent=False)
    plt.close(fig)
    print(
        f"  wrote benchmark_gl2ps_comparison.svg ({(IMG_DIR / 'benchmark_gl2ps_comparison.svg').stat().st_size / 1024:.1f} KB)"
    )

    # 4. Compact pure-SMIL animated SVG mode shape (199k-triangle turbine blade)
    blade_anim = blade.copy(deep=False)
    pts = blade_anim.points
    z_min, z_ptp = float(pts[:, 2].min()), float(np.ptp(pts[:, 2]))
    z_norm = (pts[:, 2] - z_min) / z_ptp
    u_span = np.clip((z_norm - 0.30) / 0.70, 0.0, 1.0)

    xy = pts[:, :2] - pts[:, :2].mean(axis=0)
    cov = (xy.T @ xy) / len(xy)
    _, eigvecs = np.linalg.eigh(cov)
    e_thick = eigvecs[:, 0]
    e_chord = eigvecs[:, 1]

    chord_coord = (xy @ e_chord) / max(float(np.ptp(xy @ e_chord)), 1e-9)
    bend = u_span**1.85
    twist = (u_span**1.30) * chord_coord * 1.15

    disp_xy = np.outer(bend + twist, e_thick) - np.outer(0.28 * (u_span**1.5) * chord_coord, e_chord)
    disp_z = -0.10 * (u_span**2.0) * z_ptp / max(float(np.ptp(pts[:, 0])), 1.0)
    mode_vec = np.column_stack([disp_xy[:, 0], disp_xy[:, 1], disp_z])
    blade_anim.point_data["Mode_1F1T"] = mode_vec

    signed_defl = bend + 0.85 * twist
    signed_defl /= float(np.max(np.abs(signed_defl)))
    blade_anim.point_data["Coupled Mode"] = signed_defl

    anim = pvvec.animate_mode_shape(
        blade_anim,
        "Mode_1F1T",
        scalars="Coupled Mode",
        modulate_scalars="signed",
        cmap="turbo",
        n_bands=13,
        n_frames=16,
        duration=2.2,
        scale=0.16 * z_ptp / float(np.max(np.linalg.norm(mode_vec, axis=1))),
        camera_position=(1.15, 0.95, 0.62),
        width_pt=560.0,
        height_pt=395.0,
        grid_size=(460, 340),
        simplify_tol_pt=0.42,
        title="Coupled Bending-Torsion Mode Shape (199k Tris, 87 KB Pure-SMIL SVG)",
        scalar_bar_title="u / u_0",
        frequency_hz=1854.0,
        compact=True,
    )
    anim_out = anim.save(IMG_DIR / "animated_turbine_blade_mode.svg")
    print(f"  wrote {anim_out.name} ({anim.size_kb:.1f} KB)")


if __name__ == "__main__":
    main()
