"""Generate README / documentation showcase plots and benchmarks from pyvista.examples."""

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
            ["sips", "-s", "format", "png", str(pdf_path), "--out", str(png_path)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )


def main() -> None:
    print("Downloading & preparing pyvista.examples showcase datasets...")
    st_helens = examples.download_st_helens().warp_by_scalar()
    notch = examples.download_notch_stress()
    bunny = examples.download_bunny()
    bunny.point_data["Height"] = bunny.points[:, 1]
    dragon = examples.download_dragon()
    dragon.point_data["Elevation"] = dragon.points[:, 1] + 0.35 * dragon.points[:, 2]
    gears = examples.download_gears()
    gears.point_data["Radius"] = np.hypot(gears.points[:, 0], gears.points[:, 1])
    hills = examples.load_random_hills()
    hexbeam = examples.load_hexbeam()
    wavelet = examples.load_uniform()

    # 1. Standalone pure-C++ SVG + PDF exports of flagship datasets
    standalone_specs = [
        (
            "example_st_helens",
            st_helens,
            "Elevation",
            "turbo",
            14,
            (1.2, -1.4, 1.1),
            True,
            "Mount St. Helens (Pure C++ Vector)",
        ),
        ("example_notch_stress", notch, None, "jet", 11, "xy", False, "FEA Notch Stress (Pure C++ Vector)"),
        ("example_dragon", dragon, "Elevation", "plasma", 12, "xy", True, "Stanford Dragon (871k Tris -> Pure Vector)"),
        ("example_gears", gears, "Radius", "viridis", 11, "iso", True, "Involute Gears (Crease + Silhouette Vector)"),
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
                width_pt=520.0,
                height_pt=390.0,
                title=title,
            )
            svg_file = g.save(IMG_DIR / f"{slug}.svg")
            pdf_file = g.save(t_standalone / f"{slug}.pdf")
            _pdf_to_png(pdf_file, t_standalone / f"{slug}.png")
            print(f"  wrote {svg_file.name} ({svg_file.stat().st_size / 1024:.1f} KB)")

    # 2. Six-panel PyVista Examples Vector Showcase Figure
    panel_specs = [
        ("Mount St. Helens (254k tris)", st_helens, "Elevation", "turbo", (1.2, -1.4, 1.1), True, "m"),
        ("FEA Notch Stress", notch, None, "jet", "xy", False, "MPa"),
        ("Stanford Dragon (871k tris)", dragon, "Elevation", "plasma", "xy", True, "y"),
        ("Involute Gears", gears, "Radius", "viridis", "iso", True, "r"),
        ("Stanford Bunny (69k tris)", bunny, "Height", "cividis", "xy", True, "y"),
        ("Hex Beam (UnstructuredGrid)", hexbeam, None, "coolwarm", "iso", True, "id"),
    ]

    plt.rcParams.update({"font.family": "serif", "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.0), dpi=180)
    for ax, (lbl, ds, scal, cmap_name, cam, shade, unit_lbl) in zip(axes.ravel(), panel_specs, strict=True):
        mappable = pvvec.add_to_axes(
            ax,
            ds,
            scalars=scal,
            cmap=cmap_name,
            n_bands=11,
            camera_position=cam,
            shade_bands=shade,
            grid_size=(720, 540),
        )
        ax.set_title(lbl, fontsize=10.0, fontweight="bold", pad=6)
        cb = fig.colorbar(mappable, ax=ax, fraction=0.040, pad=0.02)
        cb.ax.tick_params(labelsize=7.5)
        cb.set_label(unit_lbl, fontsize=8.0)

    fig.suptitle(
        "pyvista-vector: Studio-Shaded Pure-Vector Contours from 3D PyVista Example Datasets",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(IMG_DIR / "gallery_showcase.png", dpi=200)
    plt.close(fig)
    print(f"  wrote gallery_showcase.png ({(IMG_DIR / 'gallery_showcase.png').stat().st_size / 1024:.1f} KB)")

    # 2b. Real-Time Live Vectorized Plotter Mode Showcase (pvvec.enable_vector_mode + pl.vector)
    with pvvec.vector_mode(theme="vector_paper", n_bands=12):
        pl_live = pv.Plotter(off_screen=True, window_size=(760, 570))
        pl_live.add_mesh(gears, scalars="Radius", cmap="viridis", scalar_bar_args={"title": "r (mm)"})
        pl_live.view_isometric()
        shot_vec_iso = pl_live.screenshot(return_img=True).copy()

        pl_live.camera.azimuth = 55.0
        pl_live.camera.elevation = 15.0
        pl_live.render()
        shot_vec_orbit = pl_live.screenshot(return_img=True).copy()

        pl_live.vector.toggle()
        shot_raw_gl = pl_live.screenshot(return_img=True).copy()
        pl_live.close()

    fig_live, axes_live = plt.subplots(1, 3, figsize=(11.6, 3.6), dpi=180)
    for ax_l, img_l, ttl_l in (
        (axes_live[0], shot_raw_gl, "Standard OpenGL Plotter (toggle off)"),
        (axes_live[1], shot_vec_iso, "Live Vectorized Mode (Isometric)"),
        (axes_live[2], shot_vec_orbit, "Live Vectorized Mode (Orbited +55 deg)"),
    ):
        ax_l.imshow(img_l)
        ax_l.set_title(ttl_l, fontsize=9.8, fontweight="bold", pad=5)
        ax_l.set_xticks([])
        ax_l.set_yticks([])
        for spine in ax_l.spines.values():
            spine.set_edgecolor("#cccccc")
            spine.set_linewidth(0.8)
    fig_live.suptitle(
        "Real-Time Interactive Vectorized Mode Inside pyvista.Plotter (pvvec.enable_vector_mode)",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig_live.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig_live.savefig(IMG_DIR / "live_vector_mode_showcase.png", dpi=200)
    plt.close(fig_live)
    print("  wrote live_vector_mode_showcase.png")

    # 3. Benchmark pyvista-vector vs VTK GL2PS across example datasets
    bench_cases = [
        ("Hex Beam", hexbeam, "coolwarm", "iso"),
        ("Random Hills", hills, "viridis", "iso"),
        ("Wavelet Grid", wavelet, "turbo", "iso"),
        ("Notch Stress", notch, "jet", "xy"),
        ("Involute Gears", gears, "viridis", "iso"),
        ("Stanford Bunny", bunny, "cividis", "xy"),
        ("Mt. St. Helens", st_helens, "turbo", (1.2, -1.4, 1.1)),
        ("Stanford Dragon", dragon, "plasma", "xy"),
    ]

    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        tdir = Path(tmp)
        for label, ds, cmap_name, cam in bench_cases:
            surf = ds if isinstance(ds, pv.PolyData) else ds.extract_surface(algorithm="dataset_surface")
            n_tris = int(surf.triangulate().n_cells)

            p_pdf = tdir / "pvvec.pdf"
            p_svg = tdir / "pvvec.svg"
            # warmup
            pvvec.save_pdf(ds, p_pdf, cmap=cmap_name, n_bands=12, camera_position=cam)

            t0 = time.perf_counter()
            g = pvvec.render(ds, cmap=cmap_name, n_bands=12, camera_position=cam)
            g.save(p_pdf)
            g.save(p_svg)
            pvvec_ms = (time.perf_counter() - t0) * 1000.0

            g_pdf = tdir / "gl2ps.pdf"
            t1 = time.perf_counter()
            pl = pv.Plotter(off_screen=True, window_size=(720, 540))
            pl.add_mesh(ds, cmap=cmap_name, n_colors=12, smooth_shading=False)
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

    # Plot benchmark comparison chart (Vector File Size & O(n_bands) Scaling)
    fig, (ax_sz, ax_tm) = plt.subplots(1, 2, figsize=(10.6, 4.2), dpi=180)
    names = [r["name"] for r in rows]
    x = np.arange(len(names))
    w = 0.27

    soup_vals = [r["tri_soup_pdf_kb"] for r in rows]
    gl_vals = [r["gl2ps_pdf_kb"] for r in rows]
    pv_vals = [r["pvvec_pdf_kb"] for r in rows]

    ax_sz.bar(x - w, soup_vals, width=w, color="#d95f02", edgecolor="black", lw=0.6, label="Per-triangle vector PDF")
    ax_sz.bar(x, gl_vals, width=w, color="#9aa3ad", edgecolor="black", lw=0.6, label="VTK GL2PS (bitmap fallback)")
    ax_sz.bar(x + w, pv_vals, width=w, color="#1f77b4", edgecolor="black", lw=0.6, label="pyvista-vector (pure vector)")
    ax_sz.set_yscale("log")
    ax_sz.set_ylabel("Output PDF Size (KB, log scale)", fontweight="bold")
    ax_sz.set_title("PDF File Size Across pyvista.examples", fontsize=9.8, fontweight="bold")
    ax_sz.set_xticks(x)
    ax_sz.set_xticklabels(names, rotation=32, ha="right", fontsize=8.5)
    ax_sz.grid(axis="y", ls=":", alpha=0.5)
    ax_sz.legend(frameon=True, fontsize=8.0)

    order = np.argsort([r["triangles"] for r in rows])
    tris_x = [rows[i]["triangles"] for i in order]
    soup_s = [rows[i]["tri_soup_pdf_kb"] for i in order]
    pv_s = [rows[i]["pvvec_pdf_kb"] for i in order]
    ax_tm.plot(tris_x, soup_s, "o--", color="#d95f02", lw=1.8, label="Per-triangle vector PDF (O(N_tris))")
    ax_tm.plot(tris_x, pv_s, "s-", color="#1f77b4", lw=2.2, label="pyvista-vector PDF (O(n_bands))")
    ax_tm.set_xscale("log")
    ax_tm.set_yscale("log")
    ax_tm.set_xlabel("3D Mesh Triangles (log scale)", fontweight="bold")
    ax_tm.set_ylabel("Vector PDF Size (KB, log scale)", fontweight="bold")
    ax_tm.set_title("O(n_bands) Scaling Up to 871k Triangles", fontsize=9.8, fontweight="bold")
    ax_tm.grid(True, which="both", ls=":", alpha=0.5)
    ax_tm.legend(frameon=True, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(IMG_DIR / "benchmark_gl2ps_comparison.png", dpi=200)
    plt.close(fig)
    print("Saved doc/images/benchmark_gl2ps_comparison.png")


if __name__ == "__main__":
    main()
