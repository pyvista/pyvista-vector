"""Benchmark pyvista-vector vs VTK GL2PS across pyvista.examples datasets."""

from __future__ import annotations

from pathlib import Path
import tempfile
import time

import pandas as pd
import pyvista as pv
from pyvista import examples
from tqdm import tqdm

import pyvista_vector as pvvec

pv.OFF_SCREEN = True

BENCHMARK_CASES = [
    ("random_hills", examples.load_random_hills),
    ("hexbeam", examples.load_hexbeam),
    ("tetbeam", examples.load_tetbeam),
    ("airplane", examples.load_airplane),
    ("uniform_wavelet", examples.load_uniform),
    ("notch_stress", examples.download_notch_stress),
    ("bunny", examples.download_bunny),
    ("st_helens", lambda: examples.download_st_helens().warp_by_scalar()),
    ("dragon", examples.download_dragon),
]


def run_benchmarks() -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for name, loader in tqdm(BENCHMARK_CASES, desc="Benchmarking"):
            ds = loader()
            surf = ds if isinstance(ds, pv.PolyData) else ds.extract_surface(algorithm="dataset_surface")
            n_tris = surf.triangulate().n_cells

            pvvec_pdf = tmp_dir / f"{name}_pvvec.pdf"
            pvvec_svg = tmp_dir / f"{name}_pvvec.svg"
            # Warmup + timed run
            pvvec.save_pdf(ds, pvvec_pdf, cmap="viridis", n_bands=12)
            t0 = time.perf_counter()
            n_rep = 3
            for _ in range(n_rep):
                g = pvvec.render(ds, cmap="viridis", n_bands=12)
                g.save(pvvec_pdf)
                g.save(pvvec_svg)
            pvvec_ms = (time.perf_counter() - t0) * 1000.0 / n_rep

            gl2ps_pdf = tmp_dir / f"{name}_gl2ps.pdf"
            t1 = time.perf_counter()
            pl = pv.Plotter(off_screen=True, window_size=(720, 540))
            pl.add_mesh(ds, cmap="viridis", n_colors=12, smooth_shading=False)
            pl.save_graphic(gl2ps_pdf)
            pl.close()
            gl2ps_ms = (time.perf_counter() - t1) * 1000.0

            pv_kb = pvvec_pdf.stat().st_size / 1024.0
            gl_kb = gl2ps_pdf.stat().st_size / 1024.0
            rows.append(
                {
                    "dataset": name,
                    "triangles": n_tris,
                    "pvvec_svg_kb": round(pvvec_svg.stat().st_size / 1024.0, 1),
                    "pvvec_pdf_kb": round(pv_kb, 1),
                    "gl2ps_pdf_kb": round(gl_kb, 1),
                    "size_reduction_x": round(gl_kb / max(pv_kb, 0.1), 1),
                    "pvvec_ms": round(pvvec_ms, 1),
                    "gl2ps_ms": round(gl2ps_ms, 1),
                    "speedup_x": round(gl2ps_ms / max(pvvec_ms, 0.1), 2),
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = run_benchmarks()
    print(df.to_string(index=False))
