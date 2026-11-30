# Benchmarks

`benchmark-examples.py` benchmarks `pyvista-vector` against VTK's `GL2PS` vector
exporter (`Plotter.save_graphic`) across `pyvista.examples` datasets, recording
mesh cell count, SVG/PDF output file sizes, size reduction ratios, and export
wall-clock times.

`generate_gallery_plots.py` renders the showcase images in `doc/images/` using
real `pyvista.examples` datasets (`Mount St. Helens`, `Notch Stress`, `Stanford
Bunny`, `Stanford Dragon`, `Gear`, `Random Hills`, and `Hex Beam`).
