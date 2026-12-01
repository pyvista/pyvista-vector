Benchmarks
==========

``benchmarks/benchmark-examples.py`` compares ``pyvista-vector`` against VTK's
built-in ``GL2PS`` vector exporter (``pyvista.Plotter.save_graphic``) across
``pyvista.examples`` datasets, measuring:

1. **Output vector file size** (``.svg`` and ``.pdf``) as mesh triangle count
   scales from thousands to hundreds of thousands of faces.
2. **Wall-clock export time** on multi-core CPUs.
3. **Elimination of triangle-soup conflation seams** by emitting ``O(n_bands)``
   closed compound iso-band paths clipped to an exact silhouette mask rather
   than one polygon shard per visible triangle.

.. figure:: ../images/benchmark_gl2ps_comparison.png
   :alt: Vector PDF File Size Comparison Across pyvista.examples

   Output PDF size and end-to-end C++ render time across ``pyvista.examples``
   datasets up to 871,414 triangles.
