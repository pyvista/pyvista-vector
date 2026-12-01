pyvista-vector
==============

|pypi| |ci| |cpp| |mit|

.. |pypi| image:: https://img.shields.io/pypi/v/pyvista-vector.svg?logo=python&logoColor=white
   :target: https://pypi.org/project/pyvista-vector/
.. |ci| image:: https://github.com/pyvista/pyvista-vector/actions/workflows/ci_cd.yml/badge.svg
   :target: https://github.com/pyvista/pyvista-vector/actions/workflows/ci_cd.yml
.. |cpp| image:: https://github.com/pyvista/pyvista-vector/actions/workflows/cpp.yml/badge.svg
   :target: https://github.com/pyvista/pyvista-vector/actions/workflows/cpp.yml
.. |mit| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/license/mit/


Export 3D `PyVista <https://docs.pyvista.org>`_ meshes and scalar contours to
compact, publication-grade **pure-vector SVG and PDF** files, backed by a
**zero-dependency C++17 core** exposing a stable **C89 ABI**.

.. figure:: doc/images/gallery_showcase.png
   :alt: Pure-Vector 2D Contours from 3D PyVista Example Datasets

   Six ``pyvista.examples`` meshes rendered into pure-vector iso-band contours,
   clipped silhouettes, and feature creases by ``pyvista-vector``.


Why ``pyvista-vector``?
-----------------------

Exporting 3D finite element and scientific meshes to scalable 2D vector graphics
(``.svg`` / ``.pdf``) traditionally fails in one of two ways:

1. **Bitmap fallback (VTK 9 OpenGL2 GL2PS):** ``Plotter.save_graphic("fig.pdf")``
   rasterizes 3D ``vtkPolyDataMapper`` actors into an embedded ``/Image`` bitmap
   (~1.1 MB at ``720x540``), losing crispness when zoomed in papers or slides.
2. **Per-triangle vector soup (legacy GL2PS / ``Poly3DCollection``):** Emitting
   one 2D polygon per visible 3D mesh face produces **5–50+ MB PDFs** covered in
   anti-aliasing conflation seams that stall PDF viewers.

``pyvista-vector`` decouples **3D hidden-surface removal** from **2D vector
iso-banding** inside a multi-threaded C++17 engine (``libpvvec``):

* **Screen-space scalar + depth + mask Z-buffering:** Resolves exact 3D occlusion
  across millions of triangles in milliseconds, with depth-cliff guards that
  prevent foreground/background scalar bleed.
* **Crisscross marching-triangles + half-edge ring stitching:** Extracts closed,
  topological 2D iso-band compound rings (``O(n_bands)`` paths total) and
  simplifies them via Ramer–Douglas–Peucker.
* **2x-supersampled silhouette clip masks + 3D crease strokes:** Clips iso-bands
  against exact ``evenodd`` outer and through-hole silhouettes while overlaying
  visibility-tested dihedral feature creases and occlusion horizons.
* **Zero-dependency native SVG 1.1 & PDF 1.4 writers:** Emits standalone ``.svg``
  and ``.pdf`` files directly from C++ without Cairo, VTK, zlib, or Matplotlib.


Benchmarks on ``pyvista.examples`` Datasets
-------------------------------------------

.. figure:: doc/images/benchmark_gl2ps_comparison.png
   :alt: Vector PDF File Size Comparison Across pyvista.examples

   Output PDF size across ``pyvista.examples`` datasets up to 871,414 triangles.

+--------------------+-----------+------------------------+----------------------+-------------------------+
| Dataset            | Triangles | ``pyvista-vector`` PDF | Per-Triangle Vector  | VTK ``save_graphic``    |
+====================+===========+========================+======================+=========================+
| ``Notch Stress``   | 5,044     | **20.3 KB** (vector)   | 119.3 KB (5.9x)      | 1,141 KB (bitmap)       |
+--------------------+-----------+------------------------+----------------------+-------------------------+
| ``Random Hills``   | 19,602    | **94.4 KB** (vector)   | 896.3 KB (9.5x)      | 1,141 KB (bitmap)       |
+--------------------+-----------+------------------------+----------------------+-------------------------+
| ``Stanford Bunny`` | 69,451    | **55.1 KB** (vector)   | 1,723 KB (31.3x)     | 1,141 KB (bitmap)       |
+--------------------+-----------+------------------------+----------------------+-------------------------+
| ``Mt. St. Helens`` | 303,832   | **124.1 KB** (vector)  | 4,603 KB (37.1x)     | 1,141 KB (bitmap)       |
+--------------------+-----------+------------------------+----------------------+-------------------------+
| ``Stanford Dragon``| 871,414   | **127.1 KB** (vector)  | 6,135 KB (48.3x)     | 1,141 KB (bitmap)       |
+--------------------+-----------+------------------------+----------------------+-------------------------+


Quick Start
-----------

.. code-block:: python

    from pyvista import examples
    import pyvista_vector as pvvec

    # Export any PyVista DataSet or MultiBlock directly to pure-vector PDF or SVG
    st_helens = examples.download_st_helens().warp_by_scalar()
    pvvec.save_pdf(
        st_helens,
        "st_helens.pdf",
        preset="paper",
        scalars="Elevation",
        cmap="turbo",
        n_bands=14,
        camera_position=(1.2, -1.4, 1.1),
        title="Mount St. Helens",
    )
    # Or directly through PyVista's registered writer dispatch:
    st_helens.save("st_helens.svg", scalars="Elevation", cmap="turbo", n_bands=14)


Real-Time Vector Graphics in ``Plotter`` & ``mesh.plot()``
----------------------------------------------------------

``pyvista-vector`` integrates with PyVista 0.48+'s plugin registries
(``pyvista.plotter_components``, ``pyvista.accessors``,
``pyvista.interactor_styles``, ``pyvista.themes``, ``pyvista.jupyter_backends``,
and ``pyvista.writers``) so you can preview the **exact publication vector
output in real time** inside any interactive ``pyvista.Plotter`` or
``mesh.plot()`` call as you orbit, pan, zoom, and tune contour bands:

.. figure:: doc/images/live_vector_mode_showcase.png
   :alt: Real-Time Interactive Vector Graphics Inside pyvista.Plotter

   Live WYSIWYG vector graphics running directly inside ``pyvista.Plotter``,
   with instant ``m``-key A/B toggling against standard OpenGL.

.. code-block:: python

    import pyvista as pv
    from pyvista import examples
    import pyvista_vector  # registers Plotter methods, .vector_graphics accessor, and writers

    # 1. Enable/disable on any Plotter (matching pl.enable_ssao(), pl.enable_anti_aliasing(), etc.):
    pl = pv.Plotter()
    pl.add_mesh(examples.download_gears(), cmap="viridis")
    pl.enable_vector_graphics(preset="paper", n_bands=12)
    pl.show()  # Orbit/pan/zoom live in WYSIWYG vector graphics mode!

    # Export the exact framed camera view to publication PDF or SVG:
    pl.vector_graphics.save_pdf("gears_paper_figure.pdf")

    # 2. Or pass enable_vector_graphics=True directly to mesh.plot():
    examples.download_bunny().elevation().plot(
        cmap="cividis",
        enable_vector_graphics=True,
        vector_graphics_options={"preset": "paper", "n_bands": 11},
    )

Interactive hotkeys inside ``pl.show()``:

* ``m`` — Toggle live vectorized overlay ON / OFF (instant OpenGL A/B comparison)
* ``[`` / ``]`` — Decrease / increase discrete ``n_bands`` live
* ``l`` — Toggle pure-vector 3D studio-lighting glazes ON / OFF
* ``i`` — Toggle contour isolines ON / OFF
* ``k`` — Toggle sharp dihedral CAD creases ON / OFF
* ``E`` — Export ``pyvista_vector_figure.pdf`` and ``.svg`` of the exact view

.. figure:: doc/images/example_st_helens.svg
   :alt: Mount St. Helens pure-vector SVG

   Standalone pure-vector SVG emitted directly by the zero-dependency C++ core
   (127 KB from 303,832 triangles).

.. figure:: doc/images/example_dragon.svg
   :alt: Stanford Dragon pure-vector SVG

   871,414-triangle Stanford Dragon exported as a 202 KB pure-vector SVG.


Multi-Panel Matplotlib Integration
----------------------------------

Drop extracted C++ vector contours directly onto any Matplotlib ``Axes`` for
multi-panel journal and conference figures:

.. code-block:: python

    import matplotlib.pyplot as plt
    from pyvista import examples
    import pyvista_vector as pvvec

    notch = examples.download_notch_stress()
    gears = examples.download_gears()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.4))
    m1 = pvvec.add_to_axes(ax1, notch, cmap="jet", n_bands=11, camera_position="xy")
    m2 = pvvec.add_to_axes(ax2, gears, cmap="viridis", n_bands=11, camera_position="iso")
    fig.colorbar(m1, ax=ax1, fraction=0.042)
    fig.colorbar(m2, ax=ax2, fraction=0.042)
    fig.savefig("composite_figure.pdf")


Zero-Dependency C++ Core & C ABI
--------------------------------

The entire rendering engine lives in ``cpp/`` as standard C++17 with **zero
third-party dependencies** and exposes a pure C89 header,
``cpp/include/pvvec/pvvec.h``:

.. code-block:: bash

    cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

The Python wheel bundles ``libpvvec`` as an interpreter-independent
``py3-none-<platform>`` wheel loaded through ``ctypes``, matching the
architecture of `pyvista-zstd <https://github.com/pyvista/pyvista-zstd>`_:

+---------+---------------------------+
| OS      | Wheel Architectures       |
+=========+===========================+
| Linux   | ``x86_64``, ``aarch64``   |
+---------+---------------------------+
| macOS   | ``x86_64``, ``arm64``     |
+---------+---------------------------+
| Windows | ``AMD64``                 |
+---------+---------------------------+
| WASM    | ``emcmake`` (threads/off) |
+---------+---------------------------+


License
-------

MIT License. Copyright (c) 2026 The PyVista Developers.
