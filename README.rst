pyvista-vector
==============

|paper| |pypi| |ci| |cpp| |mit|

.. |paper| image:: https://img.shields.io/badge/Technical_Paper-Download_Pure--Vector_PDF-16385C?logo=latex&logoColor=white
   :target: https://github.com/pyvista/pyvista-vector/raw/main/doc/paper/pyvista-vector-paper.pdf
.. |pypi| image:: https://img.shields.io/pypi/v/pyvista-vector.svg?logo=python&logoColor=white
   :target: https://pypi.org/project/pyvista-vector/
.. |ci| image:: https://github.com/pyvista/pyvista-vector/actions/workflows/ci_cd.yml/badge.svg
   :target: https://github.com/pyvista/pyvista-vector/actions/workflows/ci_cd.yml
.. |cpp| image:: https://github.com/pyvista/pyvista-vector/actions/workflows/cpp.yml/badge.svg
   :target: https://github.com/pyvista/pyvista-vector/actions/workflows/cpp.yml
.. |mit| image:: https://img.shields.io/badge/License-MIT-yellow.svg
   :target: https://opensource.org/license/mit/


Export 3D `PyVista <https://docs.pyvista.org>`_ meshes and scalar contours to
compact, publication-grade **pure-vector SVG and PDF** files — or preview them
**interactively in real time** inside ``pyvista.Plotter`` — backed by a
**zero-dependency C++17 core** exposing a stable **C89 ABI**.

**Technical Whitepaper (100% Pure-Vector LaTeX PDF):**
`Download pyvista-vector-paper.pdf (3.6 MB) <https://github.com/pyvista/pyvista-vector/raw/main/doc/paper/pyvista-vector-paper.pdf>`_
— covers the mathematical formulation, shared-arrangement Taubin curve fairing,
scalar-preserving vector studio glazes, and 1.83-million-node turbomachinery
rotor benchmarks. Every figure inside the PDF is stored as pure mathematical
vector paths with zero raster bitmaps (zoom to ``3200%+`` in any PDF viewer to
inspect).

.. figure:: doc/images/gallery_showcase.svg
   :alt: Pure-Vector 2D Contours from 3D Structural FEA, Turbomachinery, and Scan Meshes

   3D aerospace structural FEA, cooled gas-turbine blade modes, structural
   vibration modes, LiDAR terrain, and dense 3D scans rendered into watertight
   pure-vector iso-band contours, studio-lighting glazes, and sharp feature
   creases by ``pyvista-vector``.


Origin & Motivation: Why ``pyvista-vector`` Exists
--------------------------------------------------

``pyvista-vector`` grew directly out of experimental and computational
turbomachinery dynamics research — specifically full-field 3D Scanning Laser
Doppler Vibrometry (SLDV) mode-shape identification and machine-learning
vibratory strain reconstruction on **20-blade mistuned integrally bladed rotors
(IBRs)** discretized with **1.83 million finite-element nodes**.

When preparing multi-panel ASME / AIAA / IEEE journal figures comparing
reference finite-element models against optical line-of-sight measurements and
modal reconstructions, existing 3D-to-2D plotting pipelines break down on three
fundamental fronts:

1. **Silent bitmap fallback in OpenGL2 GL2PS:** Calling
   ``Plotter.save_graphic("fig.pdf")`` in VTK 9 / OpenGL2 silently rasterizes 3D
   ``vtkPolyDataMapper`` actors into an embedded ``/Image`` bitmap inside the
   PDF/SVG container, blurring thin airfoil trailing edges, hub fillets, and
   contour boundaries when zoomed in a manuscript.
2. **``O(n_triangles)`` polygon-soup bloat & conflation seams:** Legacy
   vector exporters and Matplotlib ``Poly3DCollection`` emit one 2D polygon per
   visible 3D mesh face. On a 1.83M-node bladed disk, a single view balloons to
   **50–80+ MB** (hundreds of megabytes across a 10-rotor comparison figure),
   stalls LaTeX compilers and PDF viewers, and paints hairline white
   anti-aliasing conflation seams along every finite-element edge.
3. **Optical line-of-sight occlusion masking:** Non-contact laser vibrometry and
   optical diagnostics observe only line-of-sight surfaces while adjacent blades
   and aft disk faces remain in optical shadow — requiring first-class vector
   masking (``mask=...``) that separates observed scalar contours from shadowed
   geometry with razor-sharp vector boundaries.

.. figure:: doc/images/research_rotor_modes_1p83m.svg
   :alt: 1.83M-Node 20-Sector Integrally Bladed Rotor Pure-Vector Mode Shapes

   **Motivating turbomachinery research application (mode shapes):** Ten views
   of a **1.83-million-node**, 20-sector mistuned integrally bladed rotor
   comparing full-rotor reference deflections against partial line-of-sight 3D
   SLDV back-projections (grey optical shadow mask) and Subset of Nominal Modes
   (SNM) reconstructions across front oblique and aft unobserved views —
   exported as a single **1.2 MB pure-vector PDF / SVG** rather than an 800+ MB
   per-triangle polygon soup.

.. figure:: doc/images/research_rotor_strain_reconstruction.svg
   :alt: Full-Rotor and Blade-Level Vibratory Strain Pure-Vector Figures

   **Motivating turbomachinery research application (vibratory strain):**
   **(a)** Full 20-blade rotor blade-to-blade vibratory strain reconstruction
   (``585 KB`` pure-vector PDF) and **(b)** single-blade suction-side vibratory
   strain contours with explicit dashed optical line-of-sight boundaries
   (``114 KB`` pure-vector PDF).

How ``pyvista-vector`` Solves It
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Instead of projecting 3D triangles directly into 2D vector triangles,
``pyvista-vector`` decouples **3D visibility & normal projection** from **2D
topological contour extraction** inside a multi-threaded C++17 engine
(``libpvvec``):

* **Screen-space depth + scalar + normal + mask Z-buffering:** Resolves exact 3D
  hidden-surface removal across millions of elements in milliseconds, keeping
  the physical scalar buffer strictly separate from 3D studio lighting so
  colorbar values are never distorted.
* **Crisscross marching-triangles + watertight Taubin fairing:** Extracts closed
  topological 2D iso-band compound rings whose path count scales as
  ``O(n_bands)`` rather than ``O(n_triangles)``, then smooths shared band
  boundaries simultaneously via zero-shrinkage Taubin fairing (eliminating
  pixel staircases with **zero inter-band gaps**).
* **2x-SSAA silhouette cliffs, CAD creases, & pure-vector lighting glazes:**
  Clips all bands against exact ``evenodd`` outer and through-hole silhouettes,
  layers translucent pure-vector 3D studio-lighting glazes for depth cues, and
  strokes visibility-tested dihedral creases.
* **Zero-dependency native SVG 1.1, PDF 1.4, & 16x-SSAA RGBA backends:** Emits
  standalone ``.svg`` and ``.pdf`` files (plus live viewport frames) directly
  from C++ without Cairo, VTK, zlib, or Matplotlib.


Benchmarks on ``pyvista.examples`` Datasets
-------------------------------------------

.. figure:: doc/images/benchmark_gl2ps_comparison.svg
   :alt: Vector PDF File Size Comparison Across pyvista.examples

   Output PDF size and end-to-end C++ render time across ``pyvista.examples``
   datasets up to 871,414 triangles.

+---------------------+-----------+------------------------+----------------------+-------------------------+
| Dataset             | Triangles | ``pyvista-vector`` PDF | Per-Triangle Vector  | VTK ``save_graphic``    |
+=====================+===========+========================+======================+=========================+
| ``Notch Stress``    | 5,044     | **23.9 KB** (vector)   | 119.3 KB (5.0x)      | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+
| ``Random Hills``    | 19,602    | **100.9 KB** (vector)  | 896.3 KB (8.9x)      | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+
| ``Aero Bracket``    | 115,336   | **161.9 KB** (vector)  | 3,933 KB (24.3x)     | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+
| ``Turbine Blade``   | 199,034   | **61.0 KB** (vector)   | 2,020 KB (33.1x)     | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+
| ``Mt. St. Helens``  | 303,832   | **204.5 KB** (vector)  | 4,603 KB (22.5x)     | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+
| ``Stanford Dragon`` | 871,414   | **291.3 KB** (vector)  | 6,135 KB (21.1x)     | 1,141 KB (bitmap)       |
+---------------------+-----------+------------------------+----------------------+-------------------------+


Quick Start
-----------

.. code-block:: python

    from pyvista import examples
    import pyvista_vector as pvvec

    # Export a 117k-element 3D aerospace FEA UnstructuredGrid directly to pure-vector PDF or SVG
    bracket = examples.download_aero_bracket()
    bracket.point_data["Stress (MPa)"] = bracket.point_data["von Mises stress"] * 1e-6

    pvvec.save_pdf(
        bracket,
        "aero_bracket_stress.pdf",
        preset="paper",
        scalars="Stress (MPa)",
        cmap="turbo",
        n_bands=12,
        camera_position="iso",
        title="Aerospace Bracket FEA",
        scalar_bar_title="MPa",
    )
    # Or directly through PyVista's registered writer dispatch:
    bracket.save("aero_bracket_stress.svg", scalars="Stress (MPa)", cmap="turbo", n_bands=12)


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

   Live WYSIWYG vector graphics running directly inside ``pyvista.Plotter`` on
   the 117,292-element aerospace bracket FEA mesh, updating interactively as the
   camera orbits.

.. code-block:: python

    import pyvista as pv
    from pyvista import examples
    import pyvista_vector  # registers Plotter methods, .vector_graphics accessor, and writers

    bracket = examples.download_aero_bracket()
    bracket.point_data["Stress (MPa)"] = bracket.point_data["von Mises stress"] * 1e-6

    # 1. Enable/disable on any Plotter (matching pl.enable_ssao(), pl.enable_anti_aliasing(), etc.):
    pl = pv.Plotter()
    pl.add_mesh(bracket, scalars="Stress (MPa)", cmap="turbo")
    pl.enable_vector_graphics(preset="paper", n_bands=12)
    pl.show()  # Orbit/pan/zoom live in WYSIWYG vector graphics mode!

    # Export the exact framed camera view to publication PDF or SVG:
    pl.vector_graphics.save_pdf("aero_bracket_paper_figure.pdf")

    # 2. Or pass enable_vector_graphics=True directly to mesh.plot():
    bracket.plot(
        scalars="Stress (MPa)",
        cmap="turbo",
        enable_vector_graphics=True,
        vector_graphics_options={"preset": "paper", "n_bands": 12},
    )

Interactive hotkeys inside ``pl.show()``:

* ``m`` — Toggle live vector graphics overlay ON / OFF (instant OpenGL A/B comparison)
* ``[`` / ``]`` — Decrease / increase discrete ``n_bands`` live
* ``l`` — Toggle pure-vector 3D studio-lighting glazes ON / OFF
* ``i`` — Toggle contour isolines ON / OFF
* ``k`` — Toggle sharp dihedral CAD creases ON / OFF
* ``E`` — Export ``pyvista_vector_figure.pdf`` and ``.svg`` of the exact view

.. figure:: doc/images/example_aero_bracket.svg
   :alt: Aerospace Bracket FEA pure-vector SVG

   117,292-element 3D aerospace bracket FEA stress exported directly by the
   zero-dependency C++ core as a standalone 126 KB pure-vector SVG.

.. figure:: doc/images/example_turbine_blade.svg
   :alt: Cooled Gas-Turbine Blade pure-vector SVG

   199,034-triangle cooled gas-turbine blade modal deflection exported as a
   standalone 51 KB pure-vector SVG.


Multi-Panel Matplotlib Integration
----------------------------------

Drop extracted C++ vector contours (including masked optical shadow regions)
directly onto any Matplotlib ``Axes`` for multi-panel journal and conference
figures:

.. code-block:: python

    import matplotlib.pyplot as plt
    from pyvista import examples
    import pyvista_vector as pvvec

    notch = examples.download_notch_stress()
    bracket = examples.download_aero_bracket()
    bracket.point_data["Stress (MPa)"] = bracket.point_data["von Mises stress"] * 1e-6

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.5))
    m1 = pvvec.add_to_axes(ax1, notch, cmap="jet", n_bands=11, camera_position="xy")
    m2 = pvvec.add_to_axes(ax2, bracket, scalars="Stress (MPa)", cmap="turbo", n_bands=12, camera_position="iso")
    fig.colorbar(m1, ax=ax1, fraction=0.042)
    fig.colorbar(m2, ax=ax2, fraction=0.042, label="MPa")
    fig.savefig("composite_figure.pdf")


Animated Pure-Vector SVGs (Mode Shapes & Transient Fields)
----------------------------------------------------------

Export structural vibration mode shapes or arbitrary multi-frame 3D transient
sequences to **pure-SMIL animated SVGs** that loop natively inside GitHub
READMEs, Sphinx docs, Jupyter notebooks, and modern browsers—with zero
JavaScript, zero CSS ``@keyframes``, and zero raster bitmaps (following the
inline SMIL patterns documented in `svg-motion-cookbook
<https://github.com/WaterTian/svg-motion-cookbook>`_):

.. figure:: doc/images/animated_turbine_blade_mode.svg
   :alt: Pure-SMIL animated SVG of a 199k-triangle gas-turbine blade coupled bending-torsion mode shape
   :align: center
   :width: 82%

   Coupled 1F/1T flapwise-bending + airfoil-torsion vibration mode on a
   199,034-triangle cooled gas-turbine blade (16 playback frames, studio
   lighting glazes, and live phase HUD in an **87 KB** pure-SMIL vector SVG).

.. code-block:: python

    import numpy as np
    from pyvista import examples
    import pyvista_vector as pvvec

    blade = examples.download_turbine_blade()
    pts = blade.points
    span = np.clip((pts[:, 2] - pts[:, 2].min()) / np.ptp(pts[:, 2]), 0.0, 1.0)
    chord = (pts[:, 0] - pts[:, 0].mean()) / np.ptp(pts[:, 0])
    blade.point_data["Mode_1F1T"] = np.column_stack(
        [0.25 * (span**1.6) * chord, (span**1.85) + 0.9 * (span**1.3) * chord, np.zeros(len(pts))]
    )

    # One-line pure-SMIL mode animation (or via blade.vector_graphics.save_mode_animation(...))
    pvvec.save_mode_animation(
        blade,
        "blade_mode.svg",
        mode="Mode_1F1T",
        cmap="turbo",
        n_frames=16,
        duration=2.2,
        frequency_hz=1854.0,
        compact=True,
    )

    # General transient / multi-step sequence export:
    # pvvec.save_animated_svg([step_0, step_1, step_2, ...], "transient.svg", duration=2.0)

How ``pyvista-vector`` keeps multi-frame 3D vector animations under ~100 KB
(well below GitHub Camo's ~200 KB live-SVG proxy ceiling):

- **Harmonic time-reversal deduplication:** Exploiting
  ``sin(pi - theta) = sin(theta)`` renders and stores only ``2M + 1 = 9``
  unique vector states for a smooth ``4M = 16``-frame oscillation cycle.
- **Drift-free fixed-point relative paths:** Contours, studio glazes, creases,
  and silhouettes are quantized to 0.1-pt integer grids first and emitted as
  telescoping relative deltas (``M x0 y0 l dx dy ... Z``), cutting path syntax
  by ~3x with zero cumulative rounding drift.
- **Shared static chrome + inline child SMIL:** The scalar bar, title, and
  bounding-box camera are locked once across all frames, while inline child
  ``<animate attributeName="opacity" calcMode="discrete" .../>`` tags drive
  both the 3D vector frames and the live sine-wave phase HUD.


Raster-to-SVG Vectorization (Simulation & CAD Screenshots)
----------------------------------------------------------

When the underlying 3D mesh is unavailable—such as legacy report figures,
commercial FEA/CFD viewport captures, or shaded multi-part CAD screenshots—
``pyvista-vector`` can convert flat raster images (``PNG`` / ``JPEG`` /
``numpy.ndarray``) into compact, **100% pure-vector SVGs** via two domain-aware
pipelines unified behind ``pvvec.vectorize_image(..., mode="auto")``:

.. figure:: doc/images/raster_to_svg_showcase.png
   :alt: Raster-to-SVG Vectorization vs VTracer on Shaded Simulation and Multi-Part CAD Screenshots

   Head-to-head comparison against ``VTracer`` on **(a)** an OpenGL Phong-shaded
   ``jet`` turbine blade screenshot (``VTracer`` collapses the airfoil Mach
   field, ``20.1 dB``; ``pyvista-vector`` identifies ``cmap="jet"``, unmixes the
   scalar from diffuse and specular lighting, and redraws ``16`` iso-bands,
   **29.8 dB**) and **(b)** a multi-part shaded CAD assembly (watertight
   cubic-Bezier ``<linearGradient>`` surfaces plus crease strokes, **31.8 dB** in
   **39 KB**). On a ``turbo`` aero-bracket screenshot ``VTracer`` scores higher
   PSNR (28.2 vs 26.7 dB): it reproduces smooth shading pixel by pixel, whereas
   ``pyvista-vector`` deliberately redraws discrete bands.

The whole pipeline runs in the C++ core and is available from C through
``pvvec_vectorize_image()`` and ``pvvec_unmix_colormap()`` in ``pvvec.h``.

.. code-block:: python

    import pyvista_vector as pvvec

    # 1. Auto-detects simulation colormap ("turbo", "jet", "viridis", ...) vs. shaded CAD:
    vec = pvvec.vectorize_image("simulation_screenshot.png", mode="auto")
    vec.save("simulation_vector.svg")

    # 2. Or directly inspect the unmixed physical scalar, diffuse, and specular fields:
    unmix = pvvec.unmix_colormap_image("simulation_screenshot.png", cmap="auto")
    print(unmix.cmap_name, unmix.scalar.shape, unmix.residual_rmse)

Why general-purpose tracers break on engineering imagery—and how ``pyvista-vector`` solves both regimes:

* **Direction A — Intrinsic Colormap + Phong Shading Unmixing (``mode="colormap"``):**
  General-purpose tracers (``Potrace``, ``VTracer``, Image Trace) cluster raw RGB
  values, shattering 3D-lit contours into posterized blobs or collapsing smooth
  gradients altogether. ``pyvista-vector`` solves the regularized ``2x2`` shading
  projection ``c_srgb(x, y) ≈ k_d(x, y) * cmap(s(x, y)) + k_s(x, y) * 1`` in
  closed form across candidate scientific colormaps, feeds the recovered scalar
  field into ``libpvvec``'s C++17 marching-triangles + Taubin contour engine, and
  layers separated translucent diffuse-shadow and Phong-specular vector glazes on top.
* **Direction B — Piecewise-Affine OKLab RAG + Shared Cubic-Bezier Gradients (``mode="cad"``):**
  De-fringes anti-aliased boundary halos, separates and inpaints narrow dark CAD
  feature creases via Zhang-Suen thinning, merges ``OKLab`` superpixels on a
  Region Adjacency Graph (RAG) via ``O(1)`` 16-moment affine sufficient statistics
  ``L(x, y) ≈ a + b*x + d*y``, fits shared cubic-Bezier chains once so adjacent
  faces are point-for-point watertight, and emits native SVG 1.1 ``<linearGradient>``
  fills supported by every browser and PDF/SVG tool.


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
