The C Library
=============

The hidden-surface Z-buffer, marching-triangles iso-band extractor, polygon
simplifier, silhouette tracer, and standalone SVG 1.1 / PDF 1.4 serializers all
live inside a zero-dependency C++17 core, ``pvvec``. Its entire public surface
is a C89-compatible ABI declared in ``cpp/include/pvvec/pvvec.h``.

Key design properties:

* **Zero external dependencies.** Only the C++17 standard library (and optional
  ``std::thread`` when ``PVVEC_THREADS=ON``) is used, so ``pvvec`` builds out of
  the box on Linux, macOS, Windows, and WebAssembly without third-party packages.
* **Pure C ABI.** No C++ type and no VTK type appears in ``pvvec.h``. Every
  ``extern "C"`` entry point is wrapped in a C++ function-try-block so no
  exception can ever unwind across the FFI boundary.
* **Mesh-size-independent output.** Because 3D occlusion is resolved on a
  screen-space scalar/depth Z-buffer prior to 2D marching-triangles iso-band
  stitching and Ramer-Douglas-Peucker simplification, output SVG/PDF size scales
  with ``O(n_bands)`` rather than ``O(n_triangles)``.

Building Standalone
-------------------

.. code:: bash

   cmake -S cpp -B build -DCMAKE_BUILD_TYPE=Release
   cmake --build build -j
   cmake --install build --prefix /usr/local

Downstream CMake projects can consume either an install tree via
``find_package(pvvec CONFIG REQUIRED)`` or an in-tree checkout via
``add_subdirectory(cpp)``; both expose ``pvvec::pvvec``.

ABI Version Contract
--------------------

.. code:: c

   #define PVVEC_ABI_VERSION 3u
   PVVEC_API uint32_t pvvec_abi_version(void);

Compare ``pvvec_abi_version()`` with ``PVVEC_ABI_VERSION`` for **exact
equality** before calling any other entry point.

Raster-to-SVG Vectorization
---------------------------

The raster vectorizer behind :func:`pyvista_vector.vectorize_image` runs
entirely in the C++ core: background modeling, alpha and crease separation,
colormap and shading unmixing, OKLab region merging, crack-edge tracing, cubic
Bezier fitting, and SVG serialization. Callers pass a borrowed RGBA8888 buffer
(row 0 at the top); decoding image files stays with the caller.

.. code:: c

   pvvec_vectorize_options opts;
   pvvec_vectorize_options_init(&opts);  /* mode = PVVEC_VECTORIZE_AUTO, cmap = PVVEC_CMAP_AUTO */

   pvvec_vectorize_result *res = NULL;
   if (pvvec_vectorize_image(rgba, width, height, &opts, &res) == PVVEC_OK) {
     pvvec_vectorize_summary sum;
     pvvec_vectorize_result_summary(res, &sum);  /* mode_used, cmap_used, n_regions, residual_rmse */
     pvvec_vectorize_result_write_svg_file(res, "figure.svg");
     pvvec_vectorize_result_free(res);
   }

``pvvec_unmix_colormap()`` exposes the intermediate fields: the normalized
scalar, diffuse shading, specular highlight, and foreground coverage, each a
row-major ``height * width`` float array read through
``pvvec_unmix_result_field()``. All traversals run in sorted order, so repeated
calls on the same input return identical SVG bytes.
