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

   #define PVVEC_ABI_VERSION 1u
   PVVEC_API uint32_t pvvec_abi_version(void);

Compare ``pvvec_abi_version()`` with ``PVVEC_ABI_VERSION`` for **exact
equality** before calling any other entry point.
