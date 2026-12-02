---
title: "pyvista-vector: Compact Pure-Vector 2D Contours and Animated Mode Shapes from 3D PyVista Meshes"
tags:
  - Python
  - C++
  - PyVista
  - VTK
  - scientific visualization
  - vector graphics
  - finite-element analysis
  - structural dynamics
authors:
  - name: Alexander A. Kaszynski
    orcid: 0000-0002-8232-7212
    affiliation: "1, 2"
affiliations:
  - name: Advanced Engineering Analysis LLC, United States
    index: 1
  - name: The PyVista Project
    index: 2
date: 2 December 2026
bibliography: paper.bib
---

# Summary

Researchers in engineering, earth sciences, and physics routinely simulate or measure physical quantities—such as mechanical stress, temperature, terrain elevation, or structural vibration—across three-dimensional surfaces. Publishing these 3D results in scientific papers, technical reports, and web documentation requires converting 3D color-mapped models into crisp two-dimensional figures that stay sharp when zoomed and remain small enough to share easily. `pyvista-vector` is an open-source Python library and standalone C++17 rendering engine (`libpvvec`) that converts 3D `PyVista` [@Sullivan2019] datasets into compact, publication-ready `.svg` and `.pdf` vector graphics. Instead of saving blurry pixel screenshots or writing millions of individual mesh triangles into giant files, `pyvista-vector` traces smooth, gap-free color contour regions, subtle 3D surface shading, sharp geometric edges, and line-of-sight shadow masks, and can also export lightweight, JavaScript-free animated `.svg` vibration mode shapes that play directly in web browsers and documentation.

# Statement of need

Quantitative reporting in finite-element analysis (FEA), computational mechanics, geospatial modeling, and experimental structural dynamics depends on discrete scalar contour plots over 3D geometry so readers can evaluate field magnitudes directly against a calibrated colorbar. Preparing these figures for peer-reviewed manuscripts and online documentation exposes four persistent limitations in existing 3D visualization pipelines:

1. **Silent bitmap fallback in shader-based exporters:** Under modern OpenGL2 rendering backends, calling `Plotter.save_graphic` in `PyVista` or `vtkGL2PSExporter` in `VTK` [@Schroeder2006] routinely falls back to embedding a raster `/Subtype /Image` bitmap ($\approx 1.14\;\mathrm{MB}$ per $720 \times 540$ viewport) whenever fragment-shaded surface mappers or custom lookup tables cannot be lowered into fixed-function PostScript primitives, blurring thin airfoil edges and fillets under magnification.
2. **Polygon-soup bloat and viewer conflation seams:** Exporting one projected 2D triangle per visible 3D mesh face produces $O(N_{\mathrm{triangles}})$ files that exceed $80\;\mathrm{MB}$ per view on million-node assemblies, stall PDF viewers, and exhibit hairline white conflation seams where anti-aliased alpha coverage is composited independently across shared element edges.
3. **Line-of-sight optical occlusion masking:** Non-contact optical measurements such as 3D Scanning Laser Doppler Vibrometry (3D SLDV) observe only unobstructed surfaces while adjacent blades and aft hub regions lie in optical shadow. Distinguishing measured contours from unobserved geometry requires a smooth vector shadow mask (`mask=...`) rather than jagged element-facet cutouts.
4. **Compact, sanitizer-safe vector animations:** Sharing vibrating 3D mode shapes in documentation, web repositories, and supplemental archives typically requires multi-megabyte GIF/MP4 videos or WebGL viewers because naive multi-frame SVG exports exceed repository proxy limits ($\approx 200\;\mathrm{KB}$ on GitHub) or rely on `<script>` and CSS `@keyframes` stripped by SVG sanitizers.

![Four-stage pure-vector composition on a 199,034-triangle cooled gas-turbine blade (`examples.download_turbine_blade()`): (a) $2\times$-supersampled silhouette clip mask and visibility-tested CAD feature creases; (b) 12 discrete modal deflection iso-bands after shared-arrangement Taubin fairing; (c) vector contour isolines; and (d) six disjoint normal-driven 3D studio-lighting glazes that convey surface curvature without shifting physical scalar band colors ($61.0\;\mathrm{KB}$ standalone PDF vs. $2{,}020\;\mathrm{KB}$ per-triangle vector soup).\label{fig:pipeline}](../doc/paper/figures/fig1_pipeline_progression.pdf){width="100%"}

# State of the field

Existing 3D-to-2D vector export tools occupy two architectural regimes. Scene-sorting PostScript/PDF exporters built on `GL2PS` [@Geuzaine2009]—including `VTK`'s `vtkGL2PSExporter` [@Schroeder2006], `ParaView`'s vector export [@Ahrens2005], `PyVista`'s `save_graphic` [@Sullivan2019], and `Gmsh`'s post-processing module [@Geuzaine2009]—sort 3D primitives in depth via binary space partitioning before emitting per-element polygons. When programmable shaders or interpolated lookup tables prevent primitive capture, `VTK` and `ParaView` rasterize the 3D viewport silently; when per-triangle export succeeds, output size grows linearly with surface tessellation density and suffers from element-edge conflation seams. Conversely, 2D plotting libraries such as `Matplotlib` [@Hunter2007] extract compact topological contours on planar triangulations (`tricontourf`), while its `mplot3d` module (`Poly3DCollection`) sorts whole 3D facets by centroid depth without per-pixel hidden-surface intersections, causing mutual-occlusion artifacts on non-convex CAD assemblies.

`pyvista-vector` was built as a standalone C++/Python plugin package rather than modifying `PyVista` or `VTK` in place for three architectural reasons. First, `PyVista` is a pure-Python library without a compiled C++ build toolchain, whereas fast supersampled Z-buffer rasterization and topological contour chaining require native multithreaded C++17. Second, keeping `libpvvec` free of any compiled `VTK` or OpenGL dependency behind a stable C89 ABI (`pvvec.h`) produces single interpreter-independent wheels (`py3-none-<platform>`) that work identically across stock `vtk`, minimal `cvista` builds, standalone C/C++ solvers, and WebAssembly without rebuilding per `VTK` ABI. Third, `PyVista` 0.48+ exposes dedicated plugin entry points (`plotter_components`, `writers`, `accessors`, `themes`, and `jupyter_backends`) specifically designed so compiled extensions like `pyvista-vector` integrate natively without adding build complexity to core `PyVista` (\autoref{fig:pipeline}).

# Software design

`pyvista-vector` decouples 3D hidden-surface projection from 2D contour topology, trading exact per-triangle 3D polygon sorting for bounded $O(N_{\mathrm{bands}})$ vector output and constant screen-space memory. Given a triangulated boundary surface extracted from any `pyvista.DataSet` or `MultiBlock`, `libpvvec` projects vertices through VTK's exact orthographic or perspective camera frustum onto a multithreaded $2\times$-supersampled Z-buffer storing depth $z$, interpolated scalar $s$, unit normal $\mathbf{n}$, and active-element mask $m$. Scalar noise across coarse elements is filtered by a separable depth-gated Gaussian kernel that zeroes weights across depth discontinuities exceeding $\tau_z = 0.03(z_{\max} - z_{\min})$, preventing smoothing across foreground/background silhouettes. Each active cell is decomposed into four sub-triangles around its center $(x_c, y_c, \bar{s})$ to eliminate marching-squares saddle ambiguities [@Lorensen1987; @Nielson1991]. Rather than smoothing each iso-band polygon independently—which opens gaps and overlaps along shared band boundaries—`libpvvec` decomposes the planar contour graph into unique topological chains between degree-$\neq 2$ junctions, applies zero-shrinkage Taubin $\lambda|\mu$ fairing [@Taubin1995] with $(\lambda, \mu) = (0.50, -0.53)$ and topology-preserving Douglas--Peucker simplification [@Douglas1973] once per chain, and reassembles bit-for-bit watertight rings. Three-dimensional curvature is conveyed without altering physical band colors by overlaying quantized monochrome glaze polygons driven by the camera headlight inner product $\ell = \max(0, -\mathbf{n}\cdot\mathbf{v}_{\mathrm{cam}})$, topped with visibility-tested dihedral feature creases and outer silhouettes.

For structural dynamics workflows, `animate_mode_shape` deforms a mesh harmonically along $\mathbf{x}(\theta) = \mathbf{x}_0 + \alpha\sin(\theta)\,\boldsymbol{\phi}$ and exploits quarter-wave time-reversal symmetry $\sin(\pi - \theta) = \sin(\theta)$ so $4M$ smooth playback frames require rendering and storing only $2M + 1$ unique vector states. Combined with drift-free fixed-point relative SVG path deltas (`M x0 y0 l dx dy ... Z`) and inline child SMIL `<animate calcMode="discrete">` elements, a 16-frame coupled bending-torsion animation of the 199,034-triangle turbine blade occupies $86.5\;\mathrm{KB}$ and loops natively in GitHub READMEs, Sphinx documentation, and Jupyter notebooks without JavaScript.

# Research impact statement

`pyvista-vector` is actively used in experimental and numerical mistuning studies on a 20-sector integrally bladed rotor (IBR) discretized with $1.83 \times 10^6$ finite-element nodes, where comparing full-rotor reference models against partial line-of-sight 3D SLDV measurements and Subset of Nominal Modes (SNM) reconstructions [@Feiner2002] required placing ten 1.83M-node 3D rotors into a single manuscript figure (\autoref{fig:rotor}). Across those ten rotor views ($>7.1 \times 10^6$ visible triangles total, with 79.9%--82.1% of nodes in grey optical shadow on line-of-sight panels), `pyvista-vector` produces a single $1.18\;\mathrm{MB}$ pure-vector PDF ($>670\times$ smaller than per-triangle vector output). Across reproducible `pyvista.examples` benchmarks spanning four orders of magnitude up to the 871,414-triangle Stanford Dragon scan [@Curless1996], `pyvista-vector` achieves $21.1\times$--$33.1\times$ smaller vector PDFs than per-triangle export while `VTK` `GL2PS` falls back to raster bitmaps in every case (\autoref{tab:bench}). Published binary wheels on PyPI under the `pyvista` organization, automated Sphinx-Gallery tutorials, and Matplotlib `Axes` compositing (`add_to_axes`) make these workflows immediately reusable across computational mechanics and geospatial research. Because visibility is resolved on an $(N_x \times N_y)$ screen grid for single-layer opaque or shadow-masked surfaces, sub-pixel features narrower than one grid cell are bounded by `grid_size`, and multi-layer translucent volume rendering remains outside the scope of the opaque Z-buffer model.

![Ten pure-vector views of a $1.83 \times 10^6$-node, 20-sector mistuned integrally bladed rotor comparing full-rotor reference modal deflections against 1D line-of-sight SLDV back-projections (grey optical shadow mask) and Subset of Nominal Modes (SNM) reconstructions across front oblique ($m=160$, $4{,}990\;\mathrm{Hz}$) and aft unobserved ($m=140$, $4{,}486\;\mathrm{Hz}$) views in a single $1.18\;\mathrm{MB}$ pure-vector PDF.\label{fig:rotor}](../doc/paper/figures/fig2_rotor_modes_1p83m.pdf){width="100%"}

| Dataset                        |      Tris |  SVG (KB) |  PDF (KB) |          Soup (KB) |            Ratio | VTK `GL2PS`    |
| :----------------------------- | --------: | --------: | --------: | -----------------: | ---------------: | :------------- |
| Hex Beam (`UnstructuredGrid`)  |       176 |      24.8 |      26.1 |               26.1 |      $1.0\times$ | 1,141 (Bitmap) |
| FEA Plate Notch Stress         |     5,044 |      23.0 |      23.8 |              119.3 |      $5.0\times$ | 1,141 (Bitmap) |
| Aerospace Bracket FEA          |   115,336 |     142.7 |     161.9 |            3,933.0 |     $24.3\times$ | 1,141 (Bitmap) |
| Cooled Gas-Turbine Blade       |   199,034 |      55.3 |      61.0 |            2,020.0 |     $33.1\times$ | 1,141 (Bitmap) |
| Mount St. Helens LiDAR         |   303,832 |     179.7 |     204.5 |            4,602.8 |     $22.5\times$ | 1,141 (Bitmap) |
| Stanford Dragon Scan           |   871,414 |     256.8 |     291.3 |            6,134.9 |     $21.1\times$ | 1,141 (Bitmap) |
| **20-Sector IBR ($10\times$)** | **1.42M** | **1,512** | **1,179** | **$>800\text{k}$** | **$>670\times$** | **Bitmap**     |

: Vector output size comparison (in KB) across `pyvista.examples` datasets ($N_{\mathrm{bands}}=12$, `preset="paper"`) and the ten-view $1.83 \times 10^6$-node IBR benchmark (`Soup` denotes per-triangle vector PDF). \label{tab:bench}

# AI usage disclosure

Generative AI coding and writing assistants—specifically Google Antigravity (`gemini-4`, 2026) and Anthropic Claude (`claude-opus-4-6`, 2026)—were used under the author's direction for code generation and refactoring in C++17 and Python, unit-test and CI workflow scaffolding, API documentation, and drafting and copy-editing sections of this manuscript. The human author defined the problem framing, made all core design and architectural decisions (camera frustum projection, depth-gated smoothing, shared-chain Taubin fairing, studio-glaze shading, C89 ABI boundary, and harmonic SMIL deduplication), and reviewed, edited, and validated all AI-assisted outputs through deterministic C++/Python parity tests, AddressSanitizer and UndefinedBehaviorSanitizer builds, $>94\%$ automated test coverage across Linux, macOS, Windows, and WebAssembly, and direct inspection of every figure and benchmark value.

# Acknowledgements

The author thanks the PyVista developer community for designing the plugin entry-point architecture in `PyVista` 0.48+ that enables seamless plotter, theme, accessor, and file-writer integration. No external financial support was received for this work.

# References
