API Reference
=============

API reference for ``pyvista-vector``.

Convenience Functions
---------------------
``pyvista-vector`` exposes one-call functions to export any
:class:`pyvista.DataSet` or :class:`pyvista.MultiBlock` to standalone
pure-vector ``.svg`` or ``.pdf`` files, or return their serialized bytes
in memory.

.. autosummary::
   :toctree: _autosummary

   pyvista_vector.render
   pyvista_vector.render_svg
   pyvista_vector.render_pdf
   pyvista_vector.save_svg
   pyvista_vector.save_pdf
   pyvista_vector.save_vector
   pyvista_vector.animate_mode_shape
   pyvista_vector.save_mode_animation
   pyvista_vector.render_animated_svg
   pyvista_vector.save_animated_svg
   pyvista_vector.vectorize_image
   pyvista_vector.save_vectorized_image
   pyvista_vector.unmix_colormap_image
   pyvista_vector.add_to_axes
   pyvista_vector.register
   pyvista_vector.unregister
   pyvista_vector.library_path

Mixed surface actors
--------------------

Pass the plotter to :func:`pyvista_vector.save_svg` to keep a contour and
a translucent reference mesh in one drawing.

.. code-block:: python

   import pyvista as pv
   import pyvista_vector as pvvec

   selected = pv.Plane(center=(0.5, 0, 0))
   selected["result"] = selected.points[:, 1]
   pl = pv.Plotter(off_screen=True)
   pl.add_mesh(selected, scalars="result", show_scalar_bar=False)
   pl.add_mesh(pv.Plane(center=(-0.5, 0, 0)), color="grey", opacity=0.18)
   pl.view_xy()
   pvvec.save_svg(pl, "result.svg")
   pl.close()

Each SVG actor group is an editable Inkscape layer with its own opacity
and clipping path. Actors share the camera and page layout. The first
scalar actor supplies the legend and band queries and is painted last,
so a coincident reference surface leaves the contour visible. Visibility
is resolved within each actor. Intersecting actors use layer order.

For repeated renders, pass ``extract_plotter_scene(pl).surface`` to
``render_prepared_surface`` with ``camera_position=pl.camera`` and
``exact_frustum=True``. The surface's ``layers`` retain the original
point or triangle values. The merged arrays use NaN where an actor
lacks that scalar association.

Classes & Metadata
------------------
:func:`pyvista_vector.render` returns a :class:`pyvista_vector.VectorGraphic`
object exposing the extracted 2D iso-band polygon rings, 3D studio-lighting
glazes, silhouette clip rings, feature polylines, and inline Jupyter
``_repr_svg_`` display.

.. autosummary::
   :toctree: _autosummary

   pyvista_vector.VectorGraphic
   pyvista_vector.AnimatedVectorGraphic
   pyvista_vector.VectorizedImage
   pyvista_vector.ColormapUnmixResult
   pyvista_vector.VectorGraphicsPlotterComponent
   pyvista_vector.EnableVectorGraphicsMethod
   pyvista_vector.DisableVectorGraphicsMethod
   pyvista_vector.VectorGraphicsAccessor
   pyvista_vector.VectorGraphicsTheme
   pyvista_vector.VectorGraphicsPaperTheme
   pyvista_vector.CoreSummary
   pyvista_vector.BandInfo
