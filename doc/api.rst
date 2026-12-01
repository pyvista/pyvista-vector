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
   pyvista_vector.add_to_axes
   pyvista_vector.enable_vector_mode
   pyvista_vector.disable_vector_mode
   pyvista_vector.vector_mode
   pyvista_vector.is_vector_mode_enabled
   pyvista_vector.register
   pyvista_vector.unregister
   pyvista_vector.library_path

Classes & Metadata
------------------
:func:`pyvista_vector.render` returns a :class:`pyvista_vector.VectorGraphic`
object exposing the extracted 2D iso-band polygon rings, 3D studio-lighting
glazes, silhouette clip rings, feature polylines, and inline Jupyter
``_repr_svg_`` display.

.. autosummary::
   :toctree: _autosummary

   pyvista_vector.VectorGraphic
   pyvista_vector.VectorPlotterComponent
   pyvista_vector.VectorDataSetAccessor
   pyvista_vector.VectorTheme
   pyvista_vector.VectorPaperTheme
   pyvista_vector.CoreSummary
   pyvista_vector.BandInfo
