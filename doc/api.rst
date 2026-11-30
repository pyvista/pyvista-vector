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
   pyvista_vector.library_path

Classes & Metadata
------------------
:func:`pyvista_vector.render` returns a :class:`pyvista_vector.VectorGraphic`
object exposing the extracted 2D iso-band polygon rings, silhouette clip rings,
feature polylines, and inline Jupyter ``_repr_svg_`` display.

.. autosummary::
   :toctree: _autosummary

   pyvista_vector.VectorGraphic
   pyvista_vector.CoreSummary
   pyvista_vector.BandInfo
