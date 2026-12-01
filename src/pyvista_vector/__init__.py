"""Export 3D PyVista meshes and scalar contours to compact pure-vector SVG and PDF."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version

try:
    __version__ = version("pyvista-vector")
except PackageNotFoundError:  # pragma: no cover
    __version__ = "unknown"

from pyvista_vector._capi import ABI_VERSION
from pyvista_vector._capi import LINE_CREASE
from pyvista_vector._capi import LINE_ISOLINE
from pyvista_vector._capi import LINE_MESH_EDGE
from pyvista_vector._capi import LINE_PATCH_BORDER
from pyvista_vector._capi import LINE_SILHOUETTE
from pyvista_vector._capi import THREADS_AUTO
from pyvista_vector._capi import BandInfo
from pyvista_vector._capi import CoreSummary
from pyvista_vector._capi import CoreUnavailableError
from pyvista_vector._capi import EmptyViewportError
from pyvista_vector._capi import PvvecError
from pyvista_vector._capi import library_path
from pyvista_vector._plugin import VectorDataSetAccessor
from pyvista_vector._plugin import VectorPaperTheme
from pyvista_vector._plugin import VectorPlotterComponent
from pyvista_vector._plugin import VectorTheme
from pyvista_vector._plugin import disable_vector_mode
from pyvista_vector._plugin import enable_vector_mode
from pyvista_vector._plugin import is_vector_mode_enabled
from pyvista_vector._plugin import register
from pyvista_vector._plugin import unregister
from pyvista_vector._plugin import vector_mode
from pyvista_vector.mpl import add_to_axes
from pyvista_vector.render import VectorGraphic
from pyvista_vector.render import render
from pyvista_vector.render import render_pdf
from pyvista_vector.render import render_svg
from pyvista_vector.render import save_pdf
from pyvista_vector.render import save_svg
from pyvista_vector.render import save_vector

__all__ = [
    "ABI_VERSION",
    "LINE_CREASE",
    "LINE_ISOLINE",
    "LINE_MESH_EDGE",
    "LINE_PATCH_BORDER",
    "LINE_SILHOUETTE",
    "THREADS_AUTO",
    "BandInfo",
    "CoreSummary",
    "CoreUnavailableError",
    "EmptyViewportError",
    "PvvecError",
    "VectorDataSetAccessor",
    "VectorGraphic",
    "VectorPaperTheme",
    "VectorPlotterComponent",
    "VectorTheme",
    "__version__",
    "add_to_axes",
    "disable_vector_mode",
    "enable_vector_mode",
    "is_vector_mode_enabled",
    "library_path",
    "register",
    "render",
    "render_pdf",
    "render_svg",
    "save_pdf",
    "save_svg",
    "save_vector",
    "unregister",
    "vector_mode",
]
