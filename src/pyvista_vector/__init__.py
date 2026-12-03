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
from pyvista_vector._plugin import DisableVectorGraphicsMethod
from pyvista_vector._plugin import EnableVectorGraphicsMethod
from pyvista_vector._plugin import VectorGraphicsAccessor
from pyvista_vector._plugin import VectorGraphicsPaperTheme
from pyvista_vector._plugin import VectorGraphicsPlotterComponent
from pyvista_vector._plugin import VectorGraphicsTheme
from pyvista_vector._plugin import register
from pyvista_vector._plugin import unregister
from pyvista_vector.animation import AnimatedVectorGraphic
from pyvista_vector.animation import animate_mode_shape
from pyvista_vector.animation import render_animated_svg
from pyvista_vector.animation import save_animated_svg
from pyvista_vector.animation import save_mode_animation
from pyvista_vector.mpl import add_to_axes
from pyvista_vector.render import VectorGraphic
from pyvista_vector.render import render
from pyvista_vector.render import render_pdf
from pyvista_vector.render import render_svg
from pyvista_vector.render import save_pdf
from pyvista_vector.render import save_svg
from pyvista_vector.render import save_vector
from pyvista_vector.vectorize import ColormapUnmixResult
from pyvista_vector.vectorize import VectorizedImage
from pyvista_vector.vectorize import save_vectorized_image
from pyvista_vector.vectorize import unmix_colormap_image
from pyvista_vector.vectorize import vectorize_image

__all__ = [
    "ABI_VERSION",
    "LINE_CREASE",
    "LINE_ISOLINE",
    "LINE_MESH_EDGE",
    "LINE_PATCH_BORDER",
    "LINE_SILHOUETTE",
    "THREADS_AUTO",
    "AnimatedVectorGraphic",
    "BandInfo",
    "ColormapUnmixResult",
    "CoreSummary",
    "CoreUnavailableError",
    "DisableVectorGraphicsMethod",
    "EmptyViewportError",
    "EnableVectorGraphicsMethod",
    "PvvecError",
    "VectorGraphic",
    "VectorGraphicsAccessor",
    "VectorGraphicsPaperTheme",
    "VectorGraphicsPlotterComponent",
    "VectorGraphicsTheme",
    "VectorizedImage",
    "__version__",
    "add_to_axes",
    "animate_mode_shape",
    "library_path",
    "register",
    "render",
    "render_animated_svg",
    "render_pdf",
    "render_svg",
    "save_animated_svg",
    "save_mode_animation",
    "save_pdf",
    "save_svg",
    "save_vector",
    "save_vectorized_image",
    "unmix_colormap_image",
    "unregister",
    "vectorize_image",
]
