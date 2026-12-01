/* pvvec -- C ABI for pure-vector 3D mesh contour and silhouette rendering.
 *
 * The whole public surface, in C89-compatible C. No C++ type, no VTK type, and
 * no third-party type appears here, so it binds directly from C, C++, ctypes,
 * Rust, or WebAssembly.
 *
 * Turning a dataset into contiguous point and triangle arrays stays with the
 * caller, keeping VTK out of the C++ library and allowing zero-dependency
 * native and WebAssembly builds.
 */

#ifndef PVVEC_PVVEC_H
#define PVVEC_PVVEC_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(PVVEC_SHARED)
#if defined(PVVEC_BUILDING)
#define PVVEC_API __declspec(dllexport)
#else
#define PVVEC_API __declspec(dllimport)
#endif
#elif defined(__GNUC__) && __GNUC__ >= 4
#define PVVEC_API __attribute__((visibility("default")))
#else
#define PVVEC_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Bumped on any change below, additions included -- callers check equality, not
 * a floor, because FFI bindings declare every symbol up front. */
#define PVVEC_ABI_VERSION 2u

/* Let the C++ core select worker threads from hardware concurrency. */
#define PVVEC_THREADS_AUTO (-2)

typedef enum pvvec_status {
  PVVEC_OK = 0,
  PVVEC_E_IO = 1,      /* output path could not be opened or written */
  PVVEC_E_RANGE = 2,   /* band, ring, or polyline index out of range */
  PVVEC_E_NOMEM = 3,   /* memory allocation failed */
  PVVEC_E_INVALID = 4, /* NULL pointer, malformed connectivity, or invalid option */
  PVVEC_E_EMPTY = 5    /* no visible triangles landed inside the viewport */
} pvvec_status;

typedef enum pvvec_cmap_id {
  PVVEC_CMAP_VIRIDIS = 0,
  PVVEC_CMAP_PLASMA = 1,
  PVVEC_CMAP_INFERNO = 2,
  PVVEC_CMAP_MAGMA = 3,
  PVVEC_CMAP_CIVIDIS = 4,
  PVVEC_CMAP_COOLWARM = 5,
  PVVEC_CMAP_TURBO = 6,
  PVVEC_CMAP_JET = 7,
  PVVEC_CMAP_RDBU = 8,
  PVVEC_CMAP_GREYS = 9,
  PVVEC_CMAP_CUSTOM = 100
} pvvec_cmap_id;

typedef enum pvvec_projection {
  PVVEC_PROJ_ORTHOGRAPHIC = 0,
  PVVEC_PROJ_PERSPECTIVE = 1
} pvvec_projection;

typedef enum pvvec_font_family {
  PVVEC_FONT_SANS = 0,  /* Helvetica / Arial / sans-serif */
  PVVEC_FONT_SERIF = 1, /* Times-Roman / Times New Roman / academic paper serif */
  PVVEC_FONT_MONO = 2   /* Courier / monospace */
} pvvec_font_family;

typedef enum pvvec_polyline_kind {
  PVVEC_LINE_ISOLINE = 0,      /* interior contour lines between iso-bands */
  PVVEC_LINE_SILHOUETTE = 1,   /* outer boundary and depth-jump occlusion silhouettes */
  PVVEC_LINE_CREASE = 2,       /* sharp dihedral feature edges */
  PVVEC_LINE_PATCH_BORDER = 3, /* boundary between active (mask != 0) and inactive regions */
  PVVEC_LINE_MESH_EDGE = 4     /* visible triangle wireframe edges (when requested) */
} pvvec_polyline_kind;

/* ABI version built into the loaded library; compare for equality with PVVEC_ABI_VERSION. */
PVVEC_API uint32_t pvvec_abi_version(void);

/* Human-readable static string for any pvvec_status; never NULL. */
PVVEC_API const char *pvvec_status_message(int status);

/* Borrowed view over a triangulated 3D surface mesh and optional scalar / mask arrays.
 *
 * `points` holds `n_points * 3` XYZ doubles; `triangles` holds `n_triangles * 3`
 * zero-based vertex indices. At most one of `point_scalars` (`n_points` doubles)
 * and `tri_scalars` (`n_triangles` doubles) is non-NULL; when both are NULL,
 * camera-space surface Z is contoured. When `tri_mask` (`n_triangles` bytes) is
 * non-NULL, triangles with `tri_mask[t] == 0` render as neutral silhouette
 * context using `inactive_fill_rgba` while triangles with `tri_mask[t] != 0`
 * carry the active scalar contour bands. */
typedef struct pvvec_mesh_view {
  const double *points;
  uint64_t n_points;
  const int32_t *triangles;
  uint64_t n_triangles;
  const double *point_scalars;
  const double *tri_scalars;
  const uint8_t *tri_mask;
} pvvec_mesh_view;

/* Rendering, contouring, camera, and styling options. Initialize with
 * pvvec_options_init() before overriding individual fields. */
typedef struct pvvec_options {
  double width_pt;
  double height_pt;
  double margin_pt;
  int32_t grid_width;
  int32_t grid_height;
  int32_t n_threads;

  int32_t auto_camera;
  double view_dir[3];
  double eye[3];
  double focal[3];
  double view_up[3];
  int32_t projection;
  double fov_deg;
  double ortho_half_height;
  double pad_fraction;
  int32_t cull_backfaces;

  int32_t n_bands;
  int32_t cmap;
  const uint8_t *custom_rgba; /* n_bands * 4 RGBA bytes when cmap == PVVEC_CMAP_CUSTOM */
  int32_t has_clim;
  double clim_min;
  double clim_max;
  double smooth_sigma;
  int32_t halo_cells;
  double simplify_tol_pt;

  int32_t shade_bands;
  double shade_strength;
  int32_t draw_isolines;
  double isoline_width_pt;
  double isoline_opacity;
  int32_t draw_silhouette;
  double silhouette_width_pt;
  int32_t draw_creases;
  double crease_angle_deg;
  double crease_width_pt;
  int32_t draw_patch_border;
  double patch_border_width_pt;
  int32_t draw_mesh_edges;
  double mesh_edge_width_pt;
  double mesh_edge_opacity;

  uint8_t inactive_fill_rgba[4];
  uint8_t background_rgba[4];

  int32_t draw_scalar_bar;
  const char *scalar_bar_title;
  const char *title;
  int32_t font_family;
  int32_t decimals;
} pvvec_options;

/* Populate `opts` with documented defaults. Returns PVVEC_E_INVALID if `opts` is NULL. */
PVVEC_API pvvec_status pvvec_options_init(pvvec_options *opts);

typedef struct pvvec_result pvvec_result;

typedef struct pvvec_summary {
  double clim_min;
  double clim_max;
  double plot_bounds[4]; /* [x0, y0, x1, y1] in canvas points (origin bottom-left) */
  uint32_t n_bands;
  uint32_t n_iso_rings;
  uint32_t n_shade_bands;
  uint32_t n_shade_rings;
  uint32_t n_inactive_rings;
  uint32_t n_silhouette_rings;
  uint32_t n_polylines[5];
  uint64_t n_visible_triangles;
  uint64_t total_output_vertices;
} pvvec_summary;

typedef struct pvvec_band_info {
  double level_lo;
  double level_hi;
  uint8_t rgba[4];
  uint32_t first_ring;
  uint32_t ring_count;
} pvvec_band_info;

/* Run the 3D scalar Z-buffer, marching-triangles iso-band extraction, vector
 * simplification, and silhouette/crease extraction. On success `*out` receives
 * an owned handle released with pvvec_result_free(). On failure `*out` is NULL. */
PVVEC_API pvvec_status pvvec_render(const pvvec_mesh_view *mesh, const pvvec_options *opts,
                                    pvvec_result **out);

/* Release a result handle and any cached SVG/PDF buffers it owns. Accepts NULL. */
PVVEC_API void pvvec_result_free(pvvec_result *res);

/* Summary statistics and geometry counts for `res`. */
PVVEC_API pvvec_status pvvec_result_summary(const pvvec_result *res, pvvec_summary *out);

/* Describe discrete contour band `band` in `[0, n_bands)`. */
PVVEC_API pvvec_status pvvec_result_band_info(const pvvec_result *res, uint32_t band,
                                              pvvec_band_info *out);

/* Closed 2D polygon ring `ring_index` in `[0, n_iso_rings)`. `*xy` points to
 * `(*n_verts) * 2` interleaved `(x, y)` coordinates in canvas points (origin
 * bottom-left), owned by `res` until pvvec_result_free(). */
PVVEC_API pvvec_status pvvec_result_iso_ring(const pvvec_result *res, uint32_t ring_index,
                                             const double **xy, uint32_t *n_verts);

/* Describe translucent 3D studio-lighting glaze band `band` in `[0, n_shade_bands)`. */
PVVEC_API pvvec_status pvvec_result_shade_band_info(const pvvec_result *res, uint32_t band,
                                                    pvvec_band_info *out);

/* Closed 2D polygon ring `ring_index` in `[0, n_shade_rings)` for 3D lighting glazes. */
PVVEC_API pvvec_status pvvec_result_shade_ring(const pvvec_result *res, uint32_t ring_index,
                                               const double **xy, uint32_t *n_verts);

/* Closed 2D polygon ring `ring_index` in `[0, n_inactive_rings)` for neutral
 * (`tri_mask == 0`) mesh regions. */
PVVEC_API pvvec_status pvvec_result_inactive_ring(const pvvec_result *res, uint32_t ring_index,
                                                  const double **xy, uint32_t *n_verts);

/* Closed 2D outer/hole silhouette clip ring `ring_index` in `[0, n_silhouette_rings)`. */
PVVEC_API pvvec_status pvvec_result_silhouette_ring(const pvvec_result *res, uint32_t ring_index,
                                                    const double **xy, uint32_t *n_verts);

/* Open/closed 2D stroke polyline `index` for `kind` (`pvvec_polyline_kind`). */
PVVEC_API pvvec_status pvvec_result_polyline(const pvvec_result *res, int32_t kind, uint32_t index,
                                             const double **xy, uint32_t *n_verts);

/* Serialize `res` as a standalone SVG 1.1 document. `*data` (UTF-8, NUL-terminated)
 * is owned by `res` until pvvec_result_free(); `*size` excludes the trailing NUL. */
PVVEC_API pvvec_status pvvec_result_svg_bytes(pvvec_result *res, const char **data, uint64_t *size);

/* Serialize `res` as a standalone single-page PDF 1.4 vector document. `*data`
 * is owned by `res` until pvvec_result_free(). */
PVVEC_API pvvec_status pvvec_result_pdf_bytes(pvvec_result *res, const uint8_t **data,
                                              uint64_t *size);

/* Write serialized SVG or PDF directly to `path`. */
PVVEC_API pvvec_status pvvec_result_write_svg_file(pvvec_result *res, const char *path);
PVVEC_API pvvec_status pvvec_result_write_pdf_file(pvvec_result *res, const char *path);

/* Rasterize `res` directly into a caller-supplied RGBA8888 buffer (`width_px * height_px * 4`
 * bytes) using multi-threaded 4x-supersampled even-odd vector scanlines, studio-lighting
 * glazes, analytic anti-aliased strokes, scalar bar, and built-in vector typography.
 * When `flip_y != 0`, row 0 is the bottom scanline (matching VTK ImageData / OpenGL). */
PVVEC_API pvvec_status pvvec_result_render_rgba(const pvvec_result *res, int32_t width_px,
                                                int32_t height_px, int32_t flip_y,
                                                int32_t n_threads, uint8_t *rgba_out);

#ifdef __cplusplus
}
#endif

#endif /* PVVEC_PVVEC_H */
