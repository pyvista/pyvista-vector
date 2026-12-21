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
#define PVVEC_ABI_VERSION 3u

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

/* One mesh and style per actor. Use common layout and camera options.
 * The primary layer is drawn last and supplies the scalar bar and band queries. */
PVVEC_API pvvec_status pvvec_render_layers(const pvvec_mesh_view *meshes,
                                           const pvvec_options *options, const double *opacity,
                                           uint32_t count, uint32_t primary, pvvec_result **out);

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

/* ------------------------------------------------------------------------- */
/* Raster-to-SVG vectorization of engineering, CAD, and simulation images.    */
/*                                                                           */
/* Input images are borrowed `width * height * 4` RGBA8888 buffers with row 0 */
/* at the top. Decoding image files stays with the caller.                    */
/* ------------------------------------------------------------------------- */

typedef enum pvvec_vectorize_mode {
  PVVEC_VECTORIZE_AUTO = 0,     /* pick COLORMAP or CAD from the image content */
  PVVEC_VECTORIZE_COLORMAP = 1, /* colormap + diffuse/specular unmixing, contour bands */
  PVVEC_VECTORIZE_CAD = 2       /* OKLab region merging, shared Beziers, linear gradients */
} pvvec_vectorize_mode;

/* `cmap` value requesting automatic colormap identification. */
#define PVVEC_CMAP_AUTO (-1)
/* Tri-state option value letting the vectorizer decide. */
#define PVVEC_TRISTATE_AUTO (-1)

typedef struct pvvec_vectorize_options {
  int32_t mode; /* pvvec_vectorize_mode */
  int32_t cmap; /* PVVEC_CMAP_AUTO, a built-in pvvec_cmap_id, or PVVEC_CMAP_CUSTOM */
  const uint8_t
      *custom_lut_rgba;      /* custom_lut_size * 4 bytes, low to high, for PVVEC_CMAP_CUSTOM */
  int32_t custom_lut_size;   /* >= 2 entries */
  int32_t n_bands;           /* contour bands in colormap mode, [2, 256] */
  int32_t shade_bands;       /* emit translucent shadow / specular glazes (colormap mode) */
  int32_t draw_isolines;     /* faint band dividers (colormap mode) */
  int32_t draw_creases;      /* 0, 1, or PVVEC_TRISTATE_AUTO (on in CAD mode) */
  int32_t draw_silhouette;   /* 0, 1, or PVVEC_TRISTATE_AUTO (on when the rim is dark ink) */
  int32_t detect_background; /* model the border-connected backdrop and unmix edge halos */
  int32_t keep_background;   /* emit the detected backdrop as a <rect> */
  double merge_tol;          /* max affine OKLab RMSE for merging regions (CAD mode) */
  int32_t min_region_px;     /* speckle regions below this area are absorbed (CAD mode) */
  double simplify_tol_px;    /* cubic Bezier fitting tolerance in pixels */
} pvvec_vectorize_options;

/* Populate `opts` with documented defaults. */
PVVEC_API pvvec_status pvvec_vectorize_options_init(pvvec_vectorize_options *opts);

typedef struct pvvec_vectorize_result pvvec_vectorize_result;

typedef struct pvvec_vectorize_summary {
  int32_t width_px;
  int32_t height_px;
  int32_t mode_used;    /* PVVEC_VECTORIZE_COLORMAP or PVVEC_VECTORIZE_CAD */
  int32_t cmap_used;    /* fitted colormap id (or PVVEC_CMAP_CUSTOM); -1 in CAD mode */
  uint32_t n_regions;   /* filled band rings (colormap) or regions (CAD) */
  double residual_rmse; /* colormap fit RMSE in sRGB units; -1 in CAD mode */
} pvvec_vectorize_summary;

/* Vectorize an RGBA image into a standalone pure-vector SVG 1.1 document.
 * `opts` may be NULL for defaults. On success `*out` receives an owned handle
 * released with pvvec_vectorize_result_free(). */
PVVEC_API pvvec_status pvvec_vectorize_image(const uint8_t *rgba, int32_t width, int32_t height,
                                             const pvvec_vectorize_options *opts,
                                             pvvec_vectorize_result **out);
PVVEC_API void pvvec_vectorize_result_free(pvvec_vectorize_result *res);
PVVEC_API pvvec_status pvvec_vectorize_result_summary(const pvvec_vectorize_result *res,
                                                      pvvec_vectorize_summary *out);
/* `*data` (UTF-8, NUL-terminated) is owned by `res`; `*size` excludes the NUL. */
PVVEC_API pvvec_status pvvec_vectorize_result_svg_bytes(const pvvec_vectorize_result *res,
                                                        const char **data, uint64_t *size);
PVVEC_API pvvec_status pvvec_vectorize_result_write_svg_file(const pvvec_vectorize_result *res,
                                                             const char *path);

typedef enum pvvec_unmix_field {
  PVVEC_UNMIX_SCALAR = 0,   /* normalized scalar s in [0, 1] */
  PVVEC_UNMIX_DIFFUSE = 1,  /* diffuse shading multiplier k_d */
  PVVEC_UNMIX_SPECULAR = 2, /* additive white specular k_s */
  PVVEC_UNMIX_ALPHA = 3     /* foreground coverage in [0, 1] */
} pvvec_unmix_field;

typedef struct pvvec_unmix_result pvvec_unmix_result;

/* Invert c ~= k_d * cmap(s) + k_s * 1 over a shaded colormap render. `cmap` is
 * PVVEC_CMAP_AUTO, a built-in id, or PVVEC_CMAP_CUSTOM with `custom_lut_rgba`. */
PVVEC_API pvvec_status pvvec_unmix_colormap(const uint8_t *rgba, int32_t width, int32_t height,
                                            int32_t cmap, const uint8_t *custom_lut_rgba,
                                            int32_t custom_lut_size, int32_t detect_background,
                                            pvvec_unmix_result **out);
PVVEC_API void pvvec_unmix_result_free(pvvec_unmix_result *res);
PVVEC_API pvvec_status pvvec_unmix_result_info(const pvvec_unmix_result *res, int32_t *cmap_used,
                                               double *residual_rmse);
/* Row-major `height * width` float field (pvvec_unmix_field), owned by `res`. */
PVVEC_API pvvec_status pvvec_unmix_result_field(const pvvec_unmix_result *res, int32_t field,
                                                const float **data);

#ifdef __cplusplus
}
#endif

#endif /* PVVEC_PVVEC_H */
