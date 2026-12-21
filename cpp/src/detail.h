#ifndef PVVEC_DETAIL_H
#define PVVEC_DETAIL_H

#include <pvvec/pvvec.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace pvvec {

struct Vec3 {
  double x = 0.0;
  double y = 0.0;
  double z = 0.0;

  Vec3 operator+(const Vec3 &o) const { return {x + o.x, y + o.y, z + o.z}; }
  Vec3 operator-(const Vec3 &o) const { return {x - o.x, y - o.y, z - o.z}; }
  Vec3 operator*(double s) const { return {x * s, y * s, z * s}; }
};

inline double dot(const Vec3 &a, const Vec3 &b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

inline Vec3 cross(const Vec3 &a, const Vec3 &b) {
  return {
      a.y * b.z - a.z * b.y,
      a.z * b.x - a.x * b.z,
      a.x * b.y - a.y * b.x,
  };
}

inline double norm(const Vec3 &a) { return std::sqrt(dot(a, a)); }

inline Vec3 normalized(const Vec3 &a, bool *ok = nullptr) {
  const double len = norm(a);
  if (!(len > 1e-30) || !std::isfinite(len)) {
    if (ok != nullptr) *ok = false;
    return {0.0, 0.0, 0.0};
  }
  if (ok != nullptr) *ok = true;
  return {a.x / len, a.y / len, a.z / len};
}

struct Ring2D {
  std::vector<double> xy;  // interleaved (x, y), closed without duplicating first vertex
};

struct Polyline2D {
  std::vector<double> xy;  // interleaved (x, y), >= 2 vertices
};

struct BandRecord {
  double level_lo = 0.0;
  double level_hi = 0.0;
  std::array<uint8_t, 4> rgba = {0, 0, 0, 255};
  uint32_t first_ring = 0;
  uint32_t ring_count = 0;
};

struct ViewportLayout {
  double width_pt = 540.0;
  double height_pt = 405.0;
  double plot_x0 = 18.0;
  double plot_y0 = 18.0;
  double plot_x1 = 450.0;
  double plot_y1 = 387.0;
  double cbar_x0 = 468.0;
  double cbar_x1 = 482.0;
  double cbar_y0 = 36.0;
  double cbar_y1 = 369.0;
  bool has_cbar = true;
  bool has_title = false;
};

struct CameraTransform {
  Vec3 eye;
  Vec3 focal;
  Vec3 right;    // +X screen
  Vec3 up;       // +Y screen
  Vec3 forward;  // from eye toward focal (so depth toward viewer = -dot(p - focal, forward))
  bool perspective = false;
  double focal_dist = 1.0;
  double tan_half_fov = 0.2679491924311227;
  double xmin = -1.0;
  double xmax = 1.0;
  double ymin = -1.0;
  double ymax = 1.0;

  // Project 3D world point to camera plane (cx, cy) and viewer depth cz (larger cz = closer).
  bool project(const Vec3 &p, double *cx, double *cy, double *cz) const {
    if (!perspective) {
      const Vec3 d = p - focal;
      *cx = dot(d, right);
      *cy = dot(d, up);
      *cz = -dot(d, forward);
      return std::isfinite(*cx) && std::isfinite(*cy) && std::isfinite(*cz);
    }
    const Vec3 rel = p - eye;
    const double depth_along_view = dot(rel, forward);
    if (!(depth_along_view > 1e-9 * focal_dist)) {
      return false;
    }
    const double scale = 1.0 / (depth_along_view * tan_half_fov);
    *cx = dot(rel, right) * scale;
    *cy = dot(rel, up) * scale;
    *cz = -depth_along_view;
    return std::isfinite(*cx) && std::isfinite(*cy) && std::isfinite(*cz);
  }
};

struct ZBufferOutput {
  int32_t W = 0;
  int32_t H = 0;
  std::vector<float> zbuf;          // (H * W) frontmost cz (-inf on background)
  std::vector<float> scalar_raw;    // (H * W) frontmost scalar (NaN on background/inactive)
  std::vector<float> scalar_field;  // (H * W) halo-extrapolated + smoothed scalar
  std::vector<float> light_field;   // (H * W) smoothed studio lighting in [0, 1] (NaN on bg)
  std::vector<uint8_t> flag;        // (H * W) 0xFF = bg, 0 = inactive mesh, 1 = active mesh
  std::vector<int32_t> tri_id;      // (H * W) frontmost triangle index (-1 on bg)

  int32_t W2 = 0;
  int32_t H2 = 0;
  std::vector<float> zbuf_ssaa;   // (H2 * W2) 2x supersampled frontmost cz (-inf on bg)
  std::vector<float> occ_ssaa;    // (H2 * W2) 2x supersampled mesh occupancy (0 or 1)
  std::vector<float> inact_ssaa;  // (H2 * W2) 2x supersampled inactive-region occupancy

  std::vector<double> cam_xyz;     // (n_points * 3) projected (cx, cy, cz)
  std::vector<uint8_t> pt_valid;   // (n_points) 1 if point projected cleanly
  std::vector<Vec3> tri_normals;   // (n_triangles) camera-space unit face normals
  std::vector<uint8_t> tri_front;  // (n_triangles) 1 if front-facing toward viewer
  uint64_t visible_triangles = 0;
  double auto_smin = 0.0;
  double auto_smax = 1.0;
  bool has_active_scalars = false;
  bool has_inactive = false;
};

// Palette lookup: returns n_bands RGBA colors in [0..255].
inline std::vector<std::array<uint8_t, 4>> resolve_colormap(int32_t cmap_id, int32_t n_bands,
                                                            const uint8_t *custom_rgba) {
  std::vector<std::array<uint8_t, 4>> out(static_cast<size_t>(n_bands));
  if (cmap_id == PVVEC_CMAP_CUSTOM && custom_rgba != nullptr) {
    for (int32_t i = 0; i < n_bands; ++i) {
      out[static_cast<size_t>(i)] = {
          custom_rgba[4 * i + 0],
          custom_rgba[4 * i + 1],
          custom_rgba[4 * i + 2],
          custom_rgba[4 * i + 3],
      };
    }
    return out;
  }

  using Stop = std::array<uint8_t, 3>;
  static constexpr std::array<Stop, 9> kViridis = {{
      {68, 1, 84},
      {71, 44, 122},
      {59, 81, 139},
      {44, 113, 142},
      {33, 144, 141},
      {39, 173, 129},
      {92, 200, 99},
      {170, 220, 50},
      {253, 231, 37},
  }};
  static constexpr std::array<Stop, 9> kPlasma = {{
      {13, 8, 135},
      {75, 3, 161},
      {125, 3, 168},
      {168, 34, 150},
      {203, 70, 121},
      {229, 107, 93},
      {248, 148, 65},
      {253, 195, 40},
      {240, 249, 33},
  }};
  static constexpr std::array<Stop, 9> kInferno = {{
      {0, 0, 4},
      {31, 12, 72},
      {85, 15, 109},
      {136, 34, 106},
      {186, 54, 85},
      {227, 89, 51},
      {249, 140, 10},
      {249, 201, 50},
      {252, 255, 164},
  }};
  static constexpr std::array<Stop, 9> kMagma = {{
      {0, 0, 4},
      {28, 16, 68},
      {79, 18, 123},
      {129, 37, 129},
      {181, 54, 122},
      {229, 80, 100},
      {251, 135, 97},
      {254, 194, 135},
      {252, 253, 191},
  }};
  static constexpr std::array<Stop, 9> kCividis = {{
      {0, 32, 76},
      {0, 54, 110},
      {42, 74, 108},
      {76, 94, 107},
      {107, 115, 113},
      {140, 137, 120},
      {175, 161, 116},
      {214, 188, 96},
      {253, 234, 69},
  }};
  static constexpr std::array<Stop, 9> kCoolwarm = {{
      {59, 76, 192},
      {98, 130, 234},
      {141, 176, 254},
      {184, 208, 249},
      {221, 221, 221},
      {245, 196, 173},
      {244, 154, 123},
      {222, 96, 77},
      {180, 4, 38},
  }};
  static constexpr std::array<Stop, 9> kTurbo = {{
      {48, 18, 59},
      {70, 107, 227},
      {40, 188, 235},
      {50, 242, 152},
      {164, 252, 60},
      {238, 207, 58},
      {251, 126, 33},
      {208, 47, 5},
      {122, 4, 3},
  }};
  static constexpr std::array<Stop, 9> kJet = {{
      {0, 0, 131},
      {0, 0, 255},
      {0, 128, 255},
      {0, 255, 255},
      {128, 255, 128},
      {255, 255, 0},
      {255, 128, 0},
      {255, 0, 0},
      {128, 0, 0},
  }};
  static constexpr std::array<Stop, 9> kRdBu = {{
      {103, 0, 31},
      {178, 24, 43},
      {214, 96, 77},
      {244, 165, 130},
      {247, 247, 247},
      {146, 197, 222},
      {67, 147, 195},
      {33, 102, 172},
      {5, 48, 97},
  }};
  static constexpr std::array<Stop, 9> kGreys = {{
      {250, 250, 250},
      {225, 225, 225},
      {195, 195, 195},
      {160, 160, 160},
      {128, 128, 128},
      {96, 96, 96},
      {64, 64, 64},
      {32, 32, 32},
      {10, 10, 10},
  }};

  const std::array<Stop, 9> *table = &kViridis;
  switch (cmap_id) {
    case PVVEC_CMAP_PLASMA:
      table = &kPlasma;
      break;
    case PVVEC_CMAP_INFERNO:
      table = &kInferno;
      break;
    case PVVEC_CMAP_MAGMA:
      table = &kMagma;
      break;
    case PVVEC_CMAP_CIVIDIS:
      table = &kCividis;
      break;
    case PVVEC_CMAP_COOLWARM:
      table = &kCoolwarm;
      break;
    case PVVEC_CMAP_TURBO:
      table = &kTurbo;
      break;
    case PVVEC_CMAP_JET:
      table = &kJet;
      break;
    case PVVEC_CMAP_RDBU:
      table = &kRdBu;
      break;
    case PVVEC_CMAP_GREYS:
      table = &kGreys;
      break;
    default:
      table = &kViridis;
      break;
  }

  for (int32_t i = 0; i < n_bands; ++i) {
    const double t =
        (n_bands <= 1) ? 0.5 : static_cast<double>(i) / static_cast<double>(n_bands - 1);
    const double pos = std::clamp(t, 0.0, 1.0) * 8.0;
    const size_t idx = std::min<size_t>(7, static_cast<size_t>(std::floor(pos)));
    const double frac = pos - static_cast<double>(idx);
    const auto &c0 = (*table)[idx];
    const auto &c1 = (*table)[idx + 1];
    auto lerp_u8 = [frac](uint8_t a, uint8_t b) -> uint8_t {
      const double v = (1.0 - frac) * static_cast<double>(a) + frac * static_cast<double>(b);
      return static_cast<uint8_t>(std::clamp(std::round(v), 0.0, 255.0));
    };
    out[static_cast<size_t>(i)] = {lerp_u8(c0[0], c1[0]), lerp_u8(c0[1], c1[1]),
                                   lerp_u8(c0[2], c1[2]), 255};
  }
  return out;
}

inline ViewportLayout compute_layout(const pvvec_options &opts) {
  ViewportLayout lay;
  lay.width_pt = opts.width_pt;
  lay.height_pt = opts.height_pt;
  lay.has_cbar = (opts.draw_scalar_bar != 0);
  lay.has_title = (opts.title != nullptr && opts.title[0] != '\0');

  const double m = std::max(2.0, opts.margin_pt);
  const double top_extra = lay.has_title ? 22.0 : 0.0;
  const double right_extra = lay.has_cbar ? 74.0 : 0.0;

  lay.plot_x0 = m;
  lay.plot_y0 = m;
  lay.plot_x1 = std::max(lay.plot_x0 + 24.0, opts.width_pt - m - right_extra);
  lay.plot_y1 = std::max(lay.plot_y0 + 24.0, opts.height_pt - m - top_extra);

  const double ph = lay.plot_y1 - lay.plot_y0;
  lay.cbar_x0 = lay.plot_x1 + 12.0;
  lay.cbar_x1 = lay.cbar_x0 + 12.0;
  lay.cbar_y0 = lay.plot_y0 + 0.08 * ph;
  lay.cbar_y1 = lay.plot_y1 - 0.08 * ph;
  return lay;
}

inline pvvec_status build_camera(const pvvec_mesh_view &mesh, const pvvec_options &opts,
                                 const ViewportLayout &lay, CameraTransform *cam) {
  if (mesh.n_points == 0) return PVVEC_E_INVALID;

  Vec3 bmin = {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity(),
               std::numeric_limits<double>::infinity()};
  Vec3 bmax = {-std::numeric_limits<double>::infinity(), -std::numeric_limits<double>::infinity(),
               -std::numeric_limits<double>::infinity()};
  uint64_t finite_pts = 0;
  for (uint64_t i = 0; i < mesh.n_points; ++i) {
    const double x = mesh.points[3 * i + 0];
    const double y = mesh.points[3 * i + 1];
    const double z = mesh.points[3 * i + 2];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;
    bmin.x = std::min(bmin.x, x);
    bmin.y = std::min(bmin.y, y);
    bmin.z = std::min(bmin.z, z);
    bmax.x = std::max(bmax.x, x);
    bmax.y = std::max(bmax.y, y);
    bmax.z = std::max(bmax.z, z);
    ++finite_pts;
  }
  if (finite_pts == 0) return PVVEC_E_INVALID;

  const Vec3 center = (bmin + bmax) * 0.5;
  const double diag = std::max(1e-9, norm(bmax - bmin));

  bool ok = false;
  Vec3 up_hint = normalized({opts.view_up[0], opts.view_up[1], opts.view_up[2]}, &ok);
  if (!ok) return PVVEC_E_INVALID;

  if (opts.auto_camera != 0) {
    Vec3 vdir = normalized({opts.view_dir[0], opts.view_dir[1], opts.view_dir[2]}, &ok);
    if (!ok) return PVVEC_E_INVALID;
    cam->focal = center;
    cam->focal_dist = 2.6 * diag;
    cam->eye = center + vdir * cam->focal_dist;
    cam->forward = vdir * -1.0;
  } else {
    cam->eye = {opts.eye[0], opts.eye[1], opts.eye[2]};
    cam->focal = {opts.focal[0], opts.focal[1], opts.focal[2]};
    const Vec3 diff = cam->focal - cam->eye;
    cam->focal_dist = norm(diff);
    cam->forward = normalized(diff, &ok);
    if (!ok) return PVVEC_E_INVALID;
  }

  // Handle view_up collinear with forward cleanly.
  if (std::abs(dot(up_hint, cam->forward)) > 0.9995) {
    up_hint = (std::abs(cam->forward.y) < 0.9) ? Vec3{0.0, 1.0, 0.0} : Vec3{1.0, 0.0, 0.0};
  }
  cam->right = normalized(cross(cam->forward, up_hint), &ok);
  if (!ok) return PVVEC_E_INVALID;
  cam->up = normalized(cross(cam->right, cam->forward), &ok);
  if (!ok) return PVVEC_E_INVALID;

  cam->perspective = (opts.projection == PVVEC_PROJ_PERSPECTIVE);
  const double fov_rad = std::clamp(opts.fov_deg, 1.0, 150.0) * (3.14159265358979323846 / 180.0);
  cam->tan_half_fov = std::tan(0.5 * fov_rad);

  double cxmin = std::numeric_limits<double>::infinity();
  double cxmax = -std::numeric_limits<double>::infinity();
  double cymin = std::numeric_limits<double>::infinity();
  double cymax = -std::numeric_limits<double>::infinity();
  uint64_t proj_ok = 0;

  for (uint64_t i = 0; i < mesh.n_points; ++i) {
    const Vec3 p = {mesh.points[3 * i + 0], mesh.points[3 * i + 1], mesh.points[3 * i + 2]};
    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;
    if (cam->project(p, &cx, &cy, &cz)) {
      cxmin = std::min(cxmin, cx);
      cxmax = std::max(cxmax, cx);
      cymin = std::min(cymin, cy);
      cymax = std::max(cymax, cy);
      ++proj_ok;
    }
  }
  if (proj_ok == 0) return PVVEC_E_EMPTY;

  const double plot_w = std::max(1.0, lay.plot_x1 - lay.plot_x0);
  const double plot_h = std::max(1.0, lay.plot_y1 - lay.plot_y0);
  const double box_aspect = plot_w / plot_h;

  // Negative pad_fraction locks directly to the explicit camera frustum around `focal`
  // so interactive camera pan, zoom, and perspective FOV match VTK 1:1.
  if (opts.auto_camera == 0 && opts.pad_fraction < 0.0) {
    const double hh =
        cam->perspective ? 1.0
                         : ((opts.ortho_half_height > 0.0) ? opts.ortho_half_height
                                                           : std::max(1e-9, 0.5 * (cymax - cymin)));
    const double hw = hh * box_aspect;
    cam->xmin = -hw;
    cam->xmax = +hw;
    cam->ymin = -hh;
    cam->ymax = +hh;
    return PVVEC_OK;
  }

  const double pad = std::max(0.0, opts.pad_fraction);

  const double mid_x = 0.5 * (cxmin + cxmax);
  const double mid_y = 0.5 * (cymin + cymax);
  double half_w = std::max(1e-9, 0.5 * (cxmax - cxmin)) * (1.0 + pad);
  double half_h = std::max(1e-9, 0.5 * (cymax - cymin)) * (1.0 + pad);

  if (!cam->perspective && opts.ortho_half_height > 0.0) {
    half_h = opts.ortho_half_height;
    half_w = half_h * box_aspect;
  } else {
    if (half_w / half_h > box_aspect) {
      half_h = half_w / box_aspect;
    } else {
      half_w = half_h * box_aspect;
    }
  }

  cam->xmin = mid_x - half_w;
  cam->xmax = mid_x + half_w;
  cam->ymin = mid_y - half_h;
  cam->ymax = mid_y + half_h;
  return PVVEC_OK;
}

struct CbarScale {
  int exp10 = 0;
  double inv_scale = 1.0;
  int decimals = 2;
};

inline CbarScale compute_cbar_scale(double clim_min, double clim_max) {
  CbarScale sc;
  const double max_abs = std::max(std::abs(clim_min), std::abs(clim_max));
  const double span = std::max(1e-30, std::abs(clim_max - clim_min));
  if (max_abs >= 1.0e4 || (max_abs > 0.0 && max_abs < 1.0e-2)) {
    sc.exp10 = static_cast<int>(std::floor(std::log10(max_abs)));
    sc.inv_scale = std::pow(10.0, -static_cast<double>(sc.exp10));
    const double scaled_span = span * sc.inv_scale;
    sc.decimals = (scaled_span < 0.25) ? 3 : 2;
  } else if (span < 0.05) {
    sc.decimals = 4;
  } else if (span < 0.5) {
    sc.decimals = 3;
  } else if (span < 10.0) {
    sc.decimals = 2;
  } else {
    sc.decimals = 1;
  }
  return sc;
}

inline std::string format_scaled_tick(double val, const CbarScale &sc) {
  double v = val * sc.inv_scale;
  if (std::abs(v) < 0.5 * std::pow(10.0, -static_cast<double>(sc.decimals))) v = 0.0;
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%.*f", sc.decimals, v);
  return std::string(buf);
}

// Forward declarations of internal pipeline stages.
pvvec_status rasterize_scene(const pvvec_mesh_view &mesh, const pvvec_options &opts,
                             const CameraTransform &cam, int32_t W, int32_t H, ZBufferOutput *out);

void extract_contours_and_isolines(const ZBufferOutput &zb, const ViewportLayout &lay,
                                   const pvvec_options &opts, double clim_min, double clim_max,
                                   std::vector<BandRecord> *bands, std::vector<Ring2D> *iso_rings,
                                   std::vector<BandRecord> *shade_bands,
                                   std::vector<Ring2D> *shade_rings,
                                   std::vector<Polyline2D> *isolines);

void extract_occupancy_rings(const std::vector<float> &occ, int32_t W, int32_t H,
                             const ViewportLayout &lay, double blur_sigma, double simplify_tol_pt,
                             std::vector<Ring2D> *rings);

void extract_silhouettes_and_features(
    const pvvec_mesh_view &mesh, const ZBufferOutput &zb, const ViewportLayout &lay,
    const CameraTransform &cam, const pvvec_options &opts, std::vector<Ring2D> *silhouette_rings,
    std::vector<Ring2D> *inactive_rings, std::vector<Polyline2D> *silhouette_lines,
    std::vector<Polyline2D> *crease_lines, std::vector<Polyline2D> *patch_lines,
    std::vector<Polyline2D> *mesh_lines);

std::string serialize_svg(const pvvec_result &res);
std::vector<uint8_t> serialize_pdf(const pvvec_result &res);
pvvec_status rasterize_preview_rgba(const pvvec_result &res, int32_t width_px, int32_t height_px,
                                    int32_t flip_y, int32_t n_threads, uint8_t *rgba_out);

}  // namespace pvvec

struct pvvec_result {
  // The primary actor owns the legend. Underlays share its viewport.
  std::vector<pvvec_result> underlays;
  double opacity = 1.0;
  const pvvec_result &layer(size_t i) const { return i == underlays.size() ? *this : underlays[i]; }

  pvvec_options opts{};
  pvvec::ViewportLayout layout{};
  double clim_min = 0.0;
  double clim_max = 1.0;
  std::string title_str;
  std::string cbar_title_str;

  std::vector<pvvec::BandRecord> bands;
  std::vector<pvvec::Ring2D> iso_rings;
  std::vector<pvvec::BandRecord> shade_bands;
  std::vector<pvvec::Ring2D> shade_rings;
  std::vector<pvvec::Ring2D> inactive_rings;
  std::vector<pvvec::Ring2D> silhouette_rings;
  std::array<std::vector<pvvec::Polyline2D>, 5> polylines;

  uint64_t n_visible_triangles = 0;
  uint64_t total_output_vertices = 0;

  std::string svg_cache;
  std::vector<uint8_t> pdf_cache;
};

#endif  // PVVEC_DETAIL_H
