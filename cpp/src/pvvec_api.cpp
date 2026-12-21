#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>

#include "detail.h"

extern "C" {

uint32_t pvvec_abi_version(void) { return PVVEC_ABI_VERSION; }

const char *pvvec_status_message(int status) {
  switch (status) {
    case PVVEC_OK:
      return "ok";
    case PVVEC_E_IO:
      return "I/O error: output file could not be opened or written";
    case PVVEC_E_RANGE:
      return "range error: band, ring, or polyline index out of range";
    case PVVEC_E_NOMEM:
      return "out of memory";
    case PVVEC_E_INVALID:
      return "invalid argument, malformed mesh connectivity, or non-finite option";
    case PVVEC_E_EMPTY:
      return "no visible triangles landed inside the camera viewport";
    default:
      return "unknown pvvec status";
  }
}

pvvec_status pvvec_options_init(pvvec_options *opts) try {
  if (opts == nullptr) return PVVEC_E_INVALID;
  std::memset(opts, 0, sizeof(*opts));

  opts->width_pt = 540.0;
  opts->height_pt = 405.0;
  opts->margin_pt = 16.0;
  opts->grid_width = 640;
  opts->grid_height = 480;
  opts->n_threads = PVVEC_THREADS_AUTO;

  opts->auto_camera = 1;
  opts->view_dir[0] = 1.0;
  opts->view_dir[1] = 1.0;
  opts->view_dir[2] = 0.85;
  opts->eye[0] = 1.0;
  opts->eye[1] = 1.0;
  opts->eye[2] = 1.0;
  opts->focal[0] = 0.0;
  opts->focal[1] = 0.0;
  opts->focal[2] = 0.0;
  opts->view_up[0] = 0.0;
  opts->view_up[1] = 0.0;
  opts->view_up[2] = 1.0;
  opts->projection = PVVEC_PROJ_ORTHOGRAPHIC;
  opts->fov_deg = 30.0;
  opts->ortho_half_height = 0.0;
  opts->pad_fraction = 0.05;
  opts->cull_backfaces = 0;

  opts->n_bands = 12;
  opts->cmap = PVVEC_CMAP_VIRIDIS;
  opts->custom_rgba = nullptr;
  opts->has_clim = 0;
  opts->clim_min = 0.0;
  opts->clim_max = 1.0;
  opts->smooth_sigma = 0.65;
  opts->halo_cells = 3;
  opts->simplify_tol_pt = 0.22;

  opts->shade_bands = 1;
  opts->shade_strength = 0.28;
  opts->draw_isolines = 1;
  opts->isoline_width_pt = 0.24;
  opts->isoline_opacity = 0.25;
  opts->draw_silhouette = 1;
  opts->silhouette_width_pt = 0.75;
  opts->draw_creases = 1;
  opts->crease_angle_deg = 32.0;
  opts->crease_width_pt = 0.45;
  opts->draw_patch_border = 1;
  opts->patch_border_width_pt = 0.55;
  opts->draw_mesh_edges = 0;
  opts->mesh_edge_width_pt = 0.20;
  opts->mesh_edge_opacity = 0.25;

  opts->inactive_fill_rgba[0] = 230;
  opts->inactive_fill_rgba[1] = 232;
  opts->inactive_fill_rgba[2] = 235;
  opts->inactive_fill_rgba[3] = 255;

  opts->background_rgba[0] = 255;
  opts->background_rgba[1] = 255;
  opts->background_rgba[2] = 255;
  opts->background_rgba[3] = 255;

  opts->draw_scalar_bar = 1;
  opts->scalar_bar_title = nullptr;
  opts->title = nullptr;
  opts->font_family = PVVEC_FONT_SANS;
  opts->decimals = 2;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

static pvvec_status render_actor(const pvvec_mesh_view *frame, const pvvec_mesh_view *mesh,
                                 const pvvec_options *opts_in, pvvec_result **out,
                                 pvvec::CameraTransform &cam, bool &camera_ready) try {
  if (out == nullptr) return PVVEC_E_INVALID;
  *out = nullptr;
  if (mesh == nullptr || mesh->points == nullptr || mesh->triangles == nullptr) {
    return PVVEC_E_INVALID;
  }
  if (mesh->n_points < 3 || mesh->n_triangles < 1) {
    return PVVEC_E_INVALID;
  }
  if (mesh->point_scalars != nullptr && mesh->tri_scalars != nullptr) {
    return PVVEC_E_INVALID;
  }

  pvvec_options opts{};
  if (opts_in != nullptr) {
    opts = *opts_in;
  } else {
    pvvec_options_init(&opts);
  }

  if (!(opts.width_pt >= 36.0 && opts.width_pt <= 14400.0) ||
      !(opts.height_pt >= 36.0 && opts.height_pt <= 14400.0) || !std::isfinite(opts.margin_pt)) {
    return PVVEC_E_INVALID;
  }
  if (opts.n_bands < 2 || opts.n_bands > 256) {
    return PVVEC_E_INVALID;
  }
  if (opts.cmap == PVVEC_CMAP_CUSTOM && opts.custom_rgba == nullptr) {
    return PVVEC_E_INVALID;
  }
  if (opts.has_clim != 0 && (!std::isfinite(opts.clim_min) || !std::isfinite(opts.clim_max) ||
                             !(opts.clim_max > opts.clim_min))) {
    return PVVEC_E_INVALID;
  }

  const pvvec::ViewportLayout lay = pvvec::compute_layout(opts);
  const double plot_aspect = (lay.plot_x1 - lay.plot_x0) / std::max(1.0, lay.plot_y1 - lay.plot_y0);

  int32_t gw = opts.grid_width;
  int32_t gh = opts.grid_height;
  if (gw <= 0 && gh <= 0) {
    gh = 480;
    gw = static_cast<int32_t>(std::round(static_cast<double>(gh) * plot_aspect));
  } else if (gw <= 0) {
    gw = static_cast<int32_t>(std::round(static_cast<double>(gh) * plot_aspect));
  } else if (gh <= 0) {
    gh = static_cast<int32_t>(std::round(static_cast<double>(gw) / plot_aspect));
  }
  if (gw < 16 || gw > 2800 || gh < 16 || gh > 2800) {
    return PVVEC_E_INVALID;
  }

  if (!camera_ready) {
    const auto status = pvvec::build_camera(*frame, opts, lay, &cam);
    if (status != PVVEC_OK) return status;
    camera_ready = true;
  }

  pvvec::ZBufferOutput zb{};
  const pvvec_status rstat = pvvec::rasterize_scene(*mesh, opts, cam, gw, gh, &zb);
  if (rstat != PVVEC_OK) return rstat;

  auto res = std::make_unique<pvvec_result>();
  res->opts = opts;
  res->opts.title = nullptr;
  res->opts.scalar_bar_title = nullptr;
  res->opts.custom_rgba = nullptr;
  res->layout = lay;
  if (opts.title != nullptr) res->title_str = opts.title;
  if (opts.scalar_bar_title != nullptr) res->cbar_title_str = opts.scalar_bar_title;

  res->clim_min = (opts.has_clim != 0) ? opts.clim_min : zb.auto_smin;
  res->clim_max = (opts.has_clim != 0) ? opts.clim_max : zb.auto_smax;
  res->n_visible_triangles = zb.visible_triangles;

  pvvec::extract_contours_and_isolines(zb, lay, opts, res->clim_min, res->clim_max, &res->bands,
                                       &res->iso_rings, &res->shade_bands, &res->shade_rings,
                                       &res->polylines[PVVEC_LINE_ISOLINE]);

  pvvec::extract_silhouettes_and_features(
      *mesh, zb, lay, cam, opts, &res->silhouette_rings, &res->inactive_rings,
      &res->polylines[PVVEC_LINE_SILHOUETTE], &res->polylines[PVVEC_LINE_CREASE],
      &res->polylines[PVVEC_LINE_PATCH_BORDER], &res->polylines[PVVEC_LINE_MESH_EDGE]);

  uint64_t total_v = 0;
  for (const auto &r : res->iso_rings) total_v += r.xy.size() / 2;
  for (const auto &r : res->shade_rings) total_v += r.xy.size() / 2;
  for (const auto &r : res->inactive_rings) total_v += r.xy.size() / 2;
  for (const auto &r : res->silhouette_rings) total_v += r.xy.size() / 2;
  for (const auto &vec : res->polylines) {
    for (const auto &ln : vec) total_v += ln.xy.size() / 2;
  }
  res->total_output_vertices = total_v;

  *out = res.release();
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_render(const pvvec_mesh_view *mesh, const pvvec_options *opts,
                          pvvec_result **out) try {
  pvvec::CameraTransform camera{};
  bool camera_ready = false;
  return render_actor(mesh, mesh, opts, out, camera, camera_ready);
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_render_layers(const pvvec_mesh_view *meshes, const pvvec_options *options,
                                 const double *opacity, uint32_t count, uint32_t primary,
                                 pvvec_result **out) try {
  if (!out) return PVVEC_E_INVALID;
  *out = nullptr;
  if (!meshes || !options || !opacity || primary >= count) return PVVEC_E_INVALID;

  if (count == 1 && opacity[0] == 1.0) return pvvec_render(meshes, options, out);

  // Auto-fit once to the entire scene, including for oblique perspective views.
  std::vector<double> points;
  for (uint32_t i = 0; i < count; ++i) {
    const auto &m = meshes[i];
    if (!m.points || !(opacity[i] >= 0 && opacity[i] <= 1) ||
        m.n_points > (points.max_size() - points.size()) / 3)
      return PVVEC_E_INVALID;
    points.insert(points.end(), m.points, m.points + 3 * m.n_points);
  }
  pvvec_mesh_view frame{};
  frame.points = points.data();
  frame.n_points = points.size() / 3;

  pvvec::CameraTransform camera{};
  bool camera_ready = false;
  std::unique_ptr<pvvec_result> scene;
  for (uint32_t k = 0; k < count; ++k) {
    const uint32_t i = k == 0 ? primary : (k <= primary ? k - 1 : k);
    pvvec_result *raw = nullptr;
    const auto status = render_actor(&frame, &meshes[i], &options[i], &raw, camera, camera_ready);
    if (status == PVVEC_E_EMPTY) continue;
    if (status != PVVEC_OK) return status;
    std::unique_ptr<pvvec_result> actor(raw);
    actor->opacity = opacity[i];
    // A clipped primary must not leave its legend attached to another field.
    if (i != primary) actor->layout.has_cbar = false;
    if (!scene) {
      scene = std::move(actor);
    } else {
      actor->layout.has_title = false;
      scene->n_visible_triangles += actor->n_visible_triangles;
      scene->total_output_vertices += actor->total_output_vertices;
      scene->underlays.push_back(std::move(*actor));
    }
  }
  if (!scene) return PVVEC_E_EMPTY;
  *out = scene.release();
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

void pvvec_result_free(pvvec_result *res) try { delete res; } catch (...) {
}

pvvec_status pvvec_result_summary(const pvvec_result *res, pvvec_summary *out) try {
  if (res == nullptr || out == nullptr) return PVVEC_E_INVALID;
  std::memset(out, 0, sizeof(*out));
  out->clim_min = res->clim_min;
  out->clim_max = res->clim_max;
  out->plot_bounds[0] = res->layout.plot_x0;
  out->plot_bounds[1] = res->layout.plot_y0;
  out->plot_bounds[2] = res->layout.plot_x1;
  out->plot_bounds[3] = res->layout.plot_y1;
  out->n_bands = static_cast<uint32_t>(res->bands.size());
  out->n_iso_rings = static_cast<uint32_t>(res->iso_rings.size());
  out->n_shade_bands = static_cast<uint32_t>(res->shade_bands.size());
  out->n_shade_rings = static_cast<uint32_t>(res->shade_rings.size());
  out->n_inactive_rings = static_cast<uint32_t>(res->inactive_rings.size());
  out->n_silhouette_rings = static_cast<uint32_t>(res->silhouette_rings.size());
  for (size_t k = 0; k < 5; ++k) {
    out->n_polylines[k] = static_cast<uint32_t>(res->polylines[k].size());
  }
  out->n_visible_triangles = res->n_visible_triangles;
  out->total_output_vertices = res->total_output_vertices;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_band_info(const pvvec_result *res, uint32_t band,
                                    pvvec_band_info *out) try {
  if (res == nullptr || out == nullptr) return PVVEC_E_INVALID;
  if (band >= res->bands.size()) return PVVEC_E_RANGE;
  const auto &b = res->bands[band];
  out->level_lo = b.level_lo;
  out->level_hi = b.level_hi;
  std::memcpy(out->rgba, b.rgba.data(), 4);
  out->first_ring = b.first_ring;
  out->ring_count = b.ring_count;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_iso_ring(const pvvec_result *res, uint32_t ring_index, const double **xy,
                                   uint32_t *n_verts) try {
  if (res == nullptr || xy == nullptr || n_verts == nullptr) return PVVEC_E_INVALID;
  if (ring_index >= res->iso_rings.size()) return PVVEC_E_RANGE;
  const auto &r = res->iso_rings[ring_index];
  *xy = r.xy.data();
  *n_verts = static_cast<uint32_t>(r.xy.size() / 2);
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_shade_band_info(const pvvec_result *res, uint32_t band,
                                          pvvec_band_info *out) try {
  if (res == nullptr || out == nullptr) return PVVEC_E_INVALID;
  if (band >= res->shade_bands.size()) return PVVEC_E_RANGE;
  const auto &b = res->shade_bands[band];
  out->level_lo = b.level_lo;
  out->level_hi = b.level_hi;
  std::memcpy(out->rgba, b.rgba.data(), 4);
  out->first_ring = b.first_ring;
  out->ring_count = b.ring_count;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_shade_ring(const pvvec_result *res, uint32_t ring_index,
                                     const double **xy, uint32_t *n_verts) try {
  if (res == nullptr || xy == nullptr || n_verts == nullptr) return PVVEC_E_INVALID;
  if (ring_index >= res->shade_rings.size()) return PVVEC_E_RANGE;
  const auto &r = res->shade_rings[ring_index];
  *xy = r.xy.data();
  *n_verts = static_cast<uint32_t>(r.xy.size() / 2);
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_inactive_ring(const pvvec_result *res, uint32_t ring_index,
                                        const double **xy, uint32_t *n_verts) try {
  if (res == nullptr || xy == nullptr || n_verts == nullptr) return PVVEC_E_INVALID;
  if (ring_index >= res->inactive_rings.size()) return PVVEC_E_RANGE;
  const auto &r = res->inactive_rings[ring_index];
  *xy = r.xy.data();
  *n_verts = static_cast<uint32_t>(r.xy.size() / 2);
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_silhouette_ring(const pvvec_result *res, uint32_t ring_index,
                                          const double **xy, uint32_t *n_verts) try {
  if (res == nullptr || xy == nullptr || n_verts == nullptr) return PVVEC_E_INVALID;
  if (ring_index >= res->silhouette_rings.size()) return PVVEC_E_RANGE;
  const auto &r = res->silhouette_rings[ring_index];
  *xy = r.xy.data();
  *n_verts = static_cast<uint32_t>(r.xy.size() / 2);
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_polyline(const pvvec_result *res, int32_t kind, uint32_t index,
                                   const double **xy, uint32_t *n_verts) try {
  if (res == nullptr || xy == nullptr || n_verts == nullptr) return PVVEC_E_INVALID;
  if (kind < 0 || kind >= 5) return PVVEC_E_INVALID;
  const auto &vec = res->polylines[static_cast<size_t>(kind)];
  if (index >= vec.size()) return PVVEC_E_RANGE;
  const auto &ln = vec[index];
  *xy = ln.xy.data();
  *n_verts = static_cast<uint32_t>(ln.xy.size() / 2);
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_svg_bytes(pvvec_result *res, const char **data, uint64_t *size) try {
  if (res == nullptr || data == nullptr || size == nullptr) return PVVEC_E_INVALID;
  if (res->svg_cache.empty()) {
    res->svg_cache = pvvec::serialize_svg(*res);
  }
  *data = res->svg_cache.c_str();
  *size = static_cast<uint64_t>(res->svg_cache.size());
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_pdf_bytes(pvvec_result *res, const uint8_t **data, uint64_t *size) try {
  if (res == nullptr || data == nullptr || size == nullptr) return PVVEC_E_INVALID;
  if (res->pdf_cache.empty()) {
    res->pdf_cache = pvvec::serialize_pdf(*res);
  }
  *data = res->pdf_cache.data();
  *size = static_cast<uint64_t>(res->pdf_cache.size());
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_result_write_svg_file(pvvec_result *res, const char *path) try {
  if (res == nullptr || path == nullptr || path[0] == '\0') return PVVEC_E_INVALID;
  const char *data = nullptr;
  uint64_t size = 0;
  const pvvec_status st = pvvec_result_svg_bytes(res, &data, &size);
  if (st != PVVEC_OK) return st;

  std::FILE *fp = std::fopen(path, "wb");
  if (fp == nullptr) return PVVEC_E_IO;
  const size_t nw = std::fwrite(data, 1, static_cast<size_t>(size), fp);
  const int rc = std::fclose(fp);
  if (nw != static_cast<size_t>(size) || rc != 0) return PVVEC_E_IO;
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_IO;
}

pvvec_status pvvec_result_write_pdf_file(pvvec_result *res, const char *path) try {
  if (res == nullptr || path == nullptr || path[0] == '\0') return PVVEC_E_INVALID;
  const uint8_t *data = nullptr;
  uint64_t size = 0;
  const pvvec_status st = pvvec_result_pdf_bytes(res, &data, &size);
  if (st != PVVEC_OK) return st;

  std::FILE *fp = std::fopen(path, "wb");
  if (fp == nullptr) return PVVEC_E_IO;
  const size_t nw = std::fwrite(data, 1, static_cast<size_t>(size), fp);
  const int rc = std::fclose(fp);
  if (nw != static_cast<size_t>(size) || rc != 0) return PVVEC_E_IO;
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_IO;
}

pvvec_status pvvec_result_render_rgba(const pvvec_result *res, int32_t width_px, int32_t height_px,
                                      int32_t flip_y, int32_t n_threads, uint8_t *rgba_out) try {
  if (res == nullptr || rgba_out == nullptr) return PVVEC_E_INVALID;
  return pvvec::rasterize_preview_rgba(*res, width_px, height_px, flip_y, n_threads, rgba_out);
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

}  // extern "C"
