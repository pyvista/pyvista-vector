#include <algorithm>
#include <cmath>
#include <limits>

#include "detail.h"
#ifndef PVVEC_NO_THREADS
#include <thread>
#endif
#include <vector>

namespace pvvec {
namespace {

int32_t resolve_worker_count(int32_t requested, uint64_t n_tris) {
#ifdef PVVEC_NO_THREADS
  (void)requested;
  (void)n_tris;
  return 1;
#else
  if (requested == 0 || requested == 1) return 1;
  if (requested == PVVEC_THREADS_AUTO && n_tris < 8192) return 1;
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  if (requested < 0) return static_cast<int32_t>(std::min(hw, 16u));
  return std::min<int32_t>(requested, 32);
#endif
}

void gaussian_blur_masked(std::vector<float> *field, const std::vector<uint8_t> &valid,
                          const std::vector<float> &zbuf, float z_jump_tol, int32_t W, int32_t H,
                          double sigma) {
  if (!(sigma > 0.02)) return;
  const int32_t radius = std::clamp(static_cast<int32_t>(std::ceil(3.0 * sigma)), 1, 16);
  std::vector<float> kernel(static_cast<size_t>(2 * radius + 1));
  const double inv2s2 = 1.0 / (2.0 * sigma * sigma);
  for (int32_t k = -radius; k <= radius; ++k) {
    kernel[static_cast<size_t>(k + radius)] =
        static_cast<float>(std::exp(-static_cast<double>(k * k) * inv2s2));
  }

  std::vector<float> tmp(field->size(), std::numeric_limits<float>::quiet_NaN());
  for (int32_t y = 0; y < H; ++y) {
    for (int32_t x = 0; x < W; ++x) {
      const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
      if (!valid[idx]) continue;
      const float z0 = zbuf[idx];
      double acc = 0.0;
      double wsum = 0.0;
      for (int32_t k = -radius; k <= radius; ++k) {
        const int32_t xk = x + k;
        if (xk < 0 || xk >= W) continue;
        const size_t ik = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xk);
        if (valid[ik] && std::isfinite((*field)[ik]) && std::abs(zbuf[ik] - z0) <= z_jump_tol) {
          const double w = kernel[static_cast<size_t>(k + radius)];
          acc += w * static_cast<double>((*field)[ik]);
          wsum += w;
        }
      }
      if (wsum > 0.0) tmp[idx] = static_cast<float>(acc / wsum);
    }
  }

  for (int32_t y = 0; y < H; ++y) {
    for (int32_t x = 0; x < W; ++x) {
      const size_t idx = static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
      if (!valid[idx]) continue;
      const float z0 = zbuf[idx];
      double acc = 0.0;
      double wsum = 0.0;
      for (int32_t k = -radius; k <= radius; ++k) {
        const int32_t yk = y + k;
        if (yk < 0 || yk >= H) continue;
        const size_t ik = static_cast<size_t>(yk) * static_cast<size_t>(W) + static_cast<size_t>(x);
        if (valid[ik] && std::isfinite(tmp[ik]) && std::abs(zbuf[ik] - z0) <= z_jump_tol) {
          const double w = kernel[static_cast<size_t>(k + radius)];
          acc += w * static_cast<double>(tmp[ik]);
          wsum += w;
        }
      }
      if (wsum > 0.0) (*field)[idx] = static_cast<float>(acc / wsum);
    }
  }
}

}  // namespace

pvvec_status rasterize_scene(const pvvec_mesh_view &mesh, const pvvec_options &opts,
                             const CameraTransform &cam, int32_t W, int32_t H, ZBufferOutput *out) {
  out->W = W;
  out->H = H;
  out->W2 = 2 * W;
  out->H2 = 2 * H;

  const size_t npix = static_cast<size_t>(W) * static_cast<size_t>(H);
  const size_t npix2 = static_cast<size_t>(out->W2) * static_cast<size_t>(out->H2);

  out->zbuf.assign(npix, -std::numeric_limits<float>::infinity());
  out->scalar_raw.assign(npix, std::numeric_limits<float>::quiet_NaN());
  out->light_field.clear();
  out->flag.assign(npix, 0xFFu);
  out->tri_id.assign(npix, -1);
  out->zbuf_ssaa.assign(npix2, -std::numeric_limits<float>::infinity());
  out->occ_ssaa.assign(npix2, 0.0f);
  out->inact_ssaa.assign(npix2, 0.0f);

  const bool want_shade = (opts.shade_bands != 0 && opts.shade_strength > 0.01);
  std::vector<float> light_raw;
  if (want_shade) {
    light_raw.assign(npix, std::numeric_limits<float>::quiet_NaN());
  }

  out->cam_xyz.resize(mesh.n_points * 3);
  out->pt_valid.assign(mesh.n_points, 0u);
  for (uint64_t i = 0; i < mesh.n_points; ++i) {
    const Vec3 p = {mesh.points[3 * i + 0], mesh.points[3 * i + 1], mesh.points[3 * i + 2]};
    double cx = 0.0;
    double cy = 0.0;
    double cz = 0.0;
    if (cam.project(p, &cx, &cy, &cz)) {
      out->cam_xyz[3 * i + 0] = cx;
      out->cam_xyz[3 * i + 1] = cy;
      out->cam_xyz[3 * i + 2] = cz;
      out->pt_valid[i] = 1u;
    }
  }

  out->tri_normals.resize(mesh.n_triangles);
  out->tri_front.assign(mesh.n_triangles, 0u);

  const Vec3 key_light = normalized({-0.38, 0.48, 0.79});
  const Vec3 fill_light = normalized({0.46, -0.28, 0.84});
  const double cos_crease =
      std::cos(std::clamp(opts.crease_angle_deg, 1.0, 179.0) * (3.14159265358979323846 / 180.0));

  std::vector<Vec3> vert_normals;
  if (want_shade) {
    vert_normals.assign(mesh.n_points, {0.0, 0.0, 0.0});
  }

  for (uint64_t t = 0; t < mesh.n_triangles; ++t) {
    const int32_t i0 = mesh.triangles[3 * t + 0];
    const int32_t i1 = mesh.triangles[3 * t + 1];
    const int32_t i2 = mesh.triangles[3 * t + 2];
    if (i0 < 0 || i1 < 0 || i2 < 0 || static_cast<uint64_t>(i0) >= mesh.n_points ||
        static_cast<uint64_t>(i1) >= mesh.n_points || static_cast<uint64_t>(i2) >= mesh.n_points) {
      return PVVEC_E_INVALID;
    }
    if (!out->pt_valid[i0] || !out->pt_valid[i1] || !out->pt_valid[i2]) continue;

    const Vec3 p0 = {mesh.points[3 * i0 + 0], mesh.points[3 * i0 + 1], mesh.points[3 * i0 + 2]};
    const Vec3 p1 = {mesh.points[3 * i1 + 0], mesh.points[3 * i1 + 1], mesh.points[3 * i1 + 2]};
    const Vec3 p2 = {mesh.points[3 * i2 + 0], mesh.points[3 * i2 + 1], mesh.points[3 * i2 + 2]};
    const Vec3 cross_n = cross(p1 - p0, p2 - p0);
    bool ok = false;
    const Vec3 nw = normalized(cross_n, &ok);
    if (!ok) continue;

    // Camera-space normal components: right, up, -forward (toward viewer).
    const Vec3 nc = {dot(nw, cam.right), dot(nw, cam.up), -dot(nw, cam.forward)};
    out->tri_normals[t] = nc;
    const double signed_2d = (out->cam_xyz[3 * i1 + 0] - out->cam_xyz[3 * i0 + 0]) *
                                 (out->cam_xyz[3 * i2 + 1] - out->cam_xyz[3 * i0 + 1]) -
                             (out->cam_xyz[3 * i1 + 1] - out->cam_xyz[3 * i0 + 1]) *
                                 (out->cam_xyz[3 * i2 + 0] - out->cam_xyz[3 * i0 + 0]);
    if (signed_2d > 0.0) {
      out->tri_front[t] = 1u;
    }
    if (want_shade) {
      const double area_w = norm(cross_n);
      Vec3 n_vis = nc;
      if (opts.cull_backfaces == 0 && n_vis.z < 0.0) n_vis = n_vis * -1.0;
      const Vec3 wn = n_vis * area_w;
      vert_normals[static_cast<size_t>(i0)] = vert_normals[static_cast<size_t>(i0)] + wn;
      vert_normals[static_cast<size_t>(i1)] = vert_normals[static_cast<size_t>(i1)] + wn;
      vert_normals[static_cast<size_t>(i2)] = vert_normals[static_cast<size_t>(i2)] + wn;
    }
  }

  if (want_shade) {
    for (uint64_t i = 0; i < mesh.n_points; ++i) {
      vert_normals[i] = normalized(vert_normals[i]);
    }
  }

  auto eval_studio_light = [&](const Vec3 &n_in) -> double {
    Vec3 n = n_in;
    if (opts.cull_backfaces == 0 && n.z < 0.0) n = n * -1.0;
    const double k = std::max(0.0, dot(n, key_light));
    const double f = std::max(0.0, dot(n, fill_light));
    const double head = std::max(0.0, n.z);
    // Studio key + soft fill + gentle specular highlight on key-facing ridges.
    const Vec3 half_vec = normalized(key_light + Vec3{0.0, 0.0, 1.0});
    const double spec = std::pow(std::max(0.0, dot(n, half_vec)), 12.0);
    return std::clamp(0.12 + 0.56 * k + 0.18 * f + 0.10 * head + 0.14 * spec, 0.0, 1.0);
  };

  const double sx = static_cast<double>(W) / (cam.xmax - cam.xmin);
  const double sy = static_cast<double>(H) / (cam.ymax - cam.ymin);
  const double sx2 = static_cast<double>(out->W2) / (cam.xmax - cam.xmin);
  const double sy2 = static_cast<double>(out->H2) / (cam.ymax - cam.ymin);

  const int32_t n_workers = resolve_worker_count(opts.n_threads, mesh.n_triangles);

  auto raster_band = [&](int32_t y_begin, int32_t y_end) {
    const int32_t y2_begin = 2 * y_begin;
    const int32_t y2_end = 2 * y_end;

    for (uint64_t t = 0; t < mesh.n_triangles; ++t) {
      const int32_t i0 = mesh.triangles[3 * t + 0];
      const int32_t i1 = mesh.triangles[3 * t + 1];
      const int32_t i2 = mesh.triangles[3 * t + 2];
      if (!out->pt_valid[i0] || !out->pt_valid[i1] || !out->pt_valid[i2]) continue;
      if (opts.cull_backfaces != 0 && !out->tri_front[t]) continue;

      const double x0 = (out->cam_xyz[3 * i0 + 0] - cam.xmin) * sx;
      const double y0 = (out->cam_xyz[3 * i0 + 1] - cam.ymin) * sy;
      const double z0 = out->cam_xyz[3 * i0 + 2];

      const double x1 = (out->cam_xyz[3 * i1 + 0] - cam.xmin) * sx;
      const double y1 = (out->cam_xyz[3 * i1 + 1] - cam.ymin) * sy;
      const double z1 = out->cam_xyz[3 * i1 + 2];

      const double x2 = (out->cam_xyz[3 * i2 + 0] - cam.xmin) * sx;
      const double y2 = (out->cam_xyz[3 * i2 + 1] - cam.ymin) * sy;
      const double z2 = out->cam_xyz[3 * i2 + 2];

      const double denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
      if (std::abs(denom) < 1e-12) continue;
      const double inv_den = 1.0 / denom;

      const int32_t iy0 =
          std::max(y_begin, static_cast<int32_t>(std::floor(std::min({y0, y1, y2}))));
      const int32_t iy1 =
          std::min(y_end - 1, static_cast<int32_t>(std::ceil(std::max({y0, y1, y2}))));
      if (iy0 > iy1) goto ssaa_pass;

      {
        const int32_t ix0 = std::max(0, static_cast<int32_t>(std::floor(std::min({x0, x1, x2}))));
        const int32_t ix1 =
            std::min(W - 1, static_cast<int32_t>(std::ceil(std::max({x0, x1, x2}))));
        if (ix0 <= ix1) {
          const uint8_t mask_val = (mesh.tri_mask == nullptr || mesh.tri_mask[t] != 0) ? 1u : 0u;
          double s0 = z0;
          double s1 = z1;
          double s2 = z2;
          if (mesh.point_scalars != nullptr) {
            s0 = mesh.point_scalars[i0];
            s1 = mesh.point_scalars[i1];
            s2 = mesh.point_scalars[i2];
          } else if (mesh.tri_scalars != nullptr) {
            s0 = s1 = s2 = mesh.tri_scalars[t];
          }

          double l0 = 0.5;
          double l1 = 0.5;
          double l2 = 0.5;
          if (want_shade) {
            Vec3 nf = out->tri_normals[t];
            if (opts.cull_backfaces == 0 && nf.z < 0.0) nf = nf * -1.0;
            auto pick_n = [&](int32_t vi) -> const Vec3 & {
              const Vec3 &vn = vert_normals[static_cast<size_t>(vi)];
              return (dot(nf, vn) >= cos_crease) ? vn : nf;
            };
            l0 = eval_studio_light(pick_n(i0));
            l1 = eval_studio_light(pick_n(i1));
            l2 = eval_studio_light(pick_n(i2));
          }

          for (int32_t py = iy0; py <= iy1; ++py) {
            const double yc = static_cast<double>(py) + 0.5;
            for (int32_t px = ix0; px <= ix1; ++px) {
              const double xc = static_cast<double>(px) + 0.5;
              const double w0 = ((y1 - y2) * (xc - x2) + (x2 - x1) * (yc - y2)) * inv_den;
              const double w1 = ((y2 - y0) * (xc - x2) + (x0 - x2) * (yc - y2)) * inv_den;
              const double w2 = 1.0 - w0 - w1;
              if (w0 < -1e-7 || w1 < -1e-7 || w2 < -1e-7) continue;

              const float z = static_cast<float>(w0 * z0 + w1 * z1 + w2 * z2);
              const size_t idx =
                  static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px);
              if (z > out->zbuf[idx]) {
                out->zbuf[idx] = z;
                out->flag[idx] = mask_val;
                out->tri_id[idx] = static_cast<int32_t>(t);
                if (want_shade) {
                  light_raw[idx] = static_cast<float>(w0 * l0 + w1 * l1 + w2 * l2);
                }
                if (mask_val != 0) {
                  const double sval = w0 * s0 + w1 * s1 + w2 * s2;
                  out->scalar_raw[idx] = std::isfinite(sval)
                                             ? static_cast<float>(sval)
                                             : std::numeric_limits<float>::quiet_NaN();
                } else {
                  out->scalar_raw[idx] = std::numeric_limits<float>::quiet_NaN();
                }
              }
            }
          }
        }
      }

    ssaa_pass:
      // 2x supersampled silhouette and inactive-region occupancy pass.
      {
        const double sx0 = (out->cam_xyz[3 * i0 + 0] - cam.xmin) * sx2;
        const double sy0 = (out->cam_xyz[3 * i0 + 1] - cam.ymin) * sy2;
        const double sx1 = (out->cam_xyz[3 * i1 + 0] - cam.xmin) * sx2;
        const double sy1 = (out->cam_xyz[3 * i1 + 1] - cam.ymin) * sy2;
        const double sx2p = (out->cam_xyz[3 * i2 + 0] - cam.xmin) * sx2;
        const double sy2p = (out->cam_xyz[3 * i2 + 1] - cam.ymin) * sy2;
        const double sden = (sy1 - sy2p) * (sx0 - sx2p) + (sx2p - sx1) * (sy0 - sy2p);
        if (std::abs(sden) < 1e-12) continue;
        const double sinv = 1.0 / sden;

        const int32_t jy0 =
            std::max(y2_begin, static_cast<int32_t>(std::floor(std::min({sy0, sy1, sy2p}))));
        const int32_t jy1 =
            std::min(y2_end - 1, static_cast<int32_t>(std::ceil(std::max({sy0, sy1, sy2p}))));
        const int32_t jx0 =
            std::max(0, static_cast<int32_t>(std::floor(std::min({sx0, sx1, sx2p}))));
        const int32_t jx1 =
            std::min(out->W2 - 1, static_cast<int32_t>(std::ceil(std::max({sx0, sx1, sx2p}))));
        if (jy0 > jy1 || jx0 > jx1) continue;

        const bool is_inact = (mesh.tri_mask != nullptr && mesh.tri_mask[t] == 0);
        for (int32_t py = jy0; py <= jy1; ++py) {
          const double yc = static_cast<double>(py) + 0.5;
          for (int32_t px = jx0; px <= jx1; ++px) {
            const double xc = static_cast<double>(px) + 0.5;
            const double w0 = ((sy1 - sy2p) * (xc - sx2p) + (sx2p - sx1) * (yc - sy2p)) * sinv;
            const double w1 = ((sy2p - sy0) * (xc - sx2p) + (sx0 - sx2p) * (yc - sy2p)) * sinv;
            const double w2 = 1.0 - w0 - w1;
            if (w0 < -1e-7 || w1 < -1e-7 || w2 < -1e-7) continue;
            const size_t idx2 =
                static_cast<size_t>(py) * static_cast<size_t>(out->W2) + static_cast<size_t>(px);
            const float z2_px = static_cast<float>(w0 * z0 + w1 * z1 + w2 * z2);
            if (z2_px > out->zbuf_ssaa[idx2]) {
              out->zbuf_ssaa[idx2] = z2_px;
            }
            out->occ_ssaa[idx2] = 1.0f;
            if (is_inact) out->inact_ssaa[idx2] = 1.0f;
          }
        }
      }
    }
  };

#ifndef PVVEC_NO_THREADS
  if (n_workers > 1 && H >= n_workers * 4) {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(n_workers));
    for (int32_t w = 0; w < n_workers; ++w) {
      const int32_t y0 = (w * H) / n_workers;
      const int32_t y1 = ((w + 1) * H) / n_workers;
      pool.emplace_back(raster_band, y0, y1);
    }
    for (auto &th : pool) th.join();
  } else {
    raster_band(0, H);
  }
#else
  raster_band(0, H);
#endif

  // Count distinct visible triangles and auto scalar bounds over visible active pixels.
  std::vector<uint8_t> seen(mesh.n_triangles, 0u);
  double smin = std::numeric_limits<double>::infinity();
  double smax = -std::numeric_limits<double>::infinity();
  uint64_t hit_pixels = 0;

  for (size_t idx = 0; idx < npix; ++idx) {
    const int32_t tid = out->tri_id[idx];
    if (tid >= 0) {
      ++hit_pixels;
      if (!seen[static_cast<size_t>(tid)]) {
        seen[static_cast<size_t>(tid)] = 1u;
        ++out->visible_triangles;
      }
      if (out->flag[idx] == 0u) out->has_inactive = true;
      if (out->flag[idx] == 1u && std::isfinite(out->scalar_raw[idx])) {
        const double v = static_cast<double>(out->scalar_raw[idx]);
        smin = std::min(smin, v);
        smax = std::max(smax, v);
        out->has_active_scalars = true;
      }
    }
  }

  if (hit_pixels == 0) return PVVEC_E_EMPTY;

  if (!out->has_active_scalars) {
    smin = 0.0;
    smax = 1.0;
  } else if (!(smax > smin)) {
    const double pad = std::max(1e-6, 1e-3 * std::abs(smin));
    smin -= pad;
    smax += pad;
  }
  out->auto_smin = smin;
  out->auto_smax = smax;

  // Halo extrapolation across silhouette / inactive edges + Gaussian smoothing.
  out->scalar_field = out->scalar_raw;
  std::vector<uint8_t> valid(npix, 0u);
  for (size_t i = 0; i < npix; ++i) {
    if (out->flag[i] == 1u && std::isfinite(out->scalar_field[i])) valid[i] = 1u;
  }

  // Smooth interior active field across continuous depth neighborhoods, then
  // extrapolate halo cells outward so contour bands extend beneath the clip path.
  float zmin = 1.0e30f;
  float zmax = -1.0e30f;
  for (float z : out->zbuf) {
    if (std::isfinite(z)) {
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
    }
  }
  const float z_jump_tol = std::max(1e-4f, 0.045f * (zmax - zmin));
  gaussian_blur_masked(&out->scalar_field, valid, out->zbuf, z_jump_tol, W, H, opts.smooth_sigma);

  auto extrapolate_halo = [&](std::vector<float> *fld, std::vector<uint8_t> vmask, int32_t iters) {
    std::vector<float> nxt = *fld;
    std::vector<uint8_t> nxt_v = vmask;
    for (int32_t it = 0; it < iters; ++it) {
      for (int32_t y = 0; y < H; ++y) {
        for (int32_t x = 0; x < W; ++x) {
          const size_t idx =
              static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x);
          if (vmask[idx]) continue;
          double acc = 0.0;
          int cnt = 0;
          for (int32_t dy = -1; dy <= 1; ++dy) {
            const int32_t yy = y + dy;
            if (yy < 0 || yy >= H) continue;
            for (int32_t dx = -1; dx <= 1; ++dx) {
              if (dx == 0 && dy == 0) continue;
              const int32_t xx = x + dx;
              if (xx < 0 || xx >= W) continue;
              const size_t nidx =
                  static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(xx);
              if (vmask[nidx] && std::isfinite((*fld)[nidx])) {
                acc += static_cast<double>((*fld)[nidx]);
                ++cnt;
              }
            }
          }
          if (cnt > 0) {
            nxt[idx] = static_cast<float>(acc / static_cast<double>(cnt));
            nxt_v[idx] = 1u;
          }
        }
      }
      fld->swap(nxt);
      vmask.swap(nxt_v);
      nxt = *fld;
      nxt_v = vmask;
    }
  };

  const int32_t halo_iters = std::clamp(opts.halo_cells, 1, 12);
  extrapolate_halo(&out->scalar_field, valid, halo_iters);

  if (want_shade) {
    out->light_field = std::move(light_raw);
    std::vector<uint8_t> lvalid(npix, 0u);
    for (size_t i = 0; i < npix; ++i) {
      if (out->flag[i] != 0xFFu && std::isfinite(out->light_field[i])) lvalid[i] = 1u;
    }
    gaussian_blur_masked(&out->light_field, lvalid, out->zbuf, z_jump_tol, W, H,
                         std::max(0.85, opts.smooth_sigma));
    extrapolate_halo(&out->light_field, std::move(lvalid), halo_iters);
  }

  return PVVEC_OK;
}

}  // namespace pvvec
