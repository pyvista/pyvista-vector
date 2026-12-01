#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

#include "detail.h"

namespace pvvec {
namespace {

struct U64Hash {
  size_t operator()(uint64_t x) const noexcept {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return static_cast<size_t>(x ^ (x >> 32));
  }
};

struct EdgeTriRef {
  uint64_t key = 0;
  int32_t tri = -1;
  bool operator<(const EdgeTriRef &o) const noexcept {
    return (key != o.key) ? (key < o.key) : (tri < o.tri);
  }
};

struct Pt2 {
  double x = 0.0;
  double y = 0.0;
};

double dist_sq(Pt2 a, Pt2 b) {
  const double dx = a.x - b.x;
  const double dy = a.y - b.y;
  return dx * dx + dy * dy;
}

double pt_seg_dist_sq(Pt2 p, Pt2 a, Pt2 b) {
  const double dx = b.x - a.x;
  const double dy = b.y - a.y;
  const double l2 = dx * dx + dy * dy;
  if (l2 <= 1e-24) return dist_sq(p, a);
  const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / l2, 0.0, 1.0);
  return dist_sq(p, {a.x + t * dx, a.y + t * dy});
}

void rdp_open(const std::vector<Pt2> &pts, size_t first, size_t last, double tol_sq,
              std::vector<uint8_t> *keep) {
  if (last <= first + 1) return;
  double best_d2 = -1.0;
  size_t best_i = first;
  for (size_t i = first + 1; i < last; ++i) {
    const double d2 = pt_seg_dist_sq(pts[i], pts[first], pts[last]);
    if (d2 > best_d2) {
      best_d2 = d2;
      best_i = i;
    }
  }
  if (best_d2 > tol_sq) {
    (*keep)[best_i] = 1u;
    rdp_open(pts, first, best_i, tol_sq, keep);
    rdp_open(pts, best_i, last, tol_sq, keep);
  }
}

void append_simplified(const std::vector<Pt2> &raw, double tol_pt,
                       std::vector<Polyline2D> *out_lines) {
  if (raw.size() < 2) return;
  if (dist_sq(raw.front(), raw.back()) < 1e-8 && raw.size() < 4) return;

  std::vector<uint8_t> keep(raw.size(), 0u);
  keep.front() = 1u;
  keep.back() = 1u;
  if (tol_pt > 0.0 && raw.size() > 2) {
    rdp_open(raw, 0, raw.size() - 1, tol_pt * tol_pt, &keep);
  } else {
    std::fill(keep.begin(), keep.end(), uint8_t{1});
  }

  Polyline2D line;
  line.xy.reserve(raw.size() * 2);
  for (size_t i = 0; i < raw.size(); ++i) {
    if (keep[i]) {
      line.xy.push_back(raw[i].x);
      line.xy.push_back(raw[i].y);
    }
  }
  if (line.xy.size() >= 4) {
    out_lines->push_back(std::move(line));
  }
}

// Chain quantized 2D visible segments so adjacent collinear/curved mesh edges form smooth strokes.
class QuantizedPolylineChainer {
 public:
  void add(Pt2 a, Pt2 b) {
    const int64_t qa_x = static_cast<int64_t>(std::llround(a.x * 1024.0));
    const int64_t qa_y = static_cast<int64_t>(std::llround(a.y * 1024.0));
    const int64_t qb_x = static_cast<int64_t>(std::llround(b.x * 1024.0));
    const int64_t qb_y = static_cast<int64_t>(std::llround(b.y * 1024.0));
    if (qa_x == qb_x && qa_y == qb_y) return;

    const uint64_t ka = pack_q(qa_x, qa_y);
    const uint64_t kb = pack_q(qb_x, qb_y);
    coords_.try_emplace(ka, a);
    coords_.try_emplace(kb, b);
    if (ka < kb) {
      segs_.push_back({ka, kb});
    } else {
      segs_.push_back({kb, ka});
    }
  }

  void finish(double tol_pt, double min_len_pt, std::vector<Polyline2D> *out_lines,
              bool fair_smooth = false, double min_straight_ratio = 0.0) {
    if (segs_.empty()) return;
    std::sort(segs_.begin(), segs_.end());
    segs_.erase(std::unique(segs_.begin(), segs_.end()), segs_.end());

    struct Nbr {
      uint64_t to = 0;
      size_t idx = 0;
    };
    std::unordered_map<uint64_t, std::vector<Nbr>, U64Hash> adj;
    adj.reserve(segs_.size() * 2);
    for (size_t i = 0; i < segs_.size(); ++i) {
      adj[segs_[i].first].push_back({segs_[i].second, i});
      adj[segs_[i].second].push_back({segs_[i].first, i});
    }

    std::vector<uint8_t> used(segs_.size(), 0u);
    std::vector<uint64_t> nodes;
    nodes.reserve(adj.size());
    for (const auto &kv : adj) nodes.push_back(kv.first);
    std::sort(nodes.begin(), nodes.end());

    auto fair_chain = [](std::vector<Pt2> *pts, bool closed) {
      const size_t n = pts->size();
      if (n < 4) return;
      auto step = [&](double w) {
        std::vector<Pt2> nxt = *pts;
        if (closed) {
          const size_t m = n - 1;  // last duplicates first
          for (size_t i = 0; i < m; ++i) {
            const Pt2 &p0 = (*pts)[(i + m - 1) % m];
            const Pt2 &p = (*pts)[i];
            const Pt2 &p1 = (*pts)[(i + 1) % m];
            nxt[i] = {p.x + w * (0.5 * (p0.x + p1.x) - p.x), p.y + w * (0.5 * (p0.y + p1.y) - p.y)};
          }
          nxt[m] = nxt[0];
        } else {
          for (size_t i = 1; i + 1 < n; ++i) {
            const Pt2 &p0 = (*pts)[i - 1];
            const Pt2 &p = (*pts)[i];
            const Pt2 &p1 = (*pts)[i + 1];
            nxt[i] = {p.x + w * (0.5 * (p0.x + p1.x) - p.x), p.y + w * (0.5 * (p0.y + p1.y) - p.y)};
          }
        }
        pts->swap(nxt);
      };
      for (int pass = 0; pass < 3; ++pass) {
        step(0.45);
        step(-0.47);
      }
    };

    auto trace = [&](uint64_t s) {
      for (const auto &e0 : adj.at(s)) {
        if (used[e0.idx]) continue;
        used[e0.idx] = 1u;
        std::vector<Pt2> pts = {coords_.at(s), coords_.at(e0.to)};
        uint64_t cur = e0.to;
        while (cur != s) {
          const auto &nb = adj.at(cur);
          if (nb.size() > 2) break;
          int pick = -1;
          for (size_t k = 0; k < nb.size(); ++k) {
            if (!used[nb[k].idx]) {
              pick = static_cast<int>(k);
              break;
            }
          }
          if (pick < 0) break;
          used[nb[static_cast<size_t>(pick)].idx] = 1u;
          cur = nb[static_cast<size_t>(pick)].to;
          pts.push_back(coords_.at(cur));
        }
        const bool is_closed = (pts.size() >= 4 && dist_sq(pts.front(), pts.back()) < 1e-6);
        if (fair_smooth) {
          fair_chain(&pts, is_closed);
        }
        double arc_len = 0.0;
        for (size_t k = 0; k + 1 < pts.size(); ++k) {
          arc_len += std::sqrt(dist_sq(pts[k], pts[k + 1]));
        }
        if (arc_len < min_len_pt) continue;
        if (min_straight_ratio > 0.0 && !is_closed && arc_len < 18.0) {
          const double chord = std::sqrt(dist_sq(pts.front(), pts.back()));
          if (chord < min_straight_ratio * arc_len) continue;
        }
        append_simplified(pts, tol_pt, out_lines);
      }
    };

    for (uint64_t v : nodes) {
      if (adj.at(v).size() != 2) trace(v);
    }
    for (uint64_t v : nodes) trace(v);
  }

 private:
  static uint64_t pack_q(int64_t qx, int64_t qy) {
    const uint64_t ux = static_cast<uint64_t>(static_cast<uint32_t>(qx));
    const uint64_t uy = static_cast<uint64_t>(static_cast<uint32_t>(qy));
    return (ux << 32) | uy;
  }

  std::vector<std::pair<uint64_t, uint64_t>> segs_;
  std::unordered_map<uint64_t, Pt2, U64Hash> coords_;
};

}  // namespace

void extract_silhouettes_and_features(
    const pvvec_mesh_view &mesh, const ZBufferOutput &zb, const ViewportLayout &lay,
    const CameraTransform &cam, const pvvec_options &opts, std::vector<Ring2D> *silhouette_rings,
    std::vector<Ring2D> *inactive_rings, std::vector<Polyline2D> *silhouette_lines,
    std::vector<Polyline2D> *crease_lines, std::vector<Polyline2D> *patch_lines,
    std::vector<Polyline2D> *mesh_lines) {
  silhouette_rings->clear();
  inactive_rings->clear();
  silhouette_lines->clear();
  crease_lines->clear();
  patch_lines->clear();
  mesh_lines->clear();

  const double sil_tol = std::max(0.08, 0.7 * opts.simplify_tol_pt);
  extract_occupancy_rings(zb.occ_ssaa, zb.W2, zb.H2, lay, 0.55, sil_tol, silhouette_rings);

  if (zb.has_inactive) {
    extract_occupancy_rings(zb.inact_ssaa, zb.W2, zb.H2, lay, 0.45, sil_tol, inactive_rings);
  }

  // Outer silhouette rings double as exact smooth silhouette strokes when requested.
  if (opts.draw_silhouette != 0) {
    for (const auto &ring : *silhouette_rings) {
      if (ring.xy.size() < 6) continue;
      Polyline2D closed_stroke;
      closed_stroke.xy = ring.xy;
      closed_stroke.xy.push_back(ring.xy[0]);
      closed_stroke.xy.push_back(ring.xy[1]);
      silhouette_lines->push_back(std::move(closed_stroke));
    }
  }

  const bool want_occ_sil = (opts.draw_silhouette != 0);
  const bool want_creases = (opts.draw_creases != 0);
  const bool want_patch = (opts.draw_patch_border != 0 && mesh.tri_mask != nullptr);
  const bool want_wire = (opts.draw_mesh_edges != 0);
  if (!want_occ_sil && !want_creases && !want_patch && !want_wire) return;

  // Build deterministic sorted mesh edge incidence table.
  std::vector<EdgeTriRef> edge_refs;
  edge_refs.reserve(static_cast<size_t>(mesh.n_triangles) * 3);

  for (uint64_t t = 0; t < mesh.n_triangles; ++t) {
    const int32_t i0 = mesh.triangles[3 * t + 0];
    const int32_t i1 = mesh.triangles[3 * t + 1];
    const int32_t i2 = mesh.triangles[3 * t + 2];
    if (!zb.pt_valid[i0] || !zb.pt_valid[i1] || !zb.pt_valid[i2]) continue;

    const std::array<std::pair<int32_t, int32_t>, 3> es = {{{i0, i1}, {i1, i2}, {i2, i0}}};
    for (const auto &pr : es) {
      const uint32_t lo = static_cast<uint32_t>(std::min(pr.first, pr.second));
      const uint32_t hi = static_cast<uint32_t>(std::max(pr.first, pr.second));
      const uint64_t ek = (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
      edge_refs.push_back({ek, static_cast<int32_t>(t)});
    }
  }
  std::sort(edge_refs.begin(), edge_refs.end());

  // Estimate depth tolerance from visible Z span and pixel scale.
  float zmin = 1.0e30f;
  float zmax = -1.0e30f;
  for (float z : zb.zbuf) {
    if (std::isfinite(z)) {
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
    }
  }
  const double z_span = std::max(1e-6, static_cast<double>(zmax - zmin));
  const double z_tol = 0.0018 * z_span + 1e-6;

  const double cos_crease =
      std::cos(std::clamp(opts.crease_angle_deg, 1.0, 179.0) * (3.14159265358979323846 / 180.0));

  const double pw = lay.plot_x1 - lay.plot_x0;
  const double ph = lay.plot_y1 - lay.plot_y0;
  const double sx_grid = static_cast<double>(zb.W) / (cam.xmax - cam.xmin);
  const double sy_grid = static_cast<double>(zb.H) / (cam.ymax - cam.ymin);

  auto cam_to_pt = [&](double cx, double cy) -> Pt2 {
    return {
        lay.plot_x0 + ((cx - cam.xmin) / (cam.xmax - cam.xmin)) * pw,
        lay.plot_y0 + ((cy - cam.ymin) / (cam.ymax - cam.ymin)) * ph,
    };
  };

  auto sample_visible = [&](double cx, double cy, double cz, int32_t t0, int32_t t1) -> bool {
    const int32_t gx = static_cast<int32_t>(std::floor((cx - cam.xmin) * sx_grid));
    const int32_t gy = static_cast<int32_t>(std::floor((cy - cam.ymin) * sy_grid));
    if (gx < 0 || gx >= zb.W || gy < 0 || gy >= zb.H) return false;

    const size_t cidx =
        static_cast<size_t>(gy) * static_cast<size_t>(zb.W) + static_cast<size_t>(gx);
    const int32_t hit_t = zb.tri_id[cidx];
    if (hit_t == t0 || (t1 >= 0 && hit_t == t1)) return true;
    const float zb_val = zb.zbuf[cidx];
    return std::isfinite(zb_val) && (cz >= static_cast<double>(zb_val) - z_tol);
  };

  QuantizedPolylineChainer occ_sil_chainer;
  QuantizedPolylineChainer boundary_chainer;
  QuantizedPolylineChainer crease_chainer;
  QuantizedPolylineChainer patch_chainer;
  QuantizedPolylineChainer wire_chainer;

  // Screen-space 2x-SSAA foreground depth-jump cliff extractor for speckle-free
  // internal self-occlusion silhouettes (overlapping blades, coils, ears, gear rims).
  if (want_occ_sil && zb.W2 >= 4 && zb.H2 >= 4 &&
      zb.zbuf_ssaa.size() == static_cast<size_t>(zb.W2) * static_cast<size_t>(zb.H2)) {
    const float z_cliff = static_cast<float>(std::max(1e-4, 0.055 * z_span));
    const double inv_w2 = pw / static_cast<double>(zb.W2);
    const double inv_h2 = ph / static_cast<double>(zb.H2);
    auto ssaa_pt = [&](int32_t ix, int32_t iy) -> Pt2 {
      return {lay.plot_x0 + static_cast<double>(ix) * inv_w2,
              lay.plot_y0 + static_cast<double>(iy) * inv_h2};
    };

    // Vertical subpixel boundaries between (x - 1, y) and (x, y).
    for (int32_t y = 1; y + 1 < zb.H2; ++y) {
      const size_t row = static_cast<size_t>(y) * static_cast<size_t>(zb.W2);
      for (int32_t x = 2; x + 1 < zb.W2; ++x) {
        const float zl = zb.zbuf_ssaa[row + static_cast<size_t>(x - 1)];
        const float zr = zb.zbuf_ssaa[row + static_cast<size_t>(x)];
        if (!std::isfinite(zl) || !std::isfinite(zr)) continue;
        const float dz = std::abs(zr - zl);
        if (dz <= z_cliff) continue;
        // Verify smooth continuation on the foreground side so steep slopes aren't flagged.
        const float z_fg_nbr = (zl > zr) ? zb.zbuf_ssaa[row + static_cast<size_t>(x - 2)]
                                         : zb.zbuf_ssaa[row + static_cast<size_t>(x + 1)];
        if (!std::isfinite(z_fg_nbr)) continue;
        const float fg_slope = std::abs(((zl > zr) ? zl : zr) - z_fg_nbr);
        if (dz > 3.2f * fg_slope) {
          occ_sil_chainer.add(ssaa_pt(x, y), ssaa_pt(x, y + 1));
        }
      }
    }

    // Horizontal subpixel boundaries between (x, y - 1) and (x, y).
    for (int32_t y = 2; y + 1 < zb.H2; ++y) {
      const size_t row_b = static_cast<size_t>(y - 1) * static_cast<size_t>(zb.W2);
      const size_t row_t = static_cast<size_t>(y) * static_cast<size_t>(zb.W2);
      for (int32_t x = 1; x + 1 < zb.W2; ++x) {
        const float zb0 = zb.zbuf_ssaa[row_b + static_cast<size_t>(x)];
        const float zt0 = zb.zbuf_ssaa[row_t + static_cast<size_t>(x)];
        if (!std::isfinite(zb0) || !std::isfinite(zt0)) continue;
        const float dz = std::abs(zt0 - zb0);
        if (dz <= z_cliff) continue;
        const size_t row_fg = (zb0 > zt0)
                                  ? (static_cast<size_t>(y - 2) * static_cast<size_t>(zb.W2))
                                  : (static_cast<size_t>(y + 1) * static_cast<size_t>(zb.W2));
        const float z_fg_nbr = zb.zbuf_ssaa[row_fg + static_cast<size_t>(x)];
        if (!std::isfinite(z_fg_nbr)) continue;
        const float fg_slope = std::abs(((zb0 > zt0) ? zb0 : zt0) - z_fg_nbr);
        if (dz > 3.2f * fg_slope) {
          occ_sil_chainer.add(ssaa_pt(x, y), ssaa_pt(x + 1, y));
        }
      }
    }
  }

  auto clip_and_emit = [&](int32_t u, int32_t v, int32_t t0, int32_t t1,
                           QuantizedPolylineChainer *chainer, int max_subdiv) {
    const double cx0 = zb.cam_xyz[3 * u + 0];
    const double cy0 = zb.cam_xyz[3 * u + 1];
    const double cz0 = zb.cam_xyz[3 * u + 2];
    const double cx1 = zb.cam_xyz[3 * v + 0];
    const double cy1 = zb.cam_xyz[3 * v + 1];
    const double cz1 = zb.cam_xyz[3 * v + 2];

    const Pt2 p0 = cam_to_pt(cx0, cy0);
    const Pt2 p1 = cam_to_pt(cx1, cy1);
    const double len_pt = std::sqrt(dist_sq(p0, p1));
    const int n_steps = std::clamp(static_cast<int>(std::ceil(len_pt / 1.5)), 1, max_subdiv);

    bool in_run = false;
    Pt2 run_start{};
    Pt2 prev_pt{};

    for (int s = 0; s < n_steps; ++s) {
      const double a0 = static_cast<double>(s) / static_cast<double>(n_steps);
      const double a1 = static_cast<double>(s + 1) / static_cast<double>(n_steps);
      const double am = 0.5 * (a0 + a1);
      const double mx = cx0 + am * (cx1 - cx0);
      const double my = cy0 + am * (cy1 - cy0);
      const double mz = cz0 + am * (cz1 - cz0);

      if (sample_visible(mx, my, mz, t0, t1)) {
        const Pt2 q0 = {p0.x + a0 * (p1.x - p0.x), p0.y + a0 * (p1.y - p0.y)};
        const Pt2 q1 = {p0.x + a1 * (p1.x - p0.x), p0.y + a1 * (p1.y - p0.y)};
        if (!in_run) {
          in_run = true;
          run_start = q0;
        }
        prev_pt = q1;
      } else if (in_run) {
        chainer->add(run_start, prev_pt);
        in_run = false;
      }
    }
    if (in_run) {
      chainer->add(run_start, prev_pt);
    }
  };

  for (size_t idx = 0; idx < edge_refs.size();) {
    const uint64_t ek = edge_refs[idx].key;
    const int32_t ek_u = static_cast<int32_t>(static_cast<uint32_t>(ek >> 32));
    const int32_t ek_v = static_cast<int32_t>(static_cast<uint32_t>(ek & 0xFFFFFFFFULL));
    int32_t inc_t0 = -1;
    int32_t inc_t1 = -1;
    int inc_count = 0;
    while (idx < edge_refs.size() && edge_refs[idx].key == ek) {
      if (inc_count == 0) {
        inc_t0 = edge_refs[idx].tri;
      } else if (inc_count == 1) {
        inc_t1 = edge_refs[idx].tri;
      }
      ++inc_count;
      ++idx;
    }

    const bool is_boundary = (inc_count == 1);
    bool is_horizon = false;
    bool is_crease = false;
    bool is_patch = false;

    if (inc_count == 2 && inc_t0 >= 0 && inc_t1 >= 0) {
      const uint8_t f0 = zb.tri_front[static_cast<size_t>(inc_t0)];
      const uint8_t f1 = zb.tri_front[static_cast<size_t>(inc_t1)];
      const Vec3 raw_n0 = zb.tri_normals[static_cast<size_t>(inc_t0)];
      const Vec3 raw_n1 = zb.tri_normals[static_cast<size_t>(inc_t1)];
      const double raw_dot = dot(raw_n0, raw_n1);

      // True curvature horizon: consistently wound adjacent faces rolling across viewer plane
      // (excludes 180-deg flipped-winding coplanar seams in CAD meshes where raw_dot ~ -1).
      is_horizon = (f0 != f1) && (raw_dot > 0.25);

      Vec3 n0 = raw_n0;
      Vec3 n1 = raw_n1;
      if (opts.cull_backfaces == 0) {
        if (n0.z < 0.0) n0 = n0 * -1.0;
        if (n1.z < 0.0) n1 = n1 * -1.0;
      }
      is_crease = !is_horizon && (dot(n0, n1) < cos_crease);

      if (want_patch) {
        const uint8_t m0 = (mesh.tri_mask[inc_t0] != 0) ? 1u : 0u;
        const uint8_t m1 = (mesh.tri_mask[inc_t1] != 0) ? 1u : 0u;
        is_patch = (m0 != m1);
      }
    }

    // Open mesh boundary edges (e.g., terrain sheets or clipped shells):
    if (want_occ_sil && is_boundary) {
      clip_and_emit(ek_u, ek_v, inc_t0, inc_t1, &boundary_chainer, 96);
    }
    const bool any_front = (inc_t0 >= 0 && zb.tri_front[static_cast<size_t>(inc_t0)] != 0) ||
                           (inc_t1 >= 0 && zb.tri_front[static_cast<size_t>(inc_t1)] != 0);
    if (want_creases && is_crease && (opts.cull_backfaces == 0 || any_front)) {
      // On dense scanned meshes (> 25k tris), ignore noisy sub-pixel micro-edges unless
      // they form a genuinely sharp > 65-deg corner, eliminating scan-noise flecks.
      const Pt2 pu = cam_to_pt(zb.cam_xyz[3 * ek_u + 0], zb.cam_xyz[3 * ek_u + 1]);
      const Pt2 pv_pt = cam_to_pt(zb.cam_xyz[3 * ek_v + 0], zb.cam_xyz[3 * ek_v + 1]);
      const double edge_len2 = dist_sq(pu, pv_pt);
      Vec3 n0 = zb.tri_normals[static_cast<size_t>(inc_t0)];
      Vec3 n1 = zb.tri_normals[static_cast<size_t>(inc_t1)];
      if (opts.cull_backfaces == 0) {
        if (n0.z < 0.0) n0 = n0 * -1.0;
        if (n1.z < 0.0) n1 = n1 * -1.0;
      }
      const bool keep_edge =
          (mesh.n_triangles <= 25000ULL) || (edge_len2 >= 0.85 * 0.85) || (dot(n0, n1) < 0.42);
      if (keep_edge) {
        clip_and_emit(ek_u, ek_v, inc_t0, inc_t1, &crease_chainer, 96);
      }
    }
    if (want_patch && is_patch) {
      clip_and_emit(ek_u, ek_v, inc_t0, inc_t1, &patch_chainer, 64);
    }
    if (want_wire) {
      clip_and_emit(ek_u, ek_v, inc_t0, inc_t1, &wire_chainer, 24);
    }
  }

  const double line_tol = std::max(0.05, opts.simplify_tol_pt);
  if (want_occ_sil) {
    occ_sil_chainer.finish(std::max(0.18, line_tol), 8.5, silhouette_lines, true, 0.0);
    boundary_chainer.finish(line_tol, 5.0, silhouette_lines, false, 0.0);
  }
  if (want_creases) crease_chainer.finish(line_tol, 6.0, crease_lines, false, 0.78);
  if (want_patch) patch_chainer.finish(line_tol, 1.5, patch_lines, false, 0.0);
  if (want_wire) wire_chainer.finish(line_tol, 0.0, mesh_lines, false, 0.0);
}

}  // namespace pvvec
