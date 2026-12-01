#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "detail.h"

namespace pvvec {
namespace {

struct Pt2 {
  double x = 0.0;
  double y = 0.0;
};

struct TriVert {
  uint32_t mv_id = 0;
  double x = 0.0;
  double y = 0.0;
  double val = 0.0;
};

struct ClipVert {
  uint64_t key = 0;
  double x = 0.0;
  double y = 0.0;
  double val = 0.0;
  uint32_t orig_mv = UINT32_MAX;
};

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

struct PairHash {
  size_t operator()(const std::pair<uint64_t, uint64_t> &p) const noexcept {
    uint64_t h = p.first * 0x9E3779B97F4A7C15ULL;
    h ^= p.second + 0x9E3779B97F4A7C15ULL + (h << 6) + (h >> 2);
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return static_cast<size_t>(h ^ (h >> 32));
  }
};

inline uint64_t make_orig_key(uint32_t mv_id) { return static_cast<uint64_t>(mv_id); }

inline uint64_t make_cross_key(uint32_t u, uint32_t v, uint32_t level_idx) {
  const uint32_t lo = std::min(u, v);
  const uint32_t hi = std::max(u, v);
  return (1ULL << 62) | (static_cast<uint64_t>(level_idx) << 48) |
         (static_cast<uint64_t>(lo) << 24) | static_cast<uint64_t>(hi);
}

// Clip a convex polygon against `val >= thresh` (keep_ge == true) or `val <= thresh` (false).
// Note: Original triangle vertices remain stored so any crossing on an original triangle
// edge always interpolates between the two original triangle vertices!
struct EdgeEndpoint {
  ClipVert cv;
  TriVert tv_a;
  TriVert tv_b;
  bool is_orig = true;
};

ClipVert intersect_orig_segment(const EdgeEndpoint &p, const EdgeEndpoint &q, double thresh,
                                uint32_t level_idx) {
  // Both p and q lie on the SAME original triangle edge when one is an already-clipped
  // crossing on that edge and the other is an endpoint of that edge.
  TriVert a = p.tv_a;
  TriVert b = q.tv_a;
  if (!p.is_orig && q.is_orig) {
    // p is on (p.tv_a, p.tv_b); q is one of them or the third vertex.
    if (q.tv_a.mv_id == p.tv_a.mv_id || q.tv_a.mv_id == p.tv_b.mv_id) {
      a = p.tv_a;
      b = p.tv_b;
    }
  } else if (p.is_orig && !q.is_orig) {
    if (p.tv_a.mv_id == q.tv_a.mv_id || p.tv_a.mv_id == q.tv_b.mv_id) {
      a = q.tv_a;
      b = q.tv_b;
    }
  }
  if (a.mv_id > b.mv_id) std::swap(a, b);
  const double dv = b.val - a.val;
  double t = (std::abs(dv) > 1e-30) ? ((thresh - a.val) / dv) : 0.5;
  t = std::clamp(t, 1e-6, 1.0 - 1e-6);

  ClipVert out;
  out.key = make_cross_key(a.mv_id, b.mv_id, level_idx);
  out.x = a.x + t * (b.x - a.x);
  out.y = a.y + t * (b.y - a.y);
  out.val = thresh;
  out.orig_mv = UINT32_MAX;
  return out;
}

std::vector<EdgeEndpoint> clip_halfplane(const std::vector<EdgeEndpoint> &poly, double thresh,
                                         uint32_t level_idx, bool keep_ge) {
  std::vector<EdgeEndpoint> out;
  if (poly.empty()) return out;
  out.reserve(poly.size() + 2);

  auto inside = [thresh, keep_ge](double v) { return keep_ge ? (v >= thresh) : (v <= thresh); };

  const size_t n = poly.size();
  for (size_t i = 0; i < n; ++i) {
    const EdgeEndpoint &cur = poly[i];
    const EdgeEndpoint &nxt = poly[(i + 1) % n];
    const bool in_c = inside(cur.cv.val);
    const bool in_n = inside(nxt.cv.val);

    if (in_c && in_n) {
      out.push_back(nxt);
    } else if (in_c && !in_n) {
      EdgeEndpoint inter;
      inter.cv = intersect_orig_segment(cur, nxt, thresh, level_idx);
      inter.tv_a = cur.is_orig ? cur.tv_a : nxt.tv_a;
      inter.tv_b = nxt.is_orig ? nxt.tv_a : cur.tv_b;
      inter.is_orig = false;
      out.push_back(inter);
    } else if (!in_c && in_n) {
      EdgeEndpoint inter;
      inter.cv = intersect_orig_segment(cur, nxt, thresh, level_idx);
      inter.tv_a = cur.is_orig ? cur.tv_a : nxt.tv_a;
      inter.tv_b = nxt.is_orig ? nxt.tv_a : cur.tv_b;
      inter.is_orig = false;
      out.push_back(inter);
      out.push_back(nxt);
    }
  }
  return out;
}

double point_segment_dist_sq(Pt2 p, Pt2 a, Pt2 b) {
  const double dx = b.x - a.x;
  const double dy = b.y - a.y;
  const double l2 = dx * dx + dy * dy;
  if (l2 <= 1e-24) {
    const double ex = p.x - a.x;
    const double ey = p.y - a.y;
    return ex * ex + ey * ey;
  }
  const double t = std::clamp(((p.x - a.x) * dx + (p.y - a.y) * dy) / l2, 0.0, 1.0);
  const double proj_x = a.x + t * dx;
  const double proj_y = a.y + t * dy;
  const double ex = p.x - proj_x;
  const double ey = p.y - proj_y;
  return ex * ex + ey * ey;
}

void rdp_rec(const std::vector<Pt2> &pts, size_t first, size_t last, double tol_sq,
             std::vector<uint8_t> *keep) {
  if (last <= first + 1) return;
  double max_d2 = -1.0;
  size_t best = first;
  for (size_t i = first + 1; i < last; ++i) {
    const double d2 = point_segment_dist_sq(pts[i], pts[first], pts[last]);
    if (d2 > max_d2) {
      max_d2 = d2;
      best = i;
    }
  }
  if (max_d2 > tol_sq) {
    (*keep)[best] = 1u;
    rdp_rec(pts, first, best, tol_sq, keep);
    rdp_rec(pts, best, last, tol_sq, keep);
  }
}

std::vector<double> simplify_open_pts(const std::vector<Pt2> &pts, double tol) {
  if (pts.size() <= 2 || !(tol > 0.0)) {
    std::vector<double> out;
    out.reserve(pts.size() * 2);
    for (const auto &p : pts) {
      out.push_back(p.x);
      out.push_back(p.y);
    }
    return out;
  }
  std::vector<uint8_t> keep(pts.size(), 0u);
  keep.front() = 1u;
  keep.back() = 1u;
  rdp_rec(pts, 0, pts.size() - 1, tol * tol, &keep);

  std::vector<double> out;
  for (size_t i = 0; i < pts.size(); ++i) {
    if (keep[i]) {
      out.push_back(pts[i].x);
      out.push_back(pts[i].y);
    }
  }
  return out;
}

std::vector<double> simplify_closed_pts(const std::vector<Pt2> &ring, double tol) {
  const size_t n = ring.size();
  if (n < 3) return {};
  if (n <= 4 || !(tol > 0.0)) {
    std::vector<double> out;
    out.reserve(n * 2);
    for (const auto &p : ring) {
      out.push_back(p.x);
      out.push_back(p.y);
    }
    return out;
  }

  // Split closed loop at two antipodal vertices (extremal X/Y pair) so RDP preserves closure.
  size_t i0 = 0;
  for (size_t i = 1; i < n; ++i) {
    if (ring[i].x < ring[i0].x || (ring[i].x == ring[i0].x && ring[i].y < ring[i0].y)) i0 = i;
  }
  size_t i1 = (i0 + n / 2) % n;
  double max_d2 = -1.0;
  for (size_t i = 0; i < n; ++i) {
    const double dx = ring[i].x - ring[i0].x;
    const double dy = ring[i].y - ring[i0].y;
    const double d2 = dx * dx + dy * dy;
    if (d2 > max_d2) {
      max_d2 = d2;
      i1 = i;
    }
  }
  if (i1 == i0) return {};

  auto build_arc = [&](size_t start, size_t end) {
    std::vector<Pt2> arc;
    size_t cur = start;
    while (true) {
      arc.push_back(ring[cur]);
      if (cur == end) break;
      cur = (cur + 1) % n;
    }
    std::vector<uint8_t> keep(arc.size(), 0u);
    keep.front() = 1u;
    keep.back() = 1u;
    rdp_rec(arc, 0, arc.size() - 1, tol * tol, &keep);
    std::vector<Pt2> res;
    for (size_t k = 0; k < arc.size(); ++k) {
      if (keep[k]) res.push_back(arc[k]);
    }
    return res;
  };

  std::vector<Pt2> a1 = build_arc(i0, i1);
  std::vector<Pt2> a2 = build_arc(i1, i0);

  std::vector<Pt2> merged;
  merged.reserve(a1.size() + a2.size());
  for (size_t i = 0; i + 1 < a1.size(); ++i) merged.push_back(a1[i]);
  for (size_t i = 0; i + 1 < a2.size(); ++i) merged.push_back(a2[i]);

  if (merged.size() < 3) {
    // Keep minimal triangle from original ring if non-degenerate.
    merged = {ring[i0], ring[(i0 + n / 3) % n], ring[(i1 != i0) ? i1 : ((i0 + 2 * n / 3) % n)]};
  }

  double area2 = 0.0;
  for (size_t i = 0; i < merged.size(); ++i) {
    const Pt2 &p = merged[i];
    const Pt2 &q = merged[(i + 1) % merged.size()];
    area2 += p.x * q.y - q.x * p.y;
  }
  if (std::abs(area2) < 1e-9) return {};

  std::vector<double> out;
  out.reserve(merged.size() * 2);
  for (const auto &p : merged) {
    out.push_back(p.x);
    out.push_back(p.y);
  }
  return out;
}

class DirectedEdgeStitcher {
 public:
  void add_polygon(const std::vector<EdgeEndpoint> &poly) {
    const size_t n = poly.size();
    if (n < 3) return;
    for (size_t i = 0; i < n; ++i) {
      const ClipVert &a = poly[i].cv;
      const ClipVert &b = poly[(i + 1) % n].cv;
      if (a.key == b.key) continue;
      coords_.try_emplace(a.key, Pt2{a.x, a.y});
      coords_.try_emplace(b.key, Pt2{b.x, b.y});

      const auto rev = std::make_pair(b.key, a.key);
      auto it = edges_.find(rev);
      if (it != edges_.end()) {
        if (--(it->second) == 0) edges_.erase(it);
      } else {
        edges_[{a.key, b.key}] += 1;
      }
    }
  }

  void extract_rings(double simplify_tol_pt, std::vector<Ring2D> *out_rings) const {
    if (edges_.empty()) return;

    struct OutEdge {
      uint64_t to = 0;
      bool used = false;
    };
    std::unordered_map<uint64_t, std::vector<OutEdge>, U64Hash> adj;
    adj.reserve(edges_.size());
    std::vector<uint64_t> starts;
    starts.reserve(edges_.size());

    // Sort edges deterministically so output ring order is 100% reproducible across platforms.
    std::vector<std::pair<uint64_t, uint64_t>> sorted_edges;
    sorted_edges.reserve(edges_.size());
    for (const auto &kv : edges_) {
      for (int c = 0; c < kv.second; ++c) {
        sorted_edges.push_back(kv.first);
      }
    }
    std::sort(sorted_edges.begin(), sorted_edges.end());

    for (const auto &e : sorted_edges) {
      adj[e.first].push_back({e.second, false});
      starts.push_back(e.first);
    }

    for (uint64_t s : starts) {
      auto &s_list = adj[s];
      for (size_t ei = 0; ei < s_list.size(); ++ei) {
        if (s_list[ei].used) continue;

        std::vector<Pt2> loop;
        s_list[ei].used = true;
        uint64_t prev = s;
        uint64_t cur = s_list[ei].to;
        loop.push_back(coords_.at(prev));

        size_t guard = 0;
        const size_t max_steps = sorted_edges.size() + 4;
        while (cur != s && guard++ < max_steps) {
          const Pt2 p_cur = coords_.at(cur);
          loop.push_back(p_cur);

          auto it = adj.find(cur);
          if (it == adj.end()) break;
          auto &outs = it->second;

          int best_k = -1;
          if (outs.size() == 1) {
            if (!outs[0].used) best_k = 0;
          } else {
            // Pinch-vertex disambiguation: pick sharpest right turn to keep rings non-crossing.
            const Pt2 p_prev = coords_.at(prev);
            const double in_ang = std::atan2(p_prev.y - p_cur.y, p_prev.x - p_cur.x);
            double best_turn = 1e9;
            for (size_t k = 0; k < outs.size(); ++k) {
              if (outs[k].used) continue;
              const Pt2 p_nxt = coords_.at(outs[k].to);
              const double out_ang = std::atan2(p_nxt.y - p_cur.y, p_nxt.x - p_cur.x);
              double delta = in_ang - out_ang;
              while (delta <= 1e-12) delta += 2.0 * 3.14159265358979323846;
              while (delta > 2.0 * 3.14159265358979323846) delta -= 2.0 * 3.14159265358979323846;
              if (delta < best_turn) {
                best_turn = delta;
                best_k = static_cast<int>(k);
              }
            }
          }
          if (best_k < 0) break;
          outs[static_cast<size_t>(best_k)].used = true;
          prev = cur;
          cur = outs[static_cast<size_t>(best_k)].to;
        }

        if (cur == s && loop.size() >= 3) {
          std::vector<double> simp = simplify_closed_pts(loop, simplify_tol_pt);
          if (simp.size() >= 6) {
            out_rings->push_back(Ring2D{std::move(simp)});
          }
        }
      }
    }
  }

  const std::unordered_map<std::pair<uint64_t, uint64_t>, int, PairHash> &edges() const {
    return edges_;
  }
  const std::unordered_map<uint64_t, Pt2, U64Hash> &coords() const { return coords_; }
  void update_coord(uint64_t k, Pt2 p) {
    auto it = coords_.find(k);
    if (it != coords_.end()) it->second = p;
  }

 private:
  std::unordered_map<std::pair<uint64_t, uint64_t>, int, PairHash> edges_;
  std::unordered_map<uint64_t, Pt2, U64Hash> coords_;
};

class UndirectedSegmentChain {
 public:
  void add_segment(uint64_t ka, Pt2 pa, uint64_t kb, Pt2 pb) {
    if (ka == kb) return;
    if (ka > kb) {
      std::swap(ka, kb);
      std::swap(pa, pb);
    }
    coords_.try_emplace(ka, pa);
    coords_.try_emplace(kb, pb);
    segs_.push_back({ka, kb});
  }

  void update_coord(uint64_t k, Pt2 p) {
    auto it = coords_.find(k);
    if (it != coords_.end()) it->second = p;
  }

  void extract_polylines(double simplify_tol_pt, std::vector<Polyline2D> *out_lines) {
    if (segs_.empty()) return;
    std::sort(segs_.begin(), segs_.end());
    segs_.erase(std::unique(segs_.begin(), segs_.end()), segs_.end());

    struct AdjRef {
      uint64_t nbr = 0;
      size_t seg_idx = 0;
    };
    std::unordered_map<uint64_t, std::vector<AdjRef>, U64Hash> adj;
    adj.reserve(segs_.size() * 2);
    for (size_t i = 0; i < segs_.size(); ++i) {
      adj[segs_[i].first].push_back({segs_[i].second, i});
      adj[segs_[i].second].push_back({segs_[i].first, i});
    }

    std::vector<uint8_t> used(segs_.size(), 0u);

    auto trace_from = [&](uint64_t start_v) {
      auto it0 = adj.find(start_v);
      if (it0 == adj.end()) return;
      for (const auto &first_e : it0->second) {
        if (used[first_e.seg_idx]) continue;
        used[first_e.seg_idx] = 1u;
        std::vector<Pt2> pts;
        pts.push_back(coords_.at(start_v));
        uint64_t cur = first_e.nbr;
        pts.push_back(coords_.at(cur));

        while (cur != start_v) {
          const auto &nbrs = adj.at(cur);
          // Stop cleanly at junctions (degree != 2) unless continuing simple chain.
          int next_idx = -1;
          for (size_t k = 0; k < nbrs.size(); ++k) {
            if (!used[nbrs[k].seg_idx]) {
              next_idx = static_cast<int>(k);
              break;
            }
          }
          if (next_idx < 0 || nbrs.size() > 2) break;
          const auto &ne = nbrs[static_cast<size_t>(next_idx)];
          used[ne.seg_idx] = 1u;
          cur = ne.nbr;
          pts.push_back(coords_.at(cur));
        }

        std::vector<double> simp = simplify_open_pts(pts, simplify_tol_pt);
        if (simp.size() >= 4) {
          out_lines->push_back(Polyline2D{std::move(simp)});
        }
      }
    };

    // Trace open endpoints (degree != 2) first, then closed cycles (degree == 2).
    std::vector<uint64_t> nodes;
    nodes.reserve(adj.size());
    for (const auto &kv : adj) nodes.push_back(kv.first);
    std::sort(nodes.begin(), nodes.end());

    for (uint64_t v : nodes) {
      if (adj.at(v).size() != 2) trace_from(v);
    }
    for (uint64_t v : nodes) {
      trace_from(v);
    }
  }

 private:
  std::vector<std::pair<uint64_t, uint64_t>> segs_;
  std::unordered_map<uint64_t, Pt2, U64Hash> coords_;
};

// Watertight Taubin (lambda/mu) zero-shrinkage fairing across a set of DirectedEdgeStitchers.
// Smoothing only degree-2 shared boundary vertices while pinning triple junctions (degree != 2)
// guarantees adjacent contour bands share 100% identical faired boundary arcs with zero gaps.
void fair_stitcher_arrangement(std::vector<DirectedEdgeStitcher *> stitchers,
                               UndirectedSegmentChain *chain, int passes = 2) {
  std::vector<std::pair<uint64_t, uint64_t>> undirected;
  std::unordered_map<uint64_t, Pt2, U64Hash> global_coords;

  for (const DirectedEdgeStitcher *st : stitchers) {
    for (const auto &kv : st->coords()) {
      global_coords.try_emplace(kv.first, kv.second);
    }
    for (const auto &ekv : st->edges()) {
      if (ekv.second <= 0) continue;
      uint64_t a = ekv.first.first;
      uint64_t b = ekv.first.second;
      if (a == b) continue;
      if (a > b) std::swap(a, b);
      undirected.push_back({a, b});
    }
  }
  if (undirected.empty()) return;

  std::sort(undirected.begin(), undirected.end());
  undirected.erase(std::unique(undirected.begin(), undirected.end()), undirected.end());

  std::unordered_map<uint64_t, std::array<uint64_t, 2>, U64Hash> nbr2;
  std::unordered_map<uint64_t, uint8_t, U64Hash> deg;
  deg.reserve(global_coords.size());
  nbr2.reserve(global_coords.size());

  auto record = [&](uint64_t u, uint64_t v) {
    uint8_t &d = deg[u];
    if (d < 2) nbr2[u][d] = v;
    if (d < 4) ++d;
  };
  for (const auto &e : undirected) {
    record(e.first, e.second);
    record(e.second, e.first);
  }

  std::vector<uint64_t> smooth_keys;
  smooth_keys.reserve(deg.size());
  for (const auto &kv : deg) {
    if (kv.second == 2) smooth_keys.push_back(kv.first);
  }
  if (smooth_keys.empty()) return;
  std::sort(smooth_keys.begin(), smooth_keys.end());

  auto step = [&](double weight) {
    std::vector<Pt2> next_pts(smooth_keys.size());
    for (size_t i = 0; i < smooth_keys.size(); ++i) {
      const uint64_t k = smooth_keys[i];
      const Pt2 p = global_coords.at(k);
      const auto &nb = nbr2.at(k);
      const Pt2 p0 = global_coords.at(nb[0]);
      const Pt2 p1 = global_coords.at(nb[1]);
      const double lx = 0.5 * (p0.x + p1.x) - p.x;
      const double ly = 0.5 * (p0.y + p1.y) - p.y;
      next_pts[i] = {p.x + weight * lx, p.y + weight * ly};
    }
    for (size_t i = 0; i < smooth_keys.size(); ++i) {
      global_coords[smooth_keys[i]] = next_pts[i];
    }
  };

  constexpr double kLambda = 0.42;
  constexpr double kMu = -0.44;
  for (int p = 0; p < passes; ++p) {
    step(kLambda);
    step(kMu);
  }

  for (uint64_t k : smooth_keys) {
    const Pt2 pt = global_coords.at(k);
    for (DirectedEdgeStitcher *st : stitchers) {
      st->update_coord(k, pt);
    }
    if (chain != nullptr) {
      chain->update_coord(k, pt);
    }
  }
}

// Perturb value away from exact level hits so all crossings lie strictly inside triangle edges.
double nudge_away_from_levels(double val, const std::vector<double> &levels, double eps) {
  for (size_t k = 1; k + 1 < levels.size(); ++k) {
    if (std::abs(val - levels[k]) < eps) {
      val = levels[k] + eps;
    }
  }
  return val;
}

}  // namespace

void extract_contours_and_isolines(const ZBufferOutput &zb, const ViewportLayout &lay,
                                   const pvvec_options &opts, double clim_min, double clim_max,
                                   std::vector<BandRecord> *bands, std::vector<Ring2D> *iso_rings,
                                   std::vector<BandRecord> *shade_bands,
                                   std::vector<Ring2D> *shade_rings,
                                   std::vector<Polyline2D> *isolines) {
  bands->clear();
  iso_rings->clear();
  shade_bands->clear();
  shade_rings->clear();
  isolines->clear();

  const int32_t n_bands = std::clamp(opts.n_bands, 2, 256);
  const auto palette = resolve_colormap(opts.cmap, n_bands, opts.custom_rgba);

  std::vector<double> edge_levels(static_cast<size_t>(n_bands + 1));
  for (int32_t b = 0; b <= n_bands; ++b) {
    const double t = static_cast<double>(b) / static_cast<double>(n_bands);
    edge_levels[static_cast<size_t>(b)] = clim_min + t * (clim_max - clim_min);
  }
  // Open ends so values outside [clim_min, clim_max] saturate cleanly into end bands.
  std::vector<double> clip_levels = edge_levels;
  clip_levels.front() = -1.0e300;
  clip_levels.back() = +1.0e300;

  bands->resize(static_cast<size_t>(n_bands));
  for (int32_t b = 0; b < n_bands; ++b) {
    (*bands)[static_cast<size_t>(b)].level_lo = edge_levels[static_cast<size_t>(b)];
    (*bands)[static_cast<size_t>(b)].level_hi = edge_levels[static_cast<size_t>(b + 1)];
    (*bands)[static_cast<size_t>(b)].rgba = palette[static_cast<size_t>(b)];
  }

  if (!zb.has_active_scalars || zb.W < 2 || zb.H < 2) return;

  const int32_t W = zb.W;
  const int32_t H = zb.H;
  const uint32_t center_offset = static_cast<uint32_t>(W * H);
  const double span = std::max(1e-12, clim_max - clim_min);
  const double eps = 1e-9 * span;

  const double pw = lay.plot_x1 - lay.plot_x0;
  const double ph = lay.plot_y1 - lay.plot_y0;
  auto gx_to_pt = [&](double gx) { return lay.plot_x0 + (gx / static_cast<double>(W)) * pw; };
  auto gy_to_pt = [&](double gy) { return lay.plot_y0 + (gy / static_cast<double>(H)) * ph; };

  std::vector<DirectedEdgeStitcher> stitchers(static_cast<size_t>(n_bands));
  UndirectedSegmentChain isoline_chain;
  const bool want_isolines = (opts.draw_isolines != 0);

  auto process_subtri = [&](const TriVert &t0, const TriVert &t1, const TriVert &t2) {
    const double vmin = std::min({t0.val, t1.val, t2.val});
    const double vmax = std::max({t0.val, t1.val, t2.val});

    // Determine range of bands overlapped by [vmin, vmax].
    int32_t b_lo = 0;
    while (b_lo + 1 < n_bands && clip_levels[static_cast<size_t>(b_lo + 1)] < vmin) ++b_lo;
    int32_t b_hi = n_bands - 1;
    while (b_hi > b_lo && clip_levels[static_cast<size_t>(b_hi)] > vmax) --b_hi;

    const std::vector<EdgeEndpoint> base_poly = {
        {ClipVert{make_orig_key(t0.mv_id), t0.x, t0.y, t0.val, t0.mv_id}, t0, t0, true},
        {ClipVert{make_orig_key(t1.mv_id), t1.x, t1.y, t1.val, t1.mv_id}, t1, t1, true},
        {ClipVert{make_orig_key(t2.mv_id), t2.x, t2.y, t2.val, t2.mv_id}, t2, t2, true},
    };

    if (b_lo == b_hi) {
      stitchers[static_cast<size_t>(b_lo)].add_polygon(base_poly);
    } else {
      for (int32_t b = b_lo; b <= b_hi; ++b) {
        std::vector<EdgeEndpoint> p = base_poly;
        if (b > 0) {
          p = clip_halfplane(p, clip_levels[static_cast<size_t>(b)], static_cast<uint32_t>(b),
                             true);
        }
        if (b + 1 < n_bands && !p.empty()) {
          p = clip_halfplane(p, clip_levels[static_cast<size_t>(b + 1)],
                             static_cast<uint32_t>(b + 1), false);
        }
        if (p.size() >= 3) {
          stitchers[static_cast<size_t>(b)].add_polygon(p);
        }
      }
    }

    if (want_isolines && b_hi > b_lo) {
      const std::array<TriVert, 3> tv = {t0, t1, t2};
      for (int32_t k = std::max(1, b_lo + 1); k <= b_hi; ++k) {
        const double thr = clip_levels[static_cast<size_t>(k)];
        std::array<ClipVert, 2> hits{};
        int nh = 0;
        for (size_t e = 0; e < 3 && nh < 2; ++e) {
          const TriVert &a = tv[e];
          const TriVert &b = tv[(e + 1) % 3];
          if ((a.val < thr && b.val > thr) || (b.val < thr && a.val > thr)) {
            EdgeEndpoint ea{ClipVert{}, a, a, true};
            EdgeEndpoint eb{ClipVert{}, b, b, true};
            hits[static_cast<size_t>(nh++)] =
                intersect_orig_segment(ea, eb, thr, static_cast<uint32_t>(k));
          }
        }
        if (nh == 2) {
          isoline_chain.add_segment(hits[0].key, {hits[0].x, hits[0].y}, hits[1].key,
                                    {hits[1].x, hits[1].y});
        }
      }
    }
  };

  float zmin = 1.0e30f;
  float zmax = -1.0e30f;
  for (float z : zb.zbuf) {
    if (std::isfinite(z)) {
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
    }
  }
  const float z_cliff_tol = std::max(1e-4f, 0.055f * (zmax - zmin));

  for (int32_t j = 0; j < H - 1; ++j) {
    for (int32_t i = 0; i < W - 1; ++i) {
      const size_t i00 = static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
      const size_t i10 = i00 + 1;
      const size_t i01 = i00 + static_cast<size_t>(W);
      const size_t i11 = i01 + 1;

      float f00 = zb.scalar_field[i00];
      float f10 = zb.scalar_field[i10];
      float f11 = zb.scalar_field[i11];
      float f01 = zb.scalar_field[i01];
      if (!std::isfinite(f00) || !std::isfinite(f10) || !std::isfinite(f11) ||
          !std::isfinite(f01)) {
        continue;
      }

      // Suppress spurious intermediate rainbow bands across foreground/background depth cliffs.
      const float z00 = zb.zbuf[i00];
      const float z10 = zb.zbuf[i10];
      const float z11 = zb.zbuf[i11];
      const float z01 = zb.zbuf[i01];
      if (std::isfinite(z00) && std::isfinite(z10) && std::isfinite(z11) && std::isfinite(z01)) {
        const float cell_zmax = std::max({z00, z10, z11, z01});
        const float cell_zmin = std::min({z00, z10, z11, z01});
        if (cell_zmax - cell_zmin > z_cliff_tol) {
          float front_val = f00;
          if (z10 == cell_zmax) front_val = f10;
          if (z11 == cell_zmax) front_val = f11;
          if (z01 == cell_zmax) front_val = f01;
          f00 = f10 = f11 = f01 = front_val;
        }
      }

      const double v00 = nudge_away_from_levels(static_cast<double>(f00), clip_levels, eps);
      const double v10 = nudge_away_from_levels(static_cast<double>(f10), clip_levels, eps);
      const double v11 = nudge_away_from_levels(static_cast<double>(f11), clip_levels, eps);
      const double v01 = nudge_away_from_levels(static_cast<double>(f01), clip_levels, eps);
      const double vc = nudge_away_from_levels(0.25 * (v00 + v10 + v11 + v01), clip_levels, eps);

      const double x0 = gx_to_pt(static_cast<double>(i) + 0.5);
      const double x1 = gx_to_pt(static_cast<double>(i) + 1.5);
      const double y0 = gy_to_pt(static_cast<double>(j) + 0.5);
      const double y1 = gy_to_pt(static_cast<double>(j) + 1.5);
      const double xc = 0.5 * (x0 + x1);
      const double yc = 0.5 * (y0 + y1);

      const TriVert c00{static_cast<uint32_t>(i00), x0, y0, v00};
      const TriVert c10{static_cast<uint32_t>(i10), x1, y0, v10};
      const TriVert c11{static_cast<uint32_t>(i11), x1, y1, v11};
      const TriVert c01{static_cast<uint32_t>(i01), x0, y1, v01};
      const TriVert cc{center_offset + static_cast<uint32_t>(j * (W - 1) + i), xc, yc, vc};

      // Four CCW sub-triangles sharing the cell center.
      process_subtri(c00, c10, cc);
      process_subtri(c10, c11, cc);
      process_subtri(c11, c01, cc);
      process_subtri(c01, c00, cc);
    }
  }

  {
    std::vector<DirectedEdgeStitcher *> st_ptrs(static_cast<size_t>(n_bands));
    for (int32_t b = 0; b < n_bands; ++b)
      st_ptrs[static_cast<size_t>(b)] = &stitchers[static_cast<size_t>(b)];
    fair_stitcher_arrangement(st_ptrs, want_isolines ? &isoline_chain : nullptr, 2);
  }

  const double tol = std::max(0.0, opts.simplify_tol_pt);
  for (int32_t b = 0; b < n_bands; ++b) {
    const uint32_t first = static_cast<uint32_t>(iso_rings->size());
    stitchers[static_cast<size_t>(b)].extract_rings(tol, iso_rings);
    (*bands)[static_cast<size_t>(b)].first_ring = first;
    (*bands)[static_cast<size_t>(b)].ring_count = static_cast<uint32_t>(iso_rings->size()) - first;
  }

  if (want_isolines) {
    isoline_chain.extract_polylines(tol * 1.15, isolines);
  }

  // Optional pure-vector 3D studio-lighting glazes (disjoint shadow & highlight bands;
  // flat 2D planes have near-zero lighting span and automatically emit 0 shade rings).
  if (opts.shade_bands != 0 && opts.shade_strength > 0.01 &&
      zb.light_field.size() == static_cast<size_t>(W) * static_cast<size_t>(H)) {
    float lmin = 1.0e30f;
    float lmax = -1.0e30f;
    for (size_t i = 0; i < zb.light_field.size(); ++i) {
      if (zb.flag[i] != 0xFFu && std::isfinite(zb.light_field[i])) {
        lmin = std::min(lmin, zb.light_field[i]);
        lmax = std::max(lmax, zb.light_field[i]);
      }
    }
    if (lmax > lmin && (lmax - lmin) >= 0.05f) {
      const double strength = std::clamp(opts.shade_strength, 0.0, 1.0);
      // 6 lighting intervals across [0, 1]; interval 3 is the neutral un-tinted midtone.
      const std::vector<double> l_clip = {-1.0e300, 0.25, 0.37, 0.48, 0.67, 0.81, +1.0e300};
      const std::array<std::array<uint8_t, 4>, 6> l_rgba = {{
          {0, 0, 0, static_cast<uint8_t>(std::round(255.0 * 0.46 * strength))},
          {0, 0, 0, static_cast<uint8_t>(std::round(255.0 * 0.28 * strength))},
          {0, 0, 0, static_cast<uint8_t>(std::round(255.0 * 0.13 * strength))},
          {0, 0, 0, 0},
          {255, 255, 255, static_cast<uint8_t>(std::round(255.0 * 0.18 * strength))},
          {255, 255, 255, static_cast<uint8_t>(std::round(255.0 * 0.34 * strength))},
      }};
      constexpr int32_t kLightBands = 6;
      std::vector<DirectedEdgeStitcher> l_stitchers(kLightBands);
      constexpr double kLightEps = 1e-7;

      auto process_ltri = [&](const TriVert &t0, const TriVert &t1, const TriVert &t2) {
        const double vmin = std::min({t0.val, t1.val, t2.val});
        const double vmax = std::max({t0.val, t1.val, t2.val});
        int32_t b_lo = 0;
        while (b_lo + 1 < kLightBands && l_clip[static_cast<size_t>(b_lo + 1)] < vmin) ++b_lo;
        int32_t b_hi = kLightBands - 1;
        while (b_hi > b_lo && l_clip[static_cast<size_t>(b_hi)] > vmax) --b_hi;

        const std::vector<EdgeEndpoint> bp = {
            {ClipVert{make_orig_key(t0.mv_id), t0.x, t0.y, t0.val, t0.mv_id}, t0, t0, true},
            {ClipVert{make_orig_key(t1.mv_id), t1.x, t1.y, t1.val, t1.mv_id}, t1, t1, true},
            {ClipVert{make_orig_key(t2.mv_id), t2.x, t2.y, t2.val, t2.mv_id}, t2, t2, true},
        };
        if (b_lo == b_hi) {
          if (l_rgba[static_cast<size_t>(b_lo)][3] > 0) {
            l_stitchers[static_cast<size_t>(b_lo)].add_polygon(bp);
          }
        } else {
          for (int32_t b = b_lo; b <= b_hi; ++b) {
            if (l_rgba[static_cast<size_t>(b)][3] == 0) continue;
            std::vector<EdgeEndpoint> p = bp;
            if (b > 0) {
              p = clip_halfplane(p, l_clip[static_cast<size_t>(b)], static_cast<uint32_t>(b), true);
            }
            if (b + 1 < kLightBands && !p.empty()) {
              p = clip_halfplane(p, l_clip[static_cast<size_t>(b + 1)],
                                 static_cast<uint32_t>(b + 1), false);
            }
            if (p.size() >= 3) l_stitchers[static_cast<size_t>(b)].add_polygon(p);
          }
        }
      };

      for (int32_t j = 0; j < H - 1; ++j) {
        for (int32_t i = 0; i < W - 1; ++i) {
          const size_t i00 =
              static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
          const size_t i10 = i00 + 1;
          const size_t i01 = i00 + static_cast<size_t>(W);
          const size_t i11 = i01 + 1;
          float f00 = zb.light_field[i00];
          float f10 = zb.light_field[i10];
          float f11 = zb.light_field[i11];
          float f01 = zb.light_field[i01];
          if (!std::isfinite(f00) || !std::isfinite(f10) || !std::isfinite(f11) ||
              !std::isfinite(f01)) {
            continue;
          }
          const float z00 = zb.zbuf[i00];
          const float z10 = zb.zbuf[i10];
          const float z11 = zb.zbuf[i11];
          const float z01 = zb.zbuf[i01];
          if (std::isfinite(z00) && std::isfinite(z10) && std::isfinite(z11) &&
              std::isfinite(z01)) {
            const float czmax = std::max({z00, z10, z11, z01});
            const float czmin = std::min({z00, z10, z11, z01});
            if (czmax - czmin > z_cliff_tol) {
              float fv = f00;
              if (z10 == czmax) fv = f10;
              if (z11 == czmax) fv = f11;
              if (z01 == czmax) fv = f01;
              f00 = f10 = f11 = f01 = fv;
            }
          }
          const double v00 = nudge_away_from_levels(static_cast<double>(f00), l_clip, kLightEps);
          const double v10 = nudge_away_from_levels(static_cast<double>(f10), l_clip, kLightEps);
          const double v11 = nudge_away_from_levels(static_cast<double>(f11), l_clip, kLightEps);
          const double v01 = nudge_away_from_levels(static_cast<double>(f01), l_clip, kLightEps);
          const double vc =
              nudge_away_from_levels(0.25 * (v00 + v10 + v11 + v01), l_clip, kLightEps);

          const double x0 = gx_to_pt(static_cast<double>(i) + 0.5);
          const double x1 = gx_to_pt(static_cast<double>(i) + 1.5);
          const double y0 = gy_to_pt(static_cast<double>(j) + 0.5);
          const double y1 = gy_to_pt(static_cast<double>(j) + 1.5);
          const double xc = 0.5 * (x0 + x1);
          const double yc = 0.5 * (y0 + y1);

          const TriVert c00{static_cast<uint32_t>(i00), x0, y0, v00};
          const TriVert c10{static_cast<uint32_t>(i10), x1, y0, v10};
          const TriVert c11{static_cast<uint32_t>(i11), x1, y1, v11};
          const TriVert c01{static_cast<uint32_t>(i01), x0, y1, v01};
          const TriVert cc{center_offset + static_cast<uint32_t>(j * (W - 1) + i), xc, yc, vc};

          process_ltri(c00, c10, cc);
          process_ltri(c10, c11, cc);
          process_ltri(c11, c01, cc);
          process_ltri(c01, c00, cc);
        }
      }

      std::vector<DirectedEdgeStitcher *> ls_ptrs;
      for (int32_t b = 0; b < kLightBands; ++b) {
        if (l_rgba[static_cast<size_t>(b)][3] > 0) {
          ls_ptrs.push_back(&l_stitchers[static_cast<size_t>(b)]);
        }
      }
      fair_stitcher_arrangement(ls_ptrs, nullptr, 2);

      const double shade_tol = std::max(0.32, tol * 1.4);
      for (int32_t b = 0; b < kLightBands; ++b) {
        if (l_rgba[static_cast<size_t>(b)][3] == 0) continue;
        const uint32_t first = static_cast<uint32_t>(shade_rings->size());
        l_stitchers[static_cast<size_t>(b)].extract_rings(shade_tol, shade_rings);
        const uint32_t cnt = static_cast<uint32_t>(shade_rings->size()) - first;
        if (cnt > 0) {
          BandRecord rec;
          rec.level_lo = std::max(0.0, l_clip[static_cast<size_t>(b)]);
          rec.level_hi = std::min(1.0, l_clip[static_cast<size_t>(b + 1)]);
          rec.rgba = l_rgba[static_cast<size_t>(b)];
          rec.first_ring = first;
          rec.ring_count = cnt;
          shade_bands->push_back(rec);
        }
      }
    }
  }
}

void extract_occupancy_rings(const std::vector<float> &occ, int32_t W, int32_t H,
                             const ViewportLayout &lay, double blur_sigma, double simplify_tol_pt,
                             std::vector<Ring2D> *rings) {
  rings->clear();
  if (W < 2 || H < 2 || occ.size() != static_cast<size_t>(W) * static_cast<size_t>(H)) return;

  std::vector<float> field = occ;
  if (blur_sigma > 0.02) {
    const int32_t r = std::clamp(static_cast<int32_t>(std::ceil(3.0 * blur_sigma)), 1, 8);
    std::vector<float> k(static_cast<size_t>(2 * r + 1));
    double ksum = 0.0;
    for (int32_t d = -r; d <= r; ++d) {
      const double w = std::exp(-static_cast<double>(d * d) / (2.0 * blur_sigma * blur_sigma));
      k[static_cast<size_t>(d + r)] = static_cast<float>(w);
      ksum += w;
    }
    for (float &w : k) w = static_cast<float>(static_cast<double>(w) / ksum);

    std::vector<float> tmp(field.size(), 0.0f);
    for (int32_t y = 0; y < H; ++y) {
      for (int32_t x = 0; x < W; ++x) {
        float acc = 0.0f;
        for (int32_t d = -r; d <= r; ++d) {
          const int32_t xx = std::clamp(x + d, 0, W - 1);
          acc += k[static_cast<size_t>(d + r)] *
                 field[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(xx)];
        }
        tmp[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = acc;
      }
    }
    for (int32_t y = 0; y < H; ++y) {
      for (int32_t x = 0; x < W; ++x) {
        float acc = 0.0f;
        for (int32_t d = -r; d <= r; ++d) {
          const int32_t yy = std::clamp(y + d, 0, H - 1);
          acc += k[static_cast<size_t>(d + r)] *
                 tmp[static_cast<size_t>(yy) * static_cast<size_t>(W) + static_cast<size_t>(x)];
        }
        field[static_cast<size_t>(y) * static_cast<size_t>(W) + static_cast<size_t>(x)] = acc;
      }
    }
  }

  const uint32_t center_offset = static_cast<uint32_t>(W * H);
  const double pw = lay.plot_x1 - lay.plot_x0;
  const double ph = lay.plot_y1 - lay.plot_y0;
  auto gx_to_pt = [&](double gx) { return lay.plot_x0 + (gx / static_cast<double>(W)) * pw; };
  auto gy_to_pt = [&](double gy) { return lay.plot_y0 + (gy / static_cast<double>(H)) * ph; };

  DirectedEdgeStitcher stitcher;
  constexpr double kThr = 0.5;
  constexpr double kEps = 1e-7;

  auto nudge = [&](double v) { return (std::abs(v - kThr) < kEps) ? (kThr + kEps) : v; };

  auto add_tri = [&](const TriVert &t0, const TriVert &t1, const TriVert &t2) {
    if (std::max({t0.val, t1.val, t2.val}) < kThr) return;
    std::vector<EdgeEndpoint> p = {
        {ClipVert{make_orig_key(t0.mv_id), t0.x, t0.y, t0.val, t0.mv_id}, t0, t0, true},
        {ClipVert{make_orig_key(t1.mv_id), t1.x, t1.y, t1.val, t1.mv_id}, t1, t1, true},
        {ClipVert{make_orig_key(t2.mv_id), t2.x, t2.y, t2.val, t2.mv_id}, t2, t2, true},
    };
    if (std::min({t0.val, t1.val, t2.val}) < kThr) {
      p = clip_halfplane(p, kThr, 1u, true);
    }
    if (p.size() >= 3) stitcher.add_polygon(p);
  };

  for (int32_t j = 0; j < H - 1; ++j) {
    for (int32_t i = 0; i < W - 1; ++i) {
      const size_t i00 = static_cast<size_t>(j) * static_cast<size_t>(W) + static_cast<size_t>(i);
      const size_t i10 = i00 + 1;
      const size_t i01 = i00 + static_cast<size_t>(W);
      const size_t i11 = i01 + 1;

      const double v00 = nudge(static_cast<double>(field[i00]));
      const double v10 = nudge(static_cast<double>(field[i10]));
      const double v11 = nudge(static_cast<double>(field[i11]));
      const double v01 = nudge(static_cast<double>(field[i01]));
      if (std::max({v00, v10, v11, v01}) < kThr) continue;

      const double vc = nudge(0.25 * (v00 + v10 + v11 + v01));
      const double x0 = gx_to_pt(static_cast<double>(i) + 0.5);
      const double x1 = gx_to_pt(static_cast<double>(i) + 1.5);
      const double y0 = gy_to_pt(static_cast<double>(j) + 0.5);
      const double y1 = gy_to_pt(static_cast<double>(j) + 1.5);

      const TriVert c00{static_cast<uint32_t>(i00), x0, y0, v00};
      const TriVert c10{static_cast<uint32_t>(i10), x1, y0, v10};
      const TriVert c11{static_cast<uint32_t>(i11), x1, y1, v11};
      const TriVert c01{static_cast<uint32_t>(i01), x0, y1, v01};
      const TriVert cc{center_offset + static_cast<uint32_t>(j * (W - 1) + i), 0.5 * (x0 + x1),
                       0.5 * (y0 + y1), vc};

      add_tri(c00, c10, cc);
      add_tri(c10, c11, cc);
      add_tri(c11, c01, cc);
      add_tri(c01, c00, cc);
    }
  }

  fair_stitcher_arrangement({&stitcher}, nullptr, 2);
  stitcher.extract_rings(std::max(0.0, simplify_tol_pt), rings);
}

}  // namespace pvvec
