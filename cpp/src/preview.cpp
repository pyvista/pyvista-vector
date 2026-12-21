#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "detail.h"
#ifndef PVVEC_NO_THREADS
#include <thread>
#endif

namespace pvvec {
namespace {

struct ScanEdge {
  double ymin = 0.0;
  double ymax = 0.0;
  double x_at_ymin = 0.0;
  double dx_dy = 0.0;
};

void build_ring_edges(const std::vector<Ring2D> &rings, size_t first, size_t count, double sx,
                      double sy, std::vector<ScanEdge> *out) {
  for (size_t r = first; r < first + count && r < rings.size(); ++r) {
    const auto &xy = rings[r].xy;
    const size_t nv = xy.size() / 2;
    if (nv < 3) continue;
    for (size_t i = 0; i < nv; ++i) {
      const size_t j = (i + 1) % nv;
      double x0 = xy[2 * i + 0] * sx;
      double y0 = xy[2 * i + 1] * sy;
      double x1 = xy[2 * j + 0] * sx;
      double y1 = xy[2 * j + 1] * sy;
      if (std::abs(y1 - y0) < 1e-9) continue;
      if (y0 > y1) {
        std::swap(x0, x1);
        std::swap(y0, y1);
      }
      out->push_back({y0, y1, x0, (x1 - x0) / (y1 - y0)});
    }
  }
}

inline void fill_evenodd_subrow(const std::vector<ScanEdge> &edges, double y_sub, int32_t W4,
                                std::vector<double> *x_hits, uint8_t *mask_out) {
  x_hits->clear();
  for (const auto &e : edges) {
    if (y_sub >= e.ymin && y_sub < e.ymax) {
      x_hits->push_back(e.x_at_ymin + (y_sub - e.ymin) * e.dx_dy);
    }
  }
  if (x_hits->size() < 2) return;
  std::sort(x_hits->begin(), x_hits->end());
  for (size_t k = 0; k + 1 < x_hits->size(); k += 2) {
    const int32_t ix0 =
        std::clamp(static_cast<int32_t>(std::floor((*x_hits)[k] * 4.0 + 0.5)), 0, W4);
    const int32_t ix1 =
        std::clamp(static_cast<int32_t>(std::floor((*x_hits)[k + 1] * 4.0 + 0.5)), 0, W4);
    for (int32_t x = ix0; x < ix1; ++x) {
      mask_out[x] = 1u;
    }
  }
}

inline void blend_pixel(uint8_t *dst, uint8_t r, uint8_t g, uint8_t b, float alpha) {
  const float a = std::clamp(alpha, 0.0f, 1.0f);
  if (a <= 0.001f) return;
  if (a >= 0.999f) {
    dst[0] = r;
    dst[1] = g;
    dst[2] = b;
    dst[3] = 255u;
    return;
  }
  const float da = static_cast<float>(dst[3]) / 255.0f;
  const float out_a = a + da * (1.0f - a);
  if (out_a > 1e-6f) {
    const float inv = 1.0f / out_a;
    dst[0] = static_cast<uint8_t>(std::clamp(
        std::round((a * static_cast<float>(r) + (1.0f - a) * da * static_cast<float>(dst[0])) *
                   inv),
        0.0f, 255.0f));
    dst[1] = static_cast<uint8_t>(std::clamp(
        std::round((a * static_cast<float>(g) + (1.0f - a) * da * static_cast<float>(dst[1])) *
                   inv),
        0.0f, 255.0f));
    dst[2] = static_cast<uint8_t>(std::clamp(
        std::round((a * static_cast<float>(b) + (1.0f - a) * da * static_cast<float>(dst[2])) *
                   inv),
        0.0f, 255.0f));
    dst[3] = static_cast<uint8_t>(std::clamp(std::round(out_a * 255.0f), 0.0f, 255.0f));
  }
}

void stamp_segment_cov(double x0, double y0, double x1, double y1, double half_w, int32_t W,
                       int32_t H, std::vector<float> *cov, std::vector<int32_t> *dirty_list) {
  const double pad = half_w + 1.25;
  const int32_t ix0 = std::max(0, static_cast<int32_t>(std::floor(std::min(x0, x1) - pad)));
  const int32_t ix1 = std::min(W - 1, static_cast<int32_t>(std::ceil(std::max(x0, x1) + pad)));
  const int32_t iy0 = std::max(0, static_cast<int32_t>(std::floor(std::min(y0, y1) - pad)));
  const int32_t iy1 = std::min(H - 1, static_cast<int32_t>(std::ceil(std::max(y0, y1) + pad)));
  if (ix0 > ix1 || iy0 > iy1) return;

  const double dx = x1 - x0;
  const double dy = y1 - y0;
  const double l2 = dx * dx + dy * dy;

  for (int32_t py = iy0; py <= iy1; ++py) {
    const double cy = static_cast<double>(py) + 0.5;
    for (int32_t px = ix0; px <= ix1; ++px) {
      const double cx = static_cast<double>(px) + 0.5;
      double t = 0.0;
      if (l2 > 1e-18) {
        t = std::clamp(((cx - x0) * dx + (cy - y0) * dy) / l2, 0.0, 1.0);
      }
      const double ex = cx - (x0 + t * dx);
      const double ey = cy - (y0 + t * dy);
      const double dist = std::sqrt(ex * ex + ey * ey);
      const float c = static_cast<float>(std::clamp(half_w + 0.5 - dist, 0.0, 1.0));
      if (c > 0.0f) {
        const size_t idx =
            static_cast<size_t>(py) * static_cast<size_t>(W) + static_cast<size_t>(px);
        if ((*cov)[idx] == 0.0f) {
          dirty_list->push_back(static_cast<int32_t>(idx));
        }
        if (c > (*cov)[idx]) (*cov)[idx] = c;
      }
    }
  }
}

void composite_polylines(const std::vector<Polyline2D> &lines, double sx, double sy,
                         double width_pt, uint8_t r, uint8_t g, uint8_t b, float opacity,
                         bool dashed, const std::vector<float> *clip_alpha, int32_t W, int32_t H,
                         int32_t flip_y, std::vector<float> *cov, std::vector<int32_t> *dirty,
                         uint8_t *rgba_out) {
  if (lines.empty() || opacity <= 0.001f || width_pt <= 0.0) return;
  const double scale = 0.5 * (sx + sy);
  // Ensure sub-pixel thin strokes remain crisp via proportional alpha modulation.
  double stroke_px = width_pt * scale;
  float eff_opacity = opacity;
  if (stroke_px < 0.85) {
    eff_opacity *= static_cast<float>(stroke_px / 0.85);
    stroke_px = 0.85;
  }
  const double half_w = 0.5 * stroke_px;
  const double dash_on = 2.4 * scale;
  const double dash_period = 4.2 * scale;

  dirty->clear();
  for (const auto &ln : lines) {
    const size_t nv = ln.xy.size() / 2;
    if (nv < 2) continue;
    double arc = 0.0;
    for (size_t i = 0; i + 1 < nv; ++i) {
      const double x0 = ln.xy[2 * i + 0] * sx;
      const double y0 = ln.xy[2 * i + 1] * sy;
      const double x1 = ln.xy[2 * (i + 1) + 0] * sx;
      const double y1 = ln.xy[2 * (i + 1) + 1] * sy;
      if (!dashed) {
        stamp_segment_cov(x0, y0, x1, y1, half_w, W, H, cov, dirty);
      } else {
        const double seg_len = std::hypot(x1 - x0, y1 - y0);
        if (seg_len < 1e-6) continue;
        double pos = 0.0;
        while (pos < seg_len) {
          const double phase = std::fmod(arc + pos, dash_period);
          const double rem_in_phase = (phase < dash_on) ? (dash_on - phase) : (dash_period - phase);
          const double step = std::min(seg_len - pos, std::max(0.25, rem_in_phase));
          if (phase < dash_on) {
            const double a0 = pos / seg_len;
            const double a1 = (pos + step) / seg_len;
            stamp_segment_cov(x0 + a0 * (x1 - x0), y0 + a0 * (y1 - y0), x0 + a1 * (x1 - x0),
                              y0 + a1 * (y1 - y0), half_w, W, H, cov, dirty);
          }
          pos += step;
        }
        arc += seg_len;
      }
    }
  }

  for (int32_t idx : *dirty) {
    float c = (*cov)[static_cast<size_t>(idx)];
    (*cov)[static_cast<size_t>(idx)] = 0.0f;
    if (clip_alpha != nullptr) {
      c *= (*clip_alpha)[static_cast<size_t>(idx)];
    }
    if (c <= 0.001f) continue;
    const int32_t py = idx / W;
    const int32_t px = idx % W;
    const int32_t out_row = (flip_y != 0) ? py : (H - 1 - py);
    uint8_t *dst =
        rgba_out +
        (static_cast<size_t>(out_row) * static_cast<size_t>(W) + static_cast<size_t>(px)) * 4;
    blend_pixel(dst, r, g, b, c * eff_opacity);
  }
}

// Clean Hershey-inspired normalized vector glyph strokes in a [0..10] x [0..14] cell
// (baseline at y = 0, cap height = 14, x-height = 9.5, descender = -3.5).
struct GlyphStroke {
  float x0, y0, x1, y1;
};

double glyph_strokes(char ch, std::vector<GlyphStroke> *s) {
  s->clear();
  auto L = [&](float x0, float y0, float x1, float y1) { s->push_back({x0, y0, x1, y1}); };
  auto poly = [&](std::initializer_list<std::pair<float, float>> pts) {
    auto it = pts.begin();
    if (it == pts.end()) return;
    auto prev = *it++;
    for (; it != pts.end(); ++it) {
      L(prev.first, prev.second, it->first, it->second);
      prev = *it;
    }
  };

  switch (ch) {
    case ' ':
      return 5.0;
    case '-':
      L(1.2f, 6.2f, 7.2f, 6.2f);
      return 8.6;
    case '+':
      L(4.5f, 2.5f, 4.5f, 10.5f);
      L(1.0f, 6.5f, 8.0f, 6.5f);
      return 9.2;
    case '.':
      L(2.2f, 0.2f, 2.2f, 1.3f);
      L(1.7f, 0.75f, 2.7f, 0.75f);
      return 4.6;
    case ',':
      poly({{2.4f, 1.4f}, {2.4f, 0.2f}, {1.3f, -2.2f}});
      return 4.6;
    case ':':
      L(2.2f, 1.0f, 2.2f, 1.8f);
      L(2.2f, 8.2f, 2.2f, 9.0f);
      return 4.8;
    case '/':
      L(0.8f, -1.5f, 7.6f, 14.5f);
      return 8.6;
    case '(':
      poly({{5.2f, 14.5f}, {3.0f, 11.2f}, {2.0f, 6.2f}, {3.0f, 1.2f}, {5.2f, -2.2f}});
      return 6.8;
    case ')':
      poly({{1.4f, 14.5f}, {3.6f, 11.2f}, {4.6f, 6.2f}, {3.6f, 1.2f}, {1.4f, -2.2f}});
      return 6.8;
    case '[':
      poly({{5.2f, 14.5f}, {2.0f, 14.5f}, {2.0f, -2.0f}, {5.2f, -2.0f}});
      return 6.8;
    case ']':
      poly({{1.4f, 14.5f}, {4.6f, 14.5f}, {4.6f, -2.0f}, {1.4f, -2.0f}});
      return 6.8;
    case '_':
      L(0.5f, -1.8f, 8.0f, -1.8f);
      return 8.6;
    case '=':
      L(1.0f, 4.5f, 8.0f, 4.5f);
      L(1.0f, 8.5f, 8.0f, 8.5f);
      return 9.2;
    case '%':
      L(1.2f, 0.0f, 8.8f, 14.0f);
      poly({{2.2f, 14.0f}, {1.0f, 12.6f}, {2.2f, 11.2f}, {3.4f, 12.6f}, {2.2f, 14.0f}});
      poly({{7.8f, 2.8f}, {6.6f, 1.4f}, {7.8f, 0.0f}, {9.0f, 1.4f}, {7.8f, 2.8f}});
      return 10.4;
    case '0':
      poly({{4.6f, 14.0f},
            {2.2f, 12.8f},
            {1.2f, 9.5f},
            {1.2f, 4.5f},
            {2.2f, 1.2f},
            {4.6f, 0.0f},
            {7.0f, 1.2f},
            {8.0f, 4.5f},
            {8.0f, 9.5f},
            {7.0f, 12.8f},
            {4.6f, 14.0f}});
      return 9.4;
    case '1':
      poly({{2.4f, 11.4f}, {5.0f, 14.0f}, {5.0f, 0.0f}});
      L(2.2f, 0.0f, 7.6f, 0.0f);
      return 9.0;
    case '2':
      poly({{1.4f, 10.8f},
            {2.4f, 13.0f},
            {4.6f, 14.0f},
            {6.8f, 13.0f},
            {7.8f, 11.0f},
            {7.2f, 8.6f},
            {1.2f, 0.0f},
            {8.2f, 0.0f}});
      return 9.4;
    case '3':
      poly({{1.6f, 12.4f},
            {3.4f, 14.0f},
            {6.4f, 14.0f},
            {7.8f, 12.2f},
            {7.8f, 9.8f},
            {6.2f, 7.6f},
            {3.8f, 7.6f}});
      poly({{6.2f, 7.6f}, {8.0f, 5.6f}, {8.0f, 2.4f}, {6.4f, 0.2f}, {3.4f, 0.0f}, {1.4f, 1.6f}});
      return 9.4;
    case '4':
      poly({{6.4f, 0.0f}, {6.4f, 14.0f}, {1.0f, 4.2f}, {8.4f, 4.2f}});
      return 9.4;
    case '5':
      poly({{7.6f, 14.0f},
            {2.0f, 14.0f},
            {1.5f, 8.2f},
            {4.6f, 9.0f},
            {7.2f, 7.8f},
            {8.0f, 5.2f},
            {7.2f, 1.8f},
            {4.8f, 0.0f},
            {2.2f, 0.6f},
            {1.2f, 2.2f}});
      return 9.4;
    case '6':
      poly({{7.2f, 12.6f},
            {5.4f, 14.0f},
            {3.0f, 13.2f},
            {1.4f, 9.8f},
            {1.4f, 3.8f},
            {2.8f, 0.8f},
            {5.0f, 0.0f},
            {7.2f, 1.2f},
            {8.0f, 4.0f},
            {7.0f, 6.8f},
            {4.8f, 7.8f},
            {2.4f, 6.8f},
            {1.4f, 4.6f}});
      return 9.4;
    case '7':
      poly({{1.2f, 14.0f}, {8.2f, 14.0f}, {3.4f, 0.0f}});
      return 9.4;
    case '8':
      poly({{4.6f, 7.4f},
            {2.2f, 8.8f},
            {1.6f, 11.2f},
            {2.8f, 13.4f},
            {4.6f, 14.0f},
            {6.4f, 13.4f},
            {7.6f, 11.2f},
            {7.0f, 8.8f},
            {4.6f, 7.4f},
            {2.0f, 5.8f},
            {1.2f, 3.4f},
            {2.4f, 0.8f},
            {4.6f, 0.0f},
            {6.8f, 0.8f},
            {8.0f, 3.4f},
            {7.2f, 5.8f},
            {4.6f, 7.4f}});
      return 9.4;
    case '9':
      poly({{7.8f, 9.0f},
            {6.6f, 6.6f},
            {4.4f, 5.8f},
            {2.2f, 6.8f},
            {1.2f, 9.4f},
            {2.2f, 12.6f},
            {4.6f, 14.0f},
            {7.0f, 12.6f},
            {7.8f, 9.4f},
            {7.6f, 4.2f},
            {6.0f, 1.0f},
            {3.6f, 0.0f},
            {1.8f, 0.8f}});
      return 9.4;
    case 'A':
      poly({{0.8f, 0.0f}, {5.0f, 14.0f}, {9.2f, 0.0f}});
      L(2.3f, 4.8f, 7.7f, 4.8f);
      return 10.2;
    case 'B':
      poly({{1.4f, 0.0f},
            {1.4f, 14.0f},
            {6.2f, 14.0f},
            {8.0f, 12.6f},
            {8.0f, 9.0f},
            {6.2f, 7.3f},
            {1.4f, 7.3f}});
      poly({{6.2f, 7.3f}, {8.4f, 5.8f}, {8.4f, 1.8f}, {6.4f, 0.0f}, {1.4f, 0.0f}});
      return 10.0;
    case 'C':
      poly({{8.4f, 11.4f},
            {6.8f, 13.6f},
            {4.4f, 14.0f},
            {2.2f, 12.4f},
            {1.2f, 9.2f},
            {1.2f, 4.8f},
            {2.2f, 1.6f},
            {4.4f, 0.0f},
            {6.8f, 0.4f},
            {8.4f, 2.6f}});
      return 9.8;
    case 'D':
      poly({{1.4f, 0.0f},
            {1.4f, 14.0f},
            {5.4f, 14.0f},
            {7.8f, 12.0f},
            {8.6f, 8.8f},
            {8.6f, 5.2f},
            {7.8f, 2.0f},
            {5.4f, 0.0f},
            {1.4f, 0.0f}});
      return 10.2;
    case 'E':
      poly({{8.0f, 14.0f}, {1.4f, 14.0f}, {1.4f, 0.0f}, {8.2f, 0.0f}});
      L(1.4f, 7.2f, 6.8f, 7.2f);
      return 9.4;
    case 'F':
      poly({{8.0f, 14.0f}, {1.4f, 14.0f}, {1.4f, 0.0f}});
      L(1.4f, 7.2f, 6.8f, 7.2f);
      return 9.0;
    case 'G':
      poly({{8.4f, 11.4f},
            {6.8f, 13.6f},
            {4.4f, 14.0f},
            {2.2f, 12.4f},
            {1.2f, 9.2f},
            {1.2f, 4.8f},
            {2.2f, 1.6f},
            {4.6f, 0.0f},
            {7.4f, 0.6f},
            {8.4f, 2.8f},
            {8.4f, 6.2f},
            {5.2f, 6.2f}});
      return 10.2;
    case 'H':
      L(1.4f, 0.0f, 1.4f, 14.0f);
      L(8.4f, 0.0f, 8.4f, 14.0f);
      L(1.4f, 7.2f, 8.4f, 7.2f);
      return 10.2;
    case 'I':
      L(3.2f, 0.0f, 3.2f, 14.0f);
      L(1.4f, 14.0f, 5.0f, 14.0f);
      L(1.4f, 0.0f, 5.0f, 0.0f);
      return 6.6;
    case 'J':
      poly({{6.8f, 14.0f}, {6.8f, 3.2f}, {5.6f, 0.6f}, {3.6f, 0.0f}, {1.6f, 1.2f}, {1.2f, 3.2f}});
      return 8.6;
    case 'K':
      L(1.4f, 0.0f, 1.4f, 14.0f);
      L(8.4f, 14.0f, 1.4f, 6.4f);
      L(3.8f, 8.8f, 8.6f, 0.0f);
      return 10.0;
    case 'L':
      poly({{1.4f, 14.0f}, {1.4f, 0.0f}, {8.0f, 0.0f}});
      return 9.0;
    case 'M':
      poly({{1.2f, 0.0f}, {1.2f, 14.0f}, {5.6f, 2.2f}, {10.0f, 14.0f}, {10.0f, 0.0f}});
      return 11.4;
    case 'N':
      poly({{1.4f, 0.0f}, {1.4f, 14.0f}, {8.6f, 0.0f}, {8.6f, 14.0f}});
      return 10.2;
    case 'O':
      poly({{4.8f, 14.0f},
            {2.4f, 12.6f},
            {1.2f, 9.4f},
            {1.2f, 4.6f},
            {2.4f, 1.4f},
            {4.8f, 0.0f},
            {7.2f, 1.4f},
            {8.4f, 4.6f},
            {8.4f, 9.4f},
            {7.2f, 12.6f},
            {4.8f, 14.0f}});
      return 10.0;
    case 'P':
      poly({{1.4f, 0.0f},
            {1.4f, 14.0f},
            {6.2f, 14.0f},
            {8.2f, 12.4f},
            {8.2f, 8.6f},
            {6.2f, 7.0f},
            {1.4f, 7.0f}});
      return 9.8;
    case 'Q':
      poly({{4.8f, 14.0f},
            {2.4f, 12.6f},
            {1.2f, 9.4f},
            {1.2f, 4.6f},
            {2.4f, 1.4f},
            {4.8f, 0.0f},
            {7.2f, 1.4f},
            {8.4f, 4.6f},
            {8.4f, 9.4f},
            {7.2f, 12.6f},
            {4.8f, 14.0f}});
      L(5.6f, 3.0f, 9.0f, -1.2f);
      return 10.2;
    case 'R':
      poly({{1.4f, 0.0f},
            {1.4f, 14.0f},
            {6.2f, 14.0f},
            {8.2f, 12.4f},
            {8.2f, 8.8f},
            {6.2f, 7.2f},
            {1.4f, 7.2f}});
      L(5.4f, 7.2f, 8.6f, 0.0f);
      return 10.0;
    case 'S':
      poly({{8.0f, 11.8f},
            {6.4f, 13.6f},
            {3.6f, 14.0f},
            {1.6f, 12.4f},
            {1.6f, 9.8f},
            {3.2f, 8.2f},
            {6.6f, 6.6f},
            {8.2f, 4.8f},
            {8.2f, 2.0f},
            {6.4f, 0.2f},
            {3.4f, 0.0f},
            {1.2f, 1.8f}});
      return 9.6;
    case 'T':
      L(0.8f, 14.0f, 9.0f, 14.0f);
      L(4.9f, 0.0f, 4.9f, 14.0f);
      return 9.8;
    case 'U':
      poly({{1.4f, 14.0f},
            {1.4f, 3.6f},
            {2.6f, 0.8f},
            {5.0f, 0.0f},
            {7.4f, 0.8f},
            {8.6f, 3.6f},
            {8.6f, 14.0f}});
      return 10.2;
    case 'V':
      poly({{0.8f, 14.0f}, {4.9f, 0.0f}, {9.0f, 14.0f}});
      return 9.8;
    case 'W':
      poly({{0.8f, 14.0f}, {3.2f, 0.0f}, {5.8f, 10.6f}, {8.4f, 0.0f}, {10.8f, 14.0f}});
      return 11.8;
    case 'X':
      L(1.0f, 14.0f, 8.8f, 0.0f);
      L(8.8f, 14.0f, 1.0f, 0.0f);
      return 10.0;
    case 'Y':
      poly({{0.8f, 14.0f}, {4.9f, 6.8f}, {9.0f, 14.0f}});
      L(4.9f, 6.8f, 4.9f, 0.0f);
      return 9.8;
    case 'Z':
      poly({{1.2f, 14.0f}, {8.6f, 14.0f}, {1.2f, 0.0f}, {8.6f, 0.0f}});
      return 9.8;
    case 'a':
      poly({{7.2f, 9.4f}, {7.2f, 0.0f}});
      poly({{7.2f, 7.6f},
            {5.4f, 9.4f},
            {3.0f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.0f, 0.2f},
            {5.4f, 0.2f},
            {7.2f, 2.2f}});
      return 8.8;
    case 'b':
      L(1.4f, 14.0f, 1.4f, 0.0f);
      poly({{1.4f, 7.4f},
            {3.2f, 9.4f},
            {5.6f, 9.4f},
            {7.4f, 7.4f},
            {7.4f, 2.4f},
            {5.6f, 0.2f},
            {3.2f, 0.2f},
            {1.4f, 2.2f}});
      return 8.8;
    case 'c':
      poly({{7.2f, 7.6f},
            {5.6f, 9.4f},
            {3.2f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.2f, 0.2f},
            {5.6f, 0.2f},
            {7.2f, 2.0f}});
      return 8.4;
    case 'd':
      L(7.4f, 14.0f, 7.4f, 0.0f);
      poly({{7.4f, 7.4f},
            {5.6f, 9.4f},
            {3.2f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.2f, 0.2f},
            {5.6f, 0.2f},
            {7.4f, 2.2f}});
      return 8.8;
    case 'e':
      poly({{1.2f, 5.0f},
            {7.4f, 5.0f},
            {7.4f, 7.0f},
            {5.8f, 9.4f},
            {3.2f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.2f, 0.2f},
            {5.8f, 0.2f},
            {7.2f, 1.8f}});
      return 8.6;
    case 'f':
      poly({{6.2f, 13.6f}, {4.4f, 14.0f}, {3.0f, 12.6f}, {3.0f, 0.0f}});
      L(1.2f, 9.2f, 5.8f, 9.2f);
      return 6.8;
    case 'g':
      poly({{7.4f, 9.4f}, {7.4f, -1.4f}, {6.0f, -3.4f}, {3.4f, -3.6f}, {1.8f, -2.6f}});
      poly({{7.4f, 7.4f},
            {5.6f, 9.4f},
            {3.2f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.2f, 0.4f},
            {5.6f, 0.4f},
            {7.4f, 2.2f}});
      return 8.8;
    case 'h':
      L(1.4f, 14.0f, 1.4f, 0.0f);
      poly({{1.4f, 6.8f}, {3.4f, 9.4f}, {5.8f, 9.4f}, {7.2f, 7.6f}, {7.2f, 0.0f}});
      return 8.8;
    case 'i':
      L(2.6f, 0.0f, 2.6f, 9.4f);
      L(2.6f, 12.6f, 2.6f, 13.6f);
      return 5.2;
    case 'j':
      poly({{3.8f, 9.4f}, {3.8f, -1.6f}, {2.6f, -3.4f}, {1.0f, -3.4f}});
      L(3.8f, 12.6f, 3.8f, 13.6f);
      return 5.6;
    case 'k':
      L(1.4f, 14.0f, 1.4f, 0.0f);
      L(6.8f, 9.4f, 1.4f, 4.2f);
      L(3.4f, 6.0f, 7.2f, 0.0f);
      return 8.4;
    case 'l':
      L(2.6f, 14.0f, 2.6f, 0.0f);
      return 5.2;
    case 'm':
      L(1.2f, 9.4f, 1.2f, 0.0f);
      poly({{1.2f, 7.2f}, {2.8f, 9.4f}, {4.8f, 9.4f}, {6.0f, 7.6f}, {6.0f, 0.0f}});
      poly({{6.0f, 7.2f}, {7.6f, 9.4f}, {9.6f, 9.4f}, {10.8f, 7.6f}, {10.8f, 0.0f}});
      return 12.2;
    case 'n':
      L(1.4f, 9.4f, 1.4f, 0.0f);
      poly({{1.4f, 7.0f}, {3.4f, 9.4f}, {5.8f, 9.4f}, {7.2f, 7.6f}, {7.2f, 0.0f}});
      return 8.8;
    case 'o':
      poly({{4.4f, 9.4f},
            {2.2f, 8.2f},
            {1.2f, 5.8f},
            {1.2f, 3.6f},
            {2.2f, 1.2f},
            {4.4f, 0.0f},
            {6.6f, 1.2f},
            {7.6f, 3.6f},
            {7.6f, 5.8f},
            {6.6f, 8.2f},
            {4.4f, 9.4f}});
      return 8.8;
    case 'p':
      L(1.4f, 9.4f, 1.4f, -3.6f);
      poly({{1.4f, 7.4f},
            {3.2f, 9.4f},
            {5.6f, 9.4f},
            {7.4f, 7.4f},
            {7.4f, 2.4f},
            {5.6f, 0.2f},
            {3.2f, 0.2f},
            {1.4f, 2.2f}});
      return 8.8;
    case 'q':
      L(7.4f, 9.4f, 7.4f, -3.6f);
      poly({{7.4f, 7.4f},
            {5.6f, 9.4f},
            {3.2f, 9.4f},
            {1.4f, 7.4f},
            {1.4f, 2.4f},
            {3.2f, 0.2f},
            {5.6f, 0.2f},
            {7.4f, 2.2f}});
      return 8.8;
    case 'r':
      L(1.4f, 9.4f, 1.4f, 0.0f);
      poly({{1.4f, 6.4f}, {3.0f, 9.0f}, {4.8f, 9.4f}, {6.0f, 9.0f}});
      return 6.8;
    case 's':
      poly({{6.8f, 7.8f},
            {5.4f, 9.4f},
            {2.8f, 9.4f},
            {1.4f, 8.0f},
            {1.6f, 6.2f},
            {6.4f, 4.2f},
            {7.0f, 2.2f},
            {5.6f, 0.2f},
            {2.8f, 0.2f},
            {1.2f, 1.6f}});
      return 8.2;
    case 't':
      poly({{3.0f, 13.0f}, {3.0f, 1.6f}, {4.2f, 0.0f}, {5.8f, 0.4f}});
      L(1.0f, 9.4f, 5.6f, 9.4f);
      return 6.8;
    case 'u':
      poly({{1.4f, 9.4f}, {1.4f, 2.2f}, {2.8f, 0.2f}, {5.2f, 0.2f}, {7.2f, 2.4f}});
      L(7.2f, 9.4f, 7.2f, 0.0f);
      return 8.8;
    case 'v':
      poly({{1.0f, 9.4f}, {4.2f, 0.0f}, {7.4f, 9.4f}});
      return 8.4;
    case 'w':
      poly({{0.8f, 9.4f}, {2.8f, 0.0f}, {5.2f, 7.2f}, {7.6f, 0.0f}, {9.6f, 9.4f}});
      return 10.6;
    case 'x':
      L(1.2f, 9.4f, 7.2f, 0.0f);
      L(7.2f, 9.4f, 1.2f, 0.0f);
      return 8.4;
    case 'y':
      L(1.0f, 9.4f, 4.2f, 0.0f);
      poly({{7.4f, 9.4f}, {4.2f, 0.0f}, {2.8f, -3.2f}, {1.2f, -3.6f}});
      return 8.4;
    case 'z':
      poly({{1.2f, 9.4f}, {7.2f, 9.4f}, {1.2f, 0.0f}, {7.2f, 0.0f}});
      return 8.4;
    default:
      poly({{1.5f, 1.0f}, {7.0f, 1.0f}, {7.0f, 12.0f}, {1.5f, 12.0f}, {1.5f, 1.0f}});
      return 8.5;
  }
}

double measure_text_pt(const std::string &txt, double font_size_pt) {
  const double unit = font_size_pt / 14.0;
  std::vector<GlyphStroke> tmp;
  double w = 0.0;
  for (char c : txt) {
    w += glyph_strokes(c, &tmp) * unit;
  }
  return w;
}

void append_text_polylines(const std::string &txt, double x_pt, double y_pt, double font_size_pt,
                           bool center_x, std::vector<Polyline2D> *out) {
  if (txt.empty()) return;
  const double unit = font_size_pt / 14.0;
  double cx = x_pt;
  if (center_x) {
    cx -= 0.5 * measure_text_pt(txt, font_size_pt);
  }
  std::vector<GlyphStroke> gs;
  for (char ch : txt) {
    const double adv = glyph_strokes(ch, &gs) * unit;
    for (const auto &st : gs) {
      Polyline2D ln;
      ln.xy = {cx + static_cast<double>(st.x0) * unit, y_pt + static_cast<double>(st.y0) * unit,
               cx + static_cast<double>(st.x1) * unit, y_pt + static_cast<double>(st.y1) * unit};
      out->push_back(std::move(ln));
    }
    cx += adv;
  }
}

}  // namespace

static pvvec_status preview_actor(bool transparent, const pvvec_result &res, int32_t width_px,
                                  int32_t height_px, int32_t flip_y, int32_t n_threads,
                                  uint8_t *rgba_out) {
  if (rgba_out == nullptr || width_px < 8 || height_px < 8 || width_px > 8192 || height_px > 8192) {
    return PVVEC_E_INVALID;
  }

  const double W_pt = std::max(1.0, res.layout.width_pt);
  const double H_pt = std::max(1.0, res.layout.height_pt);
  const double sx = static_cast<double>(width_px) / W_pt;
  const double sy = static_cast<double>(height_px) / H_pt;

  std::vector<ScanEdge> sil_edges;
  const bool has_sil_clip = !res.silhouette_rings.empty();
  if (has_sil_clip) {
    build_ring_edges(res.silhouette_rings, 0, res.silhouette_rings.size(), sx, sy, &sil_edges);
  }

  std::vector<ScanEdge> inact_edges;
  if (!res.inactive_rings.empty()) {
    build_ring_edges(res.inactive_rings, 0, res.inactive_rings.size(), sx, sy, &inact_edges);
  }

  std::vector<std::vector<ScanEdge>> band_edges(res.bands.size());
  for (size_t b = 0; b < res.bands.size(); ++b) {
    if (res.bands[b].ring_count > 0) {
      build_ring_edges(res.iso_rings, res.bands[b].first_ring, res.bands[b].ring_count, sx, sy,
                       &band_edges[b]);
    }
  }

  std::vector<std::vector<ScanEdge>> shade_edges(res.shade_bands.size());
  for (size_t sb = 0; sb < res.shade_bands.size(); ++sb) {
    if (res.shade_bands[sb].ring_count > 0 && res.shade_bands[sb].rgba[3] > 0) {
      build_ring_edges(res.shade_rings, res.shade_bands[sb].first_ring,
                       res.shade_bands[sb].ring_count, sx, sy, &shade_edges[sb]);
    }
  }

  std::vector<float> sil_alpha(static_cast<size_t>(width_px) * static_cast<size_t>(height_px),
                               1.0f);
  const int32_t W4 = width_px * 4;
  const uint8_t bg_r = transparent ? 0 : res.opts.background_rgba[0];
  const uint8_t bg_g = transparent ? 0 : res.opts.background_rgba[1];
  const uint8_t bg_b = transparent ? 0 : res.opts.background_rgba[2];
  const uint8_t bg_a = transparent ? 0 : res.opts.background_rgba[3];

  auto scan_rows = [&](int32_t y_begin, int32_t y_end) {
    // Filter edges overlapping [y_begin, y_end] once per thread slice for O(1) scanline speed.
    auto filter_slice = [&](const std::vector<ScanEdge> &src) {
      std::vector<ScanEdge> dst;
      for (const auto &e : src) {
        if (e.ymax >= static_cast<double>(y_begin) && e.ymin <= static_cast<double>(y_end)) {
          dst.push_back(e);
        }
      }
      return dst;
    };

    const auto local_sil = filter_slice(sil_edges);
    const auto local_inact = filter_slice(inact_edges);
    std::vector<std::vector<ScanEdge>> local_bands(band_edges.size());
    for (size_t b = 0; b < band_edges.size(); ++b) {
      if (!band_edges[b].empty()) local_bands[b] = filter_slice(band_edges[b]);
    }
    std::vector<std::vector<ScanEdge>> local_shades(shade_edges.size());
    for (size_t sb = 0; sb < shade_edges.size(); ++sb) {
      if (!shade_edges[sb].empty()) local_shades[sb] = filter_slice(shade_edges[sb]);
    }

    std::vector<double> x_hits;
    x_hits.reserve(64);
    std::vector<uint8_t> sub_sil(static_cast<size_t>(W4));
    std::vector<uint8_t> sub_tmp(static_cast<size_t>(W4));
    std::vector<uint8_t> sub_rgba(static_cast<size_t>(W4) * 4);

    for (int32_t py = y_begin; py < y_end; ++py) {
      std::vector<uint32_t> acc_rgba(static_cast<size_t>(width_px) * 4, 0u);
      std::vector<uint32_t> acc_sil(static_cast<size_t>(width_px), 0u);

      for (int s = 0; s < 4; ++s) {
        const double y_sub = static_cast<double>(py) + (static_cast<double>(s) + 0.5) * 0.25;

        if (has_sil_clip) {
          std::memset(sub_sil.data(), 0, sub_sil.size());
          fill_evenodd_subrow(local_sil, y_sub, W4, &x_hits, sub_sil.data());
        } else {
          std::memset(sub_sil.data(), 1, sub_sil.size());
        }

        for (int32_t x4 = 0; x4 < W4; ++x4) {
          sub_rgba[static_cast<size_t>(x4) * 4 + 0] = bg_r;
          sub_rgba[static_cast<size_t>(x4) * 4 + 1] = bg_g;
          sub_rgba[static_cast<size_t>(x4) * 4 + 2] = bg_b;
          sub_rgba[static_cast<size_t>(x4) * 4 + 3] = bg_a;
        }

        if (!local_inact.empty()) {
          std::memset(sub_tmp.data(), 0, sub_tmp.size());
          fill_evenodd_subrow(local_inact, y_sub, W4, &x_hits, sub_tmp.data());
          const auto &ic = res.opts.inactive_fill_rgba;
          for (int32_t x4 = 0; x4 < W4; ++x4) {
            if (sub_sil[static_cast<size_t>(x4)] && sub_tmp[static_cast<size_t>(x4)]) {
              blend_pixel(&sub_rgba[static_cast<size_t>(x4) * 4], ic[0], ic[1], ic[2],
                          static_cast<float>(ic[3]) / 255.0f);
            }
          }
        }

        for (size_t b = 0; b < local_bands.size(); ++b) {
          if (local_bands[b].empty()) continue;
          std::memset(sub_tmp.data(), 0, sub_tmp.size());
          fill_evenodd_subrow(local_bands[b], y_sub, W4, &x_hits, sub_tmp.data());
          const auto &col = res.bands[b].rgba;
          const float ba = static_cast<float>(col[3]) / 255.0f;
          for (int32_t x4 = 0; x4 < W4; ++x4) {
            if (sub_sil[static_cast<size_t>(x4)] && sub_tmp[static_cast<size_t>(x4)]) {
              if (col[3] == 255u) {
                uint8_t *p = &sub_rgba[static_cast<size_t>(x4) * 4];
                p[0] = col[0];
                p[1] = col[1];
                p[2] = col[2];
                p[3] = 255u;
              } else {
                blend_pixel(&sub_rgba[static_cast<size_t>(x4) * 4], col[0], col[1], col[2], ba);
              }
            }
          }
        }

        for (size_t sb = 0; sb < local_shades.size(); ++sb) {
          if (local_shades[sb].empty()) continue;
          std::memset(sub_tmp.data(), 0, sub_tmp.size());
          fill_evenodd_subrow(local_shades[sb], y_sub, W4, &x_hits, sub_tmp.data());
          const auto &col = res.shade_bands[sb].rgba;
          const float sa = static_cast<float>(col[3]) / 255.0f;
          for (int32_t x4 = 0; x4 < W4; ++x4) {
            if (sub_sil[static_cast<size_t>(x4)] && sub_tmp[static_cast<size_t>(x4)]) {
              blend_pixel(&sub_rgba[static_cast<size_t>(x4) * 4], col[0], col[1], col[2], sa);
            }
          }
        }

        for (int32_t px = 0; px < width_px; ++px) {
          uint32_t sr = 0;
          uint32_t sg = 0;
          uint32_t sb_c = 0;
          uint32_t sa_c = 0;
          uint32_t ssil = 0;
          for (int k = 0; k < 4; ++k) {
            const size_t x4 = static_cast<size_t>(px * 4 + k);
            sr += sub_rgba[x4 * 4 + 0];
            sg += sub_rgba[x4 * 4 + 1];
            sb_c += sub_rgba[x4 * 4 + 2];
            sa_c += sub_rgba[x4 * 4 + 3];
            ssil += sub_sil[x4];
          }
          acc_rgba[static_cast<size_t>(px) * 4 + 0] += sr;
          acc_rgba[static_cast<size_t>(px) * 4 + 1] += sg;
          acc_rgba[static_cast<size_t>(px) * 4 + 2] += sb_c;
          acc_rgba[static_cast<size_t>(px) * 4 + 3] += sa_c;
          acc_sil[static_cast<size_t>(px)] += ssil;
        }
      }

      const int32_t out_row = (flip_y != 0) ? py : (height_px - 1 - py);
      uint8_t *dst_row =
          rgba_out + static_cast<size_t>(out_row) * static_cast<size_t>(width_px) * 4;
      const size_t sil_row_off = static_cast<size_t>(py) * static_cast<size_t>(width_px);
      for (int32_t px = 0; px < width_px; ++px) {
        dst_row[px * 4 + 0] =
            static_cast<uint8_t>((acc_rgba[static_cast<size_t>(px) * 4 + 0] + 8u) >> 4);
        dst_row[px * 4 + 1] =
            static_cast<uint8_t>((acc_rgba[static_cast<size_t>(px) * 4 + 1] + 8u) >> 4);
        dst_row[px * 4 + 2] =
            static_cast<uint8_t>((acc_rgba[static_cast<size_t>(px) * 4 + 2] + 8u) >> 4);
        dst_row[px * 4 + 3] =
            static_cast<uint8_t>((acc_rgba[static_cast<size_t>(px) * 4 + 3] + 8u) >> 4);
        sil_alpha[sil_row_off + static_cast<size_t>(px)] =
            static_cast<float>(acc_sil[static_cast<size_t>(px)]) * (1.0f / 16.0f);
      }
    }
  };

#ifndef PVVEC_NO_THREADS
  int32_t workers = n_threads;
  if (workers == PVVEC_THREADS_AUTO || workers < 0) {
    workers =
        static_cast<int32_t>(std::min(16u, std::max(1u, std::thread::hardware_concurrency())));
  } else if (workers == 0) {
    workers = 1;
  } else {
    workers = std::min<int32_t>(workers, 32);
  }
  if (workers > 1 && height_px >= workers * 8) {
    std::vector<std::thread> pool;
    pool.reserve(static_cast<size_t>(workers));
    for (int32_t w = 0; w < workers; ++w) {
      pool.emplace_back(scan_rows, (w * height_px) / workers, ((w + 1) * height_px) / workers);
    }
    for (auto &th : pool) th.join();
  } else {
    scan_rows(0, height_px);
  }
#else
  (void)n_threads;
  scan_rows(0, height_px);
#endif

  std::vector<float> stroke_cov(static_cast<size_t>(width_px) * static_cast<size_t>(height_px),
                                0.0f);
  std::vector<int32_t> dirty;
  dirty.reserve(8192);

  if (res.opts.draw_isolines != 0) {
    composite_polylines(res.polylines[PVVEC_LINE_ISOLINE], sx, sy, res.opts.isoline_width_pt, 0, 0,
                        0, static_cast<float>(std::clamp(res.opts.isoline_opacity, 0.0, 1.0)),
                        false, has_sil_clip ? &sil_alpha : nullptr, width_px, height_px, flip_y,
                        &stroke_cov, &dirty, rgba_out);
  }

  if (res.opts.draw_mesh_edges != 0) {
    composite_polylines(res.polylines[PVVEC_LINE_MESH_EDGE], sx, sy, res.opts.mesh_edge_width_pt,
                        17, 17, 17,
                        static_cast<float>(std::clamp(res.opts.mesh_edge_opacity, 0.0, 1.0)), false,
                        nullptr, width_px, height_px, flip_y, &stroke_cov, &dirty, rgba_out);
  }

  if (res.opts.draw_patch_border != 0) {
    composite_polylines(res.polylines[PVVEC_LINE_PATCH_BORDER], sx, sy,
                        res.opts.patch_border_width_pt, 17, 17, 17, 1.0f, true, nullptr, width_px,
                        height_px, flip_y, &stroke_cov, &dirty, rgba_out);
  }

  if (res.opts.draw_creases != 0) {
    composite_polylines(res.polylines[PVVEC_LINE_CREASE], sx, sy, res.opts.crease_width_pt, 17, 17,
                        17, 0.78f, false, nullptr, width_px, height_px, flip_y, &stroke_cov, &dirty,
                        rgba_out);
  }

  if (res.opts.draw_silhouette != 0) {
    composite_polylines(res.polylines[PVVEC_LINE_SILHOUETTE], sx, sy, res.opts.silhouette_width_pt,
                        0, 0, 0, 1.0f, false, nullptr, width_px, height_px, flip_y, &stroke_cov,
                        &dirty, rgba_out);
  }

  // Scalar bar + crisp vector typography.
  std::vector<Polyline2D> reg_text_strokes;
  std::vector<Polyline2D> bold_text_strokes;
  std::vector<Polyline2D> box_strokes;

  if (res.layout.has_cbar && !res.bands.empty()) {
    const double x0 = res.layout.cbar_x0;
    const double x1 = res.layout.cbar_x1;
    const double y0 = res.layout.cbar_y0;
    const double y1 = res.layout.cbar_y1;
    const double ch = y1 - y0;
    const size_t nb = res.bands.size();

    const int32_t ix0 = std::clamp(static_cast<int32_t>(std::round(x0 * sx)), 0, width_px);
    const int32_t ix1 = std::clamp(static_cast<int32_t>(std::round(x1 * sx)), 0, width_px);
    for (size_t b = 0; b < nb; ++b) {
      const double by0 = y0 + (static_cast<double>(b) / static_cast<double>(nb)) * ch;
      const double by1 = y0 + (static_cast<double>(b + 1) / static_cast<double>(nb)) * ch;
      const int32_t iy0 = std::clamp(static_cast<int32_t>(std::round(by0 * sy)), 0, height_px);
      const int32_t iy1 = std::clamp(static_cast<int32_t>(std::round(by1 * sy)), 0, height_px);
      const auto &col = res.bands[b].rgba;
      for (int32_t py = iy0; py < iy1; ++py) {
        const int32_t out_row = (flip_y != 0) ? py : (height_px - 1 - py);
        uint8_t *dst_row =
            rgba_out + static_cast<size_t>(out_row) * static_cast<size_t>(width_px) * 4;
        for (int32_t px = ix0; px < ix1; ++px) {
          dst_row[px * 4 + 0] = col[0];
          dst_row[px * 4 + 1] = col[1];
          dst_row[px * 4 + 2] = col[2];
          dst_row[px * 4 + 3] = 255u;
        }
      }
    }

    box_strokes.push_back(Polyline2D{{x0, y0, x1, y0, x1, y1, x0, y1, x0, y0}});

    const CbarScale sc = compute_cbar_scale(res.clim_min, res.clim_max);
    const int n_ticks = 5;
    for (int t = 0; t <= n_ticks; ++t) {
      const double frac = static_cast<double>(t) / static_cast<double>(n_ticks);
      const double ty = y0 + frac * ch;
      const double val = res.clim_min + frac * (res.clim_max - res.clim_min);
      box_strokes.push_back(Polyline2D{{x1, ty, x1 + 3.0, ty}});
      append_text_polylines(format_scaled_tick(val, sc), x1 + 5.0, ty - 3.0, 7.6, false,
                            &reg_text_strokes);
    }

    double header_y = y1 + 10.5;
    if (sc.exp10 != 0) {
      append_text_polylines("x10", x0, header_y, 7.4, false, &reg_text_strokes);
      const double w10 = measure_text_pt("x10", 7.4);
      append_text_polylines(std::to_string(sc.exp10), x0 + w10 + 0.5, header_y + 3.4, 5.6, false,
                            &reg_text_strokes);
      header_y += 11.5;
    }

    if (!res.cbar_title_str.empty()) {
      append_text_polylines(res.cbar_title_str, x0, std::min(H_pt - 10.0, header_y), 8.2, false,
                            &bold_text_strokes);
    }
  }

  if (res.layout.has_title && !res.title_str.empty()) {
    const double tx = 0.5 * (res.layout.plot_x0 + res.layout.plot_x1);
    const double ty = std::min(H_pt - 14.0, res.layout.plot_y1 + 6.0);
    append_text_polylines(res.title_str, tx, ty, 10.5, true, &bold_text_strokes);
  }

  if (!box_strokes.empty()) {
    composite_polylines(box_strokes, sx, sy, 0.65, 0, 0, 0, 1.0f, false, nullptr, width_px,
                        height_px, flip_y, &stroke_cov, &dirty, rgba_out);
  }
  if (!reg_text_strokes.empty()) {
    composite_polylines(reg_text_strokes, sx, sy, 0.72, 15, 15, 15, 1.0f, false, nullptr, width_px,
                        height_px, flip_y, &stroke_cov, &dirty, rgba_out);
  }
  if (!bold_text_strokes.empty()) {
    composite_polylines(bold_text_strokes, sx, sy, 1.05, 10, 10, 10, 1.0f, false, nullptr, width_px,
                        height_px, flip_y, &stroke_cov, &dirty, rgba_out);
  }

  return PVVEC_OK;
}

pvvec_status rasterize_preview_rgba(const pvvec_result &res, int32_t width_px, int32_t height_px,
                                    int32_t flip_y, int32_t n_threads, uint8_t *rgba_out) {
  if (res.underlays.empty() && res.opacity == 1.0)
    return preview_actor(false, res, width_px, height_px, flip_y, n_threads, rgba_out);
  if (!rgba_out || width_px < 8 || height_px < 8 || width_px > 8192 || height_px > 8192)
    return PVVEC_E_INVALID;
  std::vector<uint8_t> pixels(size_t(width_px) * height_px * 4);
  for (size_t j = 0; j < pixels.size(); j += 4)
    std::memcpy(rgba_out + j, res.opts.background_rgba, 4);
  for (size_t i = 0; i <= res.underlays.size(); ++i) {
    const auto &actor = res.layer(i);
    const auto status =
        preview_actor(true, actor, width_px, height_px, flip_y, n_threads, pixels.data());
    if (status != PVVEC_OK) return status;
    for (size_t j = 0; j < pixels.size(); j += 4) {
      const auto *p = pixels.data() + j;
      blend_pixel(rgba_out + j, p[0], p[1], p[2], static_cast<float>(actor.opacity * p[3] / 255.0));
    }
  }
  return PVVEC_OK;
}

}  // namespace pvvec
