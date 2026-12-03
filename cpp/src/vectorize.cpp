// Raster-to-SVG vectorization for engineering, CAD, and simulation imagery.
//
// Two pipelines behind pvvec_vectorize_image():
//
//  * Colormap mode inverts the display-space shading model
//      c(x, y) ~= k_d(x, y) * m(s(x, y)) + k_s(x, y) * 1
//    by closed-form regularized 2x2 least squares against each colormap LUT
//    sample, recovering the scalar s, diffuse k_d, and specular k_s fields. The
//    fields are contoured through the regular pvvec_render() pipeline.
//  * CAD mode segments OKLab colour into regions merged on a region adjacency
//    graph whenever their union fits an affine colour ramp, traces each shared
//    crack-edge chain once (Taubin-faired, cubic Bezier fitted), and emits SVG
//    <linearGradient> fills.
//
// Every traversal runs in sorted order so the SVG bytes are identical across
// platforms and standard libraries.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <new>
#include <queue>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

#include "detail.h"
#include "vectorize_luts.h"

struct pvvec_vectorize_result {
  int32_t width = 0;
  int32_t height = 0;
  int32_t mode_used = PVVEC_VECTORIZE_CAD;
  int32_t cmap_used = -1;
  uint32_t n_regions = 0;
  double residual_rmse = -1.0;
  std::string svg;
};

struct pvvec_unmix_result {
  int32_t width = 0;
  int32_t height = 0;
  int32_t cmap_used = 0;
  double residual_rmse = 0.0;
  std::array<std::vector<float>, 4> fields;  // scalar, diffuse, specular, alpha
};

namespace pvvec {
namespace vec {
namespace {

using F3 = std::array<float, 3>;
using Mask = std::vector<uint8_t>;
using Seg = std::array<double, 8>;  // cubic Bezier P0 C1 C2 P3 as (x, y) pairs

constexpr int kLutSize = 256;
using Lut = std::vector<std::array<double, 3>>;

// ---------------------------------------------------------------------------
// Colour spaces
// ---------------------------------------------------------------------------

inline double srgb_to_linear(double x) {
  x = std::clamp(x, 0.0, 1.0);
  return (x <= 0.04045) ? x / 12.92 : std::pow((x + 0.055) / 1.055, 2.4);
}

inline double linear_to_srgb(double x) {
  x = std::clamp(x, 0.0, 1.0);
  return (x <= 0.0031308) ? 12.92 * x : 1.055 * std::pow(std::max(x, 1e-12), 1.0 / 2.4) - 0.055;
}

inline F3 srgb_to_oklab(const F3 &c) {
  const double r = srgb_to_linear(c[0]);
  const double g = srgb_to_linear(c[1]);
  const double b = srgb_to_linear(c[2]);
  const double l = std::cbrt(std::max(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b, 0.0));
  const double m = std::cbrt(std::max(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b, 0.0));
  const double s = std::cbrt(std::max(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b, 0.0));
  return {static_cast<float>(0.2104542553 * l + 0.7936177850 * m - 0.0040720468 * s),
          static_cast<float>(1.9779984951 * l - 2.4285922050 * m + 0.4505937099 * s),
          static_cast<float>(0.0259040371 * l + 0.7827717662 * m - 0.8086757660 * s)};
}

inline std::array<double, 3> oklab_to_srgb_d(double L, double a, double b) {
  const double l = L + 0.3963377774 * a + 0.2158037573 * b;
  const double m = L - 0.1055613458 * a - 0.0638541728 * b;
  const double s = L - 0.0894841775 * a - 1.2914855480 * b;
  const double l3 = l * l * l;
  const double m3 = m * m * m;
  const double s3 = s * s * s;
  return {linear_to_srgb(4.0767416621 * l3 - 3.3077115913 * m3 + 0.2309699292 * s3),
          linear_to_srgb(-1.2684380046 * l3 + 2.6097574011 * m3 - 0.3413193965 * s3),
          linear_to_srgb(-0.0041960863 * l3 - 0.7034186147 * m3 + 1.7076147010 * s3)};
}

inline F3 oklab_to_srgb(const F3 &c) {
  const auto d = oklab_to_srgb_d(c[0], c[1], c[2]);
  return {static_cast<float>(d[0]), static_cast<float>(d[1]), static_cast<float>(d[2])};
}

std::string hex_color(double r, double g, double b) {
  auto q = [](double v) {
    return static_cast<int>(std::nearbyint(std::clamp(v, 0.0, 1.0) * 255.0));
  };
  char buf[8];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", q(r), q(g), q(b));
  return buf;
}

std::string hex_u8(const std::array<uint8_t, 4> &c) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", c[0], c[1], c[2]);
  return buf;
}

// numpy-style linear-interpolated percentile (q in [0, 100]).
double percentile(std::vector<double> v, double q) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = q / 100.0 * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(v.size() - 1, lo + 1);
  const double frac = pos - static_cast<double>(lo);
  return v[lo] + (v[hi] - v[lo]) * frac;
}

// ---------------------------------------------------------------------------
// Morphology, filtering, connected components
// ---------------------------------------------------------------------------

std::vector<float> box_max(const std::vector<float> &f, int w, int h, int r) {
  std::vector<float> tmp(f.size());
  std::vector<float> out(f.size());
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float m = -std::numeric_limits<float>::infinity();
      for (int k = -r; k <= r; ++k) {
        const int yy = std::clamp(y + k, 0, h - 1);
        m = std::max(m, f[static_cast<size_t>(yy) * w + x]);
      }
      tmp[static_cast<size_t>(y) * w + x] = m;
    }
  }
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float m = -std::numeric_limits<float>::infinity();
      for (int k = -r; k <= r; ++k) {
        const int xx = std::clamp(x + k, 0, w - 1);
        m = std::max(m, tmp[static_cast<size_t>(y) * w + xx]);
      }
      out[static_cast<size_t>(y) * w + x] = m;
    }
  }
  return out;
}

std::vector<float> box_min(const std::vector<float> &f, int w, int h, int r) {
  std::vector<float> neg(f.size());
  for (size_t i = 0; i < f.size(); ++i) neg[i] = -f[i];
  auto m = box_max(neg, w, h, r);
  for (auto &v : m) v = -v;
  return m;
}

Mask dilate(const Mask &m, int w, int h, int r) {
  std::vector<float> f(m.size());
  for (size_t i = 0; i < m.size(); ++i) f[i] = m[i] ? 1.0f : 0.0f;
  const auto g = box_max(f, w, h, r);
  Mask out(m.size());
  for (size_t i = 0; i < m.size(); ++i) out[i] = g[i] > 0.5f ? 1 : 0;
  return out;
}

Mask erode(const Mask &m, int w, int h, int r) {
  std::vector<float> f(m.size());
  for (size_t i = 0; i < m.size(); ++i) f[i] = m[i] ? 1.0f : 0.0f;
  const auto g = box_min(f, w, h, r);
  Mask out(m.size());
  for (size_t i = 0; i < m.size(); ++i) out[i] = g[i] > 0.5f ? 1 : 0;
  return out;
}

bool any_of(const Mask &m) {
  return std::any_of(m.begin(), m.end(), [](uint8_t v) { return v != 0; });
}

size_t count_of(const Mask &m) {
  return static_cast<size_t>(std::count_if(m.begin(), m.end(), [](uint8_t v) { return v != 0; }));
}

// Edge-preserving bilateral filter confined to `mask`.
std::vector<F3> bilateral(const std::vector<F3> &in, const Mask &mask, int w, int h, int radius,
                          double sigma_s, double sigma_c, int passes) {
  std::vector<F3> cur = in;
  const double inv2ss = 0.5 / std::max(sigma_s * sigma_s, 1e-6);
  const double inv2sc = 0.5 / std::max(sigma_c * sigma_c, 1e-8);
  for (int p = 0; p < passes; ++p) {
    std::vector<F3> next = cur;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        if (!mask[i]) continue;
        double acc0 = 0.0;
        double acc1 = 0.0;
        double acc2 = 0.0;
        double wsum = 0.0;
        for (int dy = -radius; dy <= radius; ++dy) {
          const int yy = y + dy;
          if (yy < 0 || yy >= h) continue;
          for (int dx = -radius; dx <= radius; ++dx) {
            const int xx = x + dx;
            if (xx < 0 || xx >= w) continue;
            const size_t j = static_cast<size_t>(yy) * w + xx;
            if (!mask[j]) continue;
            const double d0 = cur[j][0] - cur[i][0];
            const double d1 = cur[j][1] - cur[i][1];
            const double d2 = cur[j][2] - cur[i][2];
            const double wt = std::exp(-(dx * dx + dy * dy) * inv2ss) *
                              std::exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv2sc);
            acc0 += wt * cur[j][0];
            acc1 += wt * cur[j][1];
            acc2 += wt * cur[j][2];
            wsum += wt;
          }
        }
        if (wsum > 1e-12) {
          next[i] = {static_cast<float>(acc0 / wsum), static_cast<float>(acc1 / wsum),
                     static_cast<float>(acc2 / wsum)};
        }
      }
    }
    cur.swap(next);
  }
  return cur;
}

// 4-connected components over equal values of `key`; pixels with skip(key) get -1.
template <typename T, typename Skip>
std::vector<int32_t> components4(const std::vector<T> &key, int w, int h, Skip skip,
                                 int32_t *n_out) {
  std::vector<int32_t> comp(key.size(), -1);
  int32_t n = 0;
  std::vector<int64_t> stack;
  for (size_t s = 0; s < key.size(); ++s) {
    if (comp[s] >= 0 || skip(key[s])) continue;
    comp[s] = n;
    stack.assign(1, static_cast<int64_t>(s));
    while (!stack.empty()) {
      const int64_t i = stack.back();
      stack.pop_back();
      const int x = static_cast<int>(i % w);
      const int y = static_cast<int>(i / w);
      const int64_t nb[4] = {x > 0 ? i - 1 : -1, x + 1 < w ? i + 1 : -1, y > 0 ? i - w : -1,
                             y + 1 < h ? i + w : -1};
      for (int64_t j : nb) {
        if (j < 0) continue;
        const size_t ju = static_cast<size_t>(j);
        if (comp[ju] < 0 && key[ju] == key[static_cast<size_t>(i)]) {
          comp[ju] = n;
          stack.push_back(j);
        }
      }
    }
    ++n;
  }
  *n_out = n;
  return comp;
}

// Fill unknown pixels with the mean of known 8- (or 4-) neighbours, `iters` rings outward.
template <typename V>
void propagate(std::vector<V> *vals, Mask *known, const Mask *limit, int w, int h, int iters,
               bool eight) {
  static const int d8[8][2] = {{-1, 0},  {1, 0},  {0, -1}, {0, 1},
                               {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
  const int nn = eight ? 8 : 4;
  for (int it = 0; it < iters; ++it) {
    std::vector<V> next = *vals;
    Mask next_k = *known;
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        const size_t i = static_cast<size_t>(y) * w + x;
        if ((*known)[i] || (limit != nullptr && !(*limit)[i])) continue;
        V acc{};
        int cnt = 0;
        for (int k = 0; k < nn; ++k) {
          const int yy = y + d8[k][0];
          const int xx = x + d8[k][1];
          if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
          const size_t j = static_cast<size_t>(yy) * w + xx;
          if (!(*known)[j]) continue;
          if constexpr (std::is_same_v<V, F3>) {
            for (int c = 0; c < 3; ++c) acc[c] += (*vals)[j][c];
          } else {
            acc += (*vals)[j];
          }
          ++cnt;
        }
        if (cnt > 0) {
          if constexpr (std::is_same_v<V, F3>) {
            for (int c = 0; c < 3; ++c) acc[c] /= static_cast<float>(cnt);
          } else {
            acc /= static_cast<V>(cnt);
          }
          next[i] = acc;
          next_k[i] = 1;
        }
      }
    }
    vals->swap(next);
    known->swap(next_k);
  }
}

bool solve3(std::array<std::array<double, 3>, 3> a, std::array<std::array<double, 3>, 3> b,
            std::array<std::array<double, 3>, 3> *x) {
  // Gaussian elimination with partial pivoting; b holds three right-hand-side columns.
  for (int c = 0; c < 3; ++c) {
    int piv = c;
    for (int r = c + 1; r < 3; ++r) {
      if (std::abs(a[r][c]) > std::abs(a[piv][c])) piv = r;
    }
    if (std::abs(a[piv][c]) < 1e-300) return false;
    std::swap(a[c], a[piv]);
    std::swap(b[c], b[piv]);
    for (int r = c + 1; r < 3; ++r) {
      const double f = a[r][c] / a[c][c];
      for (int k = c; k < 3; ++k) a[r][k] -= f * a[c][k];
      for (int k = 0; k < 3; ++k) b[r][k] -= f * b[c][k];
    }
  }
  for (int r = 2; r >= 0; --r) {
    for (int k = 0; k < 3; ++k) {
      double s = b[r][k];
      for (int j = r + 1; j < 3; ++j) s -= a[r][j] * (*x)[j][k];
      (*x)[r][k] = s / a[r][r];
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// Stage 0: background model, silhouette alpha unmixing, crease separation
// ---------------------------------------------------------------------------

struct Scene {
  int w = 0;
  int h = 0;
  std::vector<F3> fg_srgb;
  std::vector<float> alpha;
  Mask fg_mask;
  Mask crease_mask;
  bool has_bg = false;
  std::string bg_hex = "#ffffff";
};

Scene unmix_background(const std::vector<F3> &rgb, const std::vector<float> &src_alpha, int w,
                       int h, bool detect_background, bool extract_creases) {
  Scene sc;
  sc.w = w;
  sc.h = h;
  const size_t n = static_cast<size_t>(w) * h;
  sc.fg_srgb = rgb;
  sc.crease_mask.assign(n, 0);
  std::vector<F3> srgb = rgb;
  std::vector<F3> lab(n);
  for (size_t i = 0; i < n; ++i) lab[i] = srgb_to_oklab(srgb[i]);

  const bool explicit_alpha =
      std::any_of(src_alpha.begin(), src_alpha.end(), [](float a) { return a < 0.98f; });
  auto all_fg = [&]() {
    sc.alpha.assign(n, 1.0f);
    sc.fg_mask.assign(n, 1);
  };

  if (explicit_alpha) {
    sc.alpha = src_alpha;
    sc.fg_mask.resize(n);
    for (size_t i = 0; i < n; ++i) sc.fg_mask[i] = sc.alpha[i] >= 0.5f ? 1 : 0;
  } else if (!detect_background) {
    all_fg();
  } else {
    const double xs = 1.0 / std::max(w - 1, 1);
    const double ys = 1.0 / std::max(h - 1, 1);
    Mask border(n, 0);
    for (int y = 0; y < h; ++y) {
      for (int x = 0; x < w; ++x) {
        if (y < 2 || y >= h - 2 || x < 2 || x >= w - 2) border[static_cast<size_t>(y) * w + x] = 1;
      }
    }
    // Robust affine OKLab plane fitted to the 2-px border (flat or gradient backdrops).
    auto fit = [&](const Mask &use) {
      std::array<std::array<double, 3>, 3> g{};
      std::array<std::array<double, 3>, 3> rhs{};
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          const size_t i = static_cast<size_t>(y) * w + x;
          if (!use[i]) continue;
          const double a[3] = {1.0, x * xs, y * ys};
          for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) g[r][c] += a[r] * a[c];
            for (int c = 0; c < 3; ++c) rhs[r][c] += a[r] * lab[i][c];
          }
        }
      }
      for (int r = 0; r < 3; ++r) g[r][r] += 1e-9;
      std::array<std::array<double, 3>, 3> coef{};
      if (!solve3(g, rhs, &coef)) coef = {};
      return coef;
    };
    auto coef = fit(border);
    auto bg_at = [&](size_t i, const std::array<std::array<double, 3>, 3> &cf) {
      const double xn = static_cast<double>(i % w) * xs;
      const double yn = static_cast<double>(i / w) * ys;
      return std::array<double, 3>{cf[0][0] + xn * cf[1][0] + yn * cf[2][0],
                                   cf[0][1] + xn * cf[1][1] + yn * cf[2][1],
                                   cf[0][2] + xn * cf[1][2] + yn * cf[2][2]};
    };
    {
      std::vector<double> res;
      std::vector<size_t> idx;
      for (size_t i = 0; i < n; ++i) {
        if (!border[i]) continue;
        const auto p = bg_at(i, coef);
        const double d0 = lab[i][0] - p[0];
        const double d1 = lab[i][1] - p[1];
        const double d2 = lab[i][2] - p[2];
        res.push_back(std::sqrt(d0 * d0 + d1 * d1 + d2 * d2));
        idx.push_back(i);
      }
      const double thr = std::max(percentile(res, 75.0) * 1.6, 0.025);
      Mask inl(n, 0);
      size_t n_in = 0;
      for (size_t k = 0; k < res.size(); ++k) {
        if (res[k] <= thr) {
          inl[idx[k]] = 1;
          ++n_in;
        }
      }
      if (n_in >=
          std::max<size_t>(16, static_cast<size_t>(0.35 * static_cast<double>(res.size())))) {
        coef = fit(inl);
      }
    }

    std::vector<uint8_t> cand(n);
    std::vector<F3> bg_lab(n);
    for (size_t i = 0; i < n; ++i) {
      const auto p = bg_at(i, coef);
      bg_lab[i] = {static_cast<float>(p[0]), static_cast<float>(p[1]), static_cast<float>(p[2])};
      const double d0 = lab[i][0] - p[0];
      const double d1 = lab[i][1] - p[1];
      const double d2 = lab[i][2] - p[2];
      cand[i] = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2) <= 0.042 ? 1 : 0;
    }
    int32_t n_comp = 0;
    const auto comp = components4(cand, w, h, [](uint8_t v) { return v == 0; }, &n_comp);
    std::vector<uint8_t> border_comp(static_cast<size_t>(n_comp) + 1, 0);
    for (size_t i = 0; i < n; ++i) {
      if (border[i] && comp[i] >= 0) border_comp[static_cast<size_t>(comp[i])] = 1;
    }
    Mask is_bg(n, 0);
    size_t n_bg = 0;
    for (size_t i = 0; i < n; ++i) {
      if (comp[i] >= 0 && border_comp[static_cast<size_t>(comp[i])]) {
        is_bg[i] = 1;
        ++n_bg;
      }
    }
    const double bg_frac = static_cast<double>(n_bg) / static_cast<double>(n);
    if (bg_frac < 0.03 || bg_frac > 0.995) {
      all_fg();
    } else {
      std::vector<F3> bg_srgb(n);
      for (size_t i = 0; i < n; ++i) bg_srgb[i] = oklab_to_srgb(bg_lab[i]);
      std::array<double, 3> med{};
      for (int c = 0; c < 3; ++c) {
        std::vector<double> v;
        v.reserve(n_bg);
        for (size_t i = 0; i < n; ++i) {
          if (is_bg[i]) v.push_back(srgb[i][c]);
        }
        med[c] = percentile(v, 50.0);
      }
      sc.bg_hex = hex_color(med[0], med[1], med[2]);
      sc.has_bg = true;

      Mask raw_fg(n);
      for (size_t i = 0; i < n; ++i) raw_fg[i] = is_bg[i] ? 0 : 1;
      Mask core = erode(raw_fg, w, h, 2);
      if (!any_of(core)) core = raw_fg;

      // Push pure interior colours outward across the anti-aliased halo ring.
      std::vector<F3> in_srgb = srgb;
      Mask known = core;
      propagate(&in_srgb, &known, nullptr, w, h, 5, true);

      // Linear alpha unmixing on the silhouette transition band.
      const Mask dil = dilate(raw_fg, w, h, 1);
      sc.alpha.assign(n, 0.0f);
      sc.fg_mask.assign(n, 0);
      for (size_t i = 0; i < n; ++i) {
        const bool fringe = dil[i] && !core[i];
        double a = raw_fg[i] ? 1.0 : 0.0;
        if (fringe) {
          double den = 0.0;
          double num = 0.0;
          for (int c = 0; c < 3; ++c) {
            const double d = in_srgb[i][c] - bg_srgb[i][c];
            den += d * d;
            num += (srgb[i][c] - bg_srgb[i][c]) * d;
          }
          if (den > 2.5e-3) a = std::clamp(num / std::max(den, 1e-4), 0.0, 1.0);
        }
        sc.alpha[i] = static_cast<float>(a);
        sc.fg_mask[i] = a >= 0.45 ? 1 : 0;
        if (fringe && a > 0.15) {
          const double da = std::max(a, 0.30);
          for (int c = 0; c < 3; ++c) {
            srgb[i][c] = static_cast<float>(
                std::clamp((srgb[i][c] - (1.0 - a) * bg_srgb[i][c]) / da, 0.0, 1.0));
          }
        }
        if (!sc.fg_mask[i]) srgb[i] = in_srgb[i];
      }
    }
  }

  // Narrow dark feature creases: sharp luminance valleys, moderate chroma.
  if (extract_creases && count_of(sc.fg_mask) > 64) {
    const Mask interior = erode(sc.fg_mask, w, h, 3);
    std::vector<float> lum(n);
    std::vector<float> chroma(n);
    for (size_t i = 0; i < n; ++i) {
      const F3 o = srgb_to_oklab(srgb[i]);
      lum[i] = o[0];
      chroma[i] = static_cast<float>(std::hypot(o[1], o[2]));
    }
    const auto closed = box_min(box_max(lum, w, h, 2), w, h, 2);
    bool any_crease = false;
    for (size_t i = 0; i < n; ++i) {
      const bool c =
          interior[i] && (closed[i] - lum[i]) >= 0.075f && lum[i] < 0.46f && chroma[i] < 0.105f;
      sc.crease_mask[i] = c ? 1 : 0;
      any_crease = any_crease || c;
    }
    if (any_crease) {
      const Mask dc = dilate(sc.crease_mask, w, h, 1);
      Mask known(n);
      for (size_t i = 0; i < n; ++i) known[i] = (sc.fg_mask[i] && !dc[i]) ? 1 : 0;
      std::vector<F3> inp = srgb;
      propagate(&inp, &known, &sc.fg_mask, w, h, 4, true);
      for (size_t i = 0; i < n; ++i) {
        if (dc[i] && sc.fg_mask[i]) srgb[i] = inp[i];
      }
    }
  }
  sc.fg_srgb = std::move(srgb);
  return sc;
}

// ---------------------------------------------------------------------------
// Curve geometry: Taubin fairing and least-squares cubic Beziers
// ---------------------------------------------------------------------------

using Pts = std::vector<std::array<double, 2>>;

Pts taubin(const Pts &p, bool closed, int iters, double lam = 0.50, double mu = -0.53) {
  const size_t n = p.size();
  if (n < (closed ? 4u : 3u)) return p;
  Pts cur = p;
  Pts nxt = p;
  for (int it = 0; it < iters; ++it) {
    for (double step : {lam, mu}) {
      for (size_t i = 0; i < n; ++i) {
        if (!closed && (i == 0 || i + 1 == n)) {
          nxt[i] = cur[i];
          continue;
        }
        const auto &a = cur[(i + n - 1) % n];
        const auto &b = cur[(i + 1) % n];
        for (int c = 0; c < 2; ++c)
          nxt[i][c] = cur[i][c] + step * (0.5 * (a[c] + b[c]) - cur[i][c]);
      }
      cur.swap(nxt);
    }
  }
  return cur;
}

std::array<double, 2> unit(double x, double y) {
  const double nrm = std::hypot(x, y);
  if (nrm > 1e-12) return {x / nrm, y / nrm};
  return {1.0, 0.0};
}

// One cubic along unit end tangents; returns (segment, max squared error, split index).
std::tuple<Seg, double, size_t> fit_single(const Pts &pts, size_t i0, size_t i1,
                                           std::array<double, 2> t1, std::array<double, 2> t2) {
  const size_t n = i1 - i0 + 1;
  const auto p0 = pts[i0];
  const auto p3 = pts[i1];
  const double chord = std::hypot(p3[0] - p0[0], p3[1] - p0[1]);
  if (n == 2) {
    return {{p0[0], p0[1], p0[0] + chord / 3.0 * t1[0], p0[1] + chord / 3.0 * t1[1],
             p3[0] + chord / 3.0 * t2[0], p3[1] + chord / 3.0 * t2[1], p3[0], p3[1]},
            0.0,
            0};
  }
  std::vector<double> u(n, 0.0);
  for (size_t k = 1; k < n; ++k) {
    u[k] = u[k - 1] +
           std::hypot(pts[i0 + k][0] - pts[i0 + k - 1][0], pts[i0 + k][1] - pts[i0 + k - 1][1]);
  }
  const double total = u[n - 1];
  if (total < 1e-12) return {{p0[0], p0[1], p0[0], p0[1], p3[0], p3[1], p3[0], p3[1]}, 0.0, n / 2};
  double c11 = 0.0;
  double c12 = 0.0;
  double c22 = 0.0;
  double x1 = 0.0;
  double x2 = 0.0;
  for (size_t k = 0; k < n; ++k) {
    const double t = u[k] / total;
    const double om = 1.0 - t;
    const double b0 = om * om * om;
    const double b1 = 3.0 * t * om * om;
    const double b2 = 3.0 * t * t * om;
    const double b3 = t * t * t;
    const double a1[2] = {b1 * t1[0], b1 * t1[1]};
    const double a2[2] = {b2 * t2[0], b2 * t2[1]};
    const double r[2] = {pts[i0 + k][0] - ((b0 + b1) * p0[0] + (b2 + b3) * p3[0]),
                         pts[i0 + k][1] - ((b0 + b1) * p0[1] + (b2 + b3) * p3[1])};
    c11 += a1[0] * a1[0] + a1[1] * a1[1];
    c12 += a1[0] * a2[0] + a1[1] * a2[1];
    c22 += a2[0] * a2[0] + a2[1] * a2[1];
    x1 += r[0] * a1[0] + r[1] * a1[1];
    x2 += r[0] * a2[0] + r[1] * a2[1];
  }
  const double det = c11 * c22 - c12 * c12;
  const double fallback = (chord > 1e-6) ? std::min(chord / 3.0, 0.35 * total) : 0.25 * total;
  const double min_a = 1e-3 * total;
  const double max_a = std::min(0.75 * std::max(chord, 0.25 * total), 0.50 * total);
  double al = fallback;
  double ar = fallback;
  if (std::abs(det) > 1e-10) {
    al = (c22 * x1 - c12 * x2) / det;
    ar = (c11 * x2 - c12 * x1) / det;
  }
  // Clamp handles: near-parallel end tangents otherwise produce off-canvas spikes.
  if (!std::isfinite(al) || al < min_a || al > max_a) al = fallback;
  if (!std::isfinite(ar) || ar < min_a || ar > max_a) ar = fallback;
  const Seg seg = {
      p0[0], p0[1], p0[0] + al * t1[0], p0[1] + al * t1[1], p3[0] + ar * t2[0], p3[1] + ar * t2[1],
      p3[0], p3[1]};
  double worst = -1.0;
  size_t split = 0;
  for (size_t k = 0; k < n; ++k) {
    const double t = u[k] / total;
    const double om = 1.0 - t;
    const double b0 = om * om * om;
    const double b1 = 3.0 * t * om * om;
    const double b2 = 3.0 * t * t * om;
    const double b3 = t * t * t;
    const double ex = b0 * seg[0] + b1 * seg[2] + b2 * seg[4] + b3 * seg[6] - pts[i0 + k][0];
    const double ey = b0 * seg[1] + b1 * seg[3] + b2 * seg[5] + b3 * seg[7] - pts[i0 + k][1];
    const double e2 = ex * ex + ey * ey;
    if (e2 > worst) {
      worst = e2;
      split = k;
    }
  }
  return {seg, worst, split};
}

void fit_rec(const Pts &pts, size_t i0, size_t i1, std::array<double, 2> t1,
             std::array<double, 2> t2, int depth, double max_err2, std::vector<Seg> *out) {
  auto [seg, err2, split] = fit_single(pts, i0, i1, t1, t2);
  const size_t n = i1 - i0 + 1;
  if (err2 <= max_err2 || n <= 4 || depth >= 8) {
    out->push_back(seg);
    return;
  }
  const size_t mid = std::max<size_t>(1, std::min(n - 2, split));
  const auto &a = pts[i0 + std::min(n - 1, mid + 1)];
  const auto &b = pts[i0 + mid - 1];
  const auto tc = unit(a[0] - b[0], a[1] - b[1]);
  fit_rec(pts, i0, i0 + mid, t1, {-tc[0], -tc[1]}, depth + 1, max_err2, out);
  fit_rec(pts, i0 + mid, i1, tc, t2, depth + 1, max_err2, out);
}

// Fit cubic segments to a polyline. Reversing a segment list as [P3 C2 C1 P0]
// traces the identical curve backwards, keeping shared region borders watertight.
std::vector<Seg> fit_chain(const Pts &pts, double tol_px, double corner_deg = 58.0) {
  std::vector<Seg> segs;
  const size_t n = pts.size();
  if (n < 2) return segs;
  if (n == 2) {
    const auto &a = pts[0];
    const auto &b = pts[1];
    segs.push_back({a[0], a[1], a[0] + (b[0] - a[0]) / 3.0, a[1] + (b[1] - a[1]) / 3.0,
                    a[0] + 2.0 * (b[0] - a[0]) / 3.0, a[1] + 2.0 * (b[1] - a[1]) / 3.0, b[0],
                    b[1]});
    return segs;
  }
  const double cos_thr = std::cos(corner_deg * 3.14159265358979323846 / 180.0);
  std::vector<size_t> corners = {0};
  for (size_t i = 1; i + 1 < n; ++i) {
    const auto &pm = pts[i >= 2 ? i - 2 : 0];
    const auto &pp = pts[std::min(n - 1, i + 2)];
    const auto vi = unit(pts[i][0] - pm[0], pts[i][1] - pm[1]);
    const auto vo = unit(pp[0] - pts[i][0], pp[1] - pts[i][1]);
    if (vi[0] * vo[0] + vi[1] * vo[1] < cos_thr) corners.push_back(i);
  }
  if (corners.size() == 1 && n >= 6 &&
      std::hypot(pts[n - 1][0] - pts[0][0], pts[n - 1][1] - pts[0][1]) < 1e-3) {
    corners.push_back((n - 1) / 2);
  }
  corners.push_back(n - 1);
  const double max_err2 = tol_px * tol_px;
  for (size_t c = 0; c + 1 < corners.size(); ++c) {
    const size_t i0 = corners[c];
    const size_t i1 = corners[c + 1];
    if (i1 <= i0) continue;
    const size_t k = std::min<size_t>(3, i1 - i0);
    const auto tl = unit(pts[i0 + k][0] - pts[i0][0], pts[i0 + k][1] - pts[i0][1]);
    const auto tr = unit(pts[i1 - k][0] - pts[i1][0], pts[i1 - k][1] - pts[i1][1]);
    fit_rec(pts, i0, i1, tl, tr, 0, max_err2, &segs);
  }
  return segs;
}

void fmt1(std::string *s, double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%.1f", v);
  *s += buf;
}

void append_segments(std::string *d, const std::vector<Seg> &segs, bool close) {
  if (segs.empty()) return;
  *d += 'M';
  fmt1(d, segs[0][0]);
  *d += ' ';
  fmt1(d, segs[0][1]);
  for (const auto &s : segs) {
    *d += 'C';
    for (int k = 2; k < 8; ++k) {
      if (k > 2) *d += ' ';
      fmt1(d, s[static_cast<size_t>(k)]);
    }
  }
  if (close) *d += 'Z';
}

// ---------------------------------------------------------------------------
// Feature creases: Zhang-Suen thinning + stroke tracing
// ---------------------------------------------------------------------------

Mask zhang_suen(const Mask &m, int w, int h, int max_iters = 12) {
  Mask img = m;
  auto at = [&](int x, int y) -> int {
    if (x < 0 || y < 0 || x >= w || y >= h) return 0;
    return img[static_cast<size_t>(y) * w + x] ? 1 : 0;
  };
  std::vector<size_t> rem;
  for (int it = 0; it < max_iters; ++it) {
    bool changed = false;
    for (int step = 0; step < 2; ++step) {
      rem.clear();
      for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
          if (!at(x, y)) continue;
          const int p2 = at(x, y - 1), p3 = at(x + 1, y - 1), p4 = at(x + 1, y);
          const int p5 = at(x + 1, y + 1), p6 = at(x, y + 1), p7 = at(x - 1, y + 1);
          const int p8 = at(x - 1, y), p9 = at(x - 1, y - 1);
          const int b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
          const int a = (!p2 && p3) + (!p3 && p4) + (!p4 && p5) + (!p5 && p6) + (!p6 && p7) +
                        (!p7 && p8) + (!p8 && p9) + (!p9 && p2);
          const int m1 = step == 0 ? p2 * p4 * p6 : p2 * p4 * p8;
          const int m2 = step == 0 ? p4 * p6 * p8 : p2 * p6 * p8;
          if (a == 1 && b >= 2 && b <= 6 && m1 == 0 && m2 == 0) {
            rem.push_back(static_cast<size_t>(y) * w + x);
          }
        }
      }
      for (size_t i : rem) img[i] = 0;
      changed = changed || !rem.empty();
    }
    if (!changed) break;
  }
  return img;
}

std::vector<std::vector<Seg>> crease_strokes(const Mask &crease, int w, int h) {
  std::vector<std::vector<Seg>> strokes;
  if (!any_of(crease)) return strokes;
  Mask bridged = erode(dilate(crease, w, h, 1), w, h, 1);
  for (size_t i = 0; i < bridged.size(); ++i) bridged[i] = (bridged[i] || crease[i]) ? 1 : 0;
  const Mask skel = zhang_suen(bridged, w, h);
  static const int nb[8][2] = {{-1, 0},  {1, 0},  {0, -1}, {0, 1},
                               {-1, -1}, {-1, 1}, {1, -1}, {1, 1}};
  auto on = [&](int y, int x) {
    return y >= 0 && y < h && x >= 0 && x < w && skel[static_cast<size_t>(y) * w + x];
  };
  std::vector<std::array<int, 3>> seeds;  // (deg != 1, y, x)
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      if (!on(y, x)) continue;
      int deg = 0;
      for (const auto &d : nb) deg += on(y + d[0], x + d[1]) ? 1 : 0;
      seeds.push_back({deg != 1 ? 1 : 0, y, x});
    }
  }
  std::sort(seeds.begin(), seeds.end());
  Mask visited(skel.size(), 0);
  for (const auto &sd : seeds) {
    int cy = sd[1];
    int cx = sd[2];
    if (visited[static_cast<size_t>(cy) * w + cx]) continue;
    Pts chain = {{cx + 0.5, cy + 0.5}};
    visited[static_cast<size_t>(cy) * w + cx] = 1;
    for (;;) {
      bool moved = false;
      for (const auto &d : nb) {
        const int ny = cy + d[0];
        const int nx = cx + d[1];
        if (on(ny, nx) && !visited[static_cast<size_t>(ny) * w + nx]) {
          cy = ny;
          cx = nx;
          visited[static_cast<size_t>(cy) * w + cx] = 1;
          chain.push_back({cx + 0.5, cy + 0.5});
          moved = true;
          break;
        }
      }
      if (!moved) break;
    }
    if (chain.size() >= 6) {
      const bool closed = chain.size() >= 12 && std::hypot(chain.back()[0] - chain[0][0],
                                                           chain.back()[1] - chain[0][1]) <= 2.5;
      Pts sm = taubin(chain, closed, 8);
      if (closed) sm.push_back(sm[0]);
      strokes.push_back(fit_chain(sm, 0.55));
    }
  }
  return strokes;
}

// ---------------------------------------------------------------------------
// Shared crack-edge region boundaries with watertight cubic Beziers
// ---------------------------------------------------------------------------

std::map<int32_t, std::string> region_paths(const std::vector<int32_t> &labels, int w, int h,
                                            double tol_px) {
  const int64_t stride = static_cast<int64_t>(w) + 1;
  auto lbl = [&](int x, int y) -> int32_t {  // padded lookup, 0 outside
    if (x < 0 || y < 0 || x >= w || y >= h) return 0;
    return labels[static_cast<size_t>(y) * w + x];
  };
  auto vid = [&](int x, int y) { return static_cast<int64_t>(y) * stride + x; };
  auto key2 = [&](int64_t a, int64_t b) {
    return static_cast<uint64_t>(a) *
               static_cast<uint64_t>(stride * (static_cast<int64_t>(h) + 1)) +
           static_cast<uint64_t>(b);
  };

  std::unordered_map<int64_t, std::vector<int64_t>> adj;
  // region -> (vertex -> outgoing vertices) with the region on the right of each half-edge
  std::map<int32_t, std::unordered_map<int64_t, std::vector<int64_t>>> reg_next;
  auto add_crack = [&](int64_t u, int64_t v, int32_t r_right, int32_t r_left) {
    adj[u].push_back(v);
    adj[v].push_back(u);
    if (r_right > 0) reg_next[r_right][u].push_back(v);
    if (r_left > 0) reg_next[r_left][v].push_back(u);
  };
  for (int y = 0; y <= h; ++y) {  // horizontal cracks
    for (int x = 0; x < w; ++x) {
      const int32_t above = lbl(x, y - 1);
      const int32_t below = lbl(x, y);
      if (above != below) add_crack(vid(x, y), vid(x + 1, y), below, above);
    }
  }
  for (int y = 0; y < h; ++y) {  // vertical cracks
    for (int x = 0; x <= w; ++x) {
      const int32_t left = lbl(x - 1, y);
      const int32_t right = lbl(x, y);
      if (left != right) add_crack(vid(x, y), vid(x, y + 1), left, right);
    }
  }

  std::vector<int64_t> verts_sorted;
  verts_sorted.reserve(adj.size());
  for (const auto &kv : adj) verts_sorted.push_back(kv.first);
  std::sort(verts_sorted.begin(), verts_sorted.end());
  std::unordered_map<int64_t, uint8_t> junction;
  for (int64_t v : verts_sorted) junction[v] = adj[v].size() != 2 ? 1 : 0;
  auto is_j = [&](int64_t v) {
    auto it = junction.find(v);
    return it != junction.end() && it->second != 0;
  };

  std::unordered_map<uint64_t, uint8_t> visited;
  auto ekey = [&](int64_t a, int64_t b) { return key2(std::min(a, b), std::max(a, b)); };
  std::unordered_map<uint64_t, std::pair<int64_t, std::vector<Seg>>> chains;
  auto vxy = [&](int64_t v) {
    return std::array<double, 2>{static_cast<double>(v % stride), static_cast<double>(v / stride)};
  };
  auto reversed = [](const std::vector<Seg> &f) {
    std::vector<Seg> r;
    r.reserve(f.size());
    for (auto it = f.rbegin(); it != f.rend(); ++it) {
      const Seg &s = *it;
      r.push_back({s[6], s[7], s[4], s[5], s[2], s[3], s[0], s[1]});
    }
    return r;
  };

  // 1. Open chains between junctions.
  for (int64_t j0 : verts_sorted) {
    if (!is_j(j0)) continue;
    for (int64_t nbv : adj[j0]) {
      if (visited[ekey(j0, nbv)]) continue;
      visited[ekey(j0, nbv)] = 1;
      std::vector<int64_t> vs = {j0, nbv};
      int64_t prev = j0;
      int64_t cur = nbv;
      while (!is_j(cur)) {
        const auto &nbs = adj[cur];
        const int64_t nxt = nbs[0] != prev ? nbs[0] : nbs[1];
        if (visited[ekey(cur, nxt)]) break;
        visited[ekey(cur, nxt)] = 1;
        vs.push_back(nxt);
        prev = cur;
        cur = nxt;
      }
      Pts p;
      p.reserve(vs.size());
      for (int64_t v : vs) p.push_back(vxy(v));
      auto fwd = fit_chain(taubin(p, false, 14), tol_px);
      auto rev = reversed(fwd);
      chains[key2(vs[0], vs[1])] = {vs.back(), std::move(fwd)};
      chains[key2(vs.back(), vs[vs.size() - 2])] = {vs[0], std::move(rev)};
    }
  }
  // 2. Closed loops with no junction (islands and holes).
  for (int64_t v0 : verts_sorted) {
    const auto nbs0 = adj[v0];
    for (int64_t nbv : nbs0) {
      if (visited[ekey(v0, nbv)]) continue;
      visited[ekey(v0, nbv)] = 1;
      std::vector<int64_t> lv = {v0, nbv};
      int64_t prev = v0;
      int64_t cur = nbv;
      for (;;) {
        const auto &nbs = adj[cur];
        const int64_t nxt = nbs[0] != prev ? nbs[0] : nbs[1];
        if (nxt == v0) {
          visited[ekey(cur, nxt)] = 1;
          break;
        }
        if (visited[ekey(cur, nxt)]) break;
        visited[ekey(cur, nxt)] = 1;
        lv.push_back(nxt);
        prev = cur;
        cur = nxt;
      }
      Pts p;
      p.reserve(lv.size() + 1);
      for (int64_t v : lv) p.push_back(vxy(v));
      Pts sm = taubin(p, true, 16);
      sm.push_back(sm[0]);
      auto fwd = fit_chain(sm, tol_px);
      auto rev = reversed(fwd);
      chains[key2(lv[0], lv[1])] = {lv[0], std::move(fwd)};
      chains[key2(lv[0], lv.back())] = {lv[0], std::move(rev)};
      junction[lv[0]] = 1;  // pseudo-junction anchors cycle assembly
    }
  }

  // Assemble each region's closed path from its directed half-edges.
  std::map<int32_t, std::string> out;
  for (auto &rk : reg_next) {
    auto &avail = rk.second;
    std::vector<int64_t> keys;
    keys.reserve(avail.size());
    for (const auto &kv : avail) keys.push_back(kv.first);
    std::sort(keys.begin(), keys.end());
    std::vector<int64_t> starts;
    for (int64_t u : keys) {
      if (is_j(u)) starts.push_back(u);
    }
    starts.insert(starts.end(), keys.begin(), keys.end());
    std::string d;
    for (int64_t u0 : starts) {
      for (;;) {
        auto it0 = avail.find(u0);
        if (it0 == avail.end() || it0->second.empty() || !is_j(u0)) break;
        const int64_t v1 = it0->second.back();
        it0->second.pop_back();
        auto ci = chains.find(key2(u0, v1));
        if (ci == chains.end()) continue;
        auto consume = [&](int64_t start, int64_t first) {
          int64_t c = first;
          while (c != start && !is_j(c)) {
            auto it = avail.find(c);
            if (it == avail.end() || it->second.empty()) break;
            const int64_t nx = it->second.front();
            it->second.erase(it->second.begin());
            c = nx;
          }
        };
        consume(u0, v1);
        std::vector<Seg> ring = ci->second.second;
        int64_t cur_j = ci->second.first;
        int guard = 0;
        while (cur_j != u0 && guard < 4096) {
          ++guard;
          auto itj = avail.find(cur_j);
          if (itj == avail.end() || itj->second.empty()) break;
          const int64_t vn = itj->second.back();
          itj->second.pop_back();
          auto c2 = chains.find(key2(cur_j, vn));
          if (c2 == chains.end()) break;
          consume(cur_j, vn);
          cur_j = c2->second.first;
          ring.insert(ring.end(), c2->second.second.begin(), c2->second.second.end());
        }
        append_segments(&d, ring, true);
      }
    }
    if (!d.empty()) out[rk.first] = std::move(d);
  }
  return out;
}

// ---------------------------------------------------------------------------
// Direction A: colormap + diffuse/specular unmixing
// ---------------------------------------------------------------------------

Lut builtin_lut(int32_t id) {
  const int idx = std::clamp(id, 0, kVecLutCount - 1);
  Lut lut(kLutSize);
  for (int j = 0; j < kLutSize; ++j) {
    const double pos = static_cast<double>(j) / (kLutSize - 1) * (kVecLutStops - 1);
    const int i0 = std::min(kVecLutStops - 2, static_cast<int>(std::floor(pos)));
    const double f = pos - i0;
    for (int c = 0; c < 3; ++c) {
      lut[static_cast<size_t>(j)][static_cast<size_t>(c)] =
          ((1.0 - f) * kVecLuts[idx][i0][c] + f * kVecLuts[idx][i0 + 1][c]) / 255.0;
    }
  }
  return lut;
}

Lut custom_lut(const uint8_t *rgba, int32_t size) {
  Lut lut(kLutSize);
  for (int j = 0; j < kLutSize; ++j) {
    const double pos = static_cast<double>(j) / (kLutSize - 1) * (size - 1);
    const int i0 = std::min(size - 2, static_cast<int>(std::floor(pos)));
    const double f = pos - i0;
    for (int c = 0; c < 3; ++c) {
      lut[static_cast<size_t>(j)][static_cast<size_t>(c)] =
          ((1.0 - f) * rgba[4 * i0 + c] + f * rgba[4 * (i0 + 1) + c]) / 255.0;
    }
  }
  return lut;
}

std::array<uint8_t, 4> lut_rgba(const Lut &lut, double t) {
  const double pos = std::clamp(t, 0.0, 1.0) * (kLutSize - 1);
  const int i0 = std::min(kLutSize - 2, static_cast<int>(std::floor(pos)));
  const double f = pos - i0;
  std::array<uint8_t, 4> c{0, 0, 0, 255};
  for (int k = 0; k < 3; ++k) {
    const double v = (1.0 - f) * lut[static_cast<size_t>(i0)][static_cast<size_t>(k)] +
                     f * lut[static_cast<size_t>(i0 + 1)][static_cast<size_t>(k)];
    c[static_cast<size_t>(k)] =
        static_cast<uint8_t>(std::nearbyint(std::clamp(v, 0.0, 1.0) * 255.0));
  }
  return c;
}

struct Projection {
  std::vector<double> s, kd, ks, err2;
};

// Closed-form regularized 2x2 projection c ~= k_d * m_j + k_s * 1 for every LUT sample j.
Projection project(const std::vector<F3> &px, const Lut &lut) {
  const double lam_d = 0.0015;
  const double lam_s = 0.015;
  const size_t k_len = lut.size();
  std::vector<double> a11(k_len), a12(k_len), det(k_len), mn2(k_len);
  for (size_t j = 0; j < k_len; ++j) {
    const auto &m = lut[j];
    mn2[j] = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
    a11[j] = mn2[j] + lam_d;
    a12[j] = m[0] + m[1] + m[2];
    det[j] = std::max(a11[j] * (3.0 + lam_s) - a12[j] * a12[j], 1e-9);
  }
  const double a22 = 3.0 + lam_s;
  Projection pr;
  pr.s.resize(px.size());
  pr.kd.resize(px.size());
  pr.ks.resize(px.size());
  pr.err2.resize(px.size());
  for (size_t i = 0; i < px.size(); ++i) {
    const double c0 = std::clamp(static_cast<double>(px[i][0]), 0.0, 1.0);
    const double c1 = std::clamp(static_cast<double>(px[i][1]), 0.0, 1.0);
    const double c2 = std::clamp(static_cast<double>(px[i][2]), 0.0, 1.0);
    const double cn2 = c0 * c0 + c1 * c1 + c2 * c2;
    const double dc1 = c0 + c1 + c2;
    double best = std::numeric_limits<double>::infinity();
    size_t bj = 0;
    double bkd = 1.0;
    double bks = 0.0;
    double berr = 0.0;
    for (size_t j = 0; j < k_len; ++j) {
      const auto &m = lut[j];
      const double cm = c0 * m[0] + c1 * m[1] + c2 * m[2];
      const double dcm = cm + lam_d;
      const double kd = std::clamp((a22 * dcm - a12[j] * dc1) / det[j], 0.14, 1.22);
      const double ks = std::clamp((a11[j] * dc1 - a12[j] * dcm) / det[j], 0.0, 0.72);
      const double rss = std::max(cn2 + kd * kd * mn2[j] + 3.0 * ks * ks + 2.0 * kd * ks * a12[j] -
                                      2.0 * kd * cm - 2.0 * ks * dc1,
                                  0.0);
      const double mse = rss / 3.0;
      const double score = mse + 5e-4 * (kd - 1.0) * (kd - 1.0) + 5e-3 * ks * ks;
      if (score < best) {
        best = score;
        bj = j;
        bkd = kd;
        bks = ks;
        berr = mse;
      }
    }
    pr.s[i] = static_cast<double>(bj) / static_cast<double>(k_len - 1);
    pr.kd[i] = bkd;
    pr.ks[i] = bks;
    pr.err2[i] = berr;
  }
  return pr;
}

struct Unmix {
  int32_t cmap_id = 0;
  double rmse = 0.0;
  Lut lut;
  std::vector<float> scalar, diffuse, specular, alpha;
};

constexpr int32_t kCandidates[] = {PVVEC_CMAP_TURBO,    PVVEC_CMAP_JET,     PVVEC_CMAP_VIRIDIS,
                                   PVVEC_CMAP_COOLWARM, PVVEC_CMAP_PLASMA,  PVVEC_CMAP_INFERNO,
                                   PVVEC_CMAP_MAGMA,    PVVEC_CMAP_CIVIDIS, PVVEC_CMAP_RDBU};

Unmix unmix_colormap(const std::vector<F3> &rgb, const std::vector<float> &src_alpha, int w, int h,
                     int32_t cmap, const uint8_t *custom, int32_t custom_size,
                     bool detect_background) {
  const Scene sc = unmix_background(rgb, src_alpha, w, h, detect_background, true);
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<F3> lab(n);
  for (size_t i = 0; i < n; ++i) lab[i] = srgb_to_oklab(sc.fg_srgb[i]);
  const auto lab_s = bilateral(lab, sc.fg_mask, w, h, 2, 1.6, 0.035, 2);
  std::vector<F3> clean(n);
  for (size_t i = 0; i < n; ++i) clean[i] = oklab_to_srgb(lab_s[i]);

  std::vector<size_t> fg_idx;
  for (size_t i = 0; i < n; ++i) {
    if (sc.fg_mask[i]) fg_idx.push_back(i);
  }
  if (fg_idx.empty()) {
    fg_idx.resize(n);
    for (size_t i = 0; i < n; ++i) fg_idx[i] = i;
  }
  std::vector<F3> fg_px(fg_idx.size());
  for (size_t k = 0; k < fg_idx.size(); ++k) fg_px[k] = clean[fg_idx[k]];

  Unmix um;
  if (cmap == PVVEC_CMAP_AUTO) {
    // Deterministic strided subsample (<= 6000 px) identifies the colormap quickly.
    const size_t step = std::max<size_t>(1, (fg_px.size() + 5999) / 6000);
    std::vector<F3> sub;
    for (size_t k = 0; k < fg_px.size(); k += step) sub.push_back(fg_px[k]);
    double best = std::numeric_limits<double>::infinity();
    um.cmap_id = PVVEC_CMAP_TURBO;
    for (int32_t cand : kCandidates) {
      const Projection p = project(sub, builtin_lut(cand));
      double mse = 0.0;
      for (double e : p.err2) mse += e;
      mse /= static_cast<double>(std::max<size_t>(1, p.err2.size()));
      const double span = percentile(p.s, 95.0) - percentile(p.s, 5.0);
      const double score = std::sqrt(mse) / std::min(std::max(span, 0.22), 0.65);
      if (score < best) {
        best = score;
        um.cmap_id = cand;
      }
    }
    um.lut = builtin_lut(um.cmap_id);
  } else if (cmap == PVVEC_CMAP_CUSTOM) {
    um.cmap_id = PVVEC_CMAP_CUSTOM;
    um.lut = custom_lut(custom, custom_size);
  } else {
    um.cmap_id = cmap;
    um.lut = builtin_lut(cmap);
  }

  const Projection p = project(fg_px, um.lut);
  double mse = 0.0;
  for (double e : p.err2) mse += e;
  um.rmse = std::sqrt(mse / static_cast<double>(std::max<size_t>(1, p.err2.size())));

  std::vector<float> s(n, 0.0f), kd(n, 1.0f), ks(n, 0.0f);
  for (size_t k = 0; k < fg_idx.size(); ++k) {
    s[fg_idx[k]] = static_cast<float>(p.s[k]);
    kd[fg_idx[k]] = static_cast<float>(p.kd[k]);
    ks[fg_idx[k]] = static_cast<float>(p.ks[k]);
  }

  // Guided edge-preserving smoothing of the scalar (OKLab chroma as the guide).
  std::vector<F3> guide(n);
  for (size_t i = 0; i < n; ++i) {
    const F3 g = srgb_to_oklab(clean[i]);
    guide[i] = {s[i], g[1], g[2]};
  }
  const auto gs = bilateral(guide, sc.fg_mask, w, h, 2, 1.8, 0.06, 2);
  for (size_t i = 0; i < n; ++i) s[i] = gs[i][0];

  // Extend fields 5 px past the silhouette so dilated contour meshes never dip at the rim.
  Mask known = sc.fg_mask;
  {
    std::vector<F3> packed(n);
    for (size_t i = 0; i < n; ++i) packed[i] = {s[i], kd[i], ks[i]};
    propagate(&packed, &known, nullptr, w, h, 5, false);
    for (size_t i = 0; i < n; ++i) {
      s[i] = std::clamp(packed[i][0], 0.0f, 1.0f);
      kd[i] = packed[i][1];
      ks[i] = packed[i][2];
    }
  }
  um.scalar = std::move(s);
  um.diffuse = std::move(kd);
  um.specular = std::move(ks);
  um.alpha = sc.alpha;
  return um;
}

// Planar pixel-grid surface over `mask` in world units (x right, y up, one unit per pixel).
struct Surface {
  std::vector<double> pts;
  std::vector<int32_t> tris;
  std::vector<double> scal;
};

Surface planar_surface(const std::vector<float> &field, const Mask &mask, int w, int h,
                       int max_dim) {
  const int step =
      std::max(1, static_cast<int>(std::ceil(static_cast<double>(std::max(w, h)) / max_dim)));
  std::vector<int> iy;
  std::vector<int> ix;
  for (int y = 0; y < h; y += step) iy.push_back(y);
  if (iy.back() != h - 1) iy.push_back(h - 1);
  for (int x = 0; x < w; x += step) ix.push_back(x);
  if (ix.back() != w - 1) ix.push_back(w - 1);
  const int hs = static_cast<int>(iy.size());
  const int ws = static_cast<int>(ix.size());
  Surface s;
  s.pts.reserve(static_cast<size_t>(hs) * ws * 3);
  s.scal.reserve(static_cast<size_t>(hs) * ws);
  std::vector<uint8_t> m(static_cast<size_t>(hs) * ws);
  for (int r = 0; r < hs; ++r) {
    for (int c = 0; c < ws; ++c) {
      const size_t src =
          static_cast<size_t>(iy[static_cast<size_t>(r)]) * w + ix[static_cast<size_t>(c)];
      s.pts.push_back(ix[static_cast<size_t>(c)] + 0.5);
      s.pts.push_back(h - (iy[static_cast<size_t>(r)] + 0.5));
      s.pts.push_back(0.0);
      s.scal.push_back(field[src]);
      m[static_cast<size_t>(r) * ws + c] = mask[src];
    }
  }
  for (int r = 0; r + 1 < hs; ++r) {
    for (int c = 0; c + 1 < ws; ++c) {
      const int32_t v00 = r * ws + c;
      const int32_t v10 = v00 + 1;
      const int32_t v01 = v00 + ws;
      const int32_t v11 = v01 + 1;
      const bool m00 = m[static_cast<size_t>(v00)], m10 = m[static_cast<size_t>(v10)];
      const bool m01 = m[static_cast<size_t>(v01)], m11 = m[static_cast<size_t>(v11)];
      if (m00 && m10 && m11) {
        s.tris.insert(s.tris.end(), {v00, v01, v11});
      }
      if (m00 && m11 && m01) {
        s.tris.insert(s.tris.end(), {v00, v11, v10});
      }
    }
  }
  return s;
}

// Contour a planar field through pvvec_render() with an exact pixel-aligned camera.
struct Contoured {
  std::unique_ptr<pvvec_result, void (*)(pvvec_result *)> res{nullptr, pvvec_result_free};
  double pcx = 0.0, pcy = 0.0, world_per_pt = 1.0;
};

pvvec_status contour_field(const Surface &surf, int w, int h, int32_t n_bands, int32_t cmap,
                           const std::vector<uint8_t> *custom_bands, double smooth_sigma,
                           double tol_px, bool isolines, Contoured *out) {
  if (surf.tris.empty()) return PVVEC_E_EMPTY;
  pvvec_options o;
  pvvec_options_init(&o);
  const double k_lo = 36.0 / std::min(w, h);
  double k = std::max(1.0, k_lo);
  if (std::max(w, h) * k > 14400.0) k = 14400.0 / std::max(w, h);
  o.width_pt = w * k;
  o.height_pt = h * k;
  o.margin_pt = 2.0;
  o.draw_scalar_bar = 0;
  o.title = nullptr;
  const ViewportLayout lay = compute_layout(o);
  const double plot_w = lay.plot_x1 - lay.plot_x0;
  const double plot_h = lay.plot_y1 - lay.plot_y0;
  const double hh = std::max(0.5 * h, 0.5 * w * plot_h / plot_w);  // frame the whole image
  o.grid_width = std::min(960, std::max(400, w));
  o.grid_height = std::min(960, std::max(400, h));
  o.auto_camera = 0;
  o.eye[0] = 0.5 * w;
  o.eye[1] = 0.5 * h;
  o.eye[2] = 10.0;
  o.focal[0] = 0.5 * w;
  o.focal[1] = 0.5 * h;
  o.focal[2] = 0.0;
  o.view_up[0] = 0.0;
  o.view_up[1] = 1.0;
  o.view_up[2] = 0.0;
  o.projection = PVVEC_PROJ_ORTHOGRAPHIC;
  o.ortho_half_height = hh;
  o.pad_fraction = -1.0;
  o.n_bands = n_bands;
  o.cmap = cmap;
  o.custom_rgba = custom_bands != nullptr ? custom_bands->data() : nullptr;
  o.has_clim = 1;
  o.clim_min = 0.0;
  o.clim_max = 1.0;
  o.smooth_sigma = smooth_sigma;
  out->world_per_pt = 2.0 * hh / plot_h;
  o.simplify_tol_pt = tol_px / out->world_per_pt;
  o.shade_bands = 0;
  o.draw_isolines = isolines ? 1 : 0;
  o.draw_silhouette = 0;
  o.draw_creases = 0;
  o.draw_patch_border = 0;
  o.draw_mesh_edges = 0;
  o.background_rgba[3] = 0;
  pvvec_mesh_view mv{};
  mv.points = surf.pts.data();
  mv.n_points = surf.pts.size() / 3;
  mv.triangles = surf.tris.data();
  mv.n_triangles = surf.tris.size() / 3;
  mv.point_scalars = surf.scal.data();
  pvvec_result *r = nullptr;
  const pvvec_status st = pvvec_render(&mv, &o, &r);
  if (st != PVVEC_OK) return st;
  out->res.reset(r);
  out->pcx = 0.5 * (lay.plot_x0 + lay.plot_x1);
  out->pcy = 0.5 * (lay.plot_y0 + lay.plot_y1);
  return PVVEC_OK;
}

Pts to_image(const std::vector<double> &xy, const Contoured &c, int w, int h, bool close) {
  Pts p;
  p.reserve(xy.size() / 2 + 1);
  for (size_t i = 0; i + 1 < xy.size(); i += 2) {
    p.push_back({0.5 * w + (xy[i] - c.pcx) * c.world_per_pt,
                 0.5 * h - (xy[i + 1] - c.pcy) * c.world_per_pt});
  }
  if (close && p.size() >= 3 && std::hypot(p.back()[0] - p[0][0], p.back()[1] - p[0][1]) >= 1e-4) {
    p.push_back(p[0]);
  }
  return p;
}

std::string rings_d(const Contoured &c, uint32_t first, uint32_t count, int w, int h,
                    double tol_px) {
  std::string d;
  const auto &rings = c.res->iso_rings;
  for (uint32_t i = first; i < std::min<size_t>(rings.size(), static_cast<size_t>(first) + count);
       ++i) {
    if (rings[i].xy.size() < 6) continue;
    append_segments(&d, fit_chain(to_image(rings[i].xy, c, w, h, true), tol_px), true);
  }
  return d;
}

std::string svg_open(int w, int h) {
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
                "<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" width=\"%dpx\" "
                "height=\"%dpx\" viewBox=\"0 0 %d %d\" shape-rendering=\"geometricPrecision\" "
                "text-rendering=\"geometricPrecision\">",
                w, h, w, h);
  return buf;
}

std::string fmt_g3(double v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%g", std::nearbyint(v * 1000.0) / 1000.0);
  return buf;
}

void append_strokes(std::string *svg, const std::vector<std::vector<Seg>> &strokes,
                    const char *attrs) {
  std::string d;
  for (const auto &s : strokes) append_segments(&d, s, false);
  if (d.empty()) return;
  *svg += "\n  <path fill=\"none\" ";
  *svg += attrs;
  *svg += " stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"";
  *svg += d;
  *svg += "\"/>";
}

double masked_percentile(const std::vector<float> &f, const Mask &m, double q) {
  std::vector<double> v;
  for (size_t i = 0; i < f.size(); ++i) {
    if (m[i]) v.push_back(f[i]);
  }
  return percentile(std::move(v), q);
}

struct Options {
  int32_t n_bands = 16;
  bool shade = true, isolines = true, creases = false, silhouette = false, keep_bg = true;
  double merge_tol = 0.022;
  int32_t min_region = 28;
  double tol = 0.60;
};

pvvec_status render_colormap(const std::vector<F3> &rgb, const std::vector<float> &alpha_in,
                             const Scene &sc, const Options &op, int32_t cmap,
                             const uint8_t *custom, int32_t custom_size,
                             pvvec_vectorize_result *out) {
  const int w = sc.w;
  const int h = sc.h;
  const Unmix um = unmix_colormap(rgb, alpha_in, w, h, cmap, custom, custom_size, sc.has_bg);
  const Mask dil = dilate(sc.fg_mask, w, h, 3);
  const int max_dim = std::min(720, std::max({420, h, w}));

  std::vector<float> sfield = um.scalar;
  for (auto &v : sfield) v = std::clamp(v, 0.002f, 0.998f);
  // Band colours come from the same LUT the unmixing fitted, sampled like resolve_colormap().
  std::vector<uint8_t> band_rgba(static_cast<size_t>(op.n_bands) * 4);
  for (int32_t b = 0; b < op.n_bands; ++b) {
    const auto c =
        lut_rgba(um.lut, op.n_bands <= 1 ? 0.5 : static_cast<double>(b) / (op.n_bands - 1));
    std::memcpy(&band_rgba[static_cast<size_t>(b) * 4], c.data(), 4);
  }

  std::string svg = svg_open(w, h);
  if (op.keep_bg && sc.has_bg) {
    svg += "\n  <rect x=\"0\" y=\"0\" width=\"" + std::to_string(w) + "\" height=\"" +
           std::to_string(h) + "\" fill=\"" + sc.bg_hex + "\"/>";
  }
  const auto sil = region_paths(
      [&]() {
        std::vector<int32_t> l(sc.fg_mask.size());
        for (size_t i = 0; i < l.size(); ++i) l[i] = sc.fg_mask[i] ? 1 : 0;
        return l;
      }(),
      w, h, op.tol * 0.80);
  const bool full =
      std::all_of(sc.fg_mask.begin(), sc.fg_mask.end(), [](uint8_t v) { return v != 0; });
  const std::string sil_d = (!full && sil.count(1)) ? sil.at(1) : std::string();
  if (!sil_d.empty()) {
    svg += "\n  <defs><clipPath id=\"pvvec-r2v-sil\"><path fill-rule=\"evenodd\" d=\"" + sil_d +
           "\"/></clipPath></defs>\n  <g clip-path=\"url(#pvvec-r2v-sil)\">";
  } else {
    svg += "\n  <g>";
  }

  uint32_t n_regions = 0;
  Contoured cs;
  const pvvec_status st =
      contour_field(planar_surface(sfield, dil, w, h, max_dim), w, h, op.n_bands, PVVEC_CMAP_CUSTOM,
                    &band_rgba, 0.75, op.tol, op.isolines, &cs);
  if (st != PVVEC_OK && st != PVVEC_E_EMPTY) return st;
  if (st == PVVEC_OK) {
    const auto &bands = cs.res->bands;
    if (!bands.empty()) {
      // Solid base in the lowest band so sub-pixel gaps never show the backdrop.
      svg += "\n    <rect x=\"0\" y=\"0\" width=\"" + std::to_string(w) + "\" height=\"" +
             std::to_string(h) + "\" fill=\"" + hex_u8(bands[0].rgba) + "\"/>";
    }
    for (const auto &b : bands) {
      if (b.ring_count == 0) continue;
      const std::string d = rings_d(cs, b.first_ring, b.ring_count, w, h, op.tol);
      if (d.empty()) continue;
      const std::string col = hex_u8(b.rgba);
      svg += "\n    <path fill=\"" + col + "\" stroke=\"" + col +
             "\" stroke-width=\"0.40\" stroke-linejoin=\"round\" fill-rule=\"evenodd\" d=\"" + d +
             "\"/>";
      n_regions += b.ring_count;
    }
  }

  if (op.shade) {
    // Translucent black shadow glazes from (1 - k_d), white glazes from k_s.
    struct Glaze {
      std::vector<float> f;
      double gate_q, gate, cap, smooth;
      int32_t n_bands;
      const char *fill;
    };
    std::vector<float> shadow(um.diffuse.size());
    std::vector<float> spec(um.specular.size());
    for (size_t i = 0; i < shadow.size(); ++i) {
      shadow[i] = std::clamp(1.0f - um.diffuse[i], 0.0f, 0.92f);
      spec[i] = std::clamp(um.specular[i], 0.0f, 0.85f);
    }
    const Glaze glazes[2] = {{std::move(shadow), 90.0, 0.04, 0.88, 1.1, 8, "#000000"},
                             {std::move(spec), 97.0, 0.05, 0.82, 1.0, 6, "#ffffff"}};
    for (const auto &g : glazes) {
      if (!(masked_percentile(g.f, sc.fg_mask, g.gate_q) > g.gate)) continue;
      Contoured cg;
      const pvvec_status gst =
          contour_field(planar_surface(g.f, dil, w, h, 420), w, h, g.n_bands, PVVEC_CMAP_GREYS,
                        nullptr, g.smooth, op.tol * 1.25, false, &cg);
      if (gst == PVVEC_E_EMPTY) continue;
      if (gst != PVVEC_OK) return gst;
      const auto &bands = cg.res->bands;
      for (size_t bi = 1; bi < bands.size(); ++bi) {
        if (bands[bi].ring_count == 0) continue;
        const std::string d =
            rings_d(cg, bands[bi].first_ring, bands[bi].ring_count, w, h, op.tol * 1.25);
        if (d.empty()) continue;
        const double opac = std::min(g.cap, 0.5 * (bands[bi].level_lo + bands[bi].level_hi));
        svg += std::string("\n    <path fill=\"") + g.fill + "\" fill-opacity=\"" + fmt_g3(opac) +
               "\" fill-rule=\"evenodd\" d=\"" + d + "\"/>";
      }
    }
  }

  if (op.isolines && cs.res) {
    std::string d;
    for (const auto &pl : cs.res->polylines[PVVEC_LINE_ISOLINE]) {
      append_segments(&d, fit_chain(to_image(pl.xy, cs, w, h, false), op.tol), false);
    }
    if (!d.empty()) {
      svg +=
          "\n    <path fill=\"none\" stroke=\"#0f172a\" stroke-width=\"0.45\" "
          "stroke-opacity=\"0.14\" "
          "stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"" +
          d + "\"/>";
    }
  }
  svg += "\n  </g>";
  if (op.creases) {
    append_strokes(&svg, crease_strokes(sc.crease_mask, w, h),
                   "stroke=\"#18181b\" stroke-width=\"1.05\" stroke-opacity=\"0.82\"");
  }
  if (op.silhouette && !sil_d.empty()) {
    svg +=
        "\n  <path fill=\"none\" stroke=\"#0f172a\" stroke-width=\"1.25\" stroke-linecap=\"round\" "
        "stroke-linejoin=\"round\" d=\"" +
        sil_d + "\"/>";
  }
  svg += "\n</svg>\n";
  out->svg = std::move(svg);
  out->mode_used = PVVEC_VECTORIZE_COLORMAP;
  out->cmap_used = um.cmap_id;
  out->residual_rmse = um.rmse;
  out->n_regions = n_regions;
  return PVVEC_OK;
}

// ---------------------------------------------------------------------------
// Direction B: piecewise-affine OKLab RAG + shared cubic-Bezier gradients
// ---------------------------------------------------------------------------

struct Stats {
  double n = 0.0;
  std::array<double, 5> g{};  // sum x, y, x^2, xy, y^2
  std::array<double, 3> c{}, xc{}, yc{};
  double c2 = 0.0;
  bool alive = true;

  void add(const Stats &o) {
    n += o.n;
    for (int k = 0; k < 5; ++k) g[static_cast<size_t>(k)] += o.g[static_cast<size_t>(k)];
    for (int k = 0; k < 3; ++k) {
      c[static_cast<size_t>(k)] += o.c[static_cast<size_t>(k)];
      xc[static_cast<size_t>(k)] += o.xc[static_cast<size_t>(k)];
      yc[static_cast<size_t>(k)] += o.yc[static_cast<size_t>(k)];
    }
    c2 += o.c2;
  }
};

// Regularized affine OKLab plane fit; returns rows [a, b, d] x cols [L, a, b] and RMSE.
std::pair<std::array<std::array<double, 3>, 3>, double> affine_fit(const Stats &s) {
  const double reg = 1e-4 * std::max(s.n, 1.0);
  const std::array<std::array<double, 3>, 3> gram = {
      {{s.n, s.g[0], s.g[1]}, {s.g[0], s.g[2] + reg, s.g[3]}, {s.g[1], s.g[3], s.g[4] + reg}}};
  const std::array<std::array<double, 3>, 3> rhs = {{s.c, s.xc, s.yc}};
  std::array<std::array<double, 3>, 3> coef{};
  if (!solve3(gram, rhs, &coef)) return {coef, std::numeric_limits<double>::infinity()};
  double dotp = 0.0;
  for (int r = 0; r < 3; ++r) {
    for (int k = 0; k < 3; ++k)
      dotp += coef[static_cast<size_t>(r)][static_cast<size_t>(k)] *
              rhs[static_cast<size_t>(r)][static_cast<size_t>(k)];
  }
  const double rss = std::max(0.0, s.c2 - dotp);
  return {coef, std::sqrt(rss / std::max(3.0 * s.n, 1.0))};
}

std::vector<Stats> region_stats(const std::vector<int32_t> &labels, int32_t n_reg,
                                const std::vector<F3> &lab, int w, int h) {
  std::vector<Stats> st(static_cast<size_t>(n_reg) + 1);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = static_cast<size_t>(y) * w + x;
      const int32_t r = labels[i];
      if (r <= 0) continue;
      const double xn = static_cast<double>(x) / std::max(w, 1);
      const double yn = static_cast<double>(y) / std::max(h, 1);
      Stats &s = st[static_cast<size_t>(r)];
      s.n += 1.0;
      s.g[0] += xn;
      s.g[1] += yn;
      s.g[2] += xn * xn;
      s.g[3] += xn * yn;
      s.g[4] += yn * yn;
      for (int c = 0; c < 3; ++c) {
        const double v = lab[i][c];
        s.c[static_cast<size_t>(c)] += v;
        s.xc[static_cast<size_t>(c)] += xn * v;
        s.yc[static_cast<size_t>(c)] += yn * v;
        s.c2 += v * v;
      }
    }
  }
  return st;
}

std::vector<int32_t> segment(const std::vector<F3> &lab, const Mask &fg, int w, int h, double quant,
                             double tol, int32_t min_px,
                             std::vector<std::array<std::array<double, 3>, 3>> *coefs) {
  const size_t n = lab.size();
  std::vector<int64_t> key(n, 0);
  for (size_t i = 0; i < n; ++i) {
    if (!fg[i]) continue;
    const int64_t ql = static_cast<int64_t>(std::nearbyint(lab[i][0] / quant));
    const int64_t qa = static_cast<int64_t>(std::nearbyint((lab[i][1] + 0.5) / (quant * 0.75)));
    const int64_t qb = static_cast<int64_t>(std::nearbyint((lab[i][2] + 0.5) / (quant * 0.75)));
    key[i] = 1 + ql * 65536 + qa * 256 + qb;
  }
  int32_t n_reg = 0;
  auto comp = components4(key, w, h, [](int64_t v) { return v == 0; }, &n_reg);
  std::vector<int32_t> labels(n, 0);
  for (size_t i = 0; i < n; ++i) labels[i] = comp[i] >= 0 ? comp[i] + 1 : 0;

  std::vector<Stats> st = region_stats(labels, n_reg, lab, w, h);
  // Region adjacency graph with summed boundary colour jumps.
  std::vector<std::map<int32_t, std::pair<double, int64_t>>> adj(static_cast<size_t>(n_reg) + 1);
  auto add_edge = [&](size_t i, size_t j) {
    const int32_t a = labels[i];
    const int32_t b = labels[j];
    if (a == b || a <= 0 || b <= 0) return;
    const double d0 = lab[i][0] - lab[j][0];
    const double d1 = lab[i][1] - lab[j][1];
    const double d2 = lab[i][2] - lab[j][2];
    const double d = std::sqrt(d0 * d0 + d1 * d1 + d2 * d2);
    auto &e1 = adj[static_cast<size_t>(a)][b];
    e1.first += d;
    e1.second += 1;
    adj[static_cast<size_t>(b)][a] = e1;
  };
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t i = static_cast<size_t>(y) * w + x;
      if (x + 1 < w) add_edge(i, i + 1);
      if (y + 1 < h) add_edge(i, i + static_cast<size_t>(w));
    }
  }

  std::vector<int32_t> parent(static_cast<size_t>(n_reg) + 1);
  for (int32_t r = 0; r <= n_reg; ++r) parent[static_cast<size_t>(r)] = r;
  auto find = [&](int32_t x) {
    while (parent[static_cast<size_t>(x)] != x) {
      parent[static_cast<size_t>(x)] = parent[static_cast<size_t>(parent[static_cast<size_t>(x)])];
      x = parent[static_cast<size_t>(x)];
    }
    return x;
  };
  auto pair_cost = [&](int32_t u, int32_t v, double bsum, int64_t bcnt, double *cost) {
    const Stats &su = st[static_cast<size_t>(u)];
    const Stats &sv = st[static_cast<size_t>(v)];
    const double jump = bsum / static_cast<double>(std::max<int64_t>(bcnt, 1));
    Stats m = su;
    m.add(sv);
    const double rmse = affine_fit(m).second;
    const bool small = std::min(su.n, sv.n) < min_px;
    if (small && jump < tol * 4.2) {
      *cost = rmse * 0.25 + 0.15 * jump;
      return true;
    }
    if (jump > tol * 2.5 || rmse > tol) return false;
    *cost = rmse + 0.38 * jump;
    return true;
  };

  using Item = std::tuple<double, int32_t, int32_t, double>;
  std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
  for (int32_t u = 1; u <= n_reg; ++u) {
    for (const auto &e : adj[static_cast<size_t>(u)]) {
      if (u < e.first) {
        double c = 0.0;
        if (pair_cost(u, e.first, e.second.first, e.second.second, &c)) {
          heap.emplace(c, u, e.first,
                       st[static_cast<size_t>(u)].n + st[static_cast<size_t>(e.first)].n);
        }
      }
    }
  }
  auto merge_into = [&](int32_t u, int32_t v) {  // v merges into u
    st[static_cast<size_t>(u)].add(st[static_cast<size_t>(v)]);
    st[static_cast<size_t>(v)].alive = false;
    parent[static_cast<size_t>(v)] = u;
    adj[static_cast<size_t>(u)].erase(v);
    const auto vadj = adj[static_cast<size_t>(v)];
    for (const auto &e : vadj) {
      const int32_t nb = e.first;
      adj[static_cast<size_t>(nb)].erase(v);
      if (nb == u) continue;
      auto &eu = adj[static_cast<size_t>(u)][nb];
      eu.first += e.second.first;
      eu.second += e.second.second;
      adj[static_cast<size_t>(nb)][u] = eu;
    }
    adj[static_cast<size_t>(v)].clear();
  };
  while (!heap.empty()) {
    const auto [cost, ur, vr, expected] = heap.top();
    heap.pop();
    (void)cost;
    int32_t u = find(ur);
    int32_t v = find(vr);
    if (u == v) continue;
    if (!st[static_cast<size_t>(u)].alive || !st[static_cast<size_t>(v)].alive ||
        std::abs(st[static_cast<size_t>(u)].n + st[static_cast<size_t>(v)].n - expected) > 0.5) {
      continue;
    }
    auto it = adj[static_cast<size_t>(u)].find(v);
    const double bs = it != adj[static_cast<size_t>(u)].end() ? it->second.first : 0.0;
    const int64_t bc = it != adj[static_cast<size_t>(u)].end() ? it->second.second : 0;
    double c = 0.0;
    if (!pair_cost(u, v, bs, bc, &c)) continue;
    if (st[static_cast<size_t>(v)].n > st[static_cast<size_t>(u)].n) std::swap(u, v);
    merge_into(u, v);
    for (const auto &e : adj[static_cast<size_t>(u)]) {
      if (!st[static_cast<size_t>(e.first)].alive) continue;
      double nc = 0.0;
      if (pair_cost(u, e.first, e.second.first, e.second.second, &nc)) {
        heap.emplace(nc, std::min(u, e.first), std::max(u, e.first),
                     st[static_cast<size_t>(u)].n + st[static_cast<size_t>(e.first)].n);
      }
    }
  }
  // Absorb leftover speckle islands into their lowest-jump neighbour.
  for (int32_t u = 1; u <= n_reg; ++u) {
    const Stats &su = st[static_cast<size_t>(u)];
    if (!su.alive || su.n >= min_px || adj[static_cast<size_t>(u)].empty()) continue;
    int32_t best = -1;
    double best_j = std::numeric_limits<double>::infinity();
    for (const auto &e : adj[static_cast<size_t>(u)]) {
      const double j = e.second.first / static_cast<double>(std::max<int64_t>(e.second.second, 1));
      if (j < best_j) {
        best_j = j;
        best = e.first;
      }
    }
    if (best > 0 && st[static_cast<size_t>(best)].alive) merge_into(best, u);
  }

  std::vector<int32_t> merged(n, 0);
  for (size_t i = 0; i < n; ++i) merged[i] = labels[i] > 0 ? find(labels[i]) : 0;
  // Split non-contiguous merges, then fit final planes.
  int32_t n_final = 0;
  auto comp2 = components4(merged, w, h, [](int32_t v) { return v == 0; }, &n_final);
  std::vector<int32_t> out(n, 0);
  for (size_t i = 0; i < n; ++i) out[i] = comp2[i] >= 0 ? comp2[i] + 1 : 0;
  const auto fst = region_stats(out, n_final, lab, w, h);
  coefs->assign(static_cast<size_t>(n_final) + 1, {});
  for (int32_t r = 1; r <= n_final; ++r)
    (*coefs)[static_cast<size_t>(r)] = affine_fit(fst[static_cast<size_t>(r)]).first;
  return out;
}

pvvec_status render_cad(const Scene &sc, const Options &op, pvvec_vectorize_result *out) {
  const int w = sc.w;
  const int h = sc.h;
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<F3> lab(n);
  for (size_t i = 0; i < n; ++i) lab[i] = srgb_to_oklab(sc.fg_srgb[i]);
  const Mask dil = dilate(sc.fg_mask, w, h, 1);
  const auto filt = bilateral(lab, dil, w, h, 2, 1.8, 0.034, 2);
  std::vector<std::array<std::array<double, 3>, 3>> coefs;
  const auto labels = segment(filt, dil, w, h, std::max(0.018, op.merge_tol * 0.95), op.merge_tol,
                              op.min_region, &coefs);
  const auto paths = region_paths(labels, w, h, op.tol);
  std::vector<int32_t> fgl(n);
  for (size_t i = 0; i < n; ++i) fgl[i] = sc.fg_mask[i] ? 1 : 0;
  const bool full =
      std::all_of(sc.fg_mask.begin(), sc.fg_mask.end(), [](uint8_t v) { return v != 0; });
  std::string sil_d;
  if (!full && any_of(sc.fg_mask)) {
    const auto sp = region_paths(fgl, w, h, op.tol * 0.80);
    if (sp.count(1)) sil_d = sp.at(1);
  }

  const size_t nr = coefs.size();
  std::vector<double> x0(nr, 1e300), x1(nr, -1e300), y0(nr, 1e300), y1(nr, -1e300);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int32_t r = labels[static_cast<size_t>(y) * w + x];
      if (r <= 0) continue;
      const size_t ru = static_cast<size_t>(r);
      x0[ru] = std::min(x0[ru], x + 0.5);
      x1[ru] = std::max(x1[ru], x + 0.5);
      y0[ru] = std::min(y0[ru], y + 0.5);
      y1[ru] = std::max(y1[ru], y + 0.5);
    }
  }
  const double wf = std::max(w, 1);
  const double hf = std::max(h, 1);
  std::string defs;
  std::string body;
  uint32_t n_regions = 0;
  for (const auto &kv : paths) {
    const size_t r = static_cast<size_t>(kv.first);
    if (r >= nr || x0[r] > x1[r]) continue;
    const auto &cf = coefs[r];
    const double cx = 0.5 * (x0[r] + x1[r]);
    const double cy = 0.5 * (y0[r] + y1[r]);
    auto lab_at = [&](double px, double py) {
      return oklab_to_srgb_d(cf[0][0] + px / wf * cf[1][0] + py / hf * cf[2][0],
                             cf[0][1] + px / wf * cf[1][1] + py / hf * cf[2][1],
                             cf[0][2] + px / wf * cf[1][2] + py / hf * cf[2][2]);
    };
    // Dominant gradient axis: top right-singular vector of the 3x2 colour Jacobian.
    double a = 0.0, b = 0.0, c = 0.0;
    for (int k = 0; k < 3; ++k) {
      const double gx = cf[1][static_cast<size_t>(k)] / wf;
      const double gy = cf[2][static_cast<size_t>(k)] / hf;
      a += gx * gx;
      b += gx * gy;
      c += gy * gy;
    }
    const double lam = 0.5 * (a + c) + std::sqrt(0.25 * (a - c) * (a - c) + b * b);
    std::array<double, 2> axis = (std::abs(b) > 1e-30) ? unit(b, lam - a)
                                                       : (a >= c ? std::array<double, 2>{1.0, 0.0}
                                                                 : std::array<double, 2>{0.0, 1.0});
    double tmin = 1e300, tmax = -1e300;
    for (double px : {x0[r], x1[r]}) {
      for (double py : {y0[r], y1[r]}) {
        const double t = (px - cx) * axis[0] + (py - cy) * axis[1];
        tmin = std::min(tmin, t);
        tmax = std::max(tmax, t);
      }
    }
    const double span = std::sqrt(std::max(lam, 0.0)) * (tmax - tmin);
    if (span < 0.022 || (tmax - tmin) < 2.5) {
      const auto m = lab_at(cx, cy);
      const std::string col = hex_color(m[0], m[1], m[2]);
      body += "\n    <path fill=\"" + col + "\" stroke=\"" + col +
              "\" stroke-width=\"0.55\" stroke-linejoin=\"round\" fill-rule=\"evenodd\" d=\"" +
              kv.second + "\"/>";
    } else {
      const double ps[2] = {cx + tmin * axis[0], cy + tmin * axis[1]};
      const double pe[2] = {cx + tmax * axis[0], cy + tmax * axis[1]};
      const std::string gid = "pvvec-lg-" + std::to_string(kv.first);
      std::string g =
          "\n    <linearGradient id=\"" + gid + "\" gradientUnits=\"userSpaceOnUse\" x1=\"";
      fmt1(&g, ps[0]);
      g += "\" y1=\"";
      fmt1(&g, ps[1]);
      g += "\" x2=\"";
      fmt1(&g, pe[0]);
      g += "\" y2=\"";
      fmt1(&g, pe[1]);
      g += "\">";
      for (int k = 0; k < 3; ++k) {
        const double f = 0.5 * k;
        const auto col = lab_at(ps[0] + f * (pe[0] - ps[0]), ps[1] + f * (pe[1] - ps[1]));
        g += "<stop offset=\"" + std::to_string(50 * k) + "%\" stop-color=\"" +
             hex_color(col[0], col[1], col[2]) + "\"/>";
      }
      g += "</linearGradient>";
      defs += g;
      body += "\n    <path fill=\"url(#" + gid + ")\" stroke=\"url(#" + gid +
              ")\" stroke-width=\"0.55\" stroke-linejoin=\"round\" fill-rule=\"evenodd\" d=\"" +
              kv.second + "\"/>";
    }
    ++n_regions;
  }

  std::string svg = svg_open(w, h);
  if (op.keep_bg && sc.has_bg) {
    svg += "\n  <rect x=\"0\" y=\"0\" width=\"" + std::to_string(w) + "\" height=\"" +
           std::to_string(h) + "\" fill=\"" + sc.bg_hex + "\"/>";
  }
  if (!sil_d.empty() || !defs.empty()) {
    svg += "\n  <defs>";
    if (!sil_d.empty()) {
      svg += "\n    <clipPath id=\"pvvec-cad-sil\"><path fill-rule=\"evenodd\" d=\"" + sil_d +
             "\"/></clipPath>";
    }
    svg += defs + "\n  </defs>";
  }
  svg += sil_d.empty() ? "\n  <g>" : "\n  <g clip-path=\"url(#pvvec-cad-sil)\">";
  svg += body + "\n  </g>";
  if (op.creases) {
    append_strokes(&svg, crease_strokes(sc.crease_mask, w, h),
                   "stroke=\"#18181b\" stroke-width=\"1.05\" stroke-opacity=\"0.84\"");
  }
  if (op.silhouette && !sil_d.empty()) {
    svg +=
        "\n  <path fill=\"none\" stroke=\"#0f172a\" stroke-width=\"1.2\" stroke-linecap=\"round\" "
        "stroke-linejoin=\"round\" d=\"" +
        sil_d + "\"/>";
  }
  svg += "\n</svg>\n";
  out->svg = std::move(svg);
  out->mode_used = PVVEC_VECTORIZE_CAD;
  out->cmap_used = -1;
  out->residual_rmse = -1.0;
  out->n_regions = n_regions;
  return PVVEC_OK;
}

bool decode_image(const uint8_t *rgba, int32_t w, int32_t h, std::vector<F3> *rgb,
                  std::vector<float> *alpha) {
  if (rgba == nullptr || w <= 0 || h <= 0) return false;
  if (static_cast<int64_t>(w) * h > (int64_t{1} << 26)) return false;  // 67 MP ceiling
  const size_t n = static_cast<size_t>(w) * h;
  rgb->resize(n);
  alpha->resize(n);
  for (size_t i = 0; i < n; ++i) {
    (*rgb)[i] = {rgba[4 * i] / 255.0f, rgba[4 * i + 1] / 255.0f, rgba[4 * i + 2] / 255.0f};
    (*alpha)[i] = rgba[4 * i + 3] / 255.0f;
  }
  return true;
}

bool valid_cmap(int32_t cmap, const uint8_t *lut, int32_t size, bool allow_auto) {
  if (cmap == PVVEC_CMAP_AUTO) return allow_auto;
  if (cmap == PVVEC_CMAP_CUSTOM) return lut != nullptr && size >= 2 && size <= 65536;
  return cmap >= 0 && cmap < kVecLutCount;
}

}  // namespace
}  // namespace vec
}  // namespace pvvec

extern "C" {

pvvec_status pvvec_vectorize_options_init(pvvec_vectorize_options *opts) try {
  if (opts == nullptr) return PVVEC_E_INVALID;
  std::memset(opts, 0, sizeof(*opts));
  opts->mode = PVVEC_VECTORIZE_AUTO;
  opts->cmap = PVVEC_CMAP_AUTO;
  opts->custom_lut_rgba = nullptr;
  opts->custom_lut_size = 0;
  opts->n_bands = 16;
  opts->shade_bands = 1;
  opts->draw_isolines = 1;
  opts->draw_creases = PVVEC_TRISTATE_AUTO;
  opts->draw_silhouette = PVVEC_TRISTATE_AUTO;
  opts->detect_background = 1;
  opts->keep_background = 1;
  opts->merge_tol = 0.022;
  opts->min_region_px = 28;
  opts->simplify_tol_px = 0.60;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_vectorize_image(const uint8_t *rgba, int32_t width, int32_t height,
                                   const pvvec_vectorize_options *opts_in,
                                   pvvec_vectorize_result **out) try {
  using namespace pvvec::vec;
  if (out == nullptr) return PVVEC_E_INVALID;
  *out = nullptr;
  pvvec_vectorize_options o;
  if (opts_in != nullptr) {
    o = *opts_in;
  } else {
    pvvec_vectorize_options_init(&o);
  }
  if (o.mode < PVVEC_VECTORIZE_AUTO || o.mode > PVVEC_VECTORIZE_CAD) return PVVEC_E_INVALID;
  if (!valid_cmap(o.cmap, o.custom_lut_rgba, o.custom_lut_size, true)) return PVVEC_E_INVALID;
  if (o.n_bands < 2 || o.n_bands > 256) return PVVEC_E_INVALID;
  if (!(o.merge_tol > 0.0) || !(o.simplify_tol_px > 0.0) || !std::isfinite(o.merge_tol) ||
      !std::isfinite(o.simplify_tol_px) || o.min_region_px < 1) {
    return PVVEC_E_INVALID;
  }
  std::vector<F3> rgb;
  std::vector<float> alpha;
  if (!decode_image(rgba, width, height, &rgb, &alpha)) return PVVEC_E_INVALID;
  const int w = width;
  const int h = height;
  const size_t n = rgb.size();
  const bool detect = o.detect_background != 0;

  const Scene probe = unmix_background(rgb, alpha, w, h, detect, false);
  int32_t mode = o.mode;
  if (mode == PVVEC_VECTORIZE_AUTO) {
    if (o.cmap != PVVEC_CMAP_AUTO) {
      mode = PVVEC_VECTORIZE_COLORMAP;
    } else {
      // Scalar renders fill intermediate LUT bins continuously; discrete multi-material
      // CAD leaves gaps between isolated part colours.
      const bool any_fg = any_of(probe.fg_mask);
      std::vector<size_t> idx;
      for (size_t i = 0; i < n; ++i) {
        if (!any_fg || probe.fg_mask[i]) idx.push_back(i);
      }
      std::vector<uint8_t> chrom(idx.size());
      size_t n_chrom = 0;
      for (size_t k = 0; k < idx.size(); ++k) {
        const F3 l = srgb_to_oklab(probe.fg_srgb[idx[k]]);
        chrom[k] = std::hypot(l[1], l[2]) > 0.045 ? 1 : 0;
        n_chrom += chrom[k];
      }
      const double frac = idx.empty() ? 0.0 : static_cast<double>(n_chrom) / idx.size();
      mode = PVVEC_VECTORIZE_CAD;
      if (frac >= 0.25) {
        const Unmix pr = unmix_colormap(rgb, alpha, w, h, PVVEC_CMAP_AUTO, nullptr, 0, detect);
        std::vector<double> s;
        for (size_t k = 0; k < idx.size(); ++k) {
          if (chrom[k]) s.push_back(pr.scalar[idx[k]]);
        }
        const double p5 = percentile(s, 5.0);
        const double p95 = percentile(s, 95.0);
        const double span = p95 - p5;
        int n_occ = 0;
        if (span > 0.30 && s.size() >= 32) {
          std::array<int64_t, 8> hist{};
          int64_t total = 0;
          for (double v : s) {
            if (v < p5 || v > p95) continue;
            const int b = std::min(7, static_cast<int>((v - p5) / span * 8.0));
            ++hist[static_cast<size_t>(b)];
            ++total;
          }
          const double need = std::max(1.0, std::nearbyint(0.025 * static_cast<double>(total)));
          for (int64_t c : hist) n_occ += static_cast<double>(c) >= need ? 1 : 0;
        }
        if (pr.rmse < 0.035 && span > 0.30 && n_occ >= 6) mode = PVVEC_VECTORIZE_COLORMAP;
      }
    }
  }

  Options op;
  op.n_bands = o.n_bands;
  op.shade = o.shade_bands != 0;
  op.isolines = o.draw_isolines != 0;
  op.creases = (o.draw_creases == PVVEC_TRISTATE_AUTO) ? (mode == PVVEC_VECTORIZE_CAD)
                                                       : (o.draw_creases != 0);
  op.keep_bg = o.keep_background != 0;
  op.merge_tol = o.merge_tol;
  op.min_region = o.min_region_px;
  op.tol = o.simplify_tol_px;
  const Scene sc = op.creases ? unmix_background(rgb, alpha, w, h, detect, true) : probe;
  if (o.draw_silhouette == PVVEC_TRISTATE_AUTO) {
    // Stroke the outline only when the source image itself has a dark ink rim.
    const Mask core = erode(sc.fg_mask, w, h, 2);
    size_t n_rim = 0;
    size_t n_dark = 0;
    for (size_t i = 0; i < n; ++i) {
      if (!sc.fg_mask[i] || core[i]) continue;
      ++n_rim;
      const F3 l = srgb_to_oklab(rgb[i]);
      if (l[0] < 0.30f && std::hypot(l[1], l[2]) < 0.075) ++n_dark;
    }
    op.silhouette = n_rim >= 24 && static_cast<double>(n_dark) / n_rim >= 0.32;
  } else {
    op.silhouette = o.draw_silhouette != 0;
  }

  auto res = std::make_unique<pvvec_vectorize_result>();
  res->width = w;
  res->height = h;
  const pvvec_status st = (mode == PVVEC_VECTORIZE_COLORMAP)
                              ? render_colormap(rgb, alpha, sc, op, o.cmap, o.custom_lut_rgba,
                                                o.custom_lut_size, res.get())
                              : render_cad(sc, op, res.get());
  if (st != PVVEC_OK) return st;
  *out = res.release();
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

void pvvec_vectorize_result_free(pvvec_vectorize_result *res) try { delete res; } catch (...) {
}

pvvec_status pvvec_vectorize_result_summary(const pvvec_vectorize_result *res,
                                            pvvec_vectorize_summary *out) try {
  if (res == nullptr || out == nullptr) return PVVEC_E_INVALID;
  std::memset(out, 0, sizeof(*out));
  out->width_px = res->width;
  out->height_px = res->height;
  out->mode_used = res->mode_used;
  out->cmap_used = res->cmap_used;
  out->n_regions = res->n_regions;
  out->residual_rmse = res->residual_rmse;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_vectorize_result_svg_bytes(const pvvec_vectorize_result *res, const char **data,
                                              uint64_t *size) try {
  if (res == nullptr || data == nullptr || size == nullptr) return PVVEC_E_INVALID;
  *data = res->svg.c_str();
  *size = static_cast<uint64_t>(res->svg.size());
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_vectorize_result_write_svg_file(const pvvec_vectorize_result *res,
                                                   const char *path) try {
  if (res == nullptr || path == nullptr) return PVVEC_E_INVALID;
  std::FILE *f = std::fopen(path, "wb");
  if (f == nullptr) return PVVEC_E_IO;
  const size_t nw = std::fwrite(res->svg.data(), 1, res->svg.size(), f);
  const int rc = std::fclose(f);
  return (nw == res->svg.size() && rc == 0) ? PVVEC_OK : PVVEC_E_IO;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_unmix_colormap(const uint8_t *rgba, int32_t width, int32_t height, int32_t cmap,
                                  const uint8_t *custom_lut_rgba, int32_t custom_lut_size,
                                  int32_t detect_background, pvvec_unmix_result **out) try {
  using namespace pvvec::vec;
  if (out == nullptr) return PVVEC_E_INVALID;
  *out = nullptr;
  if (!valid_cmap(cmap, custom_lut_rgba, custom_lut_size, true)) return PVVEC_E_INVALID;
  std::vector<F3> rgb;
  std::vector<float> alpha;
  if (!decode_image(rgba, width, height, &rgb, &alpha)) return PVVEC_E_INVALID;
  Unmix um = unmix_colormap(rgb, alpha, width, height, cmap, custom_lut_rgba, custom_lut_size,
                            detect_background != 0);
  auto res = std::make_unique<pvvec_unmix_result>();
  res->width = width;
  res->height = height;
  res->cmap_used = um.cmap_id;
  res->residual_rmse = um.rmse;
  res->fields[PVVEC_UNMIX_SCALAR] = std::move(um.scalar);
  res->fields[PVVEC_UNMIX_DIFFUSE] = std::move(um.diffuse);
  res->fields[PVVEC_UNMIX_SPECULAR] = std::move(um.specular);
  res->fields[PVVEC_UNMIX_ALPHA] = std::move(um.alpha);
  *out = res.release();
  return PVVEC_OK;
} catch (const std::bad_alloc &) {
  return PVVEC_E_NOMEM;
} catch (...) {
  return PVVEC_E_INVALID;
}

void pvvec_unmix_result_free(pvvec_unmix_result *res) try { delete res; } catch (...) {
}

pvvec_status pvvec_unmix_result_info(const pvvec_unmix_result *res, int32_t *cmap_used,
                                     double *residual_rmse) try {
  if (res == nullptr) return PVVEC_E_INVALID;
  if (cmap_used != nullptr) *cmap_used = res->cmap_used;
  if (residual_rmse != nullptr) *residual_rmse = res->residual_rmse;
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

pvvec_status pvvec_unmix_result_field(const pvvec_unmix_result *res, int32_t field,
                                      const float **data) try {
  if (res == nullptr || data == nullptr) return PVVEC_E_INVALID;
  if (field < PVVEC_UNMIX_SCALAR || field > PVVEC_UNMIX_ALPHA) return PVVEC_E_RANGE;
  *data = res->fields[static_cast<size_t>(field)].data();
  return PVVEC_OK;
} catch (...) {
  return PVVEC_E_INVALID;
}

}  // extern "C"
