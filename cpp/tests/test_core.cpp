#include <pvvec/pvvec.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "vectorize_luts.h"

namespace {

int g_failures = 0;

#define CHECK(cond)                                                        \
  do {                                                                     \
    if (!(cond)) {                                                         \
      std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                        \
    }                                                                      \
  } while (0)

void make_wavy_grid(int nx, int ny, std::vector<double> *pts, std::vector<int32_t> *tris,
                    std::vector<double> *scalars, std::vector<uint8_t> *mask) {
  pts->resize(static_cast<size_t>(nx * ny * 3));
  scalars->resize(static_cast<size_t>(nx * ny));
  tris->clear();
  mask->clear();

  for (int j = 0; j < ny; ++j) {
    const double y = -1.0 + 2.0 * static_cast<double>(j) / static_cast<double>(ny - 1);
    for (int i = 0; i < nx; ++i) {
      const double x = -1.0 + 2.0 * static_cast<double>(i) / static_cast<double>(nx - 1);
      const double z = 0.35 * std::sin(3.14159 * x) * std::cos(3.14159 * y);
      const size_t idx = static_cast<size_t>(j * nx + i);
      (*pts)[3 * idx + 0] = x;
      (*pts)[3 * idx + 1] = y;
      (*pts)[3 * idx + 2] = z;
      (*scalars)[idx] = x + 0.5 * y + z;
    }
  }

  for (int j = 0; j < ny - 1; ++j) {
    for (int i = 0; i < nx - 1; ++i) {
      const int32_t p00 = j * nx + i;
      const int32_t p10 = p00 + 1;
      const int32_t p01 = p00 + nx;
      const int32_t p11 = p01 + 1;
      tris->push_back(p00);
      tris->push_back(p10);
      tris->push_back(p11);
      mask->push_back((i >= nx / 4) ? 1u : 0u);

      tris->push_back(p00);
      tris->push_back(p11);
      tris->push_back(p01);
      mask->push_back((i >= nx / 4) ? 1u : 0u);
    }
  }
}

void test_abi_and_invalid_inputs() {
  CHECK(pvvec_abi_version() == PVVEC_ABI_VERSION);
  CHECK(std::strcmp(pvvec_status_message(PVVEC_OK), "ok") == 0);
  CHECK(pvvec_status_message(999) != nullptr);

  CHECK(pvvec_options_init(nullptr) == PVVEC_E_INVALID);
  pvvec_result *res = nullptr;
  CHECK(pvvec_render(nullptr, nullptr, &res) == PVVEC_E_INVALID);
  CHECK(res == nullptr);
  pvvec_result_free(nullptr);
}

void test_render_svg_pdf_and_determinism() {
  std::vector<double> pts;
  std::vector<int32_t> tris;
  std::vector<double> scalars;
  std::vector<uint8_t> mask;
  make_wavy_grid(40, 40, &pts, &tris, &scalars, &mask);

  pvvec_mesh_view mv{};
  mv.points = pts.data();
  mv.n_points = static_cast<uint64_t>(pts.size() / 3);
  mv.triangles = tris.data();
  mv.n_triangles = static_cast<uint64_t>(tris.size() / 3);
  mv.point_scalars = scalars.data();
  mv.tri_mask = mask.data();

  pvvec_options opts1{};
  pvvec_options_init(&opts1);
  opts1.n_threads = 1;
  opts1.n_bands = 11;
  opts1.cmap = PVVEC_CMAP_TURBO;
  opts1.title = "Wavy Patch Test";
  opts1.scalar_bar_title = "Field";

  pvvec_options opts4 = opts1;
  opts4.n_threads = 4;

  pvvec_result *r1 = nullptr;
  pvvec_result *r4 = nullptr;
  CHECK(pvvec_render(&mv, &opts1, &r1) == PVVEC_OK);
  CHECK(pvvec_render(&mv, &opts4, &r4) == PVVEC_OK);
  if (r1 == nullptr || r4 == nullptr) return;

  const char *svg1 = nullptr;
  uint64_t n_svg1 = 0;
  const char *svg4 = nullptr;
  uint64_t n_svg4 = 0;
  CHECK(pvvec_result_svg_bytes(r1, &svg1, &n_svg1) == PVVEC_OK);
  CHECK(pvvec_result_svg_bytes(r4, &svg4, &n_svg4) == PVVEC_OK);
  CHECK(n_svg1 > 500);
  CHECK(n_svg1 == n_svg4);
  CHECK(std::memcmp(svg1, svg4, static_cast<size_t>(n_svg1)) == 0);

  const std::string svg_str(svg1, static_cast<size_t>(n_svg1));
  CHECK(svg_str.find("<clipPath id=\"pvvec-sil\">") != std::string::npos);
  CHECK(svg_str.find("id=\"pvvec-patch-border\"") != std::string::npos);

  const uint8_t *pdf1 = nullptr;
  uint64_t n_pdf1 = 0;
  const uint8_t *pdf4 = nullptr;
  uint64_t n_pdf4 = 0;
  CHECK(pvvec_result_pdf_bytes(r1, &pdf1, &n_pdf1) == PVVEC_OK);
  CHECK(pvvec_result_pdf_bytes(r4, &pdf4, &n_pdf4) == PVVEC_OK);
  CHECK(n_pdf1 > 500);
  CHECK(n_pdf1 == n_pdf4);
  CHECK(std::memcmp(pdf1, pdf4, static_cast<size_t>(n_pdf1)) == 0);
  CHECK(std::memcmp(pdf1, "%PDF-1.4\n", 9) == 0);

  pvvec_summary sum{};
  CHECK(pvvec_result_summary(r1, &sum) == PVVEC_OK);
  CHECK(sum.n_bands == 11u);
  CHECK(sum.n_iso_rings > 0u);
  CHECK(sum.n_shade_bands > 0u);
  CHECK(sum.n_shade_rings > 0u);
  CHECK(sum.n_inactive_rings > 0u);
  CHECK(sum.n_silhouette_rings > 0u);

  for (uint32_t sb = 0; sb < sum.n_shade_bands; ++sb) {
    pvvec_band_info sbi{};
    CHECK(pvvec_result_shade_band_info(r1, sb, &sbi) == PVVEC_OK);
    CHECK(sbi.ring_count > 0u);
    CHECK(sbi.rgba[3] > 0u);
  }
  for (uint32_t sr = 0; sr < sum.n_shade_rings; ++sr) {
    const double *xy = nullptr;
    uint32_t nv = 0;
    CHECK(pvvec_result_shade_ring(r1, sr, &xy, &nv) == PVVEC_OK);
    CHECK(xy != nullptr && nv >= 3u);
  }

  std::vector<uint8_t> rgba_1(320 * 240 * 4, 0u);
  std::vector<uint8_t> rgba_4(320 * 240 * 4, 0u);
  CHECK(pvvec_result_render_rgba(r1, 320, 240, 0, 1, rgba_1.data()) == PVVEC_OK);
  CHECK(pvvec_result_render_rgba(r1, 320, 240, 0, 4, rgba_4.data()) == PVVEC_OK);
  CHECK(rgba_1 == rgba_4);

  for (uint32_t i = 0; i < sum.n_iso_rings; ++i) {
    const double *xy = nullptr;
    uint32_t nv = 0;
    CHECK(pvvec_result_iso_ring(r1, i, &xy, &nv) == PVVEC_OK);
    CHECK(xy != nullptr);
    CHECK(nv >= 3u);
  }
  CHECK(pvvec_result_iso_ring(r1, sum.n_iso_rings, &pts.data()[0] ? nullptr : nullptr, nullptr) ==
        PVVEC_E_INVALID);

  pvvec_result_free(r1);
  pvvec_result_free(r4);
}

void test_perspective_and_custom_cmap() {
  std::vector<double> pts;
  std::vector<int32_t> tris;
  std::vector<double> scalars;
  std::vector<uint8_t> mask;
  make_wavy_grid(24, 24, &pts, &tris, &scalars, &mask);

  pvvec_mesh_view mv{};
  mv.points = pts.data();
  mv.n_points = static_cast<uint64_t>(pts.size() / 3);
  mv.triangles = tris.data();
  mv.n_triangles = static_cast<uint64_t>(tris.size() / 3);
  mv.point_scalars = scalars.data();

  const uint8_t custom[12] = {20, 40, 200, 255, 240, 240, 240, 255, 200, 30, 30, 255};
  pvvec_options opts{};
  pvvec_options_init(&opts);
  opts.projection = PVVEC_PROJ_PERSPECTIVE;
  opts.fov_deg = 35.0;
  opts.n_bands = 3;
  opts.cmap = PVVEC_CMAP_CUSTOM;
  opts.custom_rgba = custom;
  opts.draw_mesh_edges = 1;
  opts.font_family = PVVEC_FONT_SERIF;

  pvvec_result *res = nullptr;
  CHECK(pvvec_render(&mv, &opts, &res) == PVVEC_OK);
  CHECK(res != nullptr);
  if (res != nullptr) {
    pvvec_band_info bi{};
    CHECK(pvvec_result_band_info(res, 2, &bi) == PVVEC_OK);
    CHECK(bi.rgba[0] == 200 && bi.rgba[1] == 30 && bi.rgba[2] == 30);
    pvvec_result_free(res);
  }
}

// Shaded colormap disk over a light backdrop: c = k_d * lut(s) + k_s, anti-aliased rim.
std::vector<uint8_t> make_shaded_disk(int w, int h, int cmap_id) {
  std::vector<uint8_t> img(static_cast<size_t>(w) * h * 4);
  const double cx = 0.5 * w;
  const double cy = 0.5 * h;
  const double rad = 0.37 * (w < h ? w : h);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const double dx = (x + 0.5 - cx) / rad;
      const double dy = (y + 0.5 - cy) / rad;
      const double r2 = dx * dx + dy * dy;
      const double cov = std::fmin(1.0, std::fmax(0.0, (rad + 0.75 - std::sqrt(r2) * rad) / 1.5));
      const double nz = std::sqrt(std::fmax(0.0, 1.0 - r2));
      const double ndl = std::fmax(0.0, -0.42 * dx - 0.38 * dy + 0.82 * nz);
      const double kd = 0.30 + 0.72 * ndl;
      const double ks = 0.36 * std::pow(ndl, 18.0);
      const double s = std::fmin(0.96, std::fmax(0.04, 0.50 + 0.34 * dx - 0.22 * dy));
      const double pos = s * (pvvec::kVecLutStops - 1);
      const int i0 = static_cast<int>(pos);
      const double f = pos - i0;
      const size_t o = 4 * (static_cast<size_t>(y) * w + x);
      for (int c = 0; c < 3; ++c) {
        const double m = ((1.0 - f) * pvvec::kVecLuts[cmap_id][i0][c] +
                          f * pvvec::kVecLuts[cmap_id][i0 + 1][c]) /
                         255.0;
        const double fg = std::fmin(1.0, kd * m + ks);
        const double v = cov * fg + (1.0 - cov) * 0.97;
        img[o + static_cast<size_t>(c)] = static_cast<uint8_t>(std::lround(v * 255.0));
      }
      img[o + 3] = 255;
    }
  }
  return img;
}

// Multi-part CAD-like image: flat parts, a shaded ramp, and a dark crease line.
std::vector<uint8_t> make_cad_parts(int w, int h) {
  std::vector<uint8_t> img(static_cast<size_t>(w) * h * 4, 245);
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const size_t o = 4 * (static_cast<size_t>(y) * w + x);
      const double r = std::hypot(x - 0.5 * w, y - 0.5 * h);
      double c[3] = {0.96, 0.96, 0.96};
      if (y > h / 5 && y < 4 * h / 5 && x > w / 8 && x < 7 * w / 8) {
        const double sh = 0.58 + 0.38 * (x - w / 8.0) / (0.75 * w);
        c[0] = 0.16 * sh;
        c[1] = 0.40 * sh;
        c[2] = 0.92 * sh;
      }
      if (r < 0.18 * h) c[0] = c[1] = c[2] = 0.80;
      if (std::fabs(r - 0.18 * h) < 0.8) c[0] = c[1] = c[2] = 0.08;
      for (int k = 0; k < 3; ++k)
        img[o + static_cast<size_t>(k)] = static_cast<uint8_t>(std::lround(c[k] * 255.0));
      img[o + 3] = 255;
    }
  }
  return img;
}

std::string vectorize_svg(const std::vector<uint8_t> &img, int w, int h,
                          const pvvec_vectorize_options *opts, pvvec_vectorize_summary *sum) {
  pvvec_vectorize_result *res = nullptr;
  CHECK(pvvec_vectorize_image(img.data(), w, h, opts, &res) == PVVEC_OK);
  if (res == nullptr) return std::string();
  CHECK(pvvec_vectorize_result_summary(res, sum) == PVVEC_OK);
  const char *data = nullptr;
  uint64_t size = 0;
  CHECK(pvvec_vectorize_result_svg_bytes(res, &data, &size) == PVVEC_OK);
  std::string svg(data, static_cast<size_t>(size));
  CHECK(pvvec_vectorize_result_write_svg_file(res, "/nonexistent-dir/x.svg") == PVVEC_E_IO);
  pvvec_vectorize_result_free(res);
  return svg;
}

void test_vectorize_invalid_inputs() {
  CHECK(pvvec_vectorize_options_init(nullptr) == PVVEC_E_INVALID);
  pvvec_vectorize_options o;
  CHECK(pvvec_vectorize_options_init(&o) == PVVEC_OK);
  CHECK(o.mode == PVVEC_VECTORIZE_AUTO && o.cmap == PVVEC_CMAP_AUTO && o.n_bands == 16);
  std::vector<uint8_t> img(16 * 16 * 4, 128);
  pvvec_vectorize_result *res = nullptr;
  CHECK(pvvec_vectorize_image(nullptr, 16, 16, &o, &res) == PVVEC_E_INVALID);
  CHECK(pvvec_vectorize_image(img.data(), 0, 16, &o, &res) == PVVEC_E_INVALID);
  CHECK(pvvec_vectorize_image(img.data(), 16, 16, &o, nullptr) == PVVEC_E_INVALID);
  pvvec_vectorize_options bad = o;
  bad.mode = 7;
  CHECK(pvvec_vectorize_image(img.data(), 16, 16, &bad, &res) == PVVEC_E_INVALID);
  bad = o;
  bad.cmap = 50;
  CHECK(pvvec_vectorize_image(img.data(), 16, 16, &bad, &res) == PVVEC_E_INVALID);
  bad = o;
  bad.cmap = PVVEC_CMAP_CUSTOM;  // custom without a LUT
  CHECK(pvvec_vectorize_image(img.data(), 16, 16, &bad, &res) == PVVEC_E_INVALID);
  bad = o;
  bad.n_bands = 1;
  CHECK(pvvec_vectorize_image(img.data(), 16, 16, &bad, &res) == PVVEC_E_INVALID);
  CHECK(res == nullptr);

  pvvec_unmix_result *um = nullptr;
  CHECK(pvvec_unmix_colormap(nullptr, 16, 16, PVVEC_CMAP_AUTO, nullptr, 0, 1, &um) ==
        PVVEC_E_INVALID);
  CHECK(um == nullptr);
  CHECK(pvvec_unmix_result_info(nullptr, nullptr, nullptr) == PVVEC_E_INVALID);
  pvvec_vectorize_result_free(nullptr);
  pvvec_unmix_result_free(nullptr);

  // A uniform 8x8 image is degenerate but must still produce a valid document.
  pvvec_vectorize_summary sum{};
  const std::string svg = vectorize_svg(std::vector<uint8_t>(8 * 8 * 4, 200), 8, 8, nullptr, &sum);
  CHECK(svg.rfind("<?xml", 0) == 0);
  CHECK(svg.find("</svg>") != std::string::npos);
}

void test_unmix_and_vectorize_colormap() {
  const int w = 150;
  const int h = 120;
  for (int cmap : {PVVEC_CMAP_TURBO, PVVEC_CMAP_JET}) {
    const auto img = make_shaded_disk(w, h, cmap);
    pvvec_unmix_result *um = nullptr;
    CHECK(pvvec_unmix_colormap(img.data(), w, h, PVVEC_CMAP_AUTO, nullptr, 0, 1, &um) == PVVEC_OK);
    int32_t used = -9;
    double rmse = 1.0;
    CHECK(pvvec_unmix_result_info(um, &used, &rmse) == PVVEC_OK);
    CHECK(used == cmap);
    CHECK(rmse < 0.03);
    const float *s = nullptr;
    const float *a = nullptr;
    CHECK(pvvec_unmix_result_field(um, PVVEC_UNMIX_SCALAR, &s) == PVVEC_OK);
    CHECK(pvvec_unmix_result_field(um, PVVEC_UNMIX_ALPHA, &a) == PVVEC_OK);
    CHECK(pvvec_unmix_result_field(um, 9, &s) == PVVEC_E_RANGE);
    // Recovered scalar tracks the ground-truth ramp: right side high, left side low.
    const float left = s[static_cast<size_t>(h / 2) * w + w / 2 - 30];
    const float right = s[static_cast<size_t>(h / 2) * w + w / 2 + 30];
    CHECK(right - left > 0.3f);
    CHECK(a[0] < 0.5f && a[static_cast<size_t>(h / 2) * w + w / 2] > 0.5f);
    pvvec_unmix_result_free(um);

    pvvec_vectorize_summary sum{};
    const std::string svg = vectorize_svg(img, w, h, nullptr, &sum);
    CHECK(sum.mode_used == PVVEC_VECTORIZE_COLORMAP);
    CHECK(sum.cmap_used == cmap);
    CHECK(sum.n_regions >= 8u);
    CHECK(sum.width_px == w && sum.height_px == h);
    CHECK(svg.find("clipPath id=\"pvvec-r2v-sil\"") != std::string::npos);
    CHECK(svg.find("<image") == std::string::npos);
    pvvec_vectorize_summary sum2{};
    CHECK(vectorize_svg(img, w, h, nullptr, &sum2) == svg);  // byte-deterministic
  }

  // Portrait framing must keep the full width inside the contouring viewport.
  const auto tall = make_shaded_disk(90, 200, PVVEC_CMAP_VIRIDIS);
  pvvec_vectorize_options o;
  pvvec_vectorize_options_init(&o);
  o.mode = PVVEC_VECTORIZE_COLORMAP;
  o.cmap = PVVEC_CMAP_VIRIDIS;
  pvvec_vectorize_summary sum{};
  const std::string svg = vectorize_svg(tall, 90, 200, &o, &sum);
  CHECK(sum.mode_used == PVVEC_VECTORIZE_COLORMAP && sum.cmap_used == PVVEC_CMAP_VIRIDIS);
  CHECK(sum.n_regions > 0u);
}

void test_vectorize_cad_mode() {
  const int w = 160;
  const int h = 128;
  const auto img = make_cad_parts(w, h);
  pvvec_vectorize_summary sum{};
  const std::string svg = vectorize_svg(img, w, h, nullptr, &sum);
  CHECK(sum.mode_used == PVVEC_VECTORIZE_CAD);
  CHECK(sum.cmap_used == -1);
  CHECK(sum.n_regions >= 2u);  // gradient plate + steel disc; the dark ring becomes a crease stroke
  CHECK(svg.find("<linearGradient") != std::string::npos);
  CHECK(svg.find("stroke=\"#18181b\"") != std::string::npos);  // crease strokes on by default
  CHECK(svg.find("<image") == std::string::npos);
}

}  // namespace

int main() {
  test_abi_and_invalid_inputs();
  test_render_svg_pdf_and_determinism();
  test_perspective_and_custom_cmap();
  test_vectorize_invalid_inputs();
  test_unmix_and_vectorize_colormap();
  test_vectorize_cad_mode();

  if (g_failures == 0) {
    std::printf("All pvvec C++ tests passed.\n");
    return 0;
  }
  std::fprintf(stderr, "%d C++ test failure(s).\n", g_failures);
  return 1;
}
