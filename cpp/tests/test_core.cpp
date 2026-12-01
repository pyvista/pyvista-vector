#include <pvvec/pvvec.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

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

}  // namespace

int main() {
  test_abi_and_invalid_inputs();
  test_render_svg_pdf_and_determinism();
  test_perspective_and_custom_cmap();

  if (g_failures == 0) {
    std::printf("All pvvec C++ tests passed.\n");
    return 0;
  }
  std::fprintf(stderr, "%d C++ test failure(s).\n", g_failures);
  return 1;
}
