/* pvvec_cli -- standalone CLI for conformance, parity, and WebAssembly checks.
 *
 * Modes:
 *   pvvec_cli demo [OUT.svg] [OUT.pdf] [THREADS]
 *     Build a deterministic procedural 3D twisted torus mesh, render it through
 *     pvvec, print summary metrics + FNV-1a hashes of SVG and PDF bytes, and
 *     optionally write the SVG and PDF files.
 *
 *   pvvec_cli raw IN.bin [OUT.svg] [OUT.pdf] [THREADS]
 *     Read a raw binary mesh fixture:
 *       magic[8] = "PVVECM01", uint64 n_points, uint64 n_triangles,
 *       uint8 has_point_scalars, uint8 has_tri_mask, uint16 n_bands, int32 cmap,
 *       double points[n_points * 3], int32 triangles[n_triangles * 3],
 *       optional double point_scalars[n_points], optional uint8 tri_mask[n_triangles]
 *     Render and emit deterministic summary + FNV-1a hashes.
 */

#include <pvvec/pvvec.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

uint64_t fnv1a_64(const void *data, size_t len) {
  const auto *bytes = static_cast<const uint8_t *>(data);
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(bytes[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

void build_demo_torus(std::vector<double> *pts, std::vector<int32_t> *tris,
                      std::vector<double> *scalars) {
  const int nu = 72;
  const int nv = 32;
  const double R = 2.2;
  const double r0 = 0.72;
  constexpr double kTwoPi = 6.28318530717958647692;

  pts->resize(static_cast<size_t>(nu * nv * 3));
  scalars->resize(static_cast<size_t>(nu * nv));
  tris->clear();
  tris->reserve(static_cast<size_t>(nu * nv * 6));

  for (int iu = 0; iu < nu; ++iu) {
    const double u = kTwoPi * static_cast<double>(iu) / static_cast<double>(nu);
    for (int iv = 0; iv < nv; ++iv) {
      const double v = kTwoPi * static_cast<double>(iv) / static_cast<double>(nv);
      const double ripple = 1.0 + 0.18 * std::cos(3.0 * u + 2.0 * v);
      const double r = r0 * ripple;
      const double x = (R + r * std::cos(v)) * std::cos(u);
      const double y = (R + r * std::cos(v)) * std::sin(u);
      const double z = r * std::sin(v) + 0.25 * std::sin(2.0 * u);
      const size_t idx = static_cast<size_t>(iu * nv + iv);
      (*pts)[3 * idx + 0] = static_cast<double>(static_cast<float>(x));
      (*pts)[3 * idx + 1] = static_cast<double>(static_cast<float>(y));
      (*pts)[3 * idx + 2] = static_cast<double>(static_cast<float>(z));
      (*scalars)[idx] =
          static_cast<double>(static_cast<float>(std::cos(2.0 * u) * std::sin(v) + 0.65 * z));
    }
  }

  for (int iu = 0; iu < nu; ++iu) {
    const int iu1 = (iu + 1) % nu;
    for (int iv = 0; iv < nv; ++iv) {
      const int iv1 = (iv + 1) % nv;
      const int32_t p00 = iu * nv + iv;
      const int32_t p10 = iu1 * nv + iv;
      const int32_t p11 = iu1 * nv + iv1;
      const int32_t p01 = iu * nv + iv1;
      tris->push_back(p00);
      tris->push_back(p10);
      tris->push_back(p11);
      tris->push_back(p00);
      tris->push_back(p11);
      tris->push_back(p01);
    }
  }
}

bool read_exact(std::FILE *fp, void *dst, size_t nbytes) {
  return nbytes == 0 || std::fread(dst, 1, nbytes, fp) == nbytes;
}

}  // namespace

int main(int argc, char **argv) {
  if (pvvec_abi_version() != PVVEC_ABI_VERSION) {
    std::fprintf(stderr, "ABI mismatch: header=%u runtime=%u\n",
                 static_cast<unsigned>(PVVEC_ABI_VERSION), pvvec_abi_version());
    return 2;
  }
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s demo|raw [args...]\n", argv[0]);
    return 2;
  }

  const std::string mode = argv[1];
  std::vector<double> pts;
  std::vector<int32_t> tris;
  std::vector<double> scalars;
  std::vector<uint8_t> mask;

  pvvec_options opts{};
  pvvec_options_init(&opts);

  const char *svg_out = nullptr;
  const char *pdf_out = nullptr;

  if (mode == "demo") {
    build_demo_torus(&pts, &tris, &scalars);
    opts.n_bands = 11;
    opts.cmap = PVVEC_CMAP_JET;
    opts.title = "Twisted Torus Mode";
    opts.scalar_bar_title = "u_z";
    if (argc >= 3 && std::strcmp(argv[2], "-") != 0) svg_out = argv[2];
    if (argc >= 4 && std::strcmp(argv[3], "-") != 0) pdf_out = argv[3];
    if (argc >= 5) opts.n_threads = std::atoi(argv[4]);
  } else if (mode == "raw") {
    if (argc < 3) {
      std::fprintf(stderr, "usage: %s raw IN.bin [OUT.svg] [OUT.pdf] [THREADS]\n", argv[0]);
      return 2;
    }
    std::FILE *fp = std::fopen(argv[2], "rb");
    if (fp == nullptr) {
      std::fprintf(stderr, "could not open %s\n", argv[2]);
      return 1;
    }
    char magic[8];
    uint64_t np = 0;
    uint64_t nt = 0;
    uint8_t has_ps = 0;
    uint8_t has_tm = 0;
    uint16_t nbands = 12;
    int32_t cmap = 0;
    const bool hdr_ok = read_exact(fp, magic, 8) && std::memcmp(magic, "PVVECM01", 8) == 0 &&
                        read_exact(fp, &np, sizeof(np)) && read_exact(fp, &nt, sizeof(nt)) &&
                        read_exact(fp, &has_ps, 1) && read_exact(fp, &has_tm, 1) &&
                        read_exact(fp, &nbands, sizeof(nbands)) &&
                        read_exact(fp, &cmap, sizeof(cmap));
    if (!hdr_ok || np > 50000000ULL || nt > 100000000ULL) {
      std::fclose(fp);
      std::fprintf(stderr, "invalid raw fixture header\n");
      return 1;
    }
    pts.resize(static_cast<size_t>(np * 3));
    tris.resize(static_cast<size_t>(nt * 3));
    bool body_ok = read_exact(fp, pts.data(), pts.size() * sizeof(double)) &&
                   read_exact(fp, tris.data(), tris.size() * sizeof(int32_t));
    if (body_ok && has_ps != 0) {
      scalars.resize(static_cast<size_t>(np));
      body_ok = read_exact(fp, scalars.data(), scalars.size() * sizeof(double));
    }
    if (body_ok && has_tm != 0) {
      mask.resize(static_cast<size_t>(nt));
      body_ok = read_exact(fp, mask.data(), mask.size());
    }
    std::fclose(fp);
    if (!body_ok) {
      std::fprintf(stderr, "truncated raw fixture\n");
      return 1;
    }
    opts.n_bands = static_cast<int32_t>(nbands);
    opts.cmap = cmap;
    if (argc >= 4 && std::strcmp(argv[3], "-") != 0) svg_out = argv[3];
    if (argc >= 5 && std::strcmp(argv[4], "-") != 0) pdf_out = argv[4];
    if (argc >= 6) opts.n_threads = std::atoi(argv[5]);
  } else {
    std::fprintf(stderr, "unknown mode: %s\n", mode.c_str());
    return 2;
  }

  pvvec_mesh_view view{};
  view.points = pts.data();
  view.n_points = static_cast<uint64_t>(pts.size() / 3);
  view.triangles = tris.data();
  view.n_triangles = static_cast<uint64_t>(tris.size() / 3);
  view.point_scalars = scalars.empty() ? nullptr : scalars.data();
  view.tri_scalars = nullptr;
  view.tri_mask = mask.empty() ? nullptr : mask.data();

  pvvec_result *res = nullptr;
  pvvec_status st = pvvec_render(&view, &opts, &res);
  if (st != PVVEC_OK) {
    std::fprintf(stderr, "render failed: %s\n", pvvec_status_message(st));
    return 1;
  }

  pvvec_summary sum{};
  pvvec_result_summary(res, &sum);

  const char *svg_bytes = nullptr;
  uint64_t svg_size = 0;
  pvvec_result_svg_bytes(res, &svg_bytes, &svg_size);

  const uint8_t *pdf_bytes = nullptr;
  uint64_t pdf_size = 0;
  pvvec_result_pdf_bytes(res, &pdf_bytes, &pdf_size);

  if (svg_out != nullptr) {
    st = pvvec_result_write_svg_file(res, svg_out);
    if (st != PVVEC_OK) {
      std::fprintf(stderr, "write svg failed: %s\n", pvvec_status_message(st));
      pvvec_result_free(res);
      return 1;
    }
  }
  if (pdf_out != nullptr) {
    st = pvvec_result_write_pdf_file(res, pdf_out);
    if (st != PVVEC_OK) {
      std::fprintf(stderr, "write pdf failed: %s\n", pvvec_status_message(st));
      pvvec_result_free(res);
      return 1;
    }
  }

  const uint64_t svg_hash = fnv1a_64(svg_bytes, static_cast<size_t>(svg_size));
  const uint64_t pdf_hash = fnv1a_64(pdf_bytes, static_cast<size_t>(pdf_size));

  std::printf(
      "bands=%u iso_rings=%u sil_rings=%u vis_tris=%llu out_verts=%llu "
      "svg_bytes=%llu svg_fnv1a=%016llx pdf_bytes=%llu pdf_fnv1a=%016llx\n",
      sum.n_bands, sum.n_iso_rings, sum.n_silhouette_rings,
      static_cast<unsigned long long>(sum.n_visible_triangles),
      static_cast<unsigned long long>(sum.total_output_vertices),
      static_cast<unsigned long long>(svg_size), static_cast<unsigned long long>(svg_hash),
      static_cast<unsigned long long>(pdf_size), static_cast<unsigned long long>(pdf_hash));

  pvvec_result_free(res);
  return 0;
}
