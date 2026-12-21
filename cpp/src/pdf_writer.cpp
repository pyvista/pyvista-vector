#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "detail.h"

namespace pvvec {
namespace {

void append_pdf_num(std::string *out, double val, int decimals) {
  if (!std::isfinite(val)) val = 0.0;
  if (std::abs(val) < 1e-9) val = 0.0;
  char buf[64];
  const int dec = std::clamp(decimals, 1, 6);
  std::snprintf(buf, sizeof(buf), "%.*f", dec, val);
  char *dot = std::strchr(buf, '.');
  if (dot != nullptr) {
    char *end = buf + std::strlen(buf) - 1;
    while (end > dot && *end == '0') *end-- = '\0';
    if (end == dot) *end = '\0';
  }
  if (std::strcmp(buf, "-0") == 0) {
    out->push_back('0');
  } else {
    out->append(buf);
  }
}

std::string pdf_escape_text(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (unsigned char c : s) {
    if (c == '(' || c == ')' || c == '\\') {
      out.push_back('\\');
      out.push_back(static_cast<char>(c));
    } else if (c >= 32 && c <= 126) {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('?');
    }
  }
  return out;
}

void pdf_font_names(int32_t family, const char **regular, const char **bold) {
  switch (family) {
    case PVVEC_FONT_SERIF:
      *regular = "/Times-Roman";
      *bold = "/Times-Bold";
      break;
    case PVVEC_FONT_MONO:
      *regular = "/Courier";
      *bold = "/Courier-Bold";
      break;
    default:
      *regular = "/Helvetica";
      *bold = "/Helvetica-Bold";
      break;
  }
}

void append_rgb_ops(std::string *out, const std::array<uint8_t, 4> &c, bool stroke) {
  append_pdf_num(out, static_cast<double>(c[0]) / 255.0, 4);
  out->push_back(' ');
  append_pdf_num(out, static_cast<double>(c[1]) / 255.0, 4);
  out->push_back(' ');
  append_pdf_num(out, static_cast<double>(c[2]) / 255.0, 4);
  out->append(stroke ? " RG\n" : " rg\n");
}

void append_rings_pdf(std::string *out, const std::vector<Ring2D> &rings, size_t first,
                      size_t count, int dec) {
  for (size_t r = first; r < first + count && r < rings.size(); ++r) {
    const auto &xy = rings[r].xy;
    if (xy.size() < 6) continue;
    append_pdf_num(out, xy[0], dec);
    out->push_back(' ');
    append_pdf_num(out, xy[1], dec);
    out->append(" m\n");
    for (size_t i = 2; i < xy.size(); i += 2) {
      append_pdf_num(out, xy[i], dec);
      out->push_back(' ');
      append_pdf_num(out, xy[i + 1], dec);
      out->append(" l\n");
    }
    out->append("h\n");
  }
}

void append_polylines_pdf(std::string *out, const std::vector<Polyline2D> &lines, int dec) {
  for (const auto &ln : lines) {
    const auto &xy = ln.xy;
    if (xy.size() < 4) continue;
    append_pdf_num(out, xy[0], dec);
    out->push_back(' ');
    append_pdf_num(out, xy[1], dec);
    out->append(" m\n");
    for (size_t i = 2; i < xy.size(); i += 2) {
      append_pdf_num(out, xy[i], dec);
      out->push_back(' ');
      append_pdf_num(out, xy[i + 1], dec);
      out->append(" l\n");
    }
  }
}

}  // namespace

std::vector<uint8_t> serialize_pdf(const pvvec_result &res) {
  const double W_pt = res.layout.width_pt;
  const double H_pt = res.layout.height_pt;
  const int dec = std::clamp(res.opts.decimals, 1, 6);

  std::string cs;
  cs.reserve(65536);

  // Round line caps and joins globally.
  cs.append("1 J 1 j\n");

  const std::array<uint8_t, 4> bg = {
      res.opts.background_rgba[0],
      res.opts.background_rgba[1],
      res.opts.background_rgba[2],
      res.opts.background_rgba[3],
  };
  if (bg[3] > 0) {
    cs.append("q\n");
    append_rgb_ops(&cs, bg, false);
    cs.append("0 0 ");
    append_pdf_num(&cs, W_pt, 2);
    cs.push_back(' ');
    append_pdf_num(&cs, H_pt, 2);
    cs.append(" re f\nQ\n");
  }

  for (size_t i = 0; i <= res.underlays.size(); ++i) {
    const auto &actor = res.layer(i);
    const std::string key = "GS" + std::to_string(i) + "_";
    cs.append("q\n/" + key + "actor gs\n");
    // Clipped iso-bands + isolines.
    cs.append("q\n");
    if (!actor.silhouette_rings.empty()) {
      append_rings_pdf(&cs, actor.silhouette_rings, 0, actor.silhouette_rings.size(), dec);
      cs.append("W* n\n");
    }

    if (!actor.inactive_rings.empty()) {
      const std::array<uint8_t, 4> ic = {
          actor.opts.inactive_fill_rgba[0],
          actor.opts.inactive_fill_rgba[1],
          actor.opts.inactive_fill_rgba[2],
          actor.opts.inactive_fill_rgba[3],
      };
      append_rgb_ops(&cs, ic, false);
      append_rgb_ops(&cs, ic, true);
      cs.append("0.2 w\n");
      append_rings_pdf(&cs, actor.inactive_rings, 0, actor.inactive_rings.size(), dec);
      cs.append("B*\n");
    }

    cs.append("0.18 w\n");
    for (const auto &b : actor.bands) {
      if (b.ring_count == 0) continue;
      append_rgb_ops(&cs, b.rgba, false);
      append_rgb_ops(&cs, b.rgba, true);
      append_rings_pdf(&cs, actor.iso_rings, b.first_ring, b.ring_count, dec);
      cs.append("B*\n");
    }

    for (size_t sbi = 0; sbi < actor.shade_bands.size(); ++sbi) {
      const auto &sb = actor.shade_bands[sbi];
      if (sb.ring_count == 0 || sb.rgba[3] == 0) continue;
      cs.append("q\n/" + key + "sh");
      cs.append(std::to_string(sbi));
      cs.append(" gs\n");
      append_rgb_ops(&cs, sb.rgba, false);
      append_rings_pdf(&cs, actor.shade_rings, sb.first_ring, sb.ring_count, dec);
      cs.append("f*\nQ\n");
    }

    const auto &isolines = actor.polylines[PVVEC_LINE_ISOLINE];
    if (actor.opts.draw_isolines != 0 && !isolines.empty()) {
      cs.append("q\n/" + key + "iso gs\n0 0 0 RG\n");
      append_pdf_num(&cs, actor.opts.isoline_width_pt, 2);
      cs.append(" w\n");
      append_polylines_pdf(&cs, isolines, dec);
      cs.append("S\nQ\n");
    }
    cs.append("Q\n");

    const auto &wire = actor.polylines[PVVEC_LINE_MESH_EDGE];
    if (actor.opts.draw_mesh_edges != 0 && !wire.empty()) {
      cs.append("q\n/" + key + "wire gs\n0.07 0.07 0.07 RG\n");
      append_pdf_num(&cs, actor.opts.mesh_edge_width_pt, 2);
      cs.append(" w\n");
      append_polylines_pdf(&cs, wire, dec);
      cs.append("S\nQ\n");
    }

    const auto &patch_ln = actor.polylines[PVVEC_LINE_PATCH_BORDER];
    if (actor.opts.draw_patch_border != 0 && !patch_ln.empty()) {
      cs.append("q\n[2.4 1.8] 0 d\n0.07 0.07 0.07 RG\n");
      append_pdf_num(&cs, actor.opts.patch_border_width_pt, 2);
      cs.append(" w\n");
      append_polylines_pdf(&cs, patch_ln, dec);
      cs.append("S\nQ\n");
    }

    const auto &creases = actor.polylines[PVVEC_LINE_CREASE];
    if (actor.opts.draw_creases != 0 && !creases.empty()) {
      cs.append("q\n/" + key + "crease gs\n0.07 0.07 0.07 RG\n");
      append_pdf_num(&cs, actor.opts.crease_width_pt, 2);
      cs.append(" w\n");
      append_polylines_pdf(&cs, creases, dec);
      cs.append("S\nQ\n");
    }

    const auto &sil_ln = actor.polylines[PVVEC_LINE_SILHOUETTE];
    if (actor.opts.draw_silhouette != 0 && !sil_ln.empty()) {
      cs.append("q\n0 0 0 RG\n");
      append_pdf_num(&cs, actor.opts.silhouette_width_pt, 2);
      cs.append(" w\n");
      append_polylines_pdf(&cs, sil_ln, dec);
      cs.append("S\nQ\n");
    }

    cs.append("Q\n");
  }

  // Scalar bar + Helvetica labels.
  if (res.layout.has_cbar && !res.bands.empty()) {
    const double x0 = res.layout.cbar_x0;
    const double x1 = res.layout.cbar_x1;
    const double y0 = res.layout.cbar_y0;
    const double y1 = res.layout.cbar_y1;
    const double cw = x1 - x0;
    const double ch = y1 - y0;
    const size_t nb = res.bands.size();

    cs.append("q\n");
    for (size_t b = 0; b < nb; ++b) {
      const double by0 = y0 + (static_cast<double>(b) / static_cast<double>(nb)) * ch;
      const double by1 = y0 + (static_cast<double>(b + 1) / static_cast<double>(nb)) * ch;
      append_rgb_ops(&cs, res.bands[b].rgba, false);
      append_pdf_num(&cs, x0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, by0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, cw, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, by1 - by0 + 0.15, 2);
      cs.append(" re f\n");
    }
    cs.append("0 0 0 RG 0.6 w\n");
    append_pdf_num(&cs, x0, 2);
    cs.push_back(' ');
    append_pdf_num(&cs, y0, 2);
    cs.push_back(' ');
    append_pdf_num(&cs, cw, 2);
    cs.push_back(' ');
    append_pdf_num(&cs, ch, 2);
    cs.append(" re S\n");

    const int n_ticks = 5;
    const CbarScale sc = compute_cbar_scale(res.clim_min, res.clim_max);
    for (int t = 0; t <= n_ticks; ++t) {
      const double frac = static_cast<double>(t) / static_cast<double>(n_ticks);
      const double ty = y0 + frac * ch;
      const double val = res.clim_min + frac * (res.clim_max - res.clim_min);

      append_pdf_num(&cs, x1, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, ty, 2);
      cs.append(" m ");
      append_pdf_num(&cs, x1 + 3.0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, ty, 2);
      cs.append(" l S\n");

      cs.append("BT /F1 8.2 Tf 0 0 0 rg ");
      append_pdf_num(&cs, x1 + 5.0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, ty - 2.6, 2);
      cs.append(" Td (");
      cs.append(pdf_escape_text(format_scaled_tick(val, sc)));
      cs.append(") Tj ET\n");
    }

    double header_y = y1 + 10.5;
    if (sc.exp10 != 0) {
      cs.append("BT /F1 8 Tf 0 0 0 rg ");
      append_pdf_num(&cs, x0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, header_y, 2);
      cs.append(" Td (x10) Tj /F1 6 Tf 0 3.2 Td (");
      cs.append(std::to_string(sc.exp10));
      cs.append(") Tj ET\n");
      header_y += 11.5;
    }

    if (!res.cbar_title_str.empty()) {
      cs.append("BT /F2 8.5 Tf 0 0 0 rg ");
      append_pdf_num(&cs, x0, 2);
      cs.push_back(' ');
      append_pdf_num(&cs, std::min(H_pt - 10.0, header_y), 2);
      cs.append(" Td (");
      cs.append(pdf_escape_text(res.cbar_title_str));
      cs.append(") Tj ET\n");
    }
    cs.append("Q\n");
  }

  if (res.layout.has_title && !res.title_str.empty()) {
    // Approximate centered position using average Helvetica-Bold 11pt width (~0.56 em/char).
    const double approx_w = static_cast<double>(res.title_str.size()) * 11.0 * 0.52;
    const double tx = std::max(res.layout.plot_x0,
                               0.5 * (res.layout.plot_x0 + res.layout.plot_x1) - 0.5 * approx_w);
    const double ty = std::min(H_pt - 14.0, res.layout.plot_y1 + 6.0);
    cs.append("BT /F2 11 Tf 0 0 0 rg ");
    append_pdf_num(&cs, tx, 2);
    cs.push_back(' ');
    append_pdf_num(&cs, ty, 2);
    cs.append(" Td (");
    cs.append(pdf_escape_text(res.title_str));
    cs.append(") Tj ET\n");
  }

  // Assemble PDF 1.4 object table with exact byte offsets.
  std::string pdf;
  pdf.reserve(cs.size() + 2048);
  pdf.append("%PDF-1.4\n%\xE2\xE3\xCF\xD3\n");

  std::vector<size_t> offsets(8, 0);
  auto begin_obj = [&](int id) {
    offsets[static_cast<size_t>(id)] = pdf.size();
    pdf.append(std::to_string(id) + " 0 obj\n");
  };
  auto end_obj = [&]() { pdf.append("endobj\n"); };

  begin_obj(1);
  pdf.append("<< /Type /Catalog /Pages 2 0 R >>\n");
  end_obj();

  begin_obj(2);
  pdf.append("<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n");
  end_obj();

  begin_obj(3);
  pdf.append("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 ");
  append_pdf_num(&pdf, W_pt, 2);
  pdf.push_back(' ');
  append_pdf_num(&pdf, H_pt, 2);
  pdf.append(
      "] /Resources << /Font << /F1 5 0 R /F2 6 0 R >> /ExtGState 7 0 R >> /Contents 4 0 R >>\n");
  end_obj();

  begin_obj(4);
  pdf.append("<< /Length " + std::to_string(cs.size()) + " >>\nstream\n");
  pdf.append(cs);
  pdf.append("endstream\n");
  end_obj();

  const char *font_reg = "/Helvetica";
  const char *font_bold = "/Helvetica-Bold";
  pdf_font_names(res.opts.font_family, &font_reg, &font_bold);

  begin_obj(5);
  pdf.append("<< /Type /Font /Subtype /Type1 /BaseFont ");
  pdf.append(font_reg);
  pdf.append(" >>\n");
  end_obj();

  begin_obj(6);
  pdf.append("<< /Type /Font /Subtype /Type1 /BaseFont ");
  pdf.append(font_bold);
  pdf.append(" >>\n");
  end_obj();

  begin_obj(7);
  pdf.append("<<");
  for (size_t i = 0; i <= res.underlays.size(); ++i) {
    const auto &actor = res.layer(i);
    const std::string key = " /GS" + std::to_string(i) + "_";
    auto state = [&](const std::string &name, double alpha) {
      pdf.append(key + name + " << /Type /ExtGState /CA ");
      append_pdf_num(&pdf, actor.opacity * std::clamp(alpha, 0.0, 1.0), 6);
      pdf.append(" /ca ");
      append_pdf_num(&pdf, actor.opacity * std::clamp(alpha, 0.0, 1.0), 6);
      pdf.append(" >>");
    };
    state("actor", 1.0);
    state("iso", actor.opts.isoline_opacity);
    state("wire", actor.opts.mesh_edge_opacity);
    state("crease", 0.78);
    for (size_t j = 0; j < actor.shade_bands.size(); ++j)
      state("sh" + std::to_string(j), actor.shade_bands[j].rgba[3] / 255.0);
  }
  pdf.append(" >>\n");
  end_obj();

  const size_t xref_offset = pdf.size();
  pdf.append("xref\n0 8\n");
  pdf.append("0000000000 65535 f \n");
  for (int id = 1; id <= 7; ++id) {
    char row[32];
    std::snprintf(row, sizeof(row), "%010zu 00000 n \n", offsets[static_cast<size_t>(id)]);
    pdf.append(row);
  }
  pdf.append("trailer\n<< /Size 8 /Root 1 0 R >>\nstartxref\n");
  pdf.append(std::to_string(xref_offset));
  pdf.append("\n%%EOF\n");

  return std::vector<uint8_t>(pdf.begin(), pdf.end());
}

}  // namespace pvvec
