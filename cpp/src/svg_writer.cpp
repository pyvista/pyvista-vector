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

void append_num(std::string *out, double val, int decimals) {
  if (!std::isfinite(val)) val = 0.0;
  if (std::abs(val) < 1e-9) val = 0.0;
  char buf[64];
  const int dec = std::clamp(decimals, 1, 6);
  std::snprintf(buf, sizeof(buf), "%.*f", dec, val);
  // Trim trailing zeros after decimal point for compact SVG files.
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

std::string hex_rgb(const std::array<uint8_t, 4> &c) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "#%02x%02x%02x", c[0], c[1], c[2]);
  return std::string(buf);
}

std::string xml_escape(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  for (char ch : s) {
    switch (ch) {
      case '&':
        out.append("&amp;");
        break;
      case '<':
        out.append("&lt;");
        break;
      case '>':
        out.append("&gt;");
        break;
      case '"':
        out.append("&quot;");
        break;
      default:
        out.push_back(ch);
        break;
    }
  }
  return out;
}

const char *svg_font_css(int32_t family) {
  switch (family) {
    case PVVEC_FONT_SERIF:
      return "DejaVu Serif, Liberation Serif, Georgia, Times New Roman, serif";
    case PVVEC_FONT_MONO:
      return "DejaVu Sans Mono, Liberation Mono, Menlo, Consolas, monospace";
    default:
      return "system-ui, -apple-system, Segoe UI, Roboto, DejaVu Sans, Liberation Sans, Arial, "
             "sans-serif";
  }
}

void append_rings_svg_d(std::string *out, const std::vector<Ring2D> &rings, size_t first,
                        size_t count, double H_pt, int dec) {
  for (size_t r = first; r < first + count && r < rings.size(); ++r) {
    const auto &xy = rings[r].xy;
    if (xy.size() < 6) continue;
    out->push_back('M');
    append_num(out, xy[0], dec);
    out->push_back(' ');
    append_num(out, H_pt - xy[1], dec);
    for (size_t i = 2; i < xy.size(); i += 2) {
      out->push_back('L');
      append_num(out, xy[i], dec);
      out->push_back(' ');
      append_num(out, H_pt - xy[i + 1], dec);
    }
    out->push_back('Z');
  }
}

void append_polylines_svg_d(std::string *out, const std::vector<Polyline2D> &lines, double H_pt,
                            int dec) {
  for (const auto &ln : lines) {
    const auto &xy = ln.xy;
    if (xy.size() < 4) continue;
    out->push_back('M');
    append_num(out, xy[0], dec);
    out->push_back(' ');
    append_num(out, H_pt - xy[1], dec);
    for (size_t i = 2; i < xy.size(); i += 2) {
      out->push_back('L');
      append_num(out, xy[i], dec);
      out->push_back(' ');
      append_num(out, H_pt - xy[i + 1], dec);
    }
  }
}

}  // namespace

std::string serialize_svg(const pvvec_result &res) {
  const double W_pt = res.layout.width_pt;
  const double H_pt = res.layout.height_pt;
  const int dec = std::clamp(res.opts.decimals, 1, 6);

  std::string svg;
  svg.reserve(65536);

  svg.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
  svg.append("<svg xmlns=\"http://www.w3.org/2000/svg\" version=\"1.1\" width=\"");
  append_num(&svg, W_pt, 2);
  svg.append("pt\" height=\"");
  append_num(&svg, H_pt, 2);
  svg.append("pt\" viewBox=\"0 0 ");
  append_num(&svg, W_pt, 2);
  svg.push_back(' ');
  append_num(&svg, H_pt, 2);
  svg.append("\" text-rendering=\"geometricPrecision\" shape-rendering=\"geometricPrecision\">\n");

  // Optional canvas background.
  const std::array<uint8_t, 4> bg = {
      res.opts.background_rgba[0],
      res.opts.background_rgba[1],
      res.opts.background_rgba[2],
      res.opts.background_rgba[3],
  };
  if (bg[3] > 0) {
    svg.append("  <rect x=\"0\" y=\"0\" width=\"");
    append_num(&svg, W_pt, 2);
    svg.append("\" height=\"");
    append_num(&svg, H_pt, 2);
    svg.append("\" fill=\"");
    svg.append(hex_rgb(bg));
    if (bg[3] < 255) {
      svg.append("\" fill-opacity=\"");
      append_num(&svg, static_cast<double>(bg[3]) / 255.0, 3);
    }
    svg.append("\"/>\n");
  }

  const bool grouped = !res.underlays.empty() || res.opacity != 1.0;
  for (size_t i = 0; i <= res.underlays.size(); ++i) {
    const auto &actor = res.layer(i);
    const std::string id = "pvvec-actor-" + std::to_string(i);
    const std::string prefix = grouped ? id + "-" : "pvvec-";
    if (grouped) {
      svg.append(
          "  <g xmlns:inkscape=\"http://www.inkscape.org/namespaces/inkscape\" "
          "inkscape:groupmode=\"layer\" inkscape:label=\"" +
          id + "\" id=\"" + id + "\" opacity=\"");
      append_num(&svg, actor.opacity, 6);
      svg.append("\">\n");
    }
    const bool has_clip = !actor.silhouette_rings.empty();
    if (has_clip) {
      svg.append("  <defs>\n    <clipPath id=\"" + prefix +
                 "sil\">\n      <path fill-rule=\"evenodd\" d=\"");
      append_rings_svg_d(&svg, actor.silhouette_rings, 0, actor.silhouette_rings.size(), H_pt, dec);
      svg.append("\"/>\n    </clipPath>\n  </defs>\n");
    }

    if (has_clip) {
      svg.append("  <g id=\"" + prefix + "contours\" clip-path=\"url(#" + prefix + "sil)\">\n");
    } else {
      svg.append("  <g id=\"" + prefix + "contours\">\n");
    }

    // Neutral inactive mesh context (when tri_mask had 0-valued triangles).
    if (!actor.inactive_rings.empty()) {
      const std::array<uint8_t, 4> ic = {
          actor.opts.inactive_fill_rgba[0],
          actor.opts.inactive_fill_rgba[1],
          actor.opts.inactive_fill_rgba[2],
          actor.opts.inactive_fill_rgba[3],
      };
      svg.append("    <path fill=\"");
      svg.append(hex_rgb(ic));
      svg.append("\" stroke=\"");
      svg.append(hex_rgb(ic));
      svg.append("\" stroke-width=\"0.2\" stroke-linejoin=\"round\" fill-rule=\"evenodd\" d=\"");
      append_rings_svg_d(&svg, actor.inactive_rings, 0, actor.inactive_rings.size(), H_pt, dec);
      svg.append("\"/>\n");
    }

    // Discrete contour bands (one compound <path> per non-empty band).
    for (const auto &b : actor.bands) {
      if (b.ring_count == 0) continue;
      const std::string col = hex_rgb(b.rgba);
      svg.append("    <path fill=\"");
      svg.append(col);
      svg.append("\" stroke=\"");
      svg.append(col);
      svg.append("\" stroke-width=\"0.18\" stroke-linejoin=\"round\" fill-rule=\"evenodd\"");
      if (b.rgba[3] < 255) {
        svg.append(" fill-opacity=\"");
        append_num(&svg, static_cast<double>(b.rgba[3]) / 255.0, 3);
        svg.append("\" stroke-opacity=\"");
        append_num(&svg, static_cast<double>(b.rgba[3]) / 255.0, 3);
        svg.push_back('"');
      }
      svg.append(" d=\"");
      append_rings_svg_d(&svg, actor.iso_rings, b.first_ring, b.ring_count, H_pt, dec);
      svg.append("\"/>\n");
    }

    // Optional 3D studio-lighting translucent vector glazes.
    for (const auto &sb : actor.shade_bands) {
      if (sb.ring_count == 0 || sb.rgba[3] == 0) continue;
      const std::string col = hex_rgb(sb.rgba);
      svg.append("    <path fill=\"");
      svg.append(col);
      svg.append("\" fill-opacity=\"");
      append_num(&svg, static_cast<double>(sb.rgba[3]) / 255.0, 3);
      svg.append("\" fill-rule=\"evenodd\" d=\"");
      append_rings_svg_d(&svg, actor.shade_rings, sb.first_ring, sb.ring_count, H_pt, dec);
      svg.append("\"/>\n");
    }

    // Optional iso-lines inside silhouette clip.
    const auto &isolines = actor.polylines[PVVEC_LINE_ISOLINE];
    if (actor.opts.draw_isolines != 0 && !isolines.empty()) {
      svg.append("    <path fill=\"none\" stroke=\"#000000\" stroke-width=\"");
      append_num(&svg, actor.opts.isoline_width_pt, 2);
      svg.append("\" stroke-opacity=\"");
      append_num(&svg, std::clamp(actor.opts.isoline_opacity, 0.0, 1.0), 2);
      svg.append("\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"");
      append_polylines_svg_d(&svg, isolines, H_pt, dec);
      svg.append("\"/>\n");
    }

    svg.append("  </g>\n");

    // Optional visible mesh wireframe.
    const auto &wire = actor.polylines[PVVEC_LINE_MESH_EDGE];
    if (actor.opts.draw_mesh_edges != 0 && !wire.empty()) {
      svg.append("  <path id=\"" + prefix +
                 "wireframe\" fill=\"none\" stroke=\"#111111\" stroke-width=\"");
      append_num(&svg, actor.opts.mesh_edge_width_pt, 2);
      svg.append("\" stroke-opacity=\"");
      append_num(&svg, std::clamp(actor.opts.mesh_edge_opacity, 0.0, 1.0), 2);
      svg.append("\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"");
      append_polylines_svg_d(&svg, wire, H_pt, dec);
      svg.append("\"/>\n");
    }

    // Patch border (dashed).
    const auto &patch_ln = actor.polylines[PVVEC_LINE_PATCH_BORDER];
    if (actor.opts.draw_patch_border != 0 && !patch_ln.empty()) {
      svg.append("  <path id=\"" + prefix +
                 "patch-border\" fill=\"none\" stroke=\"#111111\" "
                 "stroke-dasharray=\"2.4,1.8\" stroke-width=\"");
      append_num(&svg, actor.opts.patch_border_width_pt, 2);
      svg.append("\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"");
      append_polylines_svg_d(&svg, patch_ln, H_pt, dec);
      svg.append("\"/>\n");
    }

    // Crease / sharp dihedral feature strokes.
    const auto &creases = actor.polylines[PVVEC_LINE_CREASE];
    if (actor.opts.draw_creases != 0 && !creases.empty()) {
      svg.append("  <path id=\"" + prefix +
                 "creases\" fill=\"none\" stroke=\"#111111\" stroke-width=\"");
      append_num(&svg, actor.opts.crease_width_pt, 2);
      svg.append(
          "\" stroke-opacity=\"0.78\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"");
      append_polylines_svg_d(&svg, creases, H_pt, dec);
      svg.append("\"/>\n");
    }

    // Outer & occlusion silhouette strokes.
    const auto &sil_ln = actor.polylines[PVVEC_LINE_SILHOUETTE];
    if (actor.opts.draw_silhouette != 0 && !sil_ln.empty()) {
      svg.append("  <path id=\"" + prefix +
                 "silhouette\" fill=\"none\" stroke=\"#000000\" stroke-width=\"");
      append_num(&svg, actor.opts.silhouette_width_pt, 2);
      svg.append("\" stroke-linecap=\"round\" stroke-linejoin=\"round\" d=\"");
      append_polylines_svg_d(&svg, sil_ln, H_pt, dec);
      svg.append("\"/>\n");
    }
    if (grouped) svg.append("  </g>\n");
  }

  const char *font_css = svg_font_css(res.opts.font_family);

  // Optional scalar bar.
  if (res.layout.has_cbar && !res.bands.empty()) {
    const double x0 = res.layout.cbar_x0;
    const double x1 = res.layout.cbar_x1;
    const double y0 = res.layout.cbar_y0;
    const double y1 = res.layout.cbar_y1;
    const double cw = x1 - x0;
    const double ch = y1 - y0;
    const size_t nb = res.bands.size();
    const CbarScale sc = compute_cbar_scale(res.clim_min, res.clim_max);

    svg.append("  <g id=\"pvvec-scalar-bar\" font-family=\"");
    svg.append(font_css);
    svg.append("\">\n");
    for (size_t b = 0; b < nb; ++b) {
      const double by0 = y0 + (static_cast<double>(b) / static_cast<double>(nb)) * ch;
      const double by1 = y0 + (static_cast<double>(b + 1) / static_cast<double>(nb)) * ch;
      const std::string col = hex_rgb(res.bands[b].rgba);
      svg.append("    <rect x=\"");
      append_num(&svg, x0, 2);
      svg.append("\" y=\"");
      append_num(&svg, H_pt - by1, 2);
      svg.append("\" width=\"");
      append_num(&svg, cw, 2);
      svg.append("\" height=\"");
      append_num(&svg, by1 - by0 + 0.15, 2);
      svg.append("\" fill=\"");
      svg.append(col);
      svg.append("\"/>\n");
    }
    svg.append("    <rect x=\"");
    append_num(&svg, x0, 2);
    svg.append("\" y=\"");
    append_num(&svg, H_pt - y1, 2);
    svg.append("\" width=\"");
    append_num(&svg, cw, 2);
    svg.append("\" height=\"");
    append_num(&svg, ch, 2);
    svg.append("\" fill=\"none\" stroke=\"#000000\" stroke-width=\"0.6\"/>\n");

    const int n_ticks = 5;
    for (int t = 0; t <= n_ticks; ++t) {
      const double frac = static_cast<double>(t) / static_cast<double>(n_ticks);
      const double ty = y0 + frac * ch;
      const double val = res.clim_min + frac * (res.clim_max - res.clim_min);
      const double sy = H_pt - ty;
      svg.append("    <line x1=\"");
      append_num(&svg, x1, 2);
      svg.append("\" y1=\"");
      append_num(&svg, sy, 2);
      svg.append("\" x2=\"");
      append_num(&svg, x1 + 3.0, 2);
      svg.append("\" y2=\"");
      append_num(&svg, sy, 2);
      svg.append("\" stroke=\"#000000\" stroke-width=\"0.6\"/>\n");

      svg.append("    <text x=\"");
      append_num(&svg, x1 + 5.0, 2);
      svg.append("\" y=\"");
      append_num(&svg, sy + 2.8, 2);
      svg.append("\" font-size=\"8.2\" fill=\"#000000\">");
      svg.append(xml_escape(format_scaled_tick(val, sc)));
      svg.append("</text>\n");
    }

    double header_y = H_pt - y1 - 10.5;
    if (sc.exp10 != 0) {
      svg.append("    <text x=\"");
      append_num(&svg, x0, 2);
      svg.append("\" y=\"");
      append_num(&svg, header_y, 2);
      svg.append(
          "\" font-size=\"8\" fill=\"#000000\">\xC3\x97"
          "10<tspan dy=\"-3.2\" font-size=\"6.2\">");
      svg.append(std::to_string(sc.exp10));
      svg.append("</tspan></text>\n");
      header_y -= 11.5;
    }

    if (!res.cbar_title_str.empty()) {
      svg.append("    <text x=\"");
      append_num(&svg, x0, 2);
      svg.append("\" y=\"");
      append_num(&svg, std::max(9.0, header_y), 2);
      svg.append("\" font-size=\"8.5\" font-weight=\"bold\" fill=\"#000000\">");
      svg.append(xml_escape(res.cbar_title_str));
      svg.append("</text>\n");
    }
    svg.append("  </g>\n");
  }

  // Optional title.
  if (res.layout.has_title && !res.title_str.empty()) {
    const double tx = 0.5 * (res.layout.plot_x0 + res.layout.plot_x1);
    const double ty_svg = H_pt - res.layout.plot_y1 - 6.0;
    svg.append("  <text x=\"");
    append_num(&svg, tx, 2);
    svg.append("\" y=\"");
    append_num(&svg, std::max(13.0, ty_svg), 2);
    svg.append("\" text-anchor=\"middle\" font-family=\"");
    svg.append(font_css);
    svg.append("\" font-size=\"11\" font-weight=\"bold\" fill=\"#000000\">");
    svg.append(xml_escape(res.title_str));
    svg.append("</text>\n");
  }

  svg.append("</svg>\n");
  return svg;
}

}  // namespace pvvec
