#!/usr/bin/env python3
"""
pgf_writer.py — minimal matplotlib → PGFPlots converter for the reporting
system. Generates LaTeX source WITHOUT needing a LaTeX installation at
generation time (unlike matplotlib's pgf backend) and without tikzplotlib
(incompatible with matplotlib>=3.8 / numpy 2 — see requirements-report.txt).

Strategy per figure:
  * Vector plots (lines, scatters, bars, hists)  -> real PGFPlots `axis` code
  * Anything else (heatmaps/images, patches, fill_between, annotations,
    multi-subplot figures) -> a figure wrapper with \\includegraphics{png}
The PNG is always the authoritative render; the .tex is always compilable.
"""

import numpy as np

MAX_LINE_POINTS = 4000   # downsample per series to keep .tex files small
MAX_SCATTER_POINTS = 12000

_MARK_MAP = {"o": "*", "s": "square*", "^": "triangle*", "v": "triangle*",
             "<": "triangle*", ">": "triangle*", "D": "diamond*", "x": "x",
             "+": "+", "*": "asterisk", "None": None, "": None, None: None}


def tex_escape(s):
    if s is None:
        return ""
    s = str(s)
    for a, b in [("\N{MINUS SIGN}", "-"), ("$", r"\$"), ("%", r"\%"),
                 ("&", r"\&"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}"), ("\\", r"\textbackslash{}")]:
        s = s.replace(a, b)
    return s


def _color_hex(color):
    import matplotlib.colors as mc
    return mc.to_hex(color, keep_alpha=False).lstrip("#").upper()


def _downsample(xs, ys, max_pts):
    xs = np.asarray(xs, dtype=float)
    ys = np.asarray(ys, dtype=float)
    if len(xs) <= max_pts:
        return xs, ys
    idx = np.linspace(0, len(xs) - 1, max_pts).astype(int)
    return xs[idx], ys[idx]


def _table(xs, ys):
    lines = []
    for x, y in zip(xs, ys):
        if np.isnan(x) or np.isnan(y):
            lines.append("nan nan\\\\")
        else:
            lines.append(f"{x:.6g} {y:.6g}\\\\")
    return "\n".join(lines)


def _classify(ax):
    """Returns True if the axes contains ONLY supported vector artists."""
    from matplotlib.lines import Line2D
    from matplotlib.collections import PathCollection
    from matplotlib.patches import Rectangle, Patch
    from matplotlib.text import Text
    from matplotlib.image import AxesImage
    from matplotlib.legend import Legend

    ok_types = (Line2D, PathCollection, Rectangle)
    for art in ax.get_children():
        if isinstance(art, Legend):
            continue
        if isinstance(art, (AxesImage,)):            # heatmaps -> PNG
            return False
        if isinstance(art, Text):
            continue                                   # labels handled separately
        if isinstance(art, Rectangle):
            continue                                   # bar patches / spines
        if isinstance(art, PathCollection):
            # scatter with varying sizes/colors is not faithfully representable
            sizes = art.get_sizes()
            if sizes is not None and len(np.unique(np.asarray(sizes, dtype=float))) > 1:
                return False
            continue
        if isinstance(art, ok_types):
            continue
        # Patches other than rectangles (fill_between polygons, circles...)
        if isinstance(art, Patch):
            return False
    return True


def figure_to_pgf(fig, png_relpath):
    """Convert a single-Axes figure to PGFPlots code, or an includegraphics
    wrapper when the axes contain unsupported artists."""
    from matplotlib.lines import Line2D
    from matplotlib.collections import PathCollection
    from matplotlib.patches import Rectangle

    if len(fig.axes) != 1:
        return _png_wrapper(fig, png_relpath, "multi-subplot figure")
    ax = fig.axes[0]
    if not _classify(ax):
        return _png_wrapper(fig, png_relpath, "unsupported artists")

    lines = [art for art in ax.get_children() if isinstance(art, Line2D)
             and art.get_xdata() is not None and len(art.get_xdata()) > 0]
    scats = [art for art in ax.get_children() if isinstance(art, PathCollection)
             and len(art.get_offsets()) > 0]
    rects = [art for art in ax.get_children() if isinstance(art, Rectangle)
             and art.get_width() > 0 and art.get_height() != 0]

    if not lines and not scats and not rects:
        return _png_wrapper(fig, png_relpath, "no supported content")

    colors = {}
    body = []
    legend_entries = []

    def col_name(c):
        h = _color_hex(c)
        colors.setdefault(h, f"col_{len(colors)}")
        return colors[h]

    # --- bars (histograms and bar charts) ---
    if rects and not lines and not scats:
        xs, ys = [], []
        for r in rects:
            xs.append(r.get_x() + r.get_width() / 2)
            ys.append(r.get_height())
        order = np.argsort(xs)
        xs = [xs[i] for i in order]
        ys = [ys[i] for i in order]
        c = rects[0].get_facecolor()
        body.append(
            "\\addplot[ybar, bar width=" + f"{rects[0].get_width() * 0.9:.4g}cm"
            + f", fill={col_name(c)}, draw=none] coordinates {{\n"
            + "\n".join(f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys))
            + "\n};")
    else:
        # --- lines ---
        for line in lines:
            label = line.get_label() or ""
            if label.startswith("_"):
                label = ""
            xs, ys = _downsample(line.get_xdata(), line.get_ydata(), MAX_LINE_POINTS)
            mark = _MARK_MAP.get(line.get_marker(), None)
            opts = [f"color={col_name(line.get_color())}",
                    f"line width={max(0.5, line.get_linewidth()):.2f}pt"]
            if mark:
                opts.append(f"mark={mark}")
                opts.append("only marks" if line.get_linestyle() == "None" else
                            f"mark size={max(1.0, line.get_markersize()) * 0.7:.2f}pt")
            if label:
                legend_entries.append(tex_escape(label))
            body.append("\\addplot[" + ", ".join(opts) + "] table[row sep=\\\\\\\\] {\n"
                        + _table(xs, ys) + "\n};")
        # --- scatters ---
        for sc in scats:
            offsets = np.asarray(sc.get_offsets())
            if len(offsets) > MAX_SCATTER_POINTS:
                idx = np.linspace(0, len(offsets) - 1, MAX_SCATTER_POINTS).astype(int)
                offsets = offsets[idx]
            label = (sc.get_label() or "")
            if label and not label.startswith("_"):
                legend_entries.append(tex_escape(label))
            face = sc.get_facecolor()
            c = face[0] if getattr(face, "ndim", 0) >= 1 else face
            body.append(f"\\addplot[only marks, mark=*, color={col_name(c)},"
                        f" mark size=1.2pt, opacity=0.7] table[row sep=\\\\\\\\] {{\n"
                        + _table(offsets[:, 0], offsets[:, 1]) + "\n};")

    defs = "\n".join(f"\\definecolor{{{name}}}{{HTML}}{{{hex_}}}"
                     for hex_, name in colors.items())
    axopts = [
        f"width={fig.get_size_inches()[0] * 1.4:.2f}cm",
        f"height={fig.get_size_inches()[1] * 1.4:.2f}cm",
    ]
    if ax.get_xlabel():
        axopts.append(f"xlabel={{{tex_escape(ax.get_xlabel())}}}")
    if ax.get_ylabel():
        axopts.append(f"ylabel={{{tex_escape(ax.get_ylabel())}}}")
    if ax.get_title():
        axopts.append(f"title={{{tex_escape(ax.get_title())}}}")
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    if x0 is not None and np.isfinite(x0):
        axopts.append(f"xmin={x0:.6g}, xmax={x1:.6g}")
    if y0 is not None and np.isfinite(y0):
        axopts.append(f"ymin={y0:.6g}, ymax={y1:.6g}")
    if legend_entries:
        axopts.append("legend style={at={(0.98,0.98)}, anchor=north east,"
                      " font=\\small}")

    tex = ["% PGFPlots export generated by hpc/reporting/pgf_writer.py",
           defs,
           "\\begin{tikzpicture}",
           "\\begin{axis}[" + ",\n".join(axopts) + "]"]
    tex.extend(body)
    if legend_entries:
        tex.append("\\legend{" + ", ".join(legend_entries) + "}")
    tex.extend(["\\end{axis}", "\\end{tikzpicture}"])
    return "\n".join(tex)


def _png_wrapper(fig, png_relpath, reason):
    w = fig.get_size_inches()[0]
    return ("% PGFPlots export skipped ({reason}) — PNG is authoritative\n"
            "\\includegraphics[width={w:.2f}cm]{{{path}}}").format(
                reason=reason, w=w * 1.4, path=png_relpath.replace("\\", "/"))


def save_pgf(fig, tex_path, png_relpath):
    code = figure_to_pgf(fig, png_relpath)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write(code + "\n")
    return code
