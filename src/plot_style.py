"""Shared figure style for every script: palette, matplotlib settings and mark helpers.

Light mode on a white surface (the figures go into an APA report and slides). Colour sets were
checked with the dataviz palette validator:
  - ordinal blues 250/500/700 and 250/600: pass
  - blue/red diverging pair: pass
  - blue/orange emphasis pair (categorical slots 1-2): pass; orange is 2.88:1 on white, so charts
    using it always carry a legend and a table of the plotted values.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.ticker import FuncFormatter

SURFACE, INK, INK2 = "#ffffff", "#191919", "#666666"
GRID, AXIS, NEAR_BLACK = "#e7e7e7", "#c2c2c2", "#0b0b0b"
BLUE = "#257de0"                       # categorical slot 1 / single series
ORANGE = "#f47230"                     # categorical slot 2
DEEMPH = AXIS                          # context series in an emphasis chart
BLUE_250, BLUE_500, BLUE_600, BLUE_700 = "#84b9f3", "#2370cd", "#1757ac", "#0e3d7e"
RED = "#ec4647"                        # positive pole of the diverging pair
BLUE_RAMP = ["#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0",
             "#2370cd", "#1b64be", "#1757ac", "#0f4a96"]          # sequential steps 150-650
SEQ_BLUE = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)

PX = 1 / 96                            # one screen pixel, in inches
R_IN, GAP_IN, MAX_BAR_IN = 4 * PX, 2 * PX, 24 * PX   # 4px data-end radius, 2px gap, 24px max bar
HAIR = 72 * PX                         # 1px hairline, in points
LINE = 2 * 72 * PX                     # 2px data line, in points
MARKER, RING = 7.5, 1.5                # >= 8px marker with a 2px surface ring, in points

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": HAIR,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 4, "ytick.major.pad": 4,
    "grid.color": GRID, "grid.linewidth": HAIR, "grid.linestyle": "-",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "savefig.dpi": 300, "legend.frameon": False, "legend.fontsize": 8.5,
})
# Data lines take round caps and joins per call (ROUND); a global setting would also round gridlines.
ROUND = dict(solid_capstyle="round", solid_joinstyle="round")
PCT = FuncFormatter(lambda v, _: f"{v:.0f}%")
PCT1 = FuncFormatter(lambda v, _: f"{100 * v:.0f}%")    # for values stored as 0-1


def units_per_inch(ax):
    """Data units per inch along x and y, from the axes' fixed position (no layout engine)."""
    pos = ax.get_position()
    w_in, h_in = pos.width * ax.figure.get_figwidth(), pos.height * ax.figure.get_figheight()
    (x0, x1), (y0, y1) = ax.get_xlim(), ax.get_ylim()
    return abs(x1 - x0) / w_in, abs(y1 - y0) / h_in


def rounded_bar(ax, pos, length, thickness, color, horizontal=False, base=0.0, round_base=False, zorder=2):
    """Bar from `base` to `base + length`, 4px-rounded at the data end and square at the baseline
    (round_base=True rounds both ends, for segmented-bar blocks and table cells). Call after the
    axis limits are set."""
    ux, uy = units_per_inch(ax)
    rl, rt = (R_IN * ux, R_IN * uy) if horizontal else (R_IN * uy, R_IN * ux)
    L, t2, sgn = abs(length), thickness / 2, 1 if length >= 0 else -1
    if L == 0:
        return
    rl, rt = min(rl, L / 2 if round_base else L), min(rt, t2)
    a0 = rl if round_base else 0
    C3, LN = MPath.CURVE3, MPath.LINETO
    v = [(a0, -t2), (L - rl, -t2), (L, -t2), (L, -t2 + rt), (L, t2 - rt), (L, t2), (L - rl, t2), (a0, t2)]
    c = [MPath.MOVETO, LN, C3, C3, LN, C3, C3, LN]
    if round_base:
        v += [(0, t2), (0, t2 - rt), (0, -t2 + rt), (0, -t2), (rl, -t2)]
        c += [C3, C3, LN, C3, C3]
    v.append((a0, -t2))
    c.append(MPath.CLOSEPOLY)
    xy = [((base + sgn * a, pos + b) if horizontal else (pos + b, base + sgn * a)) for a, b in v]
    ax.add_patch(PathPatch(MPath(xy, c), facecolor=color, edgecolor="none", zorder=zorder))


def bar_thickness(ax, slot=1.0, horizontal=False):
    """Bar thickness in data units: at most 60% of the slot and at most 24px."""
    ux, uy = units_per_inch(ax)
    return min(0.6 * slot, MAX_BAR_IN * (uy if horizontal else ux))


def text_width_in(fig, s, size):
    t = fig.text(0, 0, s, fontsize=size)
    w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.dpi
    t.remove()
    return w


def style_value_axis(ax, axis="y"):
    (ax.yaxis if axis == "y" else ax.xaxis).grid(True)
    ax.set_axisbelow(True)
    ax.spines["left" if axis == "y" else "bottom"].set_visible(False)


def ink_on(fill):
    """White or near-black label ink for text set inside a fill, whichever contrasts more."""
    def lum(rgb):
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in rgb]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
    L = lum(to_rgb(fill))
    return "white" if (1.05 / (L + 0.05)) >= ((L + 0.05) / (lum(to_rgb(NEAR_BLACK)) + 0.05)) else NEAR_BLACK


def dot(ax, x, y, color, **kw):
    """A marker with the 2px surface ring."""
    return ax.plot(x, y, "o", ms=MARKER, mfc=color, mec=SURFACE, mew=RING, **kw)
