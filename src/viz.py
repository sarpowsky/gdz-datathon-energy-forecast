"""Chart styling for the notebooks.

One place for the palette and rcParams so every figure in the jury notebook
reads as one system instead of eight different matplotlib defaults.

The categorical hues are slots 1-2 of a validated colourblind-safe order
(blue / orange). Checked, not eyeballed: worst-pair CVD Delta E 24.7 (protan),
normal-vision 33.6, both well clear of the 8 / 15 floors, and both clear 3:1
against the chart surface.

Rules this module encodes, so the notebook cells do not have to restate them:
  * one y-axis per panel, never two -- when two measures have different scales
    they get stacked panels sharing an x-axis (see `stacked`)
  * grid and spines recede; data does not compete with furniture
  * numbers and labels wear ink colours, never the series colour; the coloured
    mark beside them carries the identity
  * a legend whenever there are 2+ series
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

# --- palette -------------------------------------------------------------
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
INK_MUTED = "#8a8981"
GRID = "#e4e3df"

BLUE = "#2a78d6"      # categorical slot 1 / sequential default
ORANGE = "#eb6834"    # categorical slot 2
AQUA = "#1baf7a"      # slot 3
GRAY = "#b8b7b0"      # de-emphasis, for the "everything else" in emphasis charts
RED = "#e34948"       # status: bad / warning only, never "series 4"
GOOD = "#008300"      # status: good

SERIES = [BLUE, ORANGE, AQUA]

# Sequential blue ramp, light -> dark (for ordered magnitude, not identity)
SEQ = ["#9ec5f4", "#6da7ec", "#3987e5", "#2a78d6", "#256abf", "#184f95"]


def use():
    """Apply the house style. Call once at the top of a notebook."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "figure.dpi": 110,
        "font.size": 10,
        "font.family": "sans-serif",
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": GRID,
        "axes.linewidth": 1.0,
        "axes.titlesize": 12,
        "axes.titleweight": "normal",
        "axes.titlecolor": INK,
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "figure.constrained_layout.use": False,
        "axes.grid": True,
        "axes.axisbelow": True,          # grid behind the data, always
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_MUTED,
        "ytick.color": INK_MUTED,
        "xtick.labelcolor": INK_2,
        "ytick.labelcolor": INK_2,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 9,
        "legend.labelcolor": INK_2,
        "lines.linewidth": 2.0,
        "lines.markersize": 8,
        "lines.solid_capstyle": "round",
    })


def fig(w=7.2, h=4.0, **kw):
    f, ax = plt.subplots(figsize=(w, h), **kw)
    return f, ax


def stacked(n=2, w=7.2, h=5.4, ratios=None):
    """n panels sharing an x-axis.

    The correct answer whenever two measures live on different scales -- a
    second y-axis on the same panel is the single most misread chart form
    there is, because the crossing point is an artefact of the two scalings.
    """
    f, axes = plt.subplots(n, 1, figsize=(w, h), sharex=True,
                           gridspec_kw={"height_ratios": ratios or [1] * n})
    # generous, because every panel carries a headline AND a subtitle above it
    f.subplots_adjust(hspace=0.55)
    return f, axes


def title(ax, headline, sub=None):
    """Headline states the finding; the subtitle carries units and scope.

    The subtitle sits just above the axes and the headline is pushed clear of
    it -- set_title's default pad puts the two on top of each other.
    """
    ax.set_title(headline, loc="left", pad=26 if sub else 10)
    if sub:
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9,
                color=INK_MUTED, va="bottom")


def label_end(ax, x, y, text, color, dx=6, dy=0, **kw):
    """Direct-label a series at its last point, in ink rather than series hue."""
    ax.annotate(text, (x, y), textcoords="offset points", xytext=(dx, dy),
                va="center", fontsize=9, color=INK_2, **kw)


def bar_values(ax, bars, fmt="{:.3f}", dy=3, color=None):
    """Value labels outside the bar -- selective by construction: bars only.

    Negative bars get the label below the bar end, not above it; otherwise it
    lands inside the bar and fights the fill.
    """
    for b in bars:
        h = b.get_height()
        up = h >= 0
        ax.annotate(fmt.format(h),
                    (b.get_x() + b.get_width() / 2, h),
                    textcoords="offset points", xytext=(0, dy if up else -dy),
                    ha="center", va="bottom" if up else "top",
                    fontsize=9, color=color or INK_2)


def clean_y(ax, pct=False):
    ax.tick_params(length=0)
    if pct:
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
