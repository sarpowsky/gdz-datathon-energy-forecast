"""Regenerate the aggregate figures embedded in the README.

Everything here is computed from the training frame and the published ledger --
no individual meter rows are printed or plotted. Run from anywhere:

  .venv/bin/python analysis/make_readme_figures.py

Outputs go to docs/img/:
  architecture-en.png      solution overview diagram
  target-log-scale.png     why the model trains on log1p(tuketim)
  monthly-ramp.png         the Apr-Jul seasonal gradient the test window faces
  leaderboard-journey.png  the 11 scored uploads and what moved them
"""
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import viz  # noqa: E402

OUT = ROOT / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
viz.use()


def load_train():
    cache = ROOT / "data" / "interim" / "train.parquet"
    if cache.is_file():
        return pd.read_parquet(cache)
    sys.path.insert(0, str(ROOT / "src"))
    import data as D
    return D.load_train(use_cache=False)


# ------------------------------------------------------------ architecture
def architecture():
    f = plt.figure(figsize=(8.8, 10.2))
    ax = f.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    f.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#ffffff")

    navy = "#13223f"
    ink = "#16202e"
    muted = "#5c6675"
    box_fill = "#f3f6fb"
    box_edge = "#1d2b45"
    green = "#1f6b54"
    green_fill = "#e6f2ec"
    green_edge = "#1f6b54"

    def box(x, y, w, h, title=None, body=None, fill=box_fill, edge=box_edge,
            title_color=None, body_size=9.5, title_size=10.5, lw=1.2):
        ax.add_patch(FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.4",
            facecolor=fill, edgecolor=edge, linewidth=lw))
        if title:
            ax.text(x + w / 2, y + h - 2.4, title, ha="center", va="top",
                    fontsize=title_size, color=title_color or ink, fontweight="bold")
        if body:
            ax.text(x + w / 2, y + (h - (4.0 if title else 0)) / 2, body,
                    ha="center", va="center", fontsize=body_size, color=ink,
                    linespacing=1.45)

    def arrow(x1, y1, x2, y2, color="#8d98a8"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4,
                                    shrinkA=0, shrinkB=0))

    ax.text(50, 97.2, "GDZ Elektrik Datathon", ha="center", va="top",
            fontsize=22, fontweight="bold", color=navy)
    ax.text(50, 93.2, "122 blind days  ·  two questions  ·  two findings  ·  one model",
            ha="center", va="top", fontsize=11.5, color=muted)

    box(6, 84.5, 88, 6.2, fill="#eef3fa",
        body="No actual consumption for 122 days\n"
             "Every feature is frozen strictly before its own row's date  ·  no lags, no leakage",
        body_size=10)

    arrow(27, 84.3, 27, 80.8)
    arrow(73, 84.3, 73, 80.8)
    box(6, 75.0, 41, 5.4, body="cold-start", fill=green, edge=green,
        body_size=13.5)
    box(53, 75.0, 41, 5.4, body="irrigation vs. climate", fill=green, edge=green,
        body_size=13.5)
    # white text on the green headers
    for x in (26.5, 73.5):
        ax.texts[-1 if x == 73.5 else -2].set_color("white")
        ax.texts[-1 if x == 73.5 else -2].set_fontweight("bold")

    for x, w, rows in [
        (6, 41, [
            ("QUESTION", "Where does the error come from?", box_fill, box_edge),
            ("FINDING", "Cold-start meters: 22% of test rows,\n60–70% of squared error",
             green_fill, green_edge),
            ("SOLUTION", "Empirical-Bayes cold prior fitted on the active\n"
                         "fleet; cold rows routed past the booster",
             box_fill, box_edge),
        ]),
        (53, 41, [
            ("QUESTION", "What drives the summer ramp?", box_fill, box_edge),
            ("FINDING", "Consumption rises when rain falls:\n→ irrigation pumping, not air conditioning",
             green_fill, green_edge),
            ("SOLUTION", "ERA5 weather + Turkish working calendar\n"
                         "(exogenous, leak-free)",
             box_fill, box_edge),
        ]),
    ]:
        label_y = 69.8
        for label, text, fill, edge in rows:
            ax.text(x, label_y, label, ha="left", va="bottom", fontsize=8.5,
                    color=green if label != "QUESTION" else muted, fontweight="bold")
            box(x, label_y - 7.4, w, 6.2, body=text, fill=fill, edge=edge,
                body_size=9.4)
            label_y -= 16.2

    box(10, 20.3, 80, 6.4, fill=box_fill, edge=box_edge,
        body="LightGBM  ·  log1p(tuketim) target, L2 objective\n"
             "optimises RMSLE directly  ·  log-space average of 5 seeds",
        body_size=10)
    arrow(50, 22.3, 50, 17.8)

    box(18, 9.2, 64, 7.4, fill=navy, edge=navy,
        body="122-day forecast\n2026-04-01 → 2026-07-31", body_size=11.5)
    ax.texts[-1].set_color("white")
    ax.texts[-1].set_fontweight("bold")

    ax.text(50, 4.7, "Private leaderboard: RMSLE 1.03576  ·  91st of 493 teams",
            ha="center", va="center", fontsize=10.5, color=muted)
    f.savefig(OUT / "architecture-en.png", dpi=160, bbox_inches="tight",
              facecolor="#ffffff")
    plt.close(f)


# ------------------------------------------------------------ target scale
def target_scale(tr):
    y = tr["tuketim"].to_numpy()
    f, axes = plt.subplots(1, 2, figsize=(7.8, 3.3))
    axes[0].hist(np.clip(y, 0, 20000), bins=60, color=viz.BLUE, edgecolor="none")
    axes[0].set_title("Raw kWh (clipped at 20k for display)", loc="left")
    axes[0].set_xlabel("tuketim")
    axes[1].hist(np.log1p(y), bins=60, color=viz.BLUE, edgecolor="none")
    axes[1].set_title("log1p(kWh) — what RMSLE scores", loc="left")
    axes[1].set_xlabel("log1p(tuketim)")
    for a in axes:
        a.set_yticks([])
        a.tick_params(length=0)
        a.grid(axis="y", visible=False)
    f.suptitle("The target spans five orders of magnitude — model in log space",
               x=0.005, ha="left", fontsize=12, color=viz.INK)
    f.tight_layout(rect=[0, 0, 1, 0.92])
    f.savefig(OUT / "target-log-scale.png", dpi=160, bbox_inches="tight")
    plt.close(f)


# ------------------------------------------------------------ monthly ramp
def monthly_ramp(tr):
    by_month = (tr.assign(month=tr["tarih"].dt.month)
                  .groupby("month")["tuketim"].mean())
    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep",
             "Oct", "Nov", "Dec"]
    f, ax = viz.fig(7.6, 3.6)
    colors = [viz.ORANGE if m in (4, 5, 6, 7) else viz.BLUE for m in range(1, 13)]
    bars = ax.bar([names[m - 1] for m in range(1, 13)],
                  [by_month[m] for m in range(1, 13)], 0.72, color=colors)
    viz.bar_values(ax, bars, fmt="{:,.0f}", dy=4)
    ratio = by_month[7] / by_month[5]
    ax.text(6.0, by_month.max() * 1.20,
            f"Jul / May = {ratio:.1f}×   ·   orange = test window (Apr–Jul)",
            ha="center", fontsize=9.5, color=viz.INK_2)
    viz.title(ax, "The 122-day horizon climbs the steepest seasonal ramp of the year",
              "mean daily tuketim by calendar month, train 2025-01 → 2026-03")
    ax.set_ylabel("mean tuketim (kWh)")
    ax.tick_params(length=0)
    ax.set_ylim(0, by_month.max() * 1.32)
    f.tight_layout()
    f.savefig(OUT / "monthly-ramp.png", dpi=160, bbox_inches="tight")
    plt.close(f)


# ------------------------------------------------------------ leaderboard
def leaderboard():
    uploads = [
        (1, 1.06963, "63 leaves, 1200 rounds", False),
        (2, 1.09317, "capacity cut: 31 leaves, 800 rounds + naive blend", True),
        (3, 1.06782, "31 leaves, 2000 rounds, no blend", False),
        (4, 1.06807, "+ full agronomic block", False),
        (5, 1.05316, "+ agrilite + nested prior + cold routing", False),
        (6, 1.04236, "+ prior fitted on the active fleet", False),
        (7, 1.05094, "+ drop cold rows from training (reverted)", True),
        (8, 1.04212, "+ ordinal guc + tanim_len prior layer", False),
        (9, 1.04214, "+ partial-read boundary shift (reverted)", False),
        (10, 1.03992, "+ 5-seed log-space average", False),
        (11, 1.03996, "+ ROUNDS 2000 → 3000 (final)", False),
    ]
    f, ax = viz.fig(8.2, 4.2)
    xs = [u[0] for u in uploads]
    ys = [u[1] for u in uploads]
    colors = [viz.RED if u[3] else viz.BLUE for u in uploads]
    ax.plot(xs, ys, color=viz.GRAY, linewidth=1.2, zorder=1)
    ax.scatter(xs, ys, s=55, c=colors, zorder=3, edgecolor="white", linewidth=1)
    offsets = {2: (0, 12), 6: (-18, 10), 7: (0, -14), 10: (-22, 14), 11: (24, 14)}
    for n, y, note, bad in uploads:
        if n in offsets:
            va = "top" if bad else "bottom"
            ax.annotate(f"#{n}  {y:.5f}", (n, y), xytext=offsets[n],
                        textcoords="offset points", ha="center", va=va,
                        fontsize=8.5, color=viz.INK_2)
    ax.axhline(1.03576, color=viz.GOOD, linestyle="--", linewidth=1)
    ax.text(1.15, 1.0385, "private final: 1.03576  ·  91st of 493 teams",
            fontsize=8.5, color=viz.INK_2)
    viz.title(ax, "Eleven uploads: every change predicted before the score arrived",
              "public leaderboard RMSLE  ·  red = a move that cost score and was reverted")
    ax.set_xticks(xs)
    ax.set_xlabel("upload #")
    ax.set_ylabel("public RMSLE")
    ax.set_ylim(min(ys) - 0.012, max(ys) + 0.008)
    ax.tick_params(length=0)
    f.tight_layout()
    f.savefig(OUT / "leaderboard-journey.png", dpi=160, bbox_inches="tight")
    plt.close(f)


def main():
    tr = load_train()
    architecture()
    target_scale(tr)
    monthly_ramp(tr)
    leaderboard()
    print("wrote figures to", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
