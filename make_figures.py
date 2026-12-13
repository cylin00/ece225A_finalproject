"""Column-width figures for the report (main.tex, Part II).

Reads the forecasts saved by en_svr.py (full-sample EEMD runs) and writes
figures/fig_reproduction.pdf and figures/fig_extension.pdf.

Usage: python make_figures.py
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "figures"

INK, MUTED, GRID, BAND = "#0b0b0b", "#6f6e69", "#e6e5e0", "#efeeea"
MODELS = [("RW", "Random walk", "#2a78d6"),
          ("EEMD-AR-SVR", "EEMD-AR-SVR", "#eb6834"),
          ("EEMD-EN-SVR", "EEMD-EN-SVR", "#1baf7a")]

plt.rcParams.update({"font.size": 7, "font.family": "serif",
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})


def plot(run: str, years: range, band: tuple[int, int], band_label: str, path: Path):
    fc = pd.read_csv(ROOT / "results" / run / "forecasts.csv", index_col="year").loc[list(years)]
    fig, ax = plt.subplots(figsize=(3.4, 1.9))
    ax.axvspan(band[0] - 0.5, band[1] + 0.5, color=BAND, zorder=0, lw=0)
    ax.text((band[0] + band[1]) / 2, 0.03, band_label, transform=ax.get_xaxis_transform(),
            ha="center", va="bottom", fontsize=6, color=MUTED)
    ax.plot(fc.index, fc["actual"], color=INK, lw=1.6, marker="o", ms=2.2, label="Actual", zorder=4)
    for col, label, color in MODELS:
        ax.plot(fc.index, fc[col], color=color, lw=1.1, label=label, zorder=3)
    ax.set_ylabel("Real home price index (1890 = 100)", color=MUTED)
    ax.grid(axis="y", color=GRID, lw=0.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b9b8b2")
    ax.tick_params(colors=MUTED, length=2, width=0.5)
    ax.legend(frameon=False, fontsize=6, loc="upper left", handlelength=1.6)
    fig.tight_layout(pad=0.3)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)


def main():
    OUT.mkdir(exist_ok=True)
    plot("en_full_1890-1988-2012", range(1989, 2013), (2007, 2011),
         "2007-2011 decline", OUT / "fig_reproduction.pdf")
    plot("en_full_1890-2012-2024", range(2013, 2025), (2020, 2022),
         "2020-2022 boom", OUT / "fig_extension.pdf")


if __name__ == "__main__":
    main()
