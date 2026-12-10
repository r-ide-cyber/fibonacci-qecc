"""Figures for known-position erasures inside a contiguous cyclic window."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np
import pandas as pd


WINDOWS = tuple(range(20, 101, 10))
ERASURE_COUNTS = (1, 2, 5, *range(10, 101, 10))
SIZE_COLORS = ("#0072B2", "#C74D00", "#16816E", "#98639D", "#856419", "#355487")
WIDTH_COLORS = ("#007384", "#B94B30", "#68489B", "#947323", "#3D6AB2",
                "#9B5075", "#4E7429", "#665A4F", "#AA6247")
INK = "#182A38"
MUTED = "#506371"
GRID = "#D7DFE3"
RATE_MAP = colors.LinearSegmentedColormap.from_list(
    "window_rate", ["#EFF5F4", "#B5DCD5", "#6AB8AE", "#318B86", "#075760"]
)
FIGURE_STYLE = {
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "savefig.facecolor": "white",
    "svg.hashsalt": "fibonacci-window-sweep",
}


def _grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.75)
    ax.tick_params(length=0, pad=5)


def _heading(fig, title, subtitle):
    fig.text(0.065, 0.955, title, fontsize=18, weight="bold", va="top")
    fig.text(0.065, 0.888, subtitle, fontsize=10.3, color=MUTED, va="top")


def plot_width_heatmap(rates, size, widths=WINDOWS, counts=ERASURE_COUNTS):
    """Plot a categorical grid of requested widths and erasure counts at one N."""
    widths, counts = tuple(widths), tuple(counts)
    cells = rates.loc[rates.N.eq(size)].set_index(["W", "m"], verify_integrity=True)
    with plt.rc_context(FIGURE_STYLE):
        fig = plt.figure(figsize=(9.2, 7.9))
        _heading(fig, f"Erasure correction across window widths  |  N = {size}",
                 "Cells show the percentage of correctable erasure patterns for each window width and count.")
        ax = fig.add_axes([0.106, 0.195, 0.83, 0.615])
        for i, m in enumerate(counts):
            for j, w in enumerate(widths):
                if not 1 <= m <= w <= size:
                    background, label, foreground = "#EBEEF0", "–", "#859099"
                elif (w, m) not in cells.index or pd.isna(cells.loc[(w, m), "rate"]):
                    background, label, foreground = "#FFEDB5", "?", INK
                else:
                    row = cells.loc[(w, m)]
                    rate = float(row.rate)
                    if not 0 <= rate <= 1:
                        raise ValueError(f"Invalid rate at N={size}, W={w}, m={m}")
                    pct = rate * 100
                    if rate in (0., 1.):
                        label = str(int(pct))
                    elif pct < .1:
                        label = "<0.1"
                    elif pct > 99.9:
                        label = ">99.9"
                    else:
                        label = f"{pct:.1f}"
                    if not row.is_exact:
                        label += "*"
                    background = RATE_MAP(rate)
                    foreground = "white" if rate >= .69 else INK
                ax.add_patch(Rectangle((j-.5, i-.5), 1, 1,
                                       facecolor=background, edgecolor="white", linewidth=1))
                ax.text(j, i, label, ha="center", va="center", fontsize=9.2, color=foreground)
        ax.set(xlim=(-.5, len(widths)-.5), ylim=(-.5, len(counts)-.5),
               xticks=range(len(widths)), xticklabels=widths,
               yticks=range(len(counts)), yticklabels=counts,
               xlabel="Contiguous window width, W", ylabel="Erased sites, m")
        ax.tick_params(length=0, pad=5)
        ax.xaxis.labelpad = 8
        ax.yaxis.labelpad = 9
        color_ax = fig.add_axes([.106, .086, .43, .013])
        bar = fig.colorbar(plt.cm.ScalarMappable(norm=colors.Normalize(0, 1), cmap=RATE_MAP),
                           cax=color_ax, orientation="horizontal", ticks=[0, .25, .5, .75, 1])
        bar.ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        bar.ax.tick_params(length=0, labelsize=8.5)
        bar.outline.set_visible(False)
        fig.text(.587, .096, "Plain = exact     * = sampled", fontsize=9.3, color=INK)
        fig.text(.587, .066, "– = outside domain     ? = uncomputed", fontsize=9.3, color=MUTED)
        return fig


def plot_width_rates(rates, widths=(50, 100), sizes=(165, 267, 432)):
    """Plot rates for selected window widths; sampled points include Wilson intervals."""
    widths, sizes = tuple(widths), tuple(sizes)
    if not widths or not sizes or len(set(widths)) != len(widths) or len(set(sizes)) != len(sizes):
        raise ValueError("Select at least one unique width and size each")
    for values, column in [(widths, "W"), (sizes, "N")]:
        missing = sorted(set(values) - set(rates[column]))
        if missing:
            raise ValueError(f"Requested {column} outside saved sweep: {missing}")
    with plt.rc_context(FIGURE_STYLE):
        n_panels = len(sizes)
        fig, axes = plt.subplots(1, n_panels, figsize=(max(7, n_panels*3.85), 5.15),
                                 squeeze=False, sharey=True)
        fig.subplots_adjust(left=.09, right=.972, bottom=.255, top=.715, wspace=.18)
        _heading(fig, "Correction rate as more sites are erased",
                 "Each point uses all erasure patterns or a uniform sample within its contiguous window.")
        xmax = max(widths)
        for ax, size in zip(axes[0], sizes):
            _grid(ax)
            for k, width in enumerate(widths):
                rows = rates.loc[rates.N.eq(size) & rates.W.eq(width)].sort_values("m")
                if rows.empty:
                    continue
                color = WIDTH_COLORS[k % len(WIDTH_COLORS)]
                # Concentric sizes keep coincident exact values visible for W=50 and W=100.
                zorder = 4 + (len(widths)-k)*.1
                radius = 5.2 + (k % 3)*3.1
                ax.plot(rows.m, 100*rows.rate, color=color, linewidth=1.4,
                        linestyle="-" if k % 2 == 0 else "--", zorder=2)
                proven = rows.loc[rows.is_exact]
                ax.plot(proven.m, 100*proven.rate, "o", ms=radius, mfc="none",
                        mec=color, mew=1.45, zorder=zorder)
                sampled = rows.loc[~rows.is_exact]
                if len(sampled):
                    y = sampled.rate.to_numpy()
                    err = np.maximum(0, [y-sampled.ci95_low.to_numpy(),
                                         sampled.ci95_high.to_numpy()-y])
                    ax.errorbar(sampled.m, 100*y, yerr=100*err, fmt="D", ms=radius*.78,
                                capsize=2.7, mew=1.1, mfc="none", mec=color,
                                ecolor=color, elinewidth=1.2, zorder=zorder)
            ax.set_title(f"N = {size}", loc="left", weight="bold", fontsize=13, pad=10)
            ax.set(xlim=(-xmax*.025, xmax*1.035), ylim=(-5, 105),
                   xlabel="Erased sites, m", yticks=[0, 25, 50, 75, 100])
            ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.xaxis.labelpad = 6
        axes[0, 0].set_ylabel("Correctable patterns")
        legend = [Line2D([], [], color=WIDTH_COLORS[k % len(WIDTH_COLORS)], lw=2,
                         linestyle="-" if k % 2 == 0 else "--", label=f"W = {w}")
                  for k, w in enumerate(widths)]
        legend += [Line2D([], [], marker=mark, ls="none", color=INK, mfc="none", label=text)
                   for mark, text in [("o", "Exact"), ("D", "Sample + 95% Wilson interval")]]
        fig.legend(handles=legend, loc="lower center", bbox_to_anchor=(.51, .035),
                   ncol=min(len(legend), max(3, n_panels+1)), frameon=False,
                   fontsize=9, columnspacing=1.35)
        return fig


def plot_width_guarantees(bounds, normalized=True):
    """Draw exact guarantees and unresolved intervals for every integer window width."""
    with plt.rc_context(FIGURE_STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11.55, 5.9), gridspec_kw={"width_ratios": [1.58, 1]})
        fig.subplots_adjust(left=.09, right=.965, bottom=.236, top=.735, wspace=.24)
        if normalized:
            keys = ("W_over_N", "m100_lower_over_N", "m100_upper_over_N")
            title = "Guaranteed erasures by window fraction"
            subtitle = "At each width, the guarantee covers every arrangement of that many known-position erasures."
            xlabel, ylabel = "Window fraction, W / N", "Guaranteed fraction of all sites, m₁₀₀ / N"
            focus_title = "Around each fully erasable limit"
        else:
            keys = ("W", "m100_lower", "m100_upper")
            title = "Guaranteed erasures by window width"
            subtitle = "Each curve covers every integer window width for its system size."
            xlabel, ylabel = "Window width, W", "Guaranteed erased sites, m₁₀₀"
            focus_title = "Windows near W = 50 and W = 100"
        _heading(fig, title, subtitle)
        groups = list(bounds.sort_values(["N", "W"]).groupby("N", sort=True))
        legends = []
        anchors = []
        has_bounds = False
        for k, (size, group) in enumerate(groups):
            color = SIZE_COLORS[k % len(SIZE_COLORS)]
            x, lo, hi = (group[key].to_numpy(dtype=float) for key in keys)
            if (hi < lo).any():
                raise ValueError(f"Inconsistent bounds for N={size}")
            uncertain = hi != lo
            has_bounds |= bool(uncertain.any())
            anchor = group.loc[group.W.eq(group.L_max)]
            anchors.extend(anchor[keys[0]].tolist())
            for ax in axes:
                ax.step(x, lo, where="post", color=color, alpha=.93, lw=1.35)
                if uncertain.any():
                    ax.fill_between(x, lo, hi, step="post", color=color, alpha=.21)
                    # Include one neighbour either side so isolated interval endpoints are visible.
                    show = uncertain.copy()
                    show[:-1] |= uncertain[1:]
                    show[1:] |= uncertain[:-1]
                    ax.step(x, np.where(show, hi, np.nan), where="post",
                            color=color, linewidth=1.0, linestyle=":")
                    ax.vlines(x[uncertain], lo[uncertain], hi[uncertain],
                              color=color, linewidth=.5, alpha=.32)
                ax.scatter(anchor[keys[0]], anchor[keys[1]], s=32, color=color,
                           edgecolor="white", linewidth=.55, zorder=4)
            legends.append(Line2D([], [], lw=2, color=color, label=f"N = {size}"))
        legends.append(Line2D([], [], color=INK, marker="o", ls="none", label="Whole-window limit"))
        if has_bounds:
            legends.append(Patch(facecolor="#788C9E", alpha=.42, label="Unresolved interval"))
        for ax, panel_title in zip(axes, ("Full range", focus_title)):
            _grid(ax)
            ax.set_title(panel_title, loc="left", fontsize=12, weight="bold", pad=9)
            ax.set_xlabel(xlabel)
            ax.xaxis.labelpad = 7
            if normalized:
                ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
                ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        axes[0].set_ylabel(ylabel)
        if normalized:
            axes[0].set_xlim(-.013, 1.025)
            top = max(anchors, default=.3)
            axes[0].set_ylim(-top*.025, top*1.08)
            low = min(anchors, default=.25)
            margin = max(.003, (top-low)*.32)
            focus_left = max(0, low-margin)
            axes[1].set(xlim=(focus_left, top+margin), ylim=(focus_left, top+margin))
            axes[1].xaxis.set_major_locator(MaxNLocator(4))
            axes[1].yaxis.set_major_locator(MaxNLocator(5))
            axes[1].xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            axes[1].yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        else:
            axes[0].set(xlim=(-5, bounds.W.max()*1.025), ylim=(-3, max(anchors, default=100)*1.09))
            axes[1].set(xlim=(35, 115), ylim=(-2, 119))
            axes[1].set_xticks([40, 50, 60, 80, 100, 110])
        fig.legend(handles=legends, loc="lower center", bbox_to_anchor=(.51, .035), ncol=4,
                   frameon=False, fontsize=9, columnspacing=1.55)
        return fig


def save_width_figures(result_dir, widths=(50, 100), sizes=(165, 267, 432)):
    """Save standard PNG/SVG figures and return a mapping of names to PNG paths."""
    result_dir = Path(result_dir)
    rates = pd.read_csv(result_dir / "rates.csv")
    bounds = pd.read_csv(result_dir / "bounds.csv")
    folder = result_dir / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    paths = {}

    def save(name, fig):
        paths[name] = folder / f"{name}.png"
        try:
            fig.savefig(paths[name], dpi=165, metadata={"Software": "Fibonacci window sweep"})
            fig.savefig(folder / f"{name}.svg", metadata={"Date": None})
        finally:
            plt.close(fig)

    save("guaranteed_fraction", plot_width_guarantees(bounds))
    save("guaranteed_count", plot_width_guarantees(bounds, normalized=False))
    save("window_rate_curves", plot_width_rates(rates, widths=widths, sizes=sizes))
    for size in sorted(bounds.N.unique()):
        save(f"window_heatmap_N{size}", plot_width_heatmap(rates, size))
    return paths
