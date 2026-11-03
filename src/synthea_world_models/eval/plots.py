"""Static figures for the markdown reports (PNG).

Colors are the validated reference categorical slots in fixed order (blue, orange, aqua, ...).
Aqua sits below 3:1 contrast on the light surface, so every series also gets its own marker
shape and a legend, and the reports carry the same numbers as tables.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, labelsize=9)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def reliability_figure(
    panels: Mapping[str, Mapping[str, Sequence[Sequence[float]]]],
    series_order: Sequence[str],
    title: str,
    path: Path,
    colors: Sequence[str] | None = None,
) -> Path:
    """One panel per evaluation set; each model is (mean prediction, observed rate, weight).

    ``colors`` overrides the slot order, for a subset of series validated as its own palette.
    """
    colors = SERIES if colors is None else colors
    fig, axes = plt.subplots(
        1, len(panels), figsize=(5.2 * len(panels), 4.8), squeeze=False, facecolor=SURFACE
    )
    for ax, (panel, models) in zip(axes[0], panels.items(), strict=True):
        _style(ax)
        ax.plot([0, 1], [0, 1], color=TEXT_2, linewidth=1, linestyle=(0, (4, 3)), zorder=1)
        for i, name in enumerate(series_order):
            if name not in models:
                continue
            mean_p, obs, _ = models[name]
            ax.plot(
                mean_p,
                obs,
                color=colors[i],
                linewidth=2,
                marker=MARKERS[i],
                markersize=8,
                markeredgecolor=SURFACE,
                markeredgewidth=2,
                label=name,
                zorder=2 + i,
            )
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xlabel("Mean predicted probability", color=TEXT_2, fontsize=10)
        ax.set_ylabel("Observed rate (patient-weighted)", color=TEXT_2, fontsize=10)
        ax.set_title(panel, color=TEXT, fontsize=11, loc="left")
        ax.legend(frameon=False, fontsize=9, labelcolor=TEXT, loc="upper left")
    fig.suptitle(title, color=TEXT, fontsize=12, x=0.02, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    return path
