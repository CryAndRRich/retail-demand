"""Plot style and a figure registry that saves numbered PNGs (fig01_..., fig02_...)."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: works in CI, scripts and notebooks
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402

log = logging.getLogger(__name__)

# Validated categorical palette (fixed order, never cycled) + chart chrome
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300",
          "#6250d6", "#e34948"]
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
STATUS = {"PASS": "#0ca30c", "WARN": "#fab219", "FAIL": "#d03b3b", "INFO": MUTED}
NEUTRAL = "#a8a79f"

# Category colour follows the entity (same colour in every plot)
CATEGORY_COLORS = dict(zip(C.CATEGORIES, SERIES))
KAGGLE_COLOR, SYN_COLOR = SERIES[0], SERIES[1]
SHORT = {"baby_care": "baby care", "hair_body_care": "hair & body",
         "skin_care_cosmetics": "skin care", "household_cleaning": "household",
         "food_drinks": "food & drinks", "health_vitamins": "vitamins"}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "figure.constrained_layout.use": True, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelsize": 10,
        "axes.labelcolor": INK_2, "axes.edgecolor": AXIS, "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": MUTED, "ytick.color": MUTED,
        "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
        "lines.linewidth": 2.0, "legend.frameon": False, "text.color": INK,
        "axes.prop_cycle": matplotlib.cycler(color=SERIES),
    })


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:60]


@dataclass
class FigureRecord:
    number: int
    name: str
    path: Path
    question: str
    caption: str


@dataclass
class FigureRegistry:
    """Saves figures as figNN_<name>.png and remembers which question each answers."""
    out_dir: Path
    watermark: str | None = None
    records: list[FigureRecord] = field(default_factory=list)
    show: bool = False  # True inside the notebook

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save(self, fig, name: str, question: str, caption: str,
             watermark: bool = False) -> FigureRecord:
        number = len(self.records) + 1
        if watermark and self.watermark:
            fig.text(0.99, 1.0, self.watermark, ha="right", va="bottom",
                     fontsize=9, color=STATUS["FAIL"], weight="bold")
        path = self.out_dir / f"fig{number:02d}_{slug(name)}.png"
        fig.savefig(path)
        if self.show:
            plt.show()
        plt.close(fig)
        rec = FigureRecord(number, name, path, question, caption)
        self.records.append(rec)
        log.info("Saved %s", path.name)
        return rec

    def clean_old(self) -> None:
        """Remove figNN_*.png from a previous run so numbering never mixes runs."""
        for p in self.out_dir.glob("fig[0-9][0-9]_*.png"):
            p.unlink()


def euro_formatter(ax, axis: str = "y") -> None:
    fmt = matplotlib.ticker.FuncFormatter(
        lambda v, _: f"€{v/1e6:.1f}M" if abs(v) >= 1e6 else
        (f"€{v/1e3:.0f}k" if abs(v) >= 1e3 else f"€{v:.0f}"))
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def pct_formatter(ax, axis: str = "y", decimals: int = 0) -> None:
    fmt = matplotlib.ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def bar_labels(ax, bars, fmt: str = "{:.0f}") -> None:
    for b in bars:
        h = b.get_height()
        ax.annotate(fmt.format(h), (b.get_x() + b.get_width() / 2, h),
                    ha="center", va="bottom" if h >= 0 else "top", fontsize=8, color=INK_2,
                    xytext=(0, 2 if h >= 0 else -2), textcoords="offset points")
