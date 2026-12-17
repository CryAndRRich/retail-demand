# Owner: Duc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from retail_demand.config import FIGURES  # noqa: E402

CATEGORY_COLORS = {
    "baby_care": "#8d6e63",
    "hair_body_care": "#f4a261",
    "skin_care_cosmetics": "#e63946",
    "household_cleaning": "#2a9d8f",
    "food_drinks": "#fcbf49",
    "health_vitamins": "#457b9d",
}
MAIN = "#2a6f97"
ACCENT = "#c1121f"
GOOD = "#6a994e"
GREY = "#8d99ae"
STATUS = {"PASS": GOOD, "WARN": "#f4a261", "FAIL": ACCENT}

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 120,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.titlesize": 11,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})


def save(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    return path
