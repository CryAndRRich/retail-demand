"""Member 1 - generate daily weather for the 12 German states (2013-01-01 to 2015-07-31).

For every state in data/raw/store_states.csv and every calendar day in train.csv:
  temp_c   = yearly seasonal curve (cold in Jan, warm in Jul) + state climate offset
             + AR(1) synoptic & local weather noise, realistic for Germany (-10 to 35 C)
  rain_mm  = daily rainfall with higher rainy-day probability in autumn (Sep-Nov)
  is_rainy = 1 when rain_mm > 1.0 else 0

Run from the repo root:  python data_generation/weather.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "synthetic"
FIG = ROOT / "data_generation" / "figures"

DATE_START = "2013-01-01"
DATE_END = "2015-07-31"
WEATHER_COLS = ["state", "date", "temp_c", "rain_mm", "is_rainy"]

# Baseline German climate parameters (approximate DWD 1991-2020 normals)
BASE_TEMP_MEAN_C = 9.5       # annual mean temperature in Germany (C)
BASE_TEMP_AMP_C = 9.5        # seasonal half-range (~0 C in Jan, ~19 C in Jul)
TEMP_PEAK_DOY = 196          # mid-July (July 15) warmest day of year
TEMP_CLIP = (-10.0, 35.0)    # realistic German daily-mean temperature bounds

# AR(1) persistence for realistic multi-day heatwaves and cold fronts
SYNOPTIC_PHI = 0.72          # shared Germany-wide weather persistence
SYNOPTIC_SIGMA = 2.0         # daily innovation std (C)
LOCAL_PHI = 0.60             # state-specific weather persistence
LOCAL_SIGMA = 1.0            # daily innovation std (C)

# Rainfall parameters: more rainy days in autumn (peak around Nov 1)
BASE_RAIN_PROB = 0.39        # annual average rainy-day probability
RAIN_SEASON_AMP = 0.10       # autumn peak ~0.49, spring trough ~0.29
RAIN_PEAK_DOY = 305          # Nov 1 (peak autumn wetness)
TRACE_RAIN_PROB = 0.15       # chance of light drizzle (0.1-0.9 mm) on dry days
RAIN_GAMMA_SHAPE = 1.3       # right-skewed rainfall intensity on rainy days
RAIN_GAMMA_SCALE = 4.5       # mean rainy-day intensity ~ 1.1 + 5.85 = 7.0 mm
RAIN_MAX_MM = 60.0

# Regional climate offsets per German state:
#   state: (mean_temp_offset_c, amplitude_offset_c, rain_prob_offset)
# Maritime north (SH, HH, HB,NI): slightly cooler/milder swing, wetter
# Southwest/Rhine (BW, RP, HE, NW): slightly warmer
# Continental east & alpine south (BY, SN, TH, ST, BE): larger seasonal swing
STATE_CLIMATE = {
    "BE": (+0.2, +0.6, -0.04),
    "BW": (+0.8, +0.3, -0.02),
    "BY": (-0.7, +0.9, +0.03),
    "HB,NI": (-0.2, -0.8, +0.04),
    "HE": (+0.4, +0.1, -0.01),
    "HH": (-0.3, -1.0, +0.06),
    "NW": (+0.5, -0.5, +0.03),
    "RP": (+0.7, +0.1, -0.02),
    "SH": (-0.6, -1.2, +0.07),
    "SN": (-0.3, +0.7, -0.01),
    "ST": (-0.1, +0.5, -0.04),
    "TH": (-0.5, +0.4, +0.00),
}


def ar1_series(rng: np.random.Generator, n: int, phi: float, sigma: float) -> np.ndarray:
    """Zero-mean stationary AR(1) process."""
    eps = rng.normal(0.0, sigma, size=n)
    x = np.empty(n, dtype=np.float64)
    # Start from stationary distribution
    x[0] = rng.normal(0.0, sigma / np.sqrt(1.0 - phi ** 2))
    for t in range(1, n):
        x[t] = phi * x[t - 1] + eps[t]
    return x


def build() -> pd.DataFrame:
    """Generate daily weather for all 12 states over 2013-01-01 to 2015-07-31."""
    rng = np.random.default_rng(SEED)

    store_states = pd.read_csv(RAW / "store_states.csv")
    states = sorted(store_states["State"].dropna().unique().tolist())
    dates = pd.date_range(DATE_START, DATE_END, freq="D")
    n_days = len(dates)
    doy = dates.dayofyear.to_numpy()

    # Shared Germany-wide synoptic temperature anomaly so states co-move realistically
    synoptic_temp = ar1_series(rng, n_days, SYNOPTIC_PHI, SYNOPTIC_SIGMA)
    date_str = dates.strftime("%Y-%m-%d").to_numpy()

    frames = []
    for state in states:
        t_off, amp_off, r_off = STATE_CLIMATE[state]

        # Temperature: seasonal cosine curve + regional offset + synoptic + local AR(1) noise
        seasonal = (
            (BASE_TEMP_MEAN_C + t_off)
            + (BASE_TEMP_AMP_C + amp_off) * np.cos(2.0 * np.pi * (doy - TEMP_PEAK_DOY) / 365.25)
        )
        local_temp = ar1_series(rng, n_days, LOCAL_PHI, LOCAL_SIGMA)
        temp_c = np.clip(seasonal + synoptic_temp + local_temp, *TEMP_CLIP).round(1)

        # Rainfall: higher probability of rainy days in autumn (Sep-Nov)
        p_rain = np.clip(
            BASE_RAIN_PROB
            + RAIN_SEASON_AMP * np.cos(2.0 * np.pi * (doy - RAIN_PEAK_DOY) / 365.25)
            + r_off,
            0.10,
            0.75,
        )
        is_rain = rng.random(n_days) < p_rain
        heavy_rain = 1.1 + rng.gamma(RAIN_GAMMA_SHAPE, RAIN_GAMMA_SCALE, size=n_days)
        has_trace = rng.random(n_days) < TRACE_RAIN_PROB
        dry_rain = np.where(has_trace, rng.uniform(0.1, 0.9, size=n_days), 0.0)
        rain_mm = np.clip(np.where(is_rain, heavy_rain, dry_rain), 0.0, RAIN_MAX_MM).round(1)
        is_rainy = (rain_mm > 1.0).astype(np.int8)

        frames.append(
            pd.DataFrame(
                {
                    "state": state,
                    "date": date_str,
                    "temp_c": temp_c,
                    "rain_mm": rain_mm,
                    "is_rainy": is_rainy,
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    return df.sort_values(["state", "date"], ignore_index=True)[WEATHER_COLS]


def check(df: pd.DataFrame) -> None:
    """Validate weather_daily.parquet against WORK_SPLIT rules."""
    store_states = pd.read_csv(RAW / "store_states.csv")
    expected_states = sorted(store_states["State"].dropna().unique().tolist())
    expected_dates = pd.date_range(DATE_START, DATE_END, freq="D")

    assert list(df.columns) == WEATHER_COLS, f"unexpected columns: {list(df.columns)}"
    assert len(df) == len(expected_states) * len(expected_dates), "unexpected row count"
    assert not df.duplicated(["state", "date"]).any(), "duplicate (state, date) keys"
    assert df.isna().sum().sum() == 0, "missing values found"
    assert sorted(df["state"].unique().tolist()) == expected_states, "state mismatch"

    dt = pd.to_datetime(df["date"])
    assert dt.min() == expected_dates.min() and dt.max() == expected_dates.max(), "date range mismatch"
    assert df.groupby("state")["date"].nunique().eq(len(expected_dates)).all(), "date gaps in state"

    # Realistic German temperatures
    assert df["temp_c"].between(TEMP_CLIP[0], TEMP_CLIP[1]).all(), "temp_c out of realistic range"
    monthly_temp = df.groupby(dt.dt.month)["temp_c"].mean()
    assert monthly_temp[7] - monthly_temp[1] > 14.0, "weak winter-to-summer swing"
    assert df.groupby("state")["temp_c"].mean().nunique() > 1, "no state differences"

    # Rainfall and is_rainy consistency
    assert (df["rain_mm"] >= 0).all(), "negative rainfall"
    assert (df["is_rainy"] == (df["rain_mm"] > 1.0).astype(int)).all(), "is_rainy rule broken"
    monthly_rain = df.groupby(dt.dt.month)["is_rainy"].mean()
    autumn_rain = monthly_rain.loc[[9, 10, 11]].mean()
    spring_rain = monthly_rain.loc[[4, 5, 6]].mean()
    assert autumn_rain > spring_rain + 0.05, "autumn not rainier than spring"

    print(f"all checks OK: {len(df):,} rows ({len(expected_states)} states x {len(expected_dates)} days)")
    print(f"temp_c: min={df['temp_c'].min():.1f} C, mean={df['temp_c'].mean():.1f} C, max={df['temp_c'].max():.1f} C")
    print(f"Jan mean={monthly_temp[1]:.1f} C, Jul mean={monthly_temp[7]:.1f} C")
    print(f"rain_mm: mean={df['rain_mm'].mean():.2f} mm, max={df['rain_mm'].max():.1f} mm")
    print(
        f"is_rainy: overall={df['is_rainy'].mean():.1%}, "
        f"autumn={autumn_rain:.1%}, spring={spring_rain:.1%}"
    )


def make_plots(df: pd.DataFrame) -> None:
    """Create 2 weather check plots in data_generation/figures/."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    d = df.assign(dt=pd.to_datetime(df["date"]))
    d["month"] = d["dt"].dt.month

    # Figure 9: Temperature time series & regional seasonal comparison
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    daily = d.groupby("dt")["temp_c"].agg(["mean", "min", "max"])
    axes[0].fill_between(daily.index, daily["min"], daily["max"], color="#8ecae6", alpha=0.45,
                         label="State min-max range")
    axes[0].plot(daily.index, daily["mean"], color="#219ebc", lw=0.7, alpha=0.65,
                 label="Germany daily mean")
    axes[0].plot(daily.index, daily["mean"].rolling(30, center=True).mean(), color="#023047",
                 lw=2.0, label="30-day rolling mean")
    axes[0].axhline(0, color="gray", ls=":", lw=0.9)
    axes[0].set(
        title="Germany daily temperature (2013-01 to 2015-07)",
        xlabel="",
        ylabel="Temperature (°C)",
    )
    axes[0].legend(fontsize=8, loc="lower right")
    axes[0].grid(axis="y", alpha=0.25)

    sample_states = [
        ("BW", "BW (Southwest, warmer)", "#d62828"),
        ("SH", "SH (North coast, maritime)", "#2a6f97"),
        ("BY", "BY (South/Alpine, colder winters)", "#2a9d8f"),
    ]
    months = np.arange(1, 13)
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    for st, label, color in sample_states:
        m = d[d["state"] == st].groupby("month")["temp_c"].mean().reindex(months)
        axes[1].plot(months, m.values, marker="o", ms=4, lw=1.8, color=color, label=label)
    axes[1].set_xticks(months, month_labels, fontsize=8)
    axes[1].set(
        title="Monthly mean temperature: regional differences",
        xlabel="Month",
        ylabel="Mean temperature (°C)",
    )
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig9_weather_temperature.png", dpi=120)
    plt.close(fig)

    # Figure 10: Rainfall seasonality (autumn peak) & state climate summary
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    m_rain = d.groupby("month")["is_rainy"].mean().reindex(months) * 100
    colors = [
        "#e76f51" if m in (9, 10, 11) else ("#a8dadc" if m in (4, 5, 6) else "#457b9d")
        for m in months
    ]
    bars = axes[0].bar(months, m_rain.values, color=colors, width=0.68)
    for bar, val in zip(bars, m_rain.values):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.0f}%",
                     ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(months, month_labels, fontsize=8)
    axes[0].set_ylim(0, m_rain.max() + 9)
    axes[0].set(
        title="Rainy-day share by month (orange = autumn, light = spring)",
        xlabel="Month",
        ylabel="Rainy days (% with rain_mm > 1)",
    )
    axes[0].grid(axis="y", alpha=0.25)

    st_summary = d.groupby("state").agg(
        mean_temp=("temp_c", "mean"),
        rainy_pct=("is_rainy", lambda s: s.mean() * 100),
    )
    axes[1].scatter(st_summary["mean_temp"], st_summary["rainy_pct"], s=65, color="#1d3557", zorder=4)
    for st, row in st_summary.iterrows():
        axes[1].annotate(
            st,
            (row["mean_temp"], row["rainy_pct"]),
            xytext=(4, 3),
            textcoords="offset points",
            fontsize=8,
            color="#1d3557",
        )
    axes[1].set(
        title="State climate profile: mean temperature vs rainy-day share",
        xlabel="Annual mean temperature (°C)",
        ylabel="Rainy days (%)",
    )
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig10_weather_rainfall.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    df = build()
    check(df)
    df.to_parquet(OUT / "weather_daily.parquet", index=False)
    make_plots(df)
    print("saved", OUT / "weather_daily.parquet")
