"""
CoinDesk sentiment pipeline – week 8
====================================
Exports ONE CSV:
    project3/news_clean_data/clean_news_timeseries.csv
Steps
-----
Stage 2 : cleans
Stage 3 : VADER on `all_text`, filters (|compound| ≥ THR and ≥ 25-pct words),
          rescale to 0-100, produce raw/thr/final histograms, daily line,
          monthly heat-map, fear-and-greed gauge; write the CSV.
Stage 4 : confusion matrix
"""
from __future__ import annotations
import logging, time
from datetime import timedelta
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from sklearn.metrics import confusion_matrix, classification_report

# ----------------------------------------------------------------- logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
tqdm.pandas()

# ----------------------------------------------------------------- folders
def _ensure_dir(root: Path, sub: str | Path) -> Path:
    p = root / sub
    p.mkdir(parents=True, exist_ok=True)
    return p


def build_week_dirs(
    base_dir: str | Path | None = None,
    results_folder: str = "project3",
    data_sub: str = "news_clean_data",
    fig_sub: str = "news_figures",
) -> Dict[str, Path]:
    root = Path(base_dir).expanduser().resolve() if base_dir else Path.cwd().resolve()
    res_root = _ensure_dir(root, results_folder)
    return {
        "data_dir": _ensure_dir(res_root, data_sub),
        "fig_dir": _ensure_dir(res_root, fig_sub),
    }

# ----------------------------------------------------------------- Stage 2
def stage2_add_columns(df_raw: pd.DataFrame) -> pd.DataFrame:
    """
    Add `date` and `all_text` columns and return the DataFrame.
    No files are written in this stage.
    """
    df = df_raw.copy()

    # date column
    df = df.rename(columns={"date": "time"})
    df["time"] = pd.to_datetime(df["time"])
    df.insert(1, "date", df["time"].dt.date)

    # join title + body
    df["all_text"] = df["title"].fillna("").astype(str) + " " + df["body"].fillna("").astype(str)
    cols = list(df.columns)
    cols.insert(cols.index("body") + 1, cols.pop(cols.index("all_text")))
    return df[cols]

# ----------------------------------------------------------------- helpers
_VADER = SentimentIntensityAnalyzer()


def _vader_scores(txt: str) -> pd.Series:
    return pd.Series(_VADER.polarity_scores(txt))


def _add_word_filters(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["n_words"] = out["all_text"].astype(str).str.split().str.len()
    p25 = out.groupby("date")["n_words"].transform(lambda x: np.percentile(x, 25))
    out["below_p25"] = out["n_words"] < p25
    return out


def _rescale(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["compound_pct"] = (out["compound"] + 1.0) * 50.0
    return out

# ----------------------------------------------------------------- Stage 3
def stage3_sentiment_and_plots(
    df_clean: pd.DataFrame,
    dirs: Dict[str, Path],
    *,
    thr: float = 0.05,
) -> pd.DataFrame:
    """
    Run VADER on `all_text`, apply filters, create plots, and save the single CSV.
    """
    tic = time.time()
    logging.info("Stage 3 – VADER, filters, plots")

    df = df_clean.copy()
    df[["neg", "neu", "pos", "compound"]] = df["all_text"].progress_apply(_vader_scores)

    # filter 1 – |compound| ≥ thr
    df_thr = df.loc[df["compound"].abs() >= thr].copy()

    # filter 2 – drop articles below daily 25-pct word count
    df_final = _add_word_filters(df_thr).loc[lambda d: ~d["below_p25"]].copy()

    # labels + rescale
    df_final["sentiment"] = np.where(df_final["compound"] >= thr, "positive", "negative")
    df_final = _rescale(df_final)

    # --------------------------- plots
    _hist_grid(df,       dirs["fig_dir"] / "hist_raw.png",   "Sentiment – raw sample")
    _hist_grid(df_thr,   dirs["fig_dir"] / "hist_thr.png",   f"Sentiment – |compound| ≥ {thr}")
    _hist_grid(df_final, dirs["fig_dir"] / "hist_final.png", "Sentiment – final sample")

    _daily_line(df_final, dirs["fig_dir"] / "daily_avg_sentiment.png")
    _heatmap(df_final,    dirs["fig_dir"] / "monthly_avg_heatmap.png")
    _fear_greed_gauge(df_final, dirs["fig_dir"] / "fear_greed_gauge.png")

    # --------------------------- save ONE CSV
    out_csv = dirs["data_dir"] / "clean_news_timeseries.csv"
    df_final.to_csv(out_csv, index=False)
    logging.info("Wrote final time-series -> %s  (%.2f s)", out_csv.name, time.time() - tic)
    return df_final

# --------------------------- Stage 3 plot helpers
def _hist_grid(df: pd.DataFrame, fname: Path, title: str) -> None:
    cols  = ["compound", "pos", "neg", "neu"]
    labs  = ["Compound", "Positive", "Negative", "Neutral"]
    clrs  = ["#2E86AB", "#A23B72", "#F18F01", "#C73E1D"]

    fig, ax = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.98)
    for i, (c, l, col) in enumerate(zip(cols, labs, clrs)):
        r, cc = divmod(i, 2)
        ax[r, cc].hist(df[c], bins=50, color=col, alpha=0.7, edgecolor="white")
        ax[r, cc].set_title(l)
        ax[r, cc].grid(alpha=0.3, linewidth=0.5)
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def _daily_line(df: pd.DataFrame, fname: Path) -> None:
    daily = df.groupby("date")["compound_pct"].mean().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily = daily.sort_values("date")

    plt.figure(figsize=(15, 8))
    plt.plot(daily["date"], daily["compound_pct"], linewidth=1.5, color="#2E86AB")
    plt.fill_between(daily["date"], daily["compound_pct"], color="#2E86AB", alpha=0.3)
    plt.axhline(50, color="red", linestyle="--", alpha=0.7, label="Neutral (50)")
    plt.title("Daily Average Sentiment (0-100)")
    plt.xlabel("Date"); plt.ylabel("Avg Compound (%)")
    plt.grid(alpha=0.3, linewidth=0.5); plt.legend()
    plt.xticks(rotation=45); plt.tight_layout()
    plt.savefig(fname, dpi=150); plt.close()


def _heatmap(df: pd.DataFrame, fname: Path) -> None:
    daily = df.groupby("date")["compound_pct"].mean().reset_index()
    daily["date"] = pd.to_datetime(daily["date"])
    daily["year"] = daily["date"].dt.year
    daily["month"] = daily["date"].dt.month
    pivot = (
        daily.groupby(["year", "month"])["compound_pct"].mean()
        .unstack(fill_value=np.nan)
        .sort_index(ascending=False)
    )

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        pivot, annot=True, fmt=".1f", cmap="RdYlBu_r", center=50,
        cbar_kws={"label": "Avg Sentiment (%)"},
        linewidths=0.5, linecolor="white",
    )
    plt.title("Monthly Average Sentiment Heat-map")
    plt.xlabel("Month"); plt.ylabel("Year")
    plt.xticks(
        ticks=np.arange(12) + 0.5,
        labels=["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"],
        rotation=0,
    )
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def _fear_greed_gauge(df: pd.DataFrame, fname: Path) -> None:
    recent = df[df["date"] >= df["date"].max() - timedelta(days=6)]
    avg = recent["compound_pct"].mean()

    fig, ax = plt.subplots(figsize=(12, 8), subplot_kw=dict(projection="polar"))
    colors = ["#8B0000", "#FF4500", "#FFD700", "#90EE90", "#006400"]
    bounds = [0, 20, 40, 60, 80, 100]

    for i in range(5):
        t0, t1 = np.pi * (bounds[i] / 100), np.pi * (bounds[i + 1] / 100)
        ax.fill_between(np.linspace(t0, t1, 20), 0.5, 1, color=colors[i], alpha=0.8)

    for sc in [0, 25, 50, 75, 100]:
        ang = np.pi * (sc / 100)
        ax.plot([ang, ang], [0.5, 0.55], "k-", lw=1)
        ax.text(ang, 0.6, f"{sc}", ha="center", va="center", fontsize=10)

    needle = np.pi * (avg / 100)
    ax.plot([needle, needle], [0, 0.9], "k-", lw=8); ax.plot(needle, 0, "ko", ms=15)

    cat, col = _cat(avg)
    ax.text(np.pi / 2, 0.2, f"{avg:.0f}", ha="center", va="center", fontsize=60, weight="bold")
    plt.figtext(0.5, 0.15, "Last 7-day Average", ha="center", fontsize=13)
    plt.figtext(0.5, 0.10, f"Current Status: {cat}", ha="center", fontsize=15, weight="bold", color=col)

    ax.set_ylim(0, 1.3); ax.set_xlim(0, np.pi)
    ax.set_theta_zero_location("W"); ax.set_theta_direction(1)
    ax.grid(False); ax.set_rticks([]); ax.set_thetagrids([])
    plt.tight_layout(); plt.savefig(fname, dpi=150); plt.close()


def _cat(v: float) -> tuple[str, str]:
    if v < 20: return "Extreme Fear", "#8B0000"
    if v < 40: return "Fear", "#FF4500"
    if v < 60: return "Neutral", "#FFD700"
    if v < 80: return "Greed", "#90EE90"
    return "Extreme Greed", "#006400"

# ----------------------------------------------------------------- Stage 4
def stage4_confusion(
    df_sent: pd.DataFrame,
    dirs: Dict[str, Path],
) -> None:
    """
    If a `positive` (0/1) ground-truth column exists, create a confusion matrix
    and classification report.
    """
    if "positive" not in df_sent.columns or df_sent["positive"].isna().all():
        logging.info("Stage 4 – no ground-truth labels -> skipped")
        return

    tic = time.time()
    logging.info("Stage 4 – confusion matrix")

    df = df_sent.copy()
    df["predicted_positive"] = (df["sentiment"] == "positive").astype(int)

    cm = confusion_matrix(df["positive"], df["predicted_positive"])
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Neg", "Pos"], yticklabels=["Neg", "Pos"],
    )
    plt.title("Confusion Matrix")
    plt.ylabel("Actual"); plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(dirs["fig_dir"] / "confusion_matrix.png", dpi=150)
    plt.close()

    rep = classification_report(df["positive"], df["predicted_positive"])
    (dirs["fig_dir"] / "classification_report.txt").write_text(rep)

    logging.info("Stage 4 finished (%.2f s)", time.time() - tic)