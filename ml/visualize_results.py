"""
visualize_results.py
====================

Automatically visualizes the LATEST PureEdgeSim simulation run.

Expected project structure:
    PureEdgeSim/
    ├── adaptive_dataset.csv
    ├── ml/
    │   └── visualize_results.py
    └── PureEdgeSim/
        └── output/
            ├── 2026-08-20_16-06-32/
            │   └── Sequential_simulation.csv
            ├── 2026-08-20_17-10-25/
            │   └── Sequential_simulation.csv
            └── ...

Run from the ml folder:
    python visualize_results.py

Optional:
    python visualize_results.py --run 2026-08-20_16-06-32
    python visualize_results.py --out my_results

The script:
1. Finds the newest PureEdgeSim output folder automatically.
2. Reads Sequential_simulation.csv.
3. Compares FCFS, PRIORITY, MIN_MIN and ROUND_ROBIN.
4. Generates scheduler-comparison graphs and CSV summaries, styled for
   direct use in a research paper or technical report (serif type,
   colorblind-safe palette, PNG + vector PDF export).
5. If ../adaptive_dataset.csv exists, also tunes and evaluates a
   Bagging (bootstrap-aggregated decision tree) scheduler-selection
   model, matching the exact group-aware training pipeline used in
   train_model.py (CLOUD_ONLY removal, zero-variance-column drop,
   per-task/per-device feature engineering, StratifiedGroupKFold,
   balanced-accuracy hyperparameter search), and generates the
   accompanying paper-ready figures (confusion matrix, per-fold
   accuracy/balanced-accuracy curve, metrics panel, tree-averaged
   feature importance).
"""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import joblib
import matplotlib as mpl
mpl.use("Agg")  # non-interactive backend: avoids Tk/GUI thread errors on
# Windows when joblib (RandomizedSearchCV n_jobs=-1) spawns
# worker processes; this script only ever saves figures,
# it never needs to display one.
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import BaggingClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")


ALGORITHMS = ["FCFS", "MIN_MIN", "PRIORITY", "ROUND_ROBIN"]

# Okabe-Ito colorblind-safe palette, standard in journal figures.
SCHEDULER_COLORS = {
    "FCFS": "#0072B2",
    "MIN_MIN": "#E69F00",
    "PRIORITY": "#009E73",
    "ROUND_ROBIN": "#D55E00",
}

# Extra accent colors for reference lines / secondary series.
ACCENT_MEAN = "#CC79A7"
ACCENT_NEUTRAL = "#555555"

FIGURE_DPI = 300
EXPORT_VECTOR_PDF = True

# Best hyperparameters found by a prior full RandomizedSearchCV run of
# train_model.py against this dataset. Used as the instant --quick
# default so a full search isn't required on every run.
DEFAULT_TUNED_PARAMS = {
    "n_estimators": 500,
    "max_samples": 1.0,
    "max_features": 0.5,
    "bootstrap": False,
    "estimator__max_depth": 20,
    "estimator__class_weight": None,
}

# Hyperparameter search space, identical to train_model.py, so a
# from-scratch search here reproduces the same result.
PARAM_DIST = {
    "n_estimators": [100, 200, 300, 500, 700],
    "max_samples": [0.6, 0.7, 0.8, 0.9, 1.0],
    "max_features": [0.5, 0.7, 0.8, 1.0],
    "bootstrap": [True, False],
    "estimator__max_depth": [5, 10, 15, 20, None],
    "estimator__class_weight": [None, "balanced"],
}


def apply_paper_style() -> None:
    """Global matplotlib theme tuned to look like a published figure:
    serif type, thin dark axes, restrained gridlines, high-DPI raster
    export and true vector PDF export for camera-ready use."""

    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": FIGURE_DPI,
        "savefig.bbox": "tight",
        "figure.dpi": 120,

        "font.family": "serif",
        "font.serif": [
            "Times New Roman", "Nimbus Roman", "DejaVu Serif", "Georgia",
        ],
        "mathtext.fontset": "stix",

        "axes.titlesize": 15,
        "axes.titleweight": "bold",
        "axes.labelsize": 12,
        "axes.labelweight": "medium",
        "axes.linewidth": 1.0,
        "axes.edgecolor": "#2B2B2B",
        "axes.grid": True,
        "axes.axisbelow": True,

        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.color": "#2B2B2B",
        "ytick.color": "#2B2B2B",
        "xtick.direction": "out",
        "ytick.direction": "out",

        "grid.color": "#B5B5B5",
        "grid.linewidth": 0.6,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",

        "legend.fontsize": 10,
        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "#CCCCCC",
        "legend.fancybox": False,

        "lines.linewidth": 2.2,
        "lines.markersize": 6.5,
        "lines.markeredgecolor": "white",
        "lines.markeredgewidth": 0.8,

        # Keep PDF/PS output as real vector text, not paths, so figures
        # stay editable and small when placed in a LaTeX document.
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


apply_paper_style()


def setup_plot(title, xlabel=None, ylabel=None, figsize=(10, 6)):
    """Create a clean, journal-figure-style axis: serif title, thin
    dark spines, restrained gridlines, no chart-junk."""
    fig, ax = plt.subplots(figsize=figsize)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_title(
        title,
        fontsize=15,
        fontweight="bold",
        pad=14,
        color="#1A1A1A",
    )

    if xlabel:
        ax.set_xlabel(xlabel, fontsize=11.5, labelpad=8, color="#1A1A1A")

    if ylabel:
        ax.set_ylabel(ylabel, fontsize=11.5, labelpad=8, color="#1A1A1A")

    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.32, color="#9CA3AF")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#2B2B2B")
    ax.spines["bottom"].set_color("#2B2B2B")
    ax.spines["left"].set_linewidth(1.0)
    ax.spines["bottom"].set_linewidth(1.0)

    ax.tick_params(axis="both", labelsize=10, colors="#2B2B2B", length=4, width=0.9)

    return fig, ax


def add_panel_label(ax, label, x=-0.12, y=1.06):
    """Add a bold (a)/(b)/(c)-style panel label, as used in multi-panel
    figures in academic papers."""
    ax.text(
        x, y, label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        ha="left",
        va="bottom",
        color="#111111",
    )


def style_legend(ax, **kwargs):
    defaults = dict(
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        edgecolor="#CCCCCC",
        fontsize=9.5,
        loc="best",
    )
    defaults.update(kwargs)
    return ax.legend(**defaults)


def add_bar_labels(ax, bars, fmt="{:.1f}"):
    for bar in bars:
        height = bar.get_height()
        if height != height:
            continue

        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="semibold",
            color="#1A1A1A",
        )


def scheduler_bar(ax, values):
    labels = list(values.index)
    colors = [SCHEDULER_COLORS.get(label, "#6B7280") for label in labels]

    bars = ax.bar(
        labels,
        values.values,
        color=colors,
        edgecolor="white",
        linewidth=1.3,
        width=0.66,
        zorder=3,
    )

    return bars


def savefig(path: Path):
    """Save the current figure as a high-resolution PNG and, when
    EXPORT_VECTOR_PDF is enabled, an accompanying vector PDF suitable
    for direct inclusion in a LaTeX / Word manuscript."""
    plt.tight_layout()
    path = Path(path)

    plt.savefig(path, dpi=FIGURE_DPI, bbox_inches="tight", facecolor="white")

    if EXPORT_VECTOR_PDF:
        try:
            plt.savefig(path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
        except Exception as exc:  # pragma: no cover - never block PNG output
            print(f"  (vector PDF export skipped for {path.name}: {exc})")

    plt.close()


# ---------------------------------------------------------------------
# Argument handling
# ---------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Visualize the latest PureEdgeSim simulation run."
    )

    parser.add_argument(
        "--run",
        default=None,
        help=(
            "Specific PureEdgeSim run folder name, e.g. "
            "2026-08-20_16-06-32. If omitted, the newest run is used."
        ),
    )

    parser.add_argument(
        "--out",
        default=None,
        help=(
            "Output folder. If omitted, results are written inside the "
            "selected run folder as visualization_results."
        ),
    )

    parser.add_argument(
        "--dataset",
        default=None,
        help=(
            "Optional adaptive ML dataset. Default: ../adaptive_dataset.csv "
            "relative to this script."
        ),
    )

    parser.add_argument(
        "--tune-iters",
        type=int,
        default=40,
        help=(
            "Number of RandomizedSearchCV candidates to try when tuning "
            "the Bagging scheduler-selection model (default: 40). "
            "Higher values search more thoroughly but take longer."
        ),
    )

    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of stratified cross-validation folds (default: 5).",
    )

    parser.add_argument(
        "--quick",
        action="store_true",
        help=(
            "Skip hyperparameter search and fit the Bagging model with "
            "strong known-good defaults. Much faster, slightly less "
            "accurate than a full search."
        ),
    )

    parser.add_argument(
        "--no-pdf",
        action="store_true",
        help="Skip vector PDF export and only save PNG figures.",
    )

    return parser.parse_args()


# ---------------------------------------------------------------------
# Path discovery
# ---------------------------------------------------------------------

def find_project_root(script_dir: Path) -> Path:
    """
    Normally:
        project_root = C:/Users/.../PureEdgeSim
        script_dir   = project_root/ml
    """
    if (script_dir.parent / "PureEdgeSim" / "output").is_dir():
        return script_dir.parent

    if (script_dir / "PureEdgeSim" / "output").is_dir():
        return script_dir

    # Walk upward as a fallback.
    for parent in [script_dir, *script_dir.parents]:
        if (parent / "PureEdgeSim" / "output").is_dir():
            return parent

    raise FileNotFoundError(
        "Could not find the PureEdgeSim/output folder. "
        "Make sure visualize_results.py is inside the project."
    )


def find_latest_run(project_root: Path, run_name: str | None) -> Path:
    output_root = project_root / "PureEdgeSim" / "output"

    if not output_root.is_dir():
        raise FileNotFoundError(f"Output folder not found: {output_root}")

    run_dirs = [
        p for p in output_root.iterdir()
        if p.is_dir() and (p / "Sequential_simulation.csv").is_file()
    ]

    if not run_dirs:
        raise FileNotFoundError(
            f"No PureEdgeSim runs containing Sequential_simulation.csv "
            f"were found in:\n{output_root}"
        )

    if run_name:
        selected = output_root / run_name

        if not selected.is_dir():
            raise FileNotFoundError(
                f"Requested run folder does not exist:\n{selected}"
            )

        csv_path = selected / "Sequential_simulation.csv"

        if not csv_path.is_file():
            raise FileNotFoundError(
                f"Sequential_simulation.csv not found in:\n{selected}"
            )

        return selected

    # PureEdgeSim timestamp folder names sort chronologically.
    # mtime is used as a second safety check.
    run_dirs.sort(key=lambda p: (p.name, p.stat().st_mtime))

    return run_dirs[-1]


# ---------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------

def read_simulation_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)

    # Strip accidental whitespace from PureEdgeSim column names.
    df.columns = [str(c).strip() for c in df.columns]

    required = [
        "Orchestration algorithm",
        "Edge devices count",
        "Number of generated tasks",
        "Tasks successfully executed",
        "Total tasks execution delay (s)",
        "Average execution delay (s)",
        "Total tasks waiting time (s)",
        "Average waiting time (s)",
        "Total network traffic (MBytes)",
        "Average CPU usage (%)",
        "Energy consumption of computing nodes (Wh)",
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            "The PureEdgeSim CSV is missing expected columns:\n"
            + "\n".join(f"  - {c}" for c in missing)
        )

    df["Orchestration algorithm"] = (
        df["Orchestration algorithm"]
        .astype(str)
        .str.strip()
        .str.upper()
    )

    # Keep only scheduler rows.
    df = df[df["Orchestration algorithm"].isin(ALGORITHMS)].copy()

    if df.empty:
        raise ValueError("No FCFS/PRIORITY/MIN_MIN/ROUND_ROBIN rows found.")

    # Convert useful numeric columns safely.
    numeric_columns = [
        c for c in df.columns
        if c not in [
            "Orchestration architecture",
            "Orchestration algorithm",
            "List of remaining power (%) (only battery powered devices / 0 = dead)",
            "List of the time when each device died (s)",
        ]
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df.reset_index(drop=True)


# ---------------------------------------------------------------------
# Scheduler metrics
# ---------------------------------------------------------------------

def add_derived_metrics(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    generated = df["Number of generated tasks"].replace(0, pd.NA)

    df["success_rate"] = (
            df["Tasks successfully executed"] / generated * 100
    ).fillna(0)

    df["failure_rate"] = (100 - df["success_rate"]).clip(lower=0)

    return df


def make_scenario_id(df: pd.DataFrame) -> pd.DataFrame:
    """
    A scenario is identified by architecture + edge-device count +
    generated-task count.

    Each scenario normally has four rows, one per scheduler.
    """
    df = df.copy()

    df["scenario_id"] = (
            df["Orchestration architecture"].astype(str)
            + "|devices="
            + df["Edge devices count"].astype(str)
            + "|tasks="
            + df["Number of generated tasks"].astype(str)
    )

    return df


# ---------------------------------------------------------------------
# Best scheduler calculation
# ---------------------------------------------------------------------

def calculate_best_scheduler(df: pd.DataFrame) -> pd.DataFrame:
    """
    Determine the best scheduler for each scenario using the project's
    stated priority:

        1. Higher success rate
        2. Lower total execution delay
        3. Lower energy consumption
        4. Lower average waiting time

    This is only used for visualization/summary generation from the
    PureEdgeSim CSV. It does NOT replace adaptive_dataset.csv.
    """
    records = []

    for scenario_id, group in df.groupby("scenario_id", sort=False):
        group = group.copy()

        # Lexicographic ranking implements the project's stated criteria.
        group = group.sort_values(
            by=[
                "success_rate",
                "Total tasks execution delay (s)",
                "Energy consumption of computing nodes (Wh)",
                "Average waiting time (s)",
            ],
            ascending=[False, True, True, True],
            kind="stable",
        )

        winner = group.iloc[0]

        records.append({
            "scenario_id": scenario_id,
            "edge_devices": winner["Edge devices count"],
            "generated_tasks": winner["Number of generated tasks"],
            "bestScheduler": winner["Orchestration algorithm"],
            "best_success_rate": winner["success_rate"],
            "best_execution_delay_s": winner["Total tasks execution delay (s)"],
            "best_energy_wh": winner["Energy consumption of computing nodes (Wh)"],
            "best_average_waiting_s": winner["Average waiting time (s)"],
        })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------

def plot_scheduler_distribution(best_df: pd.DataFrame, out: Path):
    counts = (
        best_df["bestScheduler"]
        .value_counts()
        .reindex(ALGORITHMS, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(8, 7))
    fig.patch.set_facecolor("white")

    colors = [SCHEDULER_COLORS[a] for a in counts.index]

    wedges, _, autotexts = ax.pie(
        counts.values,
        labels=None,
        colors=colors,
        autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
        startangle=90,
        counterclock=False,
        pctdistance=0.72,
        wedgeprops={
            "width": 0.42,
            "edgecolor": "white",
            "linewidth": 2,
        },
    )

    for t in autotexts:
        t.set_fontsize(10)
        t.set_fontweight("bold")
        t.set_color("white")

    ax.text(
        0,
        0.05,
        f"{len(best_df)}",
        ha="center",
        va="center",
        fontsize=22,
        fontweight="bold",
        color="#202124",
    )
    ax.text(
        0,
        -0.13,
        "Scenarios",
        ha="center",
        va="center",
        fontsize=10,
        color="#6B7280",
    )

    ax.legend(
        wedges,
        [f"{a}  ({counts[a]})" for a in counts.index],
        title="Best scheduler",
        loc="lower center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
        frameon=False,
    )

    ax.set_title(
        "Best Scheduler Distribution",
        fontsize=17,
        fontweight="bold",
        pad=18,
    )

    savefig(out / "01_best_scheduler_distribution.png")


METRIC_DISPLAY_NAMES = {
    "success_rate": "Success\nRate",
    "execution_delay_s": "Execution\nDelay",
    "waiting_time_s": "Waiting\nTime",
    "energy_wh": "Energy\nUse",
    "cpu_usage": "CPU\nUtilization",
    "network_traffic_mb": "Network\nTraffic",
}

# Metrics where a higher raw value is the better outcome. Every other
# metric in the summary table is treated as "lower is better" when
# building the normalized comparison score below.
BENEFIT_METRICS = {"success_rate", "cpu_usage"}


def compute_algorithm_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-scheduler mean of the core simulation metrics, in the fixed
    ALGORITHMS order so every comparison chart lines the four schedulers
    up consistently."""

    return (
        df.groupby("Orchestration algorithm")
        .agg(
            success_rate=("success_rate", "mean"),
            execution_delay_s=("Total tasks execution delay (s)", "mean"),
            waiting_time_s=("Average waiting time (s)", "mean"),
            energy_wh=("Energy consumption of computing nodes (Wh)", "mean"),
            cpu_usage=("Average CPU usage (%)", "mean"),
            network_traffic_mb=("Total network traffic (MBytes)", "mean"),
        )
        .reindex(ALGORITHMS)
    )


def compute_normalized_scores(summary: pd.DataFrame) -> pd.DataFrame:
    """Min-max normalize every metric to a 0-100 scale where 100 is
    always the best-performing scheduler for that metric (cost metrics
    are inverted), so metrics with different units and scales can be
    plotted side by side on one chart."""

    scores = pd.DataFrame(index=summary.index, columns=summary.columns, dtype=float)

    for column in summary.columns:
        values = summary[column].astype(float)
        vmin, vmax = values.min(), values.max()
        spread = vmax - vmin

        if spread == 0 or pd.isna(spread):
            scores[column] = 100.0
            continue

        if column in BENEFIT_METRICS:
            scores[column] = (values - vmin) / spread * 100
        else:
            scores[column] = (vmax - values) / spread * 100

    return scores


def plot_algorithm_comparison_chart(summary: pd.DataFrame, out: Path):
    """Single grouped-bar figure comparing all four schedulers across
    every core metric at once, on a common normalized 0-100 scale
    (higher = better), for a quick at-a-glance ranking."""

    scores = compute_normalized_scores(summary)
    scores.to_csv(out / "algorithm_comparison_normalized_scores.csv")

    metrics = list(scores.columns)
    n_metrics = len(metrics)
    present_algorithms = [a for a in ALGORITHMS if a in scores.index]
    n_algos = len(present_algorithms)

    fig, ax = setup_plot(
        "Comprehensive Scheduler Comparison",
        None,
        "Normalized Performance Score (0-100, higher is better)",
        figsize=(13, 7.5),
    )

    group_width = 0.82
    bar_width = group_width / n_algos
    x = np.arange(n_metrics)

    for i, algorithm in enumerate(present_algorithms):
        offsets = x - group_width / 2 + bar_width * i + bar_width / 2
        values = scores.loc[algorithm, metrics].values.astype(float)

        bars = ax.bar(
            offsets, values,
            width=bar_width * 0.90,
            color=SCHEDULER_COLORS[algorithm],
            edgecolor="white",
            linewidth=1.0,
            label=algorithm,
            zorder=3,
        )

        for bar, value in zip(bars, values):
            ax.annotate(
                f"{value:.0f}",
                xy=(bar.get_x() + bar.get_width() / 2, value),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="semibold",
                color="#1A1A1A",
            )

    for boundary in np.arange(0.5, n_metrics - 0.5, 1):
        ax.axvline(boundary, color="#E5E7EB", linewidth=0.8, zorder=1)

    ax.axhline(100, color="#9CA3AF", linewidth=0.9, linestyle=":", zorder=1)
    ax.set_xticks(x)
    ax.set_xticklabels([METRIC_DISPLAY_NAMES.get(m, m) for m in metrics], fontsize=10.5)
    ax.set_xlim(-0.5, n_metrics - 0.5)
    ax.set_ylim(0, 114)

    style_legend(
        ax,
        ncol=n_algos,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        fontsize=10.5,
    )

    savefig(out / "07a_algorithm_comparison_grouped.png")


def plot_algorithm_radar_chart(summary: pd.DataFrame, out: Path):
    """Spider/radar chart giving a holistic, single-glance view of how
    each scheduler trades off across all metrics simultaneously - a
    standard multi-criteria comparison figure for papers."""

    scores = compute_normalized_scores(summary)
    metrics = list(scores.columns)
    labels = [METRIC_DISPLAY_NAMES.get(m, m).replace("\n", " ") for m in metrics]
    n_metrics = len(metrics)

    angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(8.5, 8.5), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11, color="#1A1A1A")

    ax.set_rlabel_position(0)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8, color="#6B7280")
    ax.set_ylim(0, 100)

    ax.grid(color="#B5B5B5", linewidth=0.6, alpha=0.4, linestyle="--")
    ax.spines["polar"].set_color("#2B2B2B")
    ax.spines["polar"].set_linewidth(1.0)

    for algorithm in ALGORITHMS:
        if algorithm not in scores.index:
            continue

        values = scores.loc[algorithm, metrics].astype(float).tolist()
        values += values[:1]
        color = SCHEDULER_COLORS[algorithm]

        ax.plot(
            angles, values,
            linewidth=2.3, color=color, marker="o", markersize=5.5,
            label=algorithm, zorder=3,
        )
        ax.fill(angles, values, color=color, alpha=0.12, zorder=2)

    ax.set_title(
        "Multi-Criteria Scheduler Comparison\n(Normalized Score, higher is better)",
        fontsize=14.5, fontweight="bold", pad=32, color="#1A1A1A",
    )

    style_legend(ax, loc="upper right", bbox_to_anchor=(1.32, 1.12))

    savefig(out / "07b_algorithm_radar_comparison.png")


def plot_algorithm_summary(df: pd.DataFrame, out: Path):
    summary = compute_algorithm_summary(df)

    summary.to_csv(out / "algorithm_summary.csv")

    plot_algorithm_comparison_chart(summary, out)
    plot_algorithm_radar_chart(summary, out)

    metrics = [
        (
            "success_rate",
            "Average Success Rate by Scheduler",
            "Success Rate (%)",
            "02_success_rate_by_scheduler.png",
            "{:.1f}",
        ),
        (
            "execution_delay_s",
            "Average Execution Delay by Scheduler",
            "Total Execution Delay (s)",
            "03_execution_delay_by_scheduler.png",
            "{:.1f}",
        ),
        (
            "waiting_time_s",
            "Average Waiting Time by Scheduler",
            "Average Waiting Time (s)",
            "04_waiting_time_by_scheduler.png",
            "{:.1f}",
        ),
        (
            "energy_wh",
            "Average Energy Consumption by Scheduler",
            "Energy Consumption (Wh)",
            "05_energy_by_scheduler.png",
            "{:.2f}",
        ),
        (
            "cpu_usage",
            "Average CPU Utilization by Scheduler",
            "CPU Utilization (%)",
            "06_cpu_usage_by_scheduler.png",
            "{:.1f}",
        ),
        (
            "network_traffic_mb",
            "Average Network Traffic by Scheduler",
            "Network Traffic (MB)",
            "07_network_traffic_by_scheduler.png",
            "{:.1f}",
        ),
    ]

    for column, title, ylabel, filename, fmt in metrics:
        fig, ax = setup_plot(title, "Scheduler", ylabel, figsize=(9, 6))
        bars = scheduler_bar(ax, summary[column])
        add_bar_labels(ax, bars, fmt)
        ax.set_ylim(bottom=0)

        # Highlight the strongest value for the metric.
        if column == "success_rate" or column == "cpu_usage":
            best = summary[column].idxmax()
        else:
            best = summary[column].idxmin()

        ax.text(
            0.98,
            0.96,
            f"Best: {best}",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=10,
            fontweight="bold",
            color=SCHEDULER_COLORS.get(best, "#202124"),
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="white",
                edgecolor="#E5E7EB",
            ),
        )

        savefig(out / filename)


def _plot_scheduler_lines(
        df,
        x_col,
        y_col,
        title,
        xlabel,
        ylabel,
        filename,
        out,
):
    grouped = (
        df.groupby([x_col, "Orchestration algorithm"])[y_col]
        .mean()
        .unstack()
        .reindex(columns=ALGORITHMS)
        .sort_index()
    )

    fig, ax = setup_plot(title, xlabel, ylabel, figsize=(11, 6.5))

    for algorithm in ALGORITHMS:
        if algorithm not in grouped.columns:
            continue

        series = grouped[algorithm].dropna()

        ax.plot(
            series.index,
            series.values,
            marker="o",
            markersize=4.5,
            linewidth=2.4,
            label=algorithm,
            color=SCHEDULER_COLORS[algorithm],
        )

    style_legend(ax)
    ax.margins(x=0.02)

    savefig(out / filename)


def plot_success_vs_devices(df: pd.DataFrame, out: Path):
    _plot_scheduler_lines(
        df,
        "Edge devices count",
        "success_rate",
        "Scheduler Success Rate Under Increasing Edge-Node Availability",
        "Number of Edge Devices",
        "Success Rate (%)",
        "08_success_rate_vs_edge_devices.png",
        out,
    )


def plot_delay_vs_devices(df: pd.DataFrame, out: Path):
    _plot_scheduler_lines(
        df,
        "Edge devices count",
        "Total tasks execution delay (s)",
        "Scheduler Execution Delay Under Increasing Edge-Node Availability",
        "Number of Edge Devices",
        "Total Execution Delay (s)",
        "09_execution_delay_vs_edge_devices.png",
        out,
    )


def plot_energy_vs_devices(df: pd.DataFrame, out: Path):
    _plot_scheduler_lines(
        df,
        "Edge devices count",
        "Energy consumption of computing nodes (Wh)",
        "Scheduler Energy Consumption Under Increasing Edge-Node Availability",
        "Number of Edge Devices",
        "Energy Consumption (Wh)",
        "10_energy_vs_edge_devices.png",
        out,
    )


def plot_results_dashboard(df: pd.DataFrame, best_df: pd.DataFrame, out: Path):
    """
    Create a single presentation-ready project-results dashboard.
    This is intentionally generated as one image for PPT/report use.
    """
    summary = (
        df.groupby("Orchestration algorithm")
        .agg(
            success_rate=("success_rate", "mean"),
            delay=("Total tasks execution delay (s)", "mean"),
            energy=("Energy consumption of computing nodes (Wh)", "mean"),
        )
        .reindex(ALGORITHMS)
    )

    best_counts = (
        best_df["bestScheduler"]
        .value_counts()
        .reindex(ALGORITHMS, fill_value=0)
    )

    fig = plt.figure(figsize=(16, 10), facecolor="white")
    gs = fig.add_gridspec(
        2,
        3,
        height_ratios=[1.0, 1.55],
        hspace=0.38,
        wspace=0.28,
    )

    fig.suptitle(
        "Edge-AI Based Resource Management System",
        fontsize=21,
        fontweight="bold",
        color="#111827",
        y=0.985,
    )

    fig.text(
        0.5,
        0.945,
        "PureEdgeSim Scheduler Evaluation Dashboard",
        ha="center",
        fontsize=11,
        color="#6B7280",
    )

    # --- KPI cards ---
    kpis = [
        ("SCENARIOS", len(best_df), "#4C78A8"),
        (
            "TOP SCHEDULER",
            best_counts.idxmax(),
            SCHEDULER_COLORS[best_counts.idxmax()],
        ),
        (
            "TOP SCHEDULER SHARE",
            f"{best_counts.max() / max(len(best_df), 1) * 100:.1f}%",
            SCHEDULER_COLORS[best_counts.idxmax()],
        ),
    ]

    for i, (label, value, color) in enumerate(kpis):
        ax = fig.add_subplot(gs[0, i])
        ax.set_facecolor("white")
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.text(
            0.08,
            0.70,
            label,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            color="#6B7280",
        )
        ax.text(
            0.08,
            0.35,
            str(value),
            transform=ax.transAxes,
            fontsize=22 if len(str(value)) < 12 else 16,
            fontweight="bold",
            color=color,
        )

        ax.axvline(
            0.035,
            ymin=0.16,
            ymax=0.84,
            linewidth=5,
            color=color,
        )

    # --- Success rate ---
    ax1 = fig.add_subplot(gs[1, 0])
    ax1.set_facecolor("white")
    bars = ax1.bar(
        ALGORITHMS,
        summary["success_rate"],
        color=[SCHEDULER_COLORS[a] for a in ALGORITHMS],
        width=0.66,
    )
    ax1.set_title("Average Success Rate", fontweight="bold", fontsize=12)
    ax1.set_ylabel("Percent")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(axis="y", alpha=0.2, linestyle="--")
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    add_bar_labels(ax1, bars, "{:.1f}")

    # --- Delay ---
    ax2 = fig.add_subplot(gs[1, 1])
    ax2.set_facecolor("white")
    bars = ax2.bar(
        ALGORITHMS,
        summary["delay"],
        color=[SCHEDULER_COLORS[a] for a in ALGORITHMS],
        width=0.66,
    )
    ax2.set_title("Average Execution Delay", fontweight="bold", fontsize=12)
    ax2.set_ylabel("Seconds")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(axis="y", alpha=0.2, linestyle="--")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    add_bar_labels(ax2, bars, "{:.1f}")

    # --- Energy ---
    ax3 = fig.add_subplot(gs[1, 2])
    ax3.set_facecolor("white")
    bars = ax3.bar(
        ALGORITHMS,
        summary["energy"],
        color=[SCHEDULER_COLORS[a] for a in ALGORITHMS],
        width=0.66,
    )
    ax3.set_title("Average Energy Consumption", fontweight="bold", fontsize=12)
    ax3.set_ylabel("Wh")
    ax3.tick_params(axis="x", rotation=30)
    ax3.grid(axis="y", alpha=0.2, linestyle="--")
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)
    add_bar_labels(ax3, bars, "{:.2f}")

    fig.text(
        0.5,
        0.025,
        "Higher success rate is better; lower execution delay and energy consumption are better.",
        ha="center",
        fontsize=9,
        color="#6B7280",
    )

    fig.savefig(
        out / "00_project_results_dashboard.png",
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor=fig.get_facecolor(),
        )
    plt.close(fig)


# ---------------------------------------------------------------------
# ML: scheduler-selection model (mirrors train_model.py exactly)
# ---------------------------------------------------------------------

def engineer_ml_features(df: pd.DataFrame) -> pd.DataFrame:
    """Per-task / per-device ratio features - re-expressions of columns
    already in the dataset, not synthetic data. Identical to
    train_model.py; each is only added when its source columns exist,
    so the script still runs against older dataset versions."""

    df = df.copy()

    if {"totalMips", "totalTasks"}.issubset(df.columns):
        df["compute_per_task"] = df["totalMips"] / (df["totalTasks"] + 1)

    if {"totalAvailableRam", "totalTasks"}.issubset(df.columns):
        df["ram_per_task"] = df["totalAvailableRam"] / (df["totalTasks"] + 1)

    if {"totalAvailableStorage", "totalTasks"}.issubset(df.columns):
        df["storage_per_task"] = df["totalAvailableStorage"] / (df["totalTasks"] + 1)

    if {"totalMips", "edgeDeviceCount"}.issubset(df.columns):
        df["mips_per_edge_device"] = df["totalMips"] / (df["edgeDeviceCount"] + 1)

    return df


def build_tuned_bagging(params: dict) -> BaggingClassifier:
    """Construct a BaggingClassifier from a flat hyperparameter dict,
    identical in structure to train_model.py's build_tuned_model()."""

    return BaggingClassifier(
        n_estimators=params["n_estimators"],
        max_samples=params["max_samples"],
        max_features=params["max_features"],
        bootstrap=params["bootstrap"],
        estimator=DecisionTreeClassifier(
            random_state=42,
            max_depth=params["estimator__max_depth"],
            class_weight=params["estimator__class_weight"],
        ),
        random_state=42,
        n_jobs=-1,
    )


def compute_tree_feature_importance(model: BaggingClassifier, feature_names) -> pd.DataFrame:
    """Feature importance averaged across the bagged trees, counting
    only the trees that actually used each feature (relevant because
    max_features < 1.0 means not every tree sees every column).
    Identical method to train_model.py."""

    n_features = len(feature_names)
    importances = np.zeros(n_features)
    usage_counts = np.zeros(n_features)

    for tree, feature_idx in zip(model.estimators_, model.estimators_features_):
        importances[feature_idx] += tree.feature_importances_
        usage_counts[feature_idx] += 1

    importances = np.divide(
        importances, usage_counts,
        out=np.zeros_like(importances),
        where=usage_counts > 0,
    )

    return pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values("importance", ascending=False)


def plot_confusion_matrix(cm, labels, accuracy, out: Path):
    fig, ax = setup_plot(
        f"Confusion Matrix \u2014 Tuned Bagging Classifier (held-out fold)\nAccuracy: {accuracy * 100:.2f}%",
        "Predicted Scheduler",
        "Actual Scheduler",
        figsize=(8, 7),
    )
    ax.grid(False)

    row_sums = cm.sum(axis=1, keepdims=True)
    cm_pct = np.divide(
        cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0,
    ) * 100

    image = ax.imshow(cm, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_yticklabels(labels)

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(len(labels)):
        for j in range(len(labels)):
            color = "white" if cm[i, j] > threshold else "#1F2937"
            ax.text(
                j, i - 0.12, str(cm[i, j]),
                ha="center", va="center", fontsize=13, fontweight="bold", color=color,
                   )
            ax.text(
                j, i + 0.20, f"({cm_pct[i, j]:.1f}%)",
                ha="center", va="center", fontsize=8.5, color=color,
                   )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Number of samples", fontsize=10)

    savefig(out / "11_confusion_matrix.png")


def plot_metrics_panel(mean_acc, std_acc, mean_bal_acc, std_bal_acc, mean_f1, std_f1, extra: dict, out: Path):
    fig, ax = setup_plot(
        "Tuned Bagging Classifier \u2014 Group-Aware Cross-Validation Performance",
        None,
        "Score (%)",
        figsize=(9, 6),
    )

    labels = ["Accuracy", "Balanced\nAccuracy", "Macro F1"]
    means = [mean_acc * 100, mean_bal_acc * 100, mean_f1 * 100]
    stds = [std_acc * 100, std_bal_acc * 100, std_f1 * 100]
    colors = ["#0072B2", "#E69F00", "#009E73"]

    bars = ax.bar(
        labels, means, yerr=stds, capsize=5,
        color=colors, edgecolor="white", linewidth=1.3, width=0.55, zorder=3,
    )

    for bar, mean, std in zip(bars, means, stds):
        label = f"{mean:.1f}% \u00b1{std:.1f}"
        ax.annotate(
            label,
            xy=(bar.get_x() + bar.get_width() / 2, mean + std),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center", va="bottom", fontsize=10, fontweight="semibold", color="#1A1A1A",
        )

    ax.set_ylim(0, 112)

    caption = (
        f"Held-out fold \u2014 MCC {extra['mcc']:.3f}  |  Cohen's \u03ba {extra['kappa']:.3f}"
    )
    ax.text(
        0.5, -0.14, caption, transform=ax.transAxes,
        ha="center", va="top", fontsize=9.5, color="#374151",
    )

    savefig(out / "12_model_metrics.png")


def plot_cv_curve(accs, bal_accs, out: Path):
    fig, ax = setup_plot(
        "Group-Aware Stratified Cross-Validation \u2014 Tuned Bagging Classifier",
        "Fold",
        "Score (%)",
        figsize=(9.5, 5.8),
    )

    folds = np.arange(1, len(accs) + 1)

    ax.plot(
        folds, np.array(accs) * 100, marker="o", color=SCHEDULER_COLORS["FCFS"],
        label=f"Accuracy (mean {np.mean(accs) * 100:.1f}%)", zorder=3,
               )
    ax.plot(
        folds, np.array(bal_accs) * 100, marker="s", color=SCHEDULER_COLORS["ROUND_ROBIN"],
        label=f"Balanced accuracy (mean {np.mean(bal_accs) * 100:.1f}%)", zorder=3,
               )

    for i, (a, b) in enumerate(zip(accs, bal_accs), start=1):
        ax.annotate(f"{a * 100:.1f}", (i, a * 100), xytext=(0, 8), textcoords="offset points",
                    ha="center", fontsize=8.5, color=SCHEDULER_COLORS["FCFS"])
        ax.annotate(f"{b * 100:.1f}", (i, b * 100), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=8.5, color=SCHEDULER_COLORS["ROUND_ROBIN"])

    ax.set_xticks(list(folds))
    ax.set_xlim(0.5, len(accs) + 0.5)
    ax.set_ylim(0, 100)
    style_legend(ax)

    savefig(out / "14_cross_validation_accuracy.png")


def plot_feature_importance(importance_df: pd.DataFrame, out: Path):
    importance_df.to_csv(out / "feature_importance.csv", index=False)

    top = importance_df.head(15).sort_values("importance")

    fig, ax = setup_plot(
        "Feature Importance \u2014 Tuned Bagging Classifier\n(averaged across bagged trees)",
        "Mean Feature Importance",
        None,
        figsize=(10.5, max(4.5, 0.42 * len(top))),
    )

    bars = ax.barh(
        top["feature"], top["importance"],
        color=SCHEDULER_COLORS["FCFS"], edgecolor="white", linewidth=0.8, zorder=3,
    )

    max_val = max(top["importance"].max(), 1e-6)
    for bar, value in zip(bars, top["importance"]):
        ax.text(
            value + max_val * 0.02, bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}", va="center", fontsize=9, color="#1A1A1A",
            )

    savefig(out / "13_feature_importance.png")


def write_paper_summary(
        mean_acc, std_acc, mean_bal_acc, std_bal_acc, mean_f1,
        extra: dict, best_params: dict, feature_list, n_folds, out: Path,
):
    rows = [
        ("Mean Accuracy (group-aware CV)", f"{mean_acc * 100:.2f}% (\u00b1 {std_acc * 100:.2f})"),
        ("Mean Balanced Accuracy (group-aware CV)", f"{mean_bal_acc * 100:.2f}% (\u00b1 {std_bal_acc * 100:.2f})"),
        ("Mean Macro F1 (group-aware CV)", f"{mean_f1 * 100:.2f}%"),
        ("Held-out Fold Accuracy", f"{extra['accuracy'] * 100:.2f}%"),
        ("Held-out Fold Balanced Accuracy", f"{extra['balanced_accuracy'] * 100:.2f}%"),
        ("Held-out Fold Matthews Correlation Coefficient", f"{extra['mcc']:.4f}"),
        ("Held-out Fold Cohen's Kappa", f"{extra['kappa']:.4f}"),
    ]

    lines = [
        "# Scheduler-Selection Model \u2014 Final Results",
        "",
        "**Model:** Bagging Classifier (Decision Tree base learners)",
        f"**Cross-validation:** {n_folds}-fold StratifiedGroupKFold (group-aware, prevents leakage from duplicate feature rows)",
        f"**Features ({len(feature_list)}):** " + ", ".join(feature_list),
        "",
        "**Best hyperparameters:**",
        "",
        ]
    lines += [f"- `{k}`: {v}" for k, v in best_params.items()]
    lines += [
        "",
        "| Metric | Value |",
        "|---|---|",
    ]
    lines += [f"| {name} | {value} |" for name, value in rows]

    (out / "paper_results_summary.md").write_text("\n".join(lines) + "\n")
    pd.DataFrame(rows, columns=["metric", "value"]).to_csv(
        out / "paper_results_summary.csv", index=False
    )


def train_bagging_model(
        dataset_path: Path,
        out: Path,
        tune_iters: int = 40,
        cv_folds: int = 5,
        quick: bool = False,
):
    """Train and evaluate the tuned Bagging scheduler-selection model,
    reproducing train_model.py's exact pipeline: CLOUD_ONLY removal,
    zero-variance-column drop, per-task/per-device feature engineering,
    architecture one-hot encoding, group-aware StratifiedGroupKFold,
    and a balanced-accuracy hyperparameter search. Produces the same
    console report plus paper-ready figures and tables."""

    if not dataset_path.is_file():
        print(
            "\nML dataset not found:"
            f"\n  {dataset_path}"
            "\nSkipping Bagging model visualizations."
        )
        return

    print(f"\nLoading ML dataset: {dataset_path}")

    try:
        df = pd.read_csv(dataset_path)
    except Exception as exc:
        print(f"Could not read ML dataset: {exc}")
        return

    df.columns = [str(c).strip() for c in df.columns]

    if "bestScheduler" not in df.columns:
        print("ML dataset does not contain 'bestScheduler'. Skipping ML section.")
        return

    print("Dataset loaded successfully!")
    print("Original dataset shape:", df.shape)

    if "architecture" in df.columns:
        df = df[df["architecture"] != "CLOUD_ONLY"].copy()
        print("\nAfter removing CLOUD_ONLY:")
        print("Dataset shape:", df.shape)

    zero_var_cols = [
        c for c in ["edgeNodeCount", "cloudNodeCount", "edgeToCloudRatio"]
        if c in df.columns and df[c].nunique() == 1
    ]
    print("\nDropping zero-variance columns:", zero_var_cols)
    df = df.drop(columns=zero_var_cols)

    df = engineer_ml_features(df)

    X = df.drop(columns=["bestScheduler"])
    y_raw = df["bestScheduler"].astype(str).str.strip()

    if y_raw.nunique() < 2:
        print("ML dataset has fewer than two scheduler classes. Skipping ML section.")
        return

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)

    if "architecture" in X.columns:
        X = pd.get_dummies(X, columns=["architecture"], dtype=int)

    print("\nNumber of features:", X.shape[1])
    print("Number of samples:", X.shape[0])

    print("\nScheduler distribution:")
    print(y_raw.value_counts())

    groups = X.apply(lambda row: hash(tuple(row)), axis=1).values
    print("\nDistinct feature-groups:", len(set(groups)), "out of", len(X), "rows")

    min_class_count = pd.Series(y).value_counts().min()
    n_splits = max(2, min(cv_folds, int(min_class_count)))
    if n_splits < cv_folds:
        print(f"(Reducing folds to {n_splits}: smallest class only has {min_class_count} samples.)")

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=42)
    cv_splits = list(sgkf.split(X, y, groups=groups))

    if quick:
        best_params = dict(DEFAULT_TUNED_PARAMS)
        print("\n--quick: using previously-found best hyperparameters (skipping search):")
        print(best_params)
    else:
        base_model = BaggingClassifier(
            estimator=DecisionTreeClassifier(random_state=42),
            random_state=42,
            n_jobs=-1,
        )

        print(f"\nRunning hyperparameter search ({tune_iters} candidates x {n_splits} folds)...")

        search = RandomizedSearchCV(
            base_model,
            param_distributions=PARAM_DIST,
            n_iter=tune_iters,
            cv=cv_splits,
            scoring="balanced_accuracy",
            random_state=42,
            n_jobs=-1,
            verbose=0,
        )
        search.fit(X, y)

        best_params = search.best_params_
        print("\nBest parameters:", best_params)
        print(f"Best CV balanced accuracy during search: {search.best_score_ * 100:.2f}%")

    print("\n" + "=" * 40)
    print("GROUP-AWARE {}-FOLD CROSS VALIDATION".format(n_splits))
    print("=" * 40)

    accs, bal_accs, f1s = [], [], []

    for fold_num, (train_idx, test_idx) in enumerate(cv_splits, 1):
        model = build_tuned_bagging(best_params)
        model.fit(X.iloc[train_idx], y[train_idx])
        pred = model.predict(X.iloc[test_idx])

        acc = accuracy_score(y[test_idx], pred)
        bal = balanced_accuracy_score(y[test_idx], pred)
        f1 = f1_score(y[test_idx], pred, average="macro", zero_division=0)

        accs.append(acc)
        bal_accs.append(bal)
        f1s.append(f1)

        print(f"Fold {fold_num}: accuracy={acc * 100:.2f}%  balanced_accuracy={bal * 100:.2f}%")

    mean_acc, std_acc = float(np.mean(accs)), float(np.std(accs))
    mean_bal_acc, std_bal_acc = float(np.mean(bal_accs)), float(np.std(bal_accs))
    mean_f1, std_f1 = float(np.mean(f1s)), float(np.std(f1s))

    print(f"\nMean Accuracy:          {mean_acc * 100:.2f}%  (std {std_acc * 100:.2f}%)")
    print(f"Mean Balanced Accuracy: {mean_bal_acc * 100:.2f}%  (std {std_bal_acc * 100:.2f}%)")
    print(f"Mean Macro F1:          {mean_f1 * 100:.2f}%")

    train_idx, test_idx = cv_splits[0]
    final_model = build_tuned_bagging(best_params)
    final_model.fit(X.iloc[train_idx], y[train_idx])
    final_pred = final_model.predict(X.iloc[test_idx])

    print("\n" + "=" * 40)
    print("DETAILED REPORT (held-out fold)")
    print("=" * 40)

    report_str = classification_report(
        y[test_idx], final_pred,
        target_names=label_encoder.classes_,
        zero_division=0,
    )
    print(report_str)

    report_dict = classification_report(
        y[test_idx], final_pred,
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report_dict).transpose().to_csv(out / "classification_report.csv")

    cm = confusion_matrix(y[test_idx], final_pred)
    print("Confusion Matrix:")
    print(cm)

    extra = {
        "accuracy": accuracy_score(y[test_idx], final_pred),
        "balanced_accuracy": balanced_accuracy_score(y[test_idx], final_pred),
        "mcc": matthews_corrcoef(y[test_idx], final_pred),
        "kappa": cohen_kappa_score(y[test_idx], final_pred),
    }

    importances = np.zeros(X.shape[1])
    usage_counts = np.zeros(X.shape[1])
    for tree, feature_idx in zip(final_model.estimators_, final_model.estimators_features_):
        importances[feature_idx] += tree.feature_importances_
        usage_counts[feature_idx] += 1
    importances = np.divide(
        importances, usage_counts,
        out=np.zeros_like(importances),
        where=usage_counts > 0,
    )
    importance_df = pd.DataFrame({
        "feature": X.columns,
        "importance": importances,
    }).sort_values("importance", ascending=False)

    print("\n" + "=" * 40)
    print("FEATURE IMPORTANCE")
    print("=" * 40)
    print(importance_df.to_string(index=False))

    production_model = build_tuned_bagging(best_params)
    production_model.fit(X, y)

    joblib.dump(production_model, out / "scheduler_model.pkl")
    joblib.dump(label_encoder, out / "label_encoder.pkl")

    print("\nModel saved as: scheduler_model.pkl")
    print("Label encoder saved as: label_encoder.pkl")

    pd.DataFrame([{
        "mean_accuracy": mean_acc, "std_accuracy": std_acc,
        "mean_balanced_accuracy": mean_bal_acc, "std_balanced_accuracy": std_bal_acc,
        "mean_macro_f1": mean_f1,
        "held_out_accuracy": extra["accuracy"],
        "held_out_balanced_accuracy": extra["balanced_accuracy"],
        "held_out_mcc": extra["mcc"],
        "held_out_kappa": extra["kappa"],
    }]).to_csv(out / "model_metrics.csv", index=False)

    pd.DataFrame([best_params]).to_csv(out / "best_hyperparameters.csv", index=False)

    plot_confusion_matrix(cm, list(label_encoder.classes_), extra["accuracy"], out)
    plot_metrics_panel(mean_acc, std_acc, mean_bal_acc, std_bal_acc, mean_f1, std_f1, extra, out)
    plot_cv_curve(accs, bal_accs, out)
    plot_feature_importance(importance_df, out)

    write_paper_summary(
        mean_acc, std_acc, mean_bal_acc, std_bal_acc, mean_f1,
        extra, best_params, list(X.columns), n_splits, out,
    )

    print(f"\nML outputs saved to: {out}")
    print("Paper-ready summary: paper_results_summary.md / .csv")


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    args = parse_args()

    global EXPORT_VECTOR_PDF
    if args.no_pdf:
        EXPORT_VECTOR_PDF = False

    script_dir = Path(__file__).resolve().parent
    project_root = find_project_root(script_dir)

    latest_run = find_latest_run(project_root, args.run)
    simulation_csv = latest_run / "Sequential_simulation.csv"

    if args.out:
        out_dir = Path(args.out).expanduser().resolve()
    else:
        out_dir = latest_run / "visualization_results"

    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("PureEdgeSim Visualization")
    print("=" * 60)

    print(f"\nProject root : {project_root}")
    print(f"Selected run : {latest_run.name}")
    print(f"Simulation CSV: {simulation_csv}")
    print(f"Output folder : {out_dir}")

    df = read_simulation_csv(simulation_csv)
    df = add_derived_metrics(df)
    df = make_scenario_id(df)

    print(f"\nSimulation data: {len(df)} scheduler rows")

    scenario_count = df["scenario_id"].nunique()

    print(f"Scenarios: {scenario_count}")
    print("\nScheduler rows:")
    print(df["Orchestration algorithm"].value_counts().reindex(ALGORITHMS, fill_value=0))

    print("\nGenerating scheduler comparison graphs...")

    best_df = calculate_best_scheduler(df)
    best_df.to_csv(out_dir / "best_scheduler_by_scenario.csv", index=False)

    # One consolidated figure for PPT/report use.
    plot_results_dashboard(df, best_df, out_dir)

    plot_scheduler_distribution(best_df, out_dir)
    plot_algorithm_summary(df, out_dir)
    plot_success_vs_devices(df, out_dir)
    plot_delay_vs_devices(df, out_dir)
    plot_energy_vs_devices(df, out_dir)

    # Save a cleaned copy of the simulation data.
    df.to_csv(out_dir / "cleaned_simulation_results.csv", index=False)

    # ML dataset is normally at project_root/adaptive_dataset.csv.
    dataset_path = (
        Path(args.dataset).expanduser().resolve()
        if args.dataset
        else project_root / "adaptive_dataset.csv"
    )

    train_bagging_model(
        dataset_path,
        out_dir,
        tune_iters=args.tune_iters,
        cv_folds=args.cv_folds,
        quick=args.quick,
    )

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)
    print(f"Latest run processed: {latest_run.name}")
    print(f"Results saved to: {out_dir}")
    print("\nRun again after a new simulation with:")
    print("    python visualize_results.py")
    print("\nTo process a specific older run:")
    print("    python visualize_results.py --run <timestamp-folder>")


if __name__ == "__main__":
    main()