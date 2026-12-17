"""Plots for Visualise.ipynb. They read the results saved by ChoiceAssay_Analysis.ipynb.

You should not normally need to edit this file.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from feeding_rules import IMAGE_HEIGHT, IMAGE_WIDTH
from matplotlib.patches import Rectangle
from pipeline import ChoiceAssayError, ok

RAW_COLUMNS = [
    "subject_id", "device_id", "device_name", "frame_start_time_utc", "source_filename", "Tube_prob_conf",
    "counts_toward_feeding", "prob_to_tube_x_distance", "prob_to_tube_y_distance",
    "L_tube_x", "L_tube_y", "L_tube_conf", "R_tube_x", "R_tube_y", "R_tube_conf",
]  # fmt: skip


###############################################################################################################
# Loading
###############################################################################################################
def find_results_folder(results_root: Path, run: str) -> Path:
    """`run` is 'latest' or the name of a folder in results_root, e.g. '2026-12-03_114909'."""
    runs = sorted(p for p in results_root.glob("*") if (p / "raw_frames.csv").exists())
    if not runs:
        msg = f"No results found in {results_root.resolve()}. Run ChoiceAssay_Analysis.ipynb first."
        raise ChoiceAssayError(msg)
    if run == "latest":
        return runs[-1]
    folder = results_root / run
    if folder not in runs:
        names = "\n  ".join(p.name for p in runs)
        msg = f"No results folder called '{run}'. The available ones are:\n  {names}"
        raise ChoiceAssayError(msg)
    return folder


def read_settings(folder: Path) -> dict[str, float]:
    """Read the numeric settings (e.g. the feeding rules) saved in run_log.txt for that run."""
    settings: dict[str, float] = {}
    log = folder / "run_log.txt"
    if not log.exists():
        return settings
    for line in log.read_text(encoding="utf-8").splitlines():
        name, sep, value = line.strip().partition(" = ")
        if sep:
            try:
                settings[name] = float(value)
            except ValueError:
                continue
    return settings


def load_results(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """Return (raw frames, feeding seconds, settings) for one results folder."""
    frames = pd.read_csv(folder / "raw_frames.csv", usecols=lambda c: c in RAW_COLUMNS)
    frames["device_label"] = frames["device_name"].fillna(frames["device_id"])
    frames["date"] = frames["frame_start_time_utc"].str[:10]
    seconds = pd.read_csv(folder / "feeding_seconds.csv")
    seconds["date"] = seconds["second_utc"].str[:10]
    devices = frames.drop_duplicates("subject_id").set_index("subject_id")["device_label"]
    seconds["device_label"] = seconds["subject_id"].map(devices)
    ok(f"Loaded {len(frames):,} frames for {frames['subject_id'].nunique()} subjects from {folder.name}")
    return frames, seconds, read_settings(folder)


###############################################################################################################
# Plot helpers
###############################################################################################################
def _natural_order(label: object) -> tuple[str, int]:
    """Sort key that puts RPi-2 before RPi-10."""
    text = str(label)
    stem = text.rstrip("0123456789")
    return stem, int(text[len(stem) :] or 0)


def _save(fig: plt.Figure, folder: Path | None, name: str) -> None:
    if folder is not None:
        (folder / "plots").mkdir(exist_ok=True)
        path = folder / "plots" / name
        fig.savefig(path, dpi=150, bbox_inches="tight")
        ok(f"Saved {path}")
    plt.show()


def _image_axes(ax: plt.Axes, title: str) -> None:
    """Set up axes the same way round as the camera image (0,0 is the top-left corner)."""
    ax.set_xlim(0, IMAGE_WIDTH)
    ax.set_ylim(IMAGE_HEIGHT, 0)
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("x (pixels)")
    ax.set_ylabel("y (pixels)")


###############################################################################################################
# 1. Tube positions
###############################################################################################################
def plot_tube_positions(
    frames: pd.DataFrame, settings: dict[str, float], save_to: Path | None = None
) -> None:
    """Where each device saw the L and R tubes: one dot per video, coloured by device.

    Dots should form tight clusters, one per device. The dashed box shows the edge margin: tubes
    outside it are flagged as a bad tube location.
    """
    videos = frames.drop_duplicates(["device_id", "source_filename"])
    devices = sorted(videos["device_label"].unique(), key=_natural_order)
    colours = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(devices), 1)))
    margin = settings.get("edge_margin_fraction", 0.1)
    tube_min_conf = settings.get("tube_min_confidence", 0.5)

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    for ax, side in zip(axes, ("L", "R"), strict=True):
        detected = videos[videos[f"{side}_tube_conf"] >= tube_min_conf]
        for device, colour in zip(devices, colours, strict=True):
            d = detected[detected["device_label"] == device]
            ax.scatter(d[f"{side}_tube_x"], d[f"{side}_tube_y"], s=12, alpha=0.6, color=colour, label=device)
        ax.add_patch(
            Rectangle(
                (IMAGE_WIDTH * margin, IMAGE_HEIGHT * margin),
                IMAGE_WIDTH * (1 - 2 * margin),
                IMAGE_HEIGHT * (1 - 2 * margin),
                fill=False,
                linestyle="--",
                color="grey",
            )
        )
        missed = len(videos) - len(detected)
        _image_axes(ax, f"{side} tube positions ({len(detected):,} videos; tube not detected in {missed:,})")
    axes[1].legend(title="Device", bbox_to_anchor=(1.02, 1), loc="upper left", markerscale=2)
    fig.tight_layout()
    _save(fig, save_to, "1_tube_positions.png")


###############################################################################################################
# 2. Proboscis position relative to the tube
###############################################################################################################
def plot_proboscis_vs_tube(
    frames: pd.DataFrame, settings: dict[str, float], save_to: Path | None = None
) -> None:
    """Where the proboscis tip was, relative to the tube the bee was nearest.

    (0, 0) is the tube. Left: frames where the model was confident it saw the proboscis
    (Tube_prob_conf > 0.5). Right: the rest. Confident detections should cluster tightly near the tube.
    The dashed box is the 'tube zone' from the feeding rules; only frames inside it can count as feeding.
    """
    max_x = settings.get("max_x_distance_from_tube", 100)
    max_y = settings.get("max_y_distance_from_tube", 150)
    confident = frames["Tube_prob_conf"] > 0.5
    groups = (
        (confident, "Confident proboscis detections (confidence > 0.5)"),
        (~confident, "Less confident detections (confidence ≤ 0.5)"),
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharex=True, sharey=True)
    for ax, (mask, title) in zip(axes, groups, strict=True):
        d = frames[mask].dropna(subset=["prob_to_tube_x_distance", "prob_to_tube_y_distance"])
        if d.empty:
            ax.set_title(f"{title}\n(no frames)")
            continue
        hb = ax.hexbin(
            d["prob_to_tube_x_distance"],
            d["prob_to_tube_y_distance"],
            gridsize=100,
            bins="log",
            cmap="YlOrRd",
            mincnt=1,
            extent=(-IMAGE_WIDTH, IMAGE_WIDTH, -IMAGE_HEIGHT, IMAGE_HEIGHT),
        )
        ax.add_patch(
            Rectangle((-max_x, -max_y), 2 * max_x, 2 * max_y, fill=False, linestyle="--", color="blue")
        )
        inside = (
            (d["prob_to_tube_x_distance"].abs() < max_x) & (d["prob_to_tube_y_distance"].abs() < max_y)
        ).mean()
        ax.set_title(f"{title}\n{len(d):,} frames, {inside:.0%} inside the tube zone")
        ax.set_xlabel("proboscis x minus tube x (pixels)")
        ax.set_ylabel("proboscis y minus tube y (pixels)")
        ax.axhline(0, color="grey", linewidth=0.5)
        ax.axvline(0, color="grey", linewidth=0.5)
        fig.colorbar(hb, ax=ax, label="number of frames (log scale)")
    # Zoom in on the area around the tube; y is flipped so that, as in the camera image, up is up.
    axes[0].set_xlim(-400, 400)
    axes[0].set_ylim(400, -400)
    fig.tight_layout()
    _save(fig, save_to, "2_proboscis_vs_tube.png")


###############################################################################################################
# 3. Heatmaps by device and date
###############################################################################################################
def plot_heatmap(table: pd.DataFrame, title: str, save_to: Path | None, file_name: str) -> None:
    """Draw a dates x devices table as a heatmap, with the number written in each cell."""
    table = table[sorted(table.columns, key=_natural_order)]
    fig, ax = plt.subplots(figsize=(max(8, 0.7 * len(table.columns) + 2), max(4, 0.35 * len(table) + 2)))
    im = ax.imshow(table.to_numpy(dtype=float), cmap="YlGnBu", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns, rotation=90)
    ax.set_yticks(range(len(table.index)), table.index)
    top = np.nanmax(table.to_numpy(dtype=float)) if table.size else 0
    for (r, c), v in np.ndenumerate(table.to_numpy(dtype=float)):
        if not np.isnan(v):
            ax.text(
                c,
                r,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > top / 2 else "black",
            )
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    _save(fig, save_to, file_name)


def plot_feeding_frames_heatmap(frames: pd.DataFrame, save_to: Path | None = None) -> None:
    """Frames that counted towards feeding (see the feeding rules), per device per day (UTC).

    A blank cell means no frames were recorded for that device on that day.
    """
    table = frames.pivot_table(
        index="date", columns="device_label", values="counts_toward_feeding", aggfunc="sum"
    )
    plot_heatmap(
        table, "Frames counted toward feeding, by device and date (UTC)", save_to, "3_feeding_frames.png"
    )


def plot_feeding_seconds_heatmap(seconds: pd.DataFrame, save_to: Path | None = None) -> None:
    """Feeding seconds (the measure used in the summaries) per device per day (UTC)."""
    feeding = seconds[seconds["feeding"]]
    if feeding.empty:
        ok("No feeding seconds to plot.")
        return
    table = feeding.pivot_table(index="date", columns="device_label", values="feeding", aggfunc="sum")
    plot_heatmap(table, "Feeding seconds, by device and date (UTC)", save_to, "4_feeding_seconds.png")
