"""Figures for the presentation, built only from files the other scripts wrote.

Writes into results/figures/:
  pipeline_diagram.png, model_comparison.png, severity_map.png, demo_frames.jpg
Usage: .venv/Scripts/python scripts/make_figures.py [results/<run_dir>]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from road_inspection.config import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from road_inspection.severity import SeverityConfig, severity_score  # noqa: E402

BLUE, PINK, GREY = "#3b5bdb", "#d6336c", "#495057"


def pipeline_diagram() -> None:
    steps = [
        ("Dashcam\nvideo + GPS", "#e9ecef"),
        ("YOLOv8-seg\nsegmentation", "#dbe4ff"),
        ("ByteTrack\ntracking", "#dbe4ff"),
        ("Depth Anything V2\ndepth", "#dbe4ff"),
        ("Geometry\narea m²", "#d3f9d8"),
        ("Severity\n0-100", "#d3f9d8"),
        ("Map +\nrepair list", "#ffe3e3"),
    ]
    fig, ax = plt.subplots(figsize=(14, 2.6))
    ax.set_xlim(0, len(steps) * 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    for i, (label, color) in enumerate(steps):
        x = i * 2 + 0.15
        ax.add_patch(FancyBboxPatch((x, 0.45), 1.6, 1.1, boxstyle="round,pad=0.05", fc=color, ec=GREY, lw=1.2))
        ax.text(x + 0.8, 1.0, label, ha="center", va="center", fontsize=10.5, color="#212529", weight="bold")
        if i < len(steps) - 1:
            ax.annotate("", xy=(x + 2.0, 1.0), xytext=(x + 1.68, 1.0),
                        arrowprops=dict(arrowstyle="->", color=GREY, lw=1.6))
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "pipeline_diagram.png", dpi=160)
    plt.close(fig)


def model_comparison() -> None:
    path = RESULTS_DIR / "metrics.json"
    if not path.exists():
        print("skip model_comparison: no metrics.json")
        return
    m = json.loads(path.read_text())
    # pothole class first (what the pipeline uses), then the crack class and the 2-class average
    cols = [("Pothole\nmask mAP50", lambda r: r["per_class"]["pothole"]["mask_map50"]),
            ("Pothole\nmask mAP50-95", lambda r: r["per_class"]["pothole"]["mask_map50_95"]),
            ("Pothole\nprecision", lambda r: r["per_class"]["pothole"]["mask_precision"]),
            ("Pothole\nrecall", lambda r: r["per_class"]["pothole"]["mask_recall"]),
            ("Crack\nmask mAP50", lambda r: r["per_class"]["crack"]["mask_map50"]),
            ("Both classes\nmask mAP50", lambda r: r["mask_map50"])]
    names = list(m)
    x = np.arange(len(cols))
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(10, 4.2))
    for i, n in enumerate(names):
        vals = [get(m[n]) for _, get in cols]
        bars = ax.bar(x + i * w - 0.4 + w / 2, vals, w, label=f"{n} ({m[n]['params_m']}M params)",
                      color=[BLUE, PINK][i % 2])
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(x, [c for c, _ in cols], fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.set_title("Held-out TEST set (504 images) — segmentation quality")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison.png", dpi=160)
    plt.close(fig)


def severity_map() -> None:
    cfg = SeverityConfig()
    areas = np.linspace(0, 0.8, 120)
    depths = np.linspace(0, 0.16, 120)
    Z = np.array([[severity_score(a, d) for a in areas] for d in depths])
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    im = ax.imshow(Z, origin="lower", aspect="auto", extent=[0, 0.8, 0, 16], cmap="RdYlGn_r", vmin=0, vmax=100)
    cs = ax.contour(areas, depths * 100, Z, levels=[cfg.medium_at, cfg.critical_at], colors="k", linewidths=1.2)
    ax.clabel(cs, fmt={cfg.medium_at: "medium", cfg.critical_at: "critical"}, fontsize=9)
    ax.set_xlabel("Estimated area (m²)")
    ax.set_ylabel("Depth anomaly (%)")
    ax.set_title("Severity score = 50·min(area/0.5,1) + 50·min(depth/10%,1)")
    fig.colorbar(im, label="severity /100")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "severity_map.png", dpi=160)
    plt.close(fig)


def demo_frames(run_dir: Path) -> None:
    video = run_dir / "annotated.mp4"
    data = json.loads((run_dir / "potholes.json").read_text()) if (run_dir / "potholes.json").exists() else None
    if not video.exists() or not data:
        print(f"skip demo_frames: {run_dir} has no annotated video")
        return
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    times = sorted({r["first_seen_s"] + 0.3 for r in data["records"]})[:4]
    tiles = []
    for t in times:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
        ok, f = cap.read()
        if ok:
            tiles.append(cv2.resize(f, (640, 360)))
    if not tiles:
        return
    while len(tiles) < 4:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:4])])
    cv2.imwrite(str(FIGURES_DIR / "demo_frames.jpg"), grid)


if __name__ == "__main__":
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pipeline_diagram()
    model_comparison()
    severity_map()
    run = Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS_DIR / "demo_run"
    demo_frames(run)
    print(f"Figures in {FIGURES_DIR}")
