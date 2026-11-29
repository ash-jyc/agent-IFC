# /// script
# dependencies = ["matplotlib>=3.9,<4"]
# ///
"""Render the three-scenario first-handoff measurements with individual run ranges."""

import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parent / "results"
fig, ax = plt.subplots(figsize=(7.2, 3.5))
styles = [
    ("reference", "live", "Transformers", "#586878", -0.18),
    ("policy_fast", "live", "SGLang", "#167b83", 0),
    ("strict", "paired", "SGLang replay + Transformers score", "#ad542a", 0.18),
]
handles = []
for file, key, name, color, offset in styles:
    report = json.loads((out / (file + ".json")).read_text())
    for i, row in enumerate(report["rows"]):
        runs = [x["first_s"] for x in row[key]]
        mid = median(runs)
        ax.errorbar(
            mid,
            i + offset,
            xerr=[[mid - min(runs)], [max(runs) - mid]],
            fmt="o",
            color=color,
            capsize=3,
            markersize=5,
            linewidth=1.4,
        )
    handles.append(Line2D([], [], marker="o", linestyle="", color=color, label=name))
ax.set_yticks(range(3), ["main14", "main1", "main6"])
ax.set_ylim(2.45, -0.45)
ax.set_xlim(left=0, right=30)
ax.set_xlabel("Additional time until first handoff (seconds)")
ax.set_title(
    "Three alternative histories and one fixed reply", loc="left", fontweight="bold"
)
ax.grid(axis="x", alpha=0.20)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(
    handles=handles,
    loc="upper center",
    bbox_to_anchor=(0.48, -0.21),
    ncol=2,
    frameon=False,
    fontsize=9,
)
fig.subplots_adjust(left=0.13, right=0.97, top=0.88, bottom=0.32)
fig.savefig(out / "runtime.png", dpi=180, facecolor="white")
