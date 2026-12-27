"""Draw the two figures from reports/test.json."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from store import ROOT

BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#666666"
PLAIN = {"delist_perp": "Futures delisted", "delist_other": "Spot or margin removed",
         "list_perp": "Futures listed", "list_other": "Spot or margin listed", "risk": "Risk limits and fees",
         "network": "Network upgrade or maintenance"}


def style() -> None:
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.bbox": "tight"})


def depth_paths(report: dict) -> None:
    path = report["path"]
    kinds = [k for k in PLAIN if k in path]
    rows = (len(kinds) + 2) // 3
    fig, axes = plt.subplots(rows, 3, figsize=(10, 2.9 * rows), sharex=True, sharey=True, squeeze=False)
    hours = [m / 60 for m in path["minutes"]]
    for ax in axes.flat[len(kinds):]:
        ax.set_visible(False)
    for i, (ax, k) in enumerate(zip(axes.flat, kinds)):
        p = path[k]
        to = lambda v: [100 * x for x in v]
        ax.axhline(0, color=GREY, lw=.8)
        ax.axvline(0, color=ORANGE, lw=1.2, ls="--")
        ax.fill_between(hours, to(p["low"]), to(p["high"]), color=BLUE, alpha=.2, lw=0)
        ax.plot(hours, to(p["mean"]), color=BLUE, lw=1.6)
        ax.set_title(f"{PLAIN[k]} ({p['groups']} events)", fontsize=10, loc="left")
        if i + 3 >= len(kinds):
            ax.set_xlabel("Hours from the notice")
            ax.tick_params(labelbottom=True)
        if i % 3 == 0:
            ax.set_ylabel("Change in depth, 100 × log")
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "depth-path.png")
    plt.close(fig)


def gains(report: dict) -> None:
    s = report["secondary"]
    lines = [("TF-IDF words (main test)", report["primary"]), ("Keyword rules", s["keywords over type"]),
             *([("Sentence encoder", s["embedding over type"])] if "embedding over type" in s else []),
             ("Words in boosted trees", s["trees: text over type"]),
             ("Placebo: notices a week early", report["placebo_week_early"])]
    fig, ax = plt.subplots(figsize=(7.5, 3))
    for i, (name, r) in enumerate(lines):
        colour = GREY if "Placebo" in name else BLUE
        ax.plot(r["interval"], [-i, -i], color=colour, lw=2)
        ax.plot(r["gain_percent"], -i, "o", color=colour, ms=7)
    ax.axvline(0, color=GREY, lw=.8)
    ax.axvline(2, color=ORANGE, lw=1.2, ls="--")
    ax.text(2, .45, " worth having", color=ORANGE, va="bottom", fontsize=9)
    ax.set_yticks([-i for i in range(len(lines))], [n for n, _ in lines])
    ax.set_ylim(-len(lines) + .5, .9)
    ax.set_xlabel("Cut in squared error from adding the text, % (95% interval)")
    fig.savefig(ROOT / "figures" / "text-gain.png")
    plt.close(fig)


if __name__ == "__main__":
    style()
    data = json.loads((ROOT / "reports" / "test.json").read_text())
    (ROOT / "figures").mkdir(exist_ok=True)
    depth_paths(data)
    gains(data)
