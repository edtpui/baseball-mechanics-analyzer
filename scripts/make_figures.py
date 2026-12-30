"""Draw the README figures from the built reference bundles (scripts/build_reference.py, scripts/swing_build_reference.py).

Needs matplotlib, which is not a dependency of the app. Writes light and dark SVGs to docs/figures/.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("svg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "figures"
FPS = ["30", "60", "120", "240"]
THEMES = {
    "light": {"bg": "#ffffff", "ink": "#191919", "ink2": "#666666", "grid": "#e4e4e4", "series": ["#257de0", "#f47230", "#00b894", "#f2a600"], "pale": "#84b9f3", "deep": "#1b64be"},
    "dark": {"bg": "#191919", "ink": "#efefef", "ink2": "#9c9c9c", "grid": "#333333", "series": ["#338ced", "#e76624", "#00a888", "#d28e05"], "pale": "#1757ac", "deep": "#84b9f3"},
}


def load(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def style(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(colors=t["ink2"], length=0, labelsize=9)
    ax.set_axisbelow(True)


def save(fig, name, theme):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}-{theme}.svg", facecolor=fig.get_facecolor(), metadata={"Date": None})
    plt.close(fig)


def spread(ys: list[float], gap: float) -> list[float]:
    """Label heights at least `gap` apart, in the order of the points."""
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    out = list(ys)
    for a, b in zip(order, order[1:]):
        out[b] = max(out[b], out[a] + gap)
    return out


def event_timing(pitching, swing, theme):
    t = THEMES[theme]
    panels = [
        ("Pitching", {f: pitching["event_error"][f] for f in FPS}, [("br", "Release"), ("mer", "Max layback"), ("pkh", "Peak knee height"), ("fp", "Foot plant")]),
        ("Swing", {f: swing["conditions"]["side"][f]["event_error"] for f in FPS}, [("contact", "Contact"), ("load", "Load"), ("lift", "Leg lift"), ("fp", "Foot plant")]),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7), sharey=True, facecolor=t["bg"])
    for ax, (title, err, events) in zip(axes, panels):
        style(ax, t)
        ax.grid(axis="y", color=t["grid"], lw=0.8)
        rows = [[err[f][k]["mae_ms"] for f in FPS] for k, _ in events]
        for row, c in zip(rows, t["series"]):
            ax.plot(range(4), row, color=c, lw=2, marker="o", ms=7, mec=t["bg"], mew=1.5, clip_on=False)
        for (_, label), row, y, c in zip(events, rows, spread([r[0] for r in rows], 2.7), t["series"]):
            ax.annotate(f"{label}  {row[0]:.0f} ms", (0, row[0]), (-0.32, y), ha="right", va="center", fontsize=9, color=t["ink"],
                        arrowprops={"arrowstyle": "-", "color": c, "lw": 1.2, "shrinkA": 2, "shrinkB": 5})
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=t["ink"])
        ax.set_xticks(range(4), [f"{f} fps" for f in FPS])
        ax.set_xlim(-2.45, 3.15)
        ax.set_ylim(0, 37)
        ax.tick_params(labelleft=True)
    axes[0].set_ylabel("Median absolute error (ms)", color=t["ink2"], fontsize=9)
    fig.tight_layout(w_pad=2)
    save(fig, "event-timing", theme)


def reliability(pitching, swing, theme):
    t = THEMES[theme]
    panels = [("Pitching", pitching["metrics"], pitching["reliability"]),
              ("Swing", swing["metrics"], {f: swing["conditions"]["side"][f]["reliability"] for f in FPS})]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 6.4), facecolor=t["bg"])
    for ax, (title, metrics, rel) in zip(axes, panels):
        style(ax, t)
        rows = sorted(((m["label"], rel["60"][m["key"]]["r"], rel["240"][m["key"]]["r"]) for m in metrics), key=lambda r: r[2])
        ax.grid(axis="x", color=t["grid"], lw=0.8)
        for y, (_, lo, hi) in enumerate(rows):
            ax.plot([lo, hi], [y, y], color=t["grid"], lw=2, zorder=1)
        ax.scatter([r[1] for r in rows], range(len(rows)), s=42, color=t["pale"], edgecolor=t["bg"], lw=1, zorder=2, label="60 fps")
        ax.scatter([r[2] for r in rows], range(len(rows)), s=42, color=t["deep"], edgecolor=t["bg"], lw=1, zorder=3, label="240 fps")
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.tick_params(axis="y", labelsize=8, colors=t["ink"])
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.7, len(rows) - 0.3)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=t["ink"])
        ax.set_xlabel("r with the clean lab value", color=t["ink2"], fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncols=2, frameon=False, fontsize=9, labelcolor=t["ink"])
    fig.tight_layout(w_pad=2, rect=(0, 0, 1, 0.96))
    save(fig, "reliability", theme)


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.hashsalt": "pitchlab"})
    pitching, swing = load("assets/reference/reference.json"), load("assets/swing/reference/reference.json")
    for theme in THEMES:
        event_timing(pitching, swing, theme)
        reliability(pitching, swing, theme)


if __name__ == "__main__":
    main()
