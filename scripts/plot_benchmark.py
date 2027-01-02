#!/usr/bin/env python3
"""Draw the README's two benchmark figures, light and dark, from a series' summary.json.

python scripts/plot_benchmark.py benchmarks/evaluations/m5-20270102 --fonts DIR

DIR holds the static files of the Inter typeface (https://rsms.me/inter). Without it, the
figures use what the system has. Text is drawn as shapes, so readers need no font.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager, patheffects  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

IMAGES = Path(__file__).resolve().parent.parent / "docs/images"
LANGUAGES = {"en": "English", "fr": "French"}
FAMILIES = {"whisper": "Whisper", "nvidia": "NVIDIA", "other": "Others"}
# Three hues that stay apart for every kind of colour vision, on each surface.
THEMES = {
    "": {"surface": "#ffffff", "ink": "#191919", "soft": "#666666", "line": "#e6e6e6", "quiet": "#b4b4b4",
         "whisper": "#257de0", "nvidia": "#f47230", "other": "#00b894"},
    "-dark": {"surface": "#0d1117", "ink": "#efefef", "soft": "#9c9c9c", "line": "#272c33", "quiet": "#5c636d",
              "whisper": "#338ced", "nvidia": "#e76624", "other": "#00a888"},
}
REWRITTEN = 0.1  # Above this share of rewritten words, a dot is hollow.
SECONDS, PERCENT = (.4, 1.9), (0, 24)  # What the accuracy figure shows; the rest is named at its edge.


def setup(theme):
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Inter", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "svg.fonttype": "path", "font.size": 11, "figure.facecolor": theme["surface"],
        "axes.facecolor": theme["surface"], "text.color": theme["ink"], "axes.labelcolor": theme["soft"],
        "xtick.color": theme["soft"], "ytick.color": theme["soft"], "axes.edgecolor": theme["line"],
        "xtick.major.size": 0, "ytick.major.size": 0, "axes.spines.top": False, "axes.spines.right": False})


def clean(axis, theme, grid):
    axis.grid(True, axis=grid, color=theme["line"], linewidth=1)
    axis.set_axisbelow(True)
    for spine in axis.spines.values():
        spine.set_visible(False)


def heading(figure, theme, title, subtitle, left):
    height = figure.get_figheight()
    figure.text(left, 1 - .34 / height, title, fontsize=18, fontweight="bold", va="top")
    figure.text(left, 1 - .76 / height, subtitle, fontsize=11, color=theme["soft"], va="top", linespacing=1.5)


def halo(text, theme, width=3.5):
    text.set_path_effects([patheffects.withStroke(linewidth=width, foreground=theme["surface"])])


def accuracy(rows, theme, places):
    """Word error rate against the time a word takes to be on screen for good."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 7.4), sharey=True)
    figure.subplots_adjust(left=.062, right=.99, top=.785, bottom=.142, wspace=.05)
    for axis, (language, title) in zip(axes, LANGUAGES.items()):
        clean(axis, theme, "both")
        beyond = []
        for row in rows:
            point, color = row.get(language, {}), theme[row["family"]]
            if "shown_s" not in point:
                continue
            x, y, wer = point["shown_s"]["median"], point["wer"]["value"], point["wer"]
            if y > PERCENT[1] or x > SECONDS[1]:
                beyond.append(f"{row['name']}: {y:.0f}%, {x:.1f} s")
                continue
            axis.plot([x, x], [wer["low"], min(wer["high"], PERCENT[1])], color=color, alpha=.3, linewidth=2.5,
                      solid_capstyle="round", zorder=2)
            axis.plot(x, y, "o", markersize=13.5, color=theme["surface"], zorder=2.5)
            axis.plot(x, y, "o", markersize=9, markeredgewidth=2.2, zorder=3, markeredgecolor=color,
                      markerfacecolor=theme["surface"] if point["rewritten"] > REWRITTEN else color)
            dx, dy = places.get(language, {}).get(row["id"], (10, 0))
            far = abs(dx) > 14 or abs(dy) > 14
            halo(axis.annotate(
                row["name"], (x, y), (dx, dy), textcoords="offset points", va="center", fontsize=10.2, zorder=4,
                ha="left" if dx > 0 else "right" if dx < 0 else "center",
                arrowprops={"arrowstyle": "-", "color": theme["quiet"], "linewidth": 1, "shrinkA": 1, "shrinkB": 6}
                if far else None), theme)
        if beyond:
            axis.text(.985, .975, "Off the chart\n" + "\n".join(beyond), transform=axis.transAxes, ha="right", va="top",
                      fontsize=9.6, color=theme["soft"], linespacing=1.5)
        axis.set_title(title, loc="left", fontsize=13, fontweight="bold", color=theme["ink"], pad=10)
        axis.set_xlim(SECONDS)
        axis.set_ylim(PERCENT)
        axis.set_xticks([.5, 1, 1.5])
        axis.set_yticks(range(0, PERCENT[1] + 1, 5))
        axis.xaxis.set_major_formatter(lambda value, _: f"{value:g} s")
        axis.yaxis.set_major_formatter(lambda value, _: f"{value:g}%")
        axis.set_xlabel("until a spoken word is on screen for good (median)", fontsize=10.5, labelpad=7)
    axes[0].set_ylabel("words wrong", fontsize=10.5, labelpad=7)
    axes[0].annotate("", (.02, .025), (.075, .085), xycoords="axes fraction", textcoords="axes fraction",
                     arrowprops={"arrowstyle": "-|>", "color": theme["soft"], "linewidth": 1.4})
    axes[0].text(.085, .09, "better", transform=axes[0].transAxes, fontsize=10.5, color=theme["soft"], va="center")
    keys = [Line2D([], [], marker="o", linestyle="", markersize=8.5, color=theme[family], label=name)
            for family, name in FAMILIES.items()]
    keys.append(Line2D([], [], marker="o", linestyle="", markersize=7.5, markeredgewidth=2, color=theme["soft"],
                       markerfacecolor=theme["surface"], label="Rewrites more than 1 word in 10 on screen"))
    figure.legend(handles=keys, loc="lower left", bbox_to_anchor=(.048, .006), ncols=4, frameon=False, fontsize=10.2,
                  labelcolor=theme["soft"], handletextpad=.3, columnspacing=1.8)
    return figure


def context(rows, theme, references):
    """Names on the screen that are recognized, without and with the page."""
    rows = sorted((row for row in rows if "names" in row),
                  key=lambda row: ("names_with_page" in row, row.get("names_with_page", row["names"])["value"]))
    figure, axis = plt.subplots(figsize=(12, 2.35 + .36 * len(rows)))
    height = figure.get_figheight()
    figure.subplots_adjust(left=.255, right=.965, top=1 - 1.95 / height, bottom=.42 / height)
    clean(axis, theme, "x")
    for value, name, align in references:
        axis.axvline(value, color=theme["soft"], linewidth=1.5, linestyle=(0, (4, 3)), zorder=1)
        axis.annotate(name, (value, len(rows) - .35), (6 if align == "left" else -6, 4), textcoords="offset points",
                      ha=align, va="bottom", fontsize=9.8, color=theme["soft"], linespacing=1.4)
    without = [place for place, row in enumerate(rows) if "names_with_page" not in row]
    for place, row in enumerate(rows):
        before, color = row["names"]["value"], theme[row["family"]]
        after = row.get("names_with_page", {}).get("value")
        if after is not None:
            axis.plot([before, after], [place, place], color=color, alpha=.35, linewidth=4, solid_capstyle="round",
                      zorder=2)
            axis.plot(after, place, "o", markersize=11, color=color, zorder=3)
            halo(axis.annotate(f"{after:.0f}%", (after, place), (11 if after >= before else -11, 0), va="center",
                               textcoords="offset points", ha="left" if after >= before else "right", fontsize=11,
                               fontweight="bold", zorder=4), theme, 5)
        edge = color if after is not None else theme["quiet"]
        axis.plot(before, place, "o", markersize=9, markeredgewidth=2.2, markerfacecolor=theme["surface"],
                  markeredgecolor=edge, zorder=3)
        halo(axis.annotate(f"{before:.0f}%", (before, place), (-11 if after is None or after >= before else 11, 0),
                           va="center", textcoords="offset points", fontsize=10, color=theme["soft"], zorder=4,
                           ha="right" if after is None or after >= before else "left"), theme, 5)
    if without:
        place = without[-1]
        axis.annotate("takes no live context yet", (rows[place]["names"]["value"], place), (12, 0), va="center",
                      textcoords="offset points", fontsize=10, color=theme["soft"])
    axis.set_yticks(range(len(rows)), [row["name"] for row in rows], fontsize=11)
    for label, row in zip(axis.get_yticklabels(), rows):
        label.set_color(theme["ink"] if "names_with_page" in row else theme["soft"])
    axis.set_ylim(-.6, len(rows) - .35)
    axis.xaxis.set_major_formatter(lambda value, _: f"{value:g}%")
    keys = [Line2D([], [], marker="o", linestyle="", markersize=7.5, markeredgewidth=2, color=theme["soft"],
                   markerfacecolor=theme["surface"], label="Without context"),
            Line2D([], [], marker="o", linestyle="", markersize=9, color=theme["soft"], label="With the page")]
    figure.legend(handles=keys, loc="upper left", bbox_to_anchor=(.028, 1 - 1.42 / height), ncols=2, frameon=False,
                  fontsize=10.2, labelcolor=theme["soft"], handletextpad=.3, columnspacing=1.6)
    return figure


def save(figure, name, theme, suffix):
    IMAGES.mkdir(parents=True, exist_ok=True)
    figure.savefig(IMAGES / f"{name}{suffix}.svg", metadata={"Date": None})
    figure.savefig(IMAGES / f"{name}{suffix}.png", dpi=200)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("series", type=Path)
    parser.add_argument("--fonts", type=Path)
    arguments = parser.parse_args()
    for path in sorted(arguments.fonts.glob("*.ttf")) if arguments.fonts else ():
        font_manager.fontManager.addfont(path)
    rows, text = (json.loads((arguments.series / name).read_text()) for name in ("summary.json", "figure.json"))
    for suffix, theme in THEMES.items():
        setup(theme)
        for name, draw, option, left in (("accuracy", accuracy, "labels", .034), ("context", context, "references", .034)):
            figure = draw(rows, theme, text[name][option])
            heading(figure, theme, text[name]["title"], text[name]["subtitle"], left)
            save(figure, f"benchmark-{name}", theme, suffix)


if __name__ == "__main__":
    main()
