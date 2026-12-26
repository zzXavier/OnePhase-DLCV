"""Regenerate the two report plots from the timing means and measured strength sweeps."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FormatStrFormatter

SOURCE = Path(__file__).resolve().parents[1]
FIGURES = SOURCE / "onephase-figures"
GREEN, RUST, SLATE, INK = "#116957", "#AC462B", "#637782", "#172925"
mpl.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 8, "pdf.fonttype": 42, "axes.titleweight": "bold",
    "axes.titlesize": 8.7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SLATE, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .5,
    "xtick.labelsize": 7.8, "ytick.labelsize": 7.8,
})


def save(fig, name):
    fig.savefig(FIGURES / (name + ".pdf"), metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIGURES / (name + ".png"), dpi=300)
    plt.close(fig)


def runtime():
    # Reported V100 means in seconds. Per-case timing records were unavailable.
    means = [32.253, 1.202]
    fig = plt.figure(figsize=(243/72, 65/72))
    ax = fig.add_axes([.235, .245, .747, .748])
    ax.set_axisbelow(True)
    ax.grid(axis="x", linewidth=.4, color="#CDDBD7")
    ax.barh([1, 0], means, height=.52, color=[SLATE, GREEN])
    ax.set(xlim=(0, 39.5), ylim=(-.53, 1.53), xticks=[0, 10, 20, 30])
    ax.set_yticks([1, 0], ["PTDiffusion", "OnePhase"], fontweight="bold", fontsize=8.5)
    ax.tick_params(length=0, pad=3)
    for i, val in enumerate(means):
        ax.text(val + .85, 1-i, f"{val:.3f} s", va="center", fontsize=8.2)
    ax.set_xticks([0, 10, 20, 30], ["0", "10", "20", "30 s"])
    save(fig, "runtime")


def strength():
    with (SOURCE / "analysis/strength/by_condition.csv").open(encoding="utf-8-sig") as f:
        rows = {row["condition"]: row for row in csv.DictReader(f)}
    assert len(rows) == 10 and all(r["n"] == "32" for r in rows.values())
    steps = [0, .25, .5, .75, 1]
    curves = [
        (["off", "i25", "i50", "i75", "init"], "Vary init, mid off", RUST, "s", "--"),
        (["init", "m25", "m50", "m75", "full"], "Vary mid, init at 1", GREEN, "o", "-"),
    ]
    fig = plt.figure(figsize=(243/72, 104/72))
    for col, (key, title) in enumerate([("r16", "Grayscale correlation"), ("clip100", "CLIP-Sim")]):
        ax = fig.add_axes([.086 + .512 * col, .24, .375, .505])
        for keys, label, color, marker, style in curves:
            ys = [float(rows[k][key]) for k in keys]
            ax.plot(steps, ys, label=label, linestyle=style, color=color, marker=marker,
                    linewidth=1.2, markersize=4, markeredgecolor="white", markeredgewidth=.4)
        ax.set_xlim(-.055, 1.055)
        ax.set_xticks(steps, ["0", ".25", ".50", ".75", "1"])
        ax.set_title(title, pad=2.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#C9D6D4", linewidth=.45)
        ax.tick_params(length=2, pad=1.7, width=.5)
        if col == 0:
            ax.set_ylim(-.015, .34)
            ax.set_yticks([0, .10, .20, .30])
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
        else:
            ax.margins(y=.14)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FormatStrFormatter("%.1f"))
    fig.legend(*ax.get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5,1.015),
               ncol=2, borderaxespad=0, frameon=False, fontsize=8.2, columnspacing=1.35,
               handletextpad=.4, handlelength=1.7)
    fig.text(.527,.013,"Phase transfer strength", ha="center", va="bottom", fontsize=8.2)
    save(fig, "strength")


if __name__ == "__main__":
    runtime()
    strength()
