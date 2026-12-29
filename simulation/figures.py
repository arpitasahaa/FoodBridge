# FoodBridge simulation | Figures for the extended abstract and the robustness study
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager as fm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from .config import FIGURES, RESULTS

INK, MUTED = "#1f2328", "#59636e"
COLOURS = {"newest": "#8c959f", "expiry": "#0072B2", "risk": "#D55E00", "risknear": "#009E73"}
NAMES = {"newest": "Newest first (current)", "expiry": "Expiry first", "risk": "Risk ranking",
         "risknear": "Risk ranking with nearness"}


def setup_fonts():
    for path in fm.findSystemFonts():
        if "pagella" in path.lower():
            fm.fontManager.addfont(path)
    plt.rcParams.update({"font.family": "serif",
                         "font.serif": ["Book Antiqua", "Palatino Linotype", "TeX Gyre Pagella", "Palatino",
                                        "DejaVu Serif"],
                         "axes.spines.top": False, "axes.spines.right": False})


def results_graph():
    frame = pd.read_csv(RESULTS / "listing_designs_per_run.csv")
    supply = pd.read_csv(RESULTS / "supply_sensitivity.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.25), gridspec_kw={"width_ratios": [1.05, 1]})

    a = ax[0]
    order = ["newest", "expiry", "risk", "risknear"][::-1]
    for k, p in enumerate(order):
        mean = frame[p].mean()
        ci = 1.96 * frame[p].std(ddof=1) / np.sqrt(len(frame))
        a.barh(k, mean, height=.55, color=COLOURS[p], zorder=2)
        a.errorbar(mean, k, xerr=ci, color=INK, capsize=3, lw=1, zorder=3)
        a.text(mean + ci + 0.8, k, f"{mean:.0f}", va="center", fontsize=8, color=INK)
    a.set_yticks(range(4))
    a.set_yticklabels([NAMES[p] for p in order], fontsize=7.5, color=INK)
    a.set_xlim(0, 30)
    a.set_xticks([0, 10, 20, 30])
    a.tick_params(labelsize=7.5, colors=MUTED, length=2)
    a.set_xlabel("Servings wasted, percent of posted", fontsize=8, color=INK)
    a.set_title("A  Waste by listing design, 24 runs", fontsize=8.5, loc="left", color=INK, fontweight="bold")
    a.grid(axis="x", color="#e6e8eb", lw=.6, zorder=0)

    b = ax[1]
    for p, label in (("newest", "Newest first"), ("expiry", "Expiry first"), ("risk", "Risk ranking")):
        b.plot(supply["collectors"], supply[p], color=COLOURS[p], lw=2, marker="o", ms=4, label=label,
               zorder=3 if p == "risk" else 2)
    b.legend(frameon=False, fontsize=7.5, loc="upper right", handlelength=1.6)
    b.set_xticks(supply["collectors"])
    b.set_yticks([0, 20, 40, 60])
    b.set_ylim(0, 62)
    b.tick_params(labelsize=7.5, colors=MUTED, length=2)
    b.set_xlabel("Active collectors on the platform", fontsize=8, color=INK)
    b.set_ylabel("Waste, percent", fontsize=8, color=INK)
    b.set_title("B  Waste as collector supply changes", fontsize=8.5, loc="left", color=INK, fontweight="bold")
    b.grid(axis="y", color="#e6e8eb", lw=.6, zorder=0)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(FIGURES / "results_graph.png", dpi=300)
    plt.close(fig)


def pipeline_diagram():
    fig, ax = plt.subplots(figsize=(6.7, 1.85))
    ax.set_xlim(0, 106)
    ax.set_ylim(0, 27)
    ax.axis("off")
    boxes = [("Platform rules", "5 food types\npartial claims\nrelease before pickup", "#eef1f4"),
             ("Simulator", "22 Dhaka areas\n60 collectors, 21 days\n24 paired seeds", "#eef1f4"),
             ("Snapshot features", "17 inputs per open post\nrefreshed every\n30 minutes", "#e3eefa"),
             ("Risk model", "gradient boosting\npredicts the unclaimed\nshare of a post", "#fbe7da"),
             ("Ranked list", "risk times root of\nservings left, shown\nto collectors", "#fbe7da")]
    w, h, y0, gap = 18.0, 15.5, 10, 3.2
    for k, (title, text, colour) in enumerate(boxes):
        x = 1 + k * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.2,rounding_size=1.2", fc=colour,
                                    ec="#8c959f", lw=.8))
        ax.text(x + w / 2, y0 + h - 2.8, title, ha="center", va="center", fontsize=7.4, fontweight="bold", color=INK)
        ax.text(x + w / 2, y0 + 5.4, text, ha="center", va="center", fontsize=6.0, color=MUTED, linespacing=1.25)
        if k < 4:
            ax.add_patch(FancyArrowPatch((x + w + .4, y0 + h / 2), (x + w + gap - .4, y0 + h / 2),
                                         arrowstyle="-|>", mutation_scale=11, color=INK, lw=1.4))
    x4 = 1 + 3 * (w + gap) + w / 2
    x5 = 1 + 4 * (w + gap) + w / 2
    loop = 4.2
    ax.plot([x5, x5, x4], [y0 - .2, loop, loop], color=INK, lw=1.5, solid_capstyle="round", solid_joinstyle="round")
    ax.add_patch(FancyArrowPatch((x4, loop), (x4, y0 - .2), arrowstyle="-|>", mutation_scale=12, color=INK, lw=1.5,
                                 shrinkA=0, shrinkB=0))
    ax.text(x4 - 2, loop - .6, "Outcome logs retrain the risk model", ha="right", va="top", fontsize=6.6,
            color=INK, style="italic")
    fig.savefig(FIGURES / "pipeline_diagram.png", dpi=300, bbox_inches="tight", pad_inches=.05)
    plt.close(fig)


def robustness_graph():
    frame = pd.read_csv(RESULTS / "behaviour_robustness.csv")
    fig, ax = plt.subplots(figsize=(6.7, 3.0))
    y = np.arange(len(frame))[::-1]
    for key, label in (("newest", "Newest first"), ("expiry", "Expiry first"), ("risk", "Risk ranking")):
        ax.scatter(frame[key], y, s=34, color=COLOURS[key], label=label, zorder=3)
    for yi, lo, hi in zip(y, frame[["newest", "expiry", "risk"]].min(axis=1), frame[["newest", "expiry", "risk"]].max(axis=1)):
        ax.plot([lo, hi], [yi, yi], color="#d0d7de", lw=1.5, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels(frame["scenario"], fontsize=7.5, color=INK)
    ax.tick_params(axis="x", labelsize=7.5, colors=MUTED, length=2)
    ax.set_xlabel("Servings wasted, percent of posted", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3)
    ax.grid(axis="x", color="#e6e8eb", lw=.6, zorder=0)
    fig.tight_layout()
    fig.savefig(FIGURES / "behaviour_robustness.png", dpi=300)
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    setup_fonts()
    results_graph()
    pipeline_diagram()
    if (RESULTS / "behaviour_robustness.csv").exists():
        robustness_graph()
    print("saved results/figures")


if __name__ == "__main__":
    main()
