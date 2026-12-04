"""CPAL paper figures from paper/figdata/*.csv (laptop): python scripts/plot_cpal_figures.py"""

import csv
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
D, O = ROOT / "paper/figdata", ROOT / "paper/figures"
BLUE, ORANGE, AQUA, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#0b0b0b", "#8a8984"
NAMES = {"olmoe": "OLMoE", "qwen15": "Qwen1.5-MoE", "dsv2lite": "DeepSeek-V2-Lite", "gptoss": "gpt-oss-20b", "qwen3": "Qwen3-30B-A3B"}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "axes.linewidth": .6, "xtick.major.width": .6, "ytick.major.width": .6,
                     "pdf.fonttype": 42, "legend.frameon": False})


def rows(name):
    return [{k: (v if k == "model" else float(v)) for k, v in r.items()} for r in csv.DictReader(open(D / f"{name}.csv"))]


def save(fig, name):
    fig.savefig(O / f"{name}.pdf", bbox_inches="tight", metadata={"Creator": None, "Producer": None, "CreationDate": None})
    fig.savefig(O / f"{name}.png", bbox_inches="tight", dpi=150)


def panels(h=1.75):
    fig, ax = plt.subplots(1, 5, figsize=(7, h), sharey=True, gridspec_kw={"wspace": .12})
    for a, k in zip(ax, NAMES):
        a.set_title(NAMES[k])
        a.axhline(0, color=MUTED, lw=.6)
        a.grid(axis="y", color="#e6e5e1", lw=.5)
        a.set_axisbelow(True)
        a.set_xlabel("Layer")
    return fig, dict(zip(NAMES, ax))


def main():
    O.mkdir(parents=True, exist_ok=True)
    fig, ax = panels(1.95)
    for k in NAMES:
        R = [r for r in rows("F2_evidence") if r["model"] == k]
        for c, lab, col, m, dx in (("drop", "local contribution", ORANGE, "s", .18), ("fn", "response strength", BLUE, "o", -.18)):
            x = np.array([r["layer"] for r in R]) + dx * (max(1, R[-1]["layer"]) / 25)
            y = np.array([r[c] for r in R])
            ax[k].errorbar(x, y, yerr=[y - [r[c + "_lo"] for r in R], [r[c + "_hi"] for r in R] - y], fmt="none", ecolor=col, elinewidth=.9, alpha=.6)
            for xi, r in zip(x, R):
                ok = r[c + "_holm"] < .05 and r[c] > 0
                ax[k].plot(xi, r[c], m, ms=4.2, mfc=col if ok else "white", mec=col, mew=1, label=lab if r is R[0] else None)
    ax["olmoe"].set_ylabel("Score beyond routing")
    ax["dsv2lite"].legend(loc="upper center", bbox_to_anchor=(.5, -.3), ncol=2)
    save(fig, "F2_beyond_routing")

    P = [("forced_norm", "response strength", BLUE, "o"), ("usage", "routing: usage", ORANGE, "s"), ("share", "routing: share", AQUA, "^")]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7, 1.9), gridspec_kw={"wspace": .18}, sharey=True)
    H, C = rows("F3_head_to_head"), rows("F3b_cv_local")
    for i, k in enumerate(NAMES):
        y = len(NAMES) - 1 - i
        for c, lab, col, m in P:
            a.plot(np.mean([r[c] for r in H if r["model"] == k]), y, m, color=col, ms=6, label=lab if i == 0 else None)
        r0, r1, r2 = (np.mean([r[c] for r in C if r["model"] == k]) for c in ("routing", "fn", "drop"))
        b.plot([r0, r2], [y, y], color=MUTED, lw=1, zorder=1)
        b.plot(r0, y, "D", mfc="white", mec=INK, mew=1.1, ms=7, label="routing only" if i == 0 else None, zorder=3)
        b.plot(r1, y, "o", color=BLUE, ms=4.5, label="+ response" if i == 0 else None, zorder=4)
        b.plot(r2, y, "s", color=AQUA, ms=5, label="+ local contribution" if i == 0 else None, zorder=2)
    a.set_yticks(range(5), list(NAMES.values())[::-1])
    for q, t in ((a, "(a) Single predictors, pooled profile"), (b, "(b) Held-out experts, fold-safe 5-fold")):
        q.set_title(t, loc="left")
        q.set_xlabel("Mean score over layers")
        q.grid(axis="x", color="#e6e5e1", lw=.5)
        q.set_axisbelow(True)
        q.legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3, handletextpad=.05, columnspacing=.5, fontsize=6.3, borderaxespad=0)
    save(fig, "F3_routing_vs_response")

    fig, ax = panels()
    for k in NAMES:
        R = [r for r in rows("F4_substitution") if r["model"] == k]
        for c, lab, col, m in (("removal_sq_beyond", "local removal effect", ORANGE, "s"), ("drop_sq_beyond", "dropped contribution", AQUA, "^"),
                               ("forced_norm_beyond", "response strength", BLUE, "o")):
            ax[k].plot([r["layer"] for r in R], [r[c] for r in R], m + "-", color=col, ms=4, lw=1, label=lab)
    ax["olmoe"].set_ylabel("Score beyond routing")
    ax["dsv2lite"].legend(loc="upper center", bbox_to_anchor=(.5, -.28), ncol=3)
    save(fig, "F4_substitution")

    fig, ax = plt.subplots(1, 2, figsize=(5, 1.8), gridspec_kw={"wspace": .25})
    for a, k in zip(ax, ("qwen15", "dsv2lite")):
        R = [r for r in rows("F5_shared") if r["model"] == k]
        x = np.arange(len(R))
        a.errorbar(x, [r["routed_median"] for r in R], yerr=[[r["routed_median"] - r["q25"] for r in R], [r["q75"] - r["routed_median"] for r in R]],
                   fmt="s", color=ORANGE, ms=5, lw=1, label="routed experts (median, IQR)")
        a.plot(x, [r["spread"] for r in R], "o", color=BLUE, ms=6, label="shared expert(s)")
        a.set_xticks(x, [int(r["layer"]) for r in R])
        a.set_title(NAMES[k])
        a.set_xlabel("Layer")
        a.set_ylim(0)
        a.grid(axis="y", color="#e6e5e1", lw=.5)
        a.set_axisbelow(True)
    ax[0].set_ylabel("Spread over categories")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, -.28), ncol=2)
    save(fig, "F5_shared")


if __name__ == "__main__":
    main()
