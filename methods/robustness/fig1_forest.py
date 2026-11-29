"""Figure 1: per-SD estimates by outcome, generation and road-class control (values from
severity_decomposition_b46.txt). Rate ratios for counts per passage, odds ratio for KSI | crash."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROWS = [  # label, G1 marginal, G1 +class, G2 marginal, G2 +class  as (est, lo, hi, boot p)
    ("KSI per passage (RR)", (1.17, 1.08, 1.27, .031), (1.12, 1.00, 1.26, .183),
     (1.18, 1.12, 1.25, .001), (1.15, 1.04, 1.27, .019)),
    ("Non-KSI crashes per passage (RR)", (0.97, 0.87, 1.08, .507), (1.02, 0.92, 1.13, .759),
     (1.07, 0.99, 1.14, .198), (0.98, 0.88, 1.09, .323)),
    ("KSI share of crashes (OR)", (1.12, 1.08, 1.16, .002), (1.11, 1.07, 1.16, .013),
     (1.10, 1.07, 1.14, .004), (1.11, 1.06, 1.15, .006)),
]
SPECS = [("G1, marginal", "#9aa5b1", "o"), ("G1, + road class", "#3e4c59", "s"),
         ("G2, marginal", "#f0a97a", "o"), ("G2, + road class", "#c2410c", "s")]
fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=200)
y = 0
yt, yl = [], []
for label, *vals in ROWS:
    for k, (est, lo, hi, p) in enumerate(vals):
        yy = y - k * 0.18
        ax.plot([lo, hi], [yy, yy], color=SPECS[k][1], lw=1.4)
        ax.scatter([est], [yy], color=SPECS[k][1], marker=SPECS[k][2], s=22, zorder=3,
                   label=SPECS[k][0] if y == 0 else None)
        ax.text(1.345, yy, f"p*={p:.3f}", va="center", fontsize=6.5, color="#323f4b")
    yt.append(y - 0.27); yl.append(label)
    y -= 1.0
ax.axvline(1.0, color="#7b8794", lw=0.8, ls="--")
ax.set_xscale("log")
ax.set_xticks([0.9, 1.0, 1.1, 1.2, 1.3]); ax.set_xticklabels(["0.9", "1.0", "1.1", "1.2", "1.3"])
ax.minorticks_off()
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=8)
ax.set_xlim(0.85, 1.42); ax.set_xlabel("Estimate per 1 SD of risk score, log scale (95% CI, region-clustered)", fontsize=8)
ax.tick_params(axis="x", labelsize=7.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.16), ncol=4)
ax.set_title("p* = exact wild-cluster score bootstrap (13 regions)", fontsize=7, loc="right", color="#52606d")
fig.tight_layout()
fig.savefig(__import__("sys").argv[1])
