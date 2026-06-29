"""
Figures for the RGCF-RL paper, generated from the benchmark results.

Outputs (PDF, in this directory):
  action_space.pdf     - the data-driven action space for one feature
  rgcfrl_pipeline.pdf   - the RGCF-RL loop (state -> policy -> edit -> reward)
  rgcfrl_results.pdf    - quality/speed trade-off and the action-space ablation

Run:  ../.venv/Scripts/python.exe gen_figures.py
"""
import os
import csv
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Polygon

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.linewidth": 0.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# restrained palette (one ink, one accent, soft fills)
INK = "#222222"
ACC = "#33628f"      # accent: the learned policy
ACC_F = "#e8eef4"    # accent fill
OUT = "#3f7d4e"      # output
OUT_F = "#e7f0e8"    # output fill
BOX_F = "#f4f4f3"    # neutral box fill
GREY = "#9a9a9a"
OURS = "#c1121f"

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(os.path.dirname(HERE), "mace_compare", "_results", "compare_summary.csv")

# --------------------------------------------------------------------------- data
rows = list(csv.DictReader(open(RESULTS)))
agg = defaultdict(lambda: defaultdict(list))
for r in rows:
    m = r["method"]
    agg[m]["cov"].append(float(r["coverage_pct"]))
    agg[m]["dist"].append(float(r["mean_distance"]))
    agg[m]["spars"].append(float(r["mean_sparsity"]))
    agg[m]["time"].append(float(r["mean_time_s"]))

LABEL = {"mace": "MACE", "dice": "DiCE", "certifai": "CERTIFAI",
         "rgcfrl_ppo": "PPO", "rgcfrl_grpo": "GRPO", "rgcfrl_a2c": "A2C",
         "rgcfrl_dqn": "DQN", "rgcfrl_ddqn": "Double-DQN"}
RGCFRL = ["rgcfrl_ppo", "rgcfrl_grpo", "rgcfrl_a2c", "rgcfrl_dqn", "rgcfrl_ddqn"]


def nmean(m, k):
    v = [x for x in agg[m][k] if x == x]
    return float(np.mean(v)) if v else float("nan")


# ============================================================================ #
def fig_action_space():
    """One feature's action values: observed (used) vs a uniform grid."""
    fig, ax = plt.subplots(figsize=(6.6, 1.7))

    rng = np.random.default_rng(3)
    observed = np.sort(np.concatenate([
        rng.normal(2.0, 1.1, 6), rng.normal(7.4, 1.3, 7), [0.5, 4.1, 9.5]]))
    observed = np.clip(observed, 0, 10)
    factual, boundary = 2.2, 6.4

    ax.axvspan(boundary, 10.6, color="#eef4ef", zorder=0)
    ax.axvline(boundary, color=OUT, lw=1.1, ls=(0, (4, 3)), zorder=1)
    ax.text(boundary + 0.15, 1.62, "decision boundary", color=OUT, fontsize=7.5, va="center")
    ax.text(10.45, 1.18, "flips $y'$", color=OUT, fontsize=7, va="center", style="italic")

    # observed values (the action set the policy uses)
    ax.scatter(observed, np.full_like(observed, 1.15), marker="|", s=320,
               color=ACC, lw=1.6, zorder=3)
    # uniform grid (the naive alternative)
    grid = np.linspace(0, 10, 10)
    ax.scatter(grid, np.full_like(grid, 0.5), marker="|", s=320, color=GREY, lw=1.4, zorder=3)
    # factual
    ax.scatter([factual], [1.15], marker="o", s=42, color=INK, zorder=4)
    ax.annotate("factual $x_j$", (factual, 1.15), (factual, 1.52),
                ha="center", fontsize=7.5, color=INK)

    ax.text(-0.35, 1.15, "observed\n(used)", ha="right", va="center", fontsize=7.5, color=ACC)
    ax.text(-0.35, 0.5, "uniform\ngrid", ha="right", va="center", fontsize=7.5, color=GREY)

    ax.set_xlim(-2.0, 11.0)
    ax.set_ylim(0.1, 1.85)
    ax.set_yticks([]); ax.set_xticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(HERE, "action_space.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote action_space.pdf")


# ============================================================================ #
def fig_rgcfrl_pipeline():
    """Method schematic: data-driven action space (left) feeding the RL loop (right)."""
    INKc, ACCc, GRY = "#27323b", "#2f5d8a", "#8b97a1"
    CHIP, CHIPE = "#eef2f6", "#c1cad2"
    LOCKF, LOCKE = "#e9e9ec", "#c4c4c9"
    SEL, SELF = "#a8323f", "#f4e3e5"
    OUTc, OUTF = "#3c6b54", "#e6efe9"
    fig, ax = plt.subplots(figsize=(7.2, 3.15))
    ax.set_xlim(0, 100); ax.set_ylim(0, 50); ax.axis("off")

    def box(x, y, w, h, text, fill="#f6f7f9", edge=INKc, fs=8.0, bold=False, tc=INKc,
            rounding=0.6, lw=1.1, va="center"):
        ax.add_patch(FancyBboxPatch((x, y), w, h,
                     boxstyle=f"round,pad=0.25,rounding_size={rounding}",
                     linewidth=lw, facecolor=fill, edgecolor=edge, zorder=2))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va=va, fontsize=fs,
                color=tc, zorder=3, fontweight="bold" if bold else "normal")
        return (x, y, w, h)

    def chip(cx, cy, text, fill=CHIP, edge=CHIPE, tc=INKc, w=8.4, h=4.2, fs=6.6, lw=0.9):
        ax.add_patch(FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                     boxstyle="round,pad=0.1,rounding_size=0.6", linewidth=lw,
                     facecolor=fill, edgecolor=edge, zorder=3))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc, zorder=4)

    def arrow(p1, p2, color=INKc, rad=0.0, lw=1.3, z=4, style="-|>", ls="-"):
        ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=10,
                     lw=lw, color=color, zorder=z, shrinkA=2, shrinkB=2, linestyle=ls,
                     connectionstyle=f"arc3,rad={rad}"))

    R = lambda b: (b[0] + b[2], b[1] + b[3] / 2)
    L = lambda b: (b[0], b[1] + b[3] / 2)
    Bm = lambda b: (b[0] + b[2] / 2, b[1])
    Tm = lambda b: (b[0] + b[2] / 2, b[1] + b[3])

    # ===================== (1) data-driven action space ====================
    ax.add_patch(FancyBboxPatch((0.5, 2.5), 40.5, 44, boxstyle="round,pad=0.3,rounding_size=0.8",
                 linewidth=1.0, facecolor="#fcfdfe", edgecolor=CHIPE, zorder=1))
    ax.text(2.5, 43.0, r"$\mathbf{1}$  Data-driven action space",
            fontsize=8.6, color=INKc, ha="left", fontweight="bold")
    ax.text(2.5, 39.4, "observed values per feature, by actionability",
            fontsize=6.6, color=GRY, ha="left", style="italic")

    feats = [
        ("Age $\\uparrow$", ["24", "31", "45"], None),
        ("CapitalGain", ["0", "3.2k", "7056"], 2),   # picked = index 2
        ("Education", ["HS", "BSc", "MSc"], None),
        ("Sex  (fixed)", ["F"], "lock"),
    ]
    rys = [33.5, 27.0, 20.5, 14.0]
    for (name, vals, mark), ry in zip(feats, rys):
        locked = (mark == "lock")
        ax.text(13.0, ry, name, fontsize=7.0, ha="right", va="center",
                color=(GRY if locked else INKc))
        for k, v in enumerate(vals):
            cx = 17.5 + k * 9.4
            if locked:
                chip(cx, ry, v, fill=LOCKF, edge=LOCKE, tc=GRY)
                ax.text(cx + 5.4, ry, r"$\times$", fontsize=8, color=GRY, va="center")
            elif mark == k:
                chip(cx, ry, v, fill=SELF, edge=SEL, tc=SEL, lw=1.5)
            else:
                chip(cx, ry, v)
    # collapse to the flat action set
    ax.text(20.5, 7.6, r"$\mathcal{A}=\{(\text{feature},\,\text{value})\ \text{moves}\}$",
            fontsize=7.6, color=INKc, ha="center")

    # ===================== (2) RL loop over the action space ===============
    ax.text(45.0, 47.2, r"$\mathbf{2}$  RL policy over the action space",
            fontsize=8.6, color=INKc, ha="left", fontweight="bold")

    b_state = box(45, 39, 25, 6.8, r"state $s_t=[x,\,x'_t,\,t/T,\,d_t,\,y']$",
                  fill="#f1f4f7", edge=GRY, fs=7.0)
    b_pol = box(45, 28, 25, 9.5, "", fill="#eaf0f6", edge=ACCc, lw=1.3)
    ax.text(57.5, 35.0, r"policy $\pi_\theta$", fontsize=8.6, color=ACCc, ha="center",
            fontweight="bold")
    # tiny MLP glyph inside the policy box
    xs = [51.0, 57.5, 64.0]
    layers = [[29.6, 31.0, 32.4], [29.2, 30.4, 31.6, 32.8], [30.4, 31.6]]
    for li in range(len(layers) - 1):
        for a in layers[li]:
            for b2 in layers[li + 1]:
                ax.plot([xs[li], xs[li + 1]], [a, b2], color="#b9c6d4", lw=0.4, zorder=2)
    for li, col in enumerate(layers):
        for ny in col:
            ax.add_patch(Circle((xs[li], ny), 0.5, facecolor=ACCc, edgecolor="none", zorder=3))

    b_step = box(74, 28, 25, 9.5, "apply $x'_t[j]\\!\\leftarrow\\! v$\nquery black box $f$",
                 fs=7.2)
    b_rew = box(74, 15.5, 25, 9.5,
                r"reward $R=w_v\mathbf{1}[f{=}y']$" + "\n" + r"$-\,w_p d-w_s s-w_\ell\rho$",
                fs=7.2)

    # decision diamond
    dcx, dcy, dh, dw = 57.5, 19.0, 4.0, 7.0
    ax.add_patch(Polygon([(dcx, dcy + dh), (dcx + dw, dcy), (dcx, dcy - dh), (dcx - dw, dcy)],
                 closed=True, facecolor="#fbeede", edgecolor="#c07d2a", lw=1.1, zorder=2))
    ax.text(dcx, dcy, r"$f(x'_t)=y'$?", fontsize=6.6, ha="center", va="center", color="#8a5616")
    b_cf = box(74, 3.5, 25, 8.5, "counterfactual $x'$", fill=OUTF, edge=OUTc, bold=True,
               fs=8.0, tc=OUTc)

    # arrows of the loop
    arrow(Bm(b_state), Tm(b_pol))
    arrow(R(b_pol), L(b_step))
    ax.text(72.0, 35.0, r"$a_t=(j,v)$", fontsize=6.8, color=ACCc, ha="right")
    arrow(Bm(b_step), Tm(b_rew))
    arrow(L(b_rew), (dcx + dw, dcy), rad=0.0)
    arrow((dcx, dcy - dh), L(b_cf), color=OUTc, rad=-0.1)
    ax.text(67.0, 9.5, "yes", fontsize=6.8, color=OUTc, ha="center")
    # no -> next step back to state (clean arc on the far left of the loop column)
    arrow((dcx - dw, dcy), (45, 41.5), color=GRY, rad=0.42, lw=1.1, z=1)
    ax.text(45.3, 35.5, "no", fontsize=6.8, color=GRY, ha="left", style="italic")

    # feeder: action space supplies the candidates the policy chooses among
    arrow((30, 9.0), (45.5, 30.5), color=SEL, rad=-0.16, lw=1.2, ls=(0, (4, 2)))
    ax.text(36.5, 16.5, "candidates", fontsize=6.6, color=SEL, ha="center", rotation=22)

    # policies trained + enhancements (footer)
    ax.text(57.0, 0.6, "policies: PPO, A2C, DQN, Double-DQN, GRPO   "
            "curriculum (easy$\\to$hard)   refine on failure",
            fontsize=6.2, color=GRY, ha="center")

    fig.savefig(os.path.join(HERE, "rgcfrl_pipeline.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote rgcfrl_pipeline.pdf")


# ============================================================================ #
def fig_rgcfrl_results():
    """(a) distance vs runtime per method; (b) per-policy action-space ablation."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0))
    OURS = "#c1121f"

    # ---- (a) distance vs runtime --------------------------------------------
    # other baselines (light grey, labelled)
    for m in ["dice", "certifai"]:
        x, yv = nmean(m, "time"), nmean(m, "dist")
        ax1.scatter(x, yv, s=34, color="#c7c7c7", zorder=2)
        ax1.annotate(LABEL[m], (x, yv), (x * 1.3, yv), fontsize=6.6, color="#8a8a8a", va="center")
    # generic action-space RL (grey rings)
    GEN = ["ppo", "grpo", "a2c", "dqn", "ddqn"]
    gx = [nmean(m, "time") for m in GEN]; gy = [nmean(m, "dist") for m in GEN]
    ax1.scatter(gx, gy, s=42, facecolor="white", edgecolor=GREY, linewidth=1.2,
                zorder=3, label="generic-RL")
    # MACE (black square)
    xm, ym = nmean("mace", "time"), nmean("mace", "dist")
    ax1.scatter(xm, ym, s=66, color=INK, marker="s", zorder=4, label="MACE")
    ax1.annotate("MACE", (xm, ym), (xm * 0.45, ym + 0.022), fontsize=7.2,
                 color=INK, va="center", ha="right")
    # RGCF-RL (ours): bold red, clearly highlighted
    ox = [nmean(m, "time") for m in RGCFRL]; oy = [nmean(m, "dist") for m in RGCFRL]
    ax1.scatter(ox, oy, s=70, color=OURS, edgecolor="white", linewidth=0.7,
                zorder=5, label="RGCF-RL (ours)")
    ax1.annotate("RGCF-RL\n(ours)", (min(ox), min(oy)), (0.12, 0.012),
                 fontsize=8.0, color=OURS, fontweight="bold", ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="-", color=OURS, lw=0.8, alpha=0.6))
    ax1.set_xscale("log")
    ax1.set_xlabel("runtime per instance (s, log)")
    ax1.set_ylabel("mean distance")
    ax1.set_title("(a)", fontsize=9, loc="left")
    ax1.grid(True, which="both", ls=":", alpha=0.3)
    ax1.set_xlim(0.07, 3000); ax1.set_ylim(-0.01, 0.37)
    ax1.legend(loc="upper right", framealpha=0.9, fontsize=6.8, handletextpad=0.3)

    # ---- (b) ablation: generic vs RGCF action space, per policy --------------
    pol = [("ppo", "rgcfrl_ppo", "PPO"), ("grpo", "rgcfrl_grpo", "GRPO"),
           ("a2c", "rgcfrl_a2c", "A2C"), ("dqn", "rgcfrl_dqn", "DQN"),
           ("ddqn", "rgcfrl_ddqn", "Double-\nDQN")]
    gen = [nmean(g, "dist") for g, _, _ in pol]
    rg = [nmean(r, "dist") for _, r, _ in pol]
    xp = np.arange(len(pol)); w = 0.4
    ax2.bar(xp - w / 2, gen, w, color=GREY, label="generic")
    ax2.bar(xp + w / 2, rg, w, color=OURS, label="RGCF (ours)")
    ax2.set_xticks(xp); ax2.set_xticklabels([p[2] for p in pol], fontsize=7)
    ax2.set_ylabel("mean distance")
    ax2.set_title("(b)", fontsize=9, loc="left")
    ax2.grid(True, axis="y", ls=":", alpha=0.3)
    ax2.legend(loc="upper left", framealpha=0.9, fontsize=7)
    for sp in ["top", "right"]:
        ax1.spines[sp].set_visible(False); ax2.spines[sp].set_visible(False)

    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(HERE, "rgcfrl_results.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("wrote rgcfrl_results.pdf")


if __name__ == "__main__":
    fig_rgcfrl_pipeline()
    fig_rgcfrl_results()
    print("done")
