"""Every LaTeX table and figure of the IJCAI-27 paper, from _results_ijcai/.
    python make_paper_assets.py [--results _results_ijcai] [--out ../Paper_IJCAI] [--no-datasets]
Tables are bare booktabs `tabular`s (the paper wraps them); numbers.tex defines one \\newcommand per
number quoted in the text. Missing inputs give "n/a" cells, never NaN."""
import argparse
import json
import math
import os
import re

import numpy as np
import pandas as pd

import stats

HERE = os.path.dirname(os.path.abspath(__file__))
TREES = ["tree", "forest", "rf100", "xgb"]
MLPS = ["mlp", "mlp64"]
POLICIES = ["ppo", "a2c", "dqn", "ddqn", "grpo"]
MAIN = (["mace", "ocean", "our"] + [f"rgcfrl_{p}_r" for p in POLICIES]
        + ["nice", "dice", "dice_genetic", "certifai", "cfrl"] + POLICIES)
NAMES = {"our": "RGCF-Search", "mace": "MACE", "ocean": "OCEAN", "nice": "NICE", "dice": "DiCE",
         "dice_genetic": "DiCE-gen", "certifai": "CERTIFAI", "cfrl": "CFRL"}
NAMES.update({p: p.upper() for p in POLICIES})
NAMES.update({f"rgcfrl_{p}": f"RGCF-{p.upper()}" for p in POLICIES})
NAMES.update({f"rgcfrl_{p}_r": f"RGCF-{p.upper()}+R" for p in POLICIES})
FAMILY = {"mace": "Exact", "ocean": "Exact", "our": "RGCF-Search", "nice": "Heuristic", "dice": "Heuristic",
          "dice_genetic": "Heuristic", "certifai": "Heuristic", "cfrl": "Learned (CFRL)"}
FAMILY.update({p: "Generic-action RL" for p in POLICIES})
FAMILY.update({f"rgcfrl_{p}_r": "RGCF-RL+R" for p in POLICIES})
# dataviz reference palette, categorical slots 1-6 in fixed order (validated light mode; slot 7 for OCEAN in scaling);
# contrast < 3:1 for slots 2-5, so every figure also carries markers + legend + a backing table
FAMILY_COLOR = {"RGCF-Search": "#257de0", "RGCF-RL+R": "#f47230", "Exact": "#00b894",
                "Heuristic": "#f2a600", "Generic-action RL": "#ee7fac", "Learned (CFRL)": "#008a17"}
MARKERS = "osD^vP*X<>"
NUMBERS = {}


# ---------------------------------------------------------------- formatting helpers
def fmt(v, nd=3):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "n/a" if v is None or math.isnan(v) else r"$\infty$"
    return f"{v:.{nd}f}"


def pm(mean, std, nd=3):
    if mean is None or not math.isfinite(mean):
        return "n/a"
    return f"{mean:.{nd}f} $\\pm$ {std:.{nd}f}" if std is not None and math.isfinite(std) and std > 0 else f"{mean:.{nd}f}"


def tabular(path, header, rows, align=None):
    align = align or "l" + "r" * (len(header) - 1)
    lines = [f"\\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    lines += [" & ".join(str(c) for c in r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}"]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def num(name, value, nd=3):
    """Register a number quoted in the text: \\name in numbers.tex."""
    NUMBERS[re.sub(r"[^A-Za-z]", "", name)] = fmt(value, nd) if not isinstance(value, str) else value


def name(m):
    base, _, tag = m.partition("@")
    return NAMES.get(base, base) + (f" ({tag})" if tag else "")


# ---------------------------------------------------------------- data access
def load(results):
    p = os.path.join(results, "compare_per_sample.csv")
    df = pd.read_csv(p, keep_default_na=False, na_values=[""]) if os.path.exists(p) else pd.DataFrame(
        columns=stats.CELL + ["method", "seed", "found", "distance", "status"])
    df["found"] = df["found"].astype(float)
    return df


def scope(df, models, methods=None, tagged=False):
    d = df[df["model"].isin(models)]
    if "status" in d:
        d = d[d["status"] != "unsupported"]
    if not tagged:
        d = d[~d["method"].astype(str).str.contains("@")]
    if methods is not None:
        d = d[d["method"].isin(methods)]
    return d


def per_seed(d, col, found_only=True):
    """Mean of `col` per seed (over all settings and samples), then mean and std over seeds."""
    if d.empty:
        return np.nan, np.nan
    x = d[d["found"] > 0] if found_only else d
    if x.empty or x[col].dropna().empty:
        return np.nan, np.nan
    s = x.groupby("seed")[col].mean()
    return float(s.mean()), float(s.std(ddof=1)) if len(s) > 1 else np.nan


def with_common(d, m, ref="our"):
    """Rows of method m on the samples that m and `ref` both solved (seed-averaged)."""
    c = stats.common_solved(d, [m, ref]) if m != ref else stats.seed_mean(d[d["method"] == m]).query("found >= 1")
    return c[c["method"] == m]


# ---------------------------------------------------------------- tables
def results_table(df, models, path, tag):
    d = scope(df, models, MAIN)
    methods = [m for m in MAIN if m in set(d["method"])]
    pairs = [(m, "our") for m in methods if m != "our"] + [("our", "mace")] * ("mace" in methods)
    sig = stats.wilcoxon_holm(d, pairs) if len(methods) > 1 else pd.DataFrame(columns=["a", "b", "p_holm"])
    sig = {(r.a, r.b): r.p_holm for r in sig.itertuples()}
    rows = []
    for m in methods:
        dm = d[d["method"] == m]
        cov = per_seed(dm.assign(found=dm["found"] * 100), "found", found_only=False)
        dist = per_seed(dm, "distance")
        common = with_common(d, m)["distance"].mean() if "our" in methods else np.nan
        mark = r"$^\dagger$" if sig.get((m, "our"), 1) < 0.05 else ""
        mark += r"$^\ddagger$" if m == "our" and sig.get(("our", "mace"), 1) < 0.05 else ""
        rows.append([name(m), pm(*cov, nd=1), pm(*dist), fmt(common) + mark, pm(*per_seed(dm, "sparsity"), nd=2),
                     fmt(per_seed(dm, "queries", found_only=False)[0], 0), fmt(per_seed(dm, "time", found_only=False)[0], 2),
                     fmt(per_seed(dm, "train_time", found_only=False)[0], 0)])
        num(f"{tag}cov{name(m)}", cov[0], 1)
        num(f"{tag}dist{name(m)}", dist[0], 4)
        num(f"{tag}queries{name(m)}", per_seed(dm, "queries", found_only=False)[0], 0)
    tabular(path, ["Method", "Cov.\\,(\\%)", "Dist.", "Dist.\\,$\\cap$\\,Search", "Spars.", "Queries", "Time (s)", "Train (s)"], rows)


def regret_table(df, path):
    d = scope(df, TREES + MLPS)
    d = d.assign(regret=stats.regret(d))
    rows = []
    for m in [m for m in MAIN if m not in stats.EXACT and m in set(d["method"])]:
        r = stats.seed_mean(d[d["method"] == m])["regret"].dropna()
        rows.append([name(m), fmt(r.median()), fmt(r.mean()), fmt(float((r <= 1.05).mean() * 100) if len(r) else np.nan, 1), len(r)])
        num(f"regretmed{name(m)}", r.median() if len(r) else np.nan)
    ex = d[d["method"].isin(stats.EXACT) & (d["found"] > 0)].groupby(stats.CELL).size()
    allcells = d.groupby(stats.CELL).size()
    num("regretNA", str(int(len(allcells) - len(ex))))
    tabular(path, ["Method", "Median regret", "Mean regret", "$\\le$1.05 (\\%)", "$n$"], rows)


def breakeven_table(df, path):
    d = scope(df, TREES)
    t = lambda m: d[d["method"] == m]["time"].mean() if m in set(d["method"]) else np.nan
    rows = []
    for p in POLICIES:
        m = f"rgcfrl_{p}_r"
        dm = d[d["method"] == m]
        if dm.empty:
            continue
        train = dm.groupby(["dataset", "model", "seed"])["train_time"].first().mean()
        gen = dm["time"].mean()
        be = [stats.break_even(train, gen, t(b)) for b in ("mace", "ocean", "our")]
        rows.append([name(m), fmt(train, 0), fmt(gen, 3)] + [fmt(v, 0) for v in be])
        num(f"breakevenmace{p}", be[0], 0)
    tabular(path, ["Policy", "Train (s)", "Gen. (s)", "vs MACE", "vs OCEAN", "vs Search"], rows)


def plaus_table(df, path):
    d = scope(df, TREES + MLPS, MAIN)
    rows = []
    for m in [m for m in MAIN if m in set(d["method"])]:
        dm = d[(d["method"] == m) & (d["found"] > 0)]
        g = lambda c: dm[c].mean() if c in dm and len(dm) else np.nan
        rows.append([name(m), fmt(g("lof_outlier") * 100, 1), fmt(g("iforest_score")), fmt(g("gower_knn")),
                     fmt(g("plausibility")), fmt(g("dist_nominal")), fmt(g("act_violations"), 2)])
    tabular(path, ["Method", "LOF out.\\,(\\%)", "iForest", "Gower-kNN", "kNN-5", "Dist.\\,(nominal)", "Act.\\,viol."], rows)


def ablation_table(df, path):
    d = scope(df, ["forest", "mlp"], tagged=True)
    rows = []
    for src in ["uniform", "quantile", "all", "increment", "hybrid"]:
        cells = []
        for opt in ["exh", "greedy", "rand"]:
            dm = d[d["method"] == f"grid_{src}_{opt}"]
            cells.append(f"{fmt(per_seed(dm, 'distance')[0])} / {fmt(per_seed(dm.assign(found=dm['found'] * 100), 'found', False)[0], 0)}")
        ppo = d[d["method"] == f"rgcfrl_ppo_r@src={src}"]
        cells.append(f"{fmt(per_seed(ppo, 'distance')[0])} / {fmt(per_seed(ppo.assign(found=ppo['found'] * 100), 'found', False)[0], 0)}"
                     if not ppo.empty else "n/a")
        rows.append([src] + cells)
    tabular(path, ["Value source", "Exhaustive", "Greedy", "Random", "PPO+R"], rows)
    # raw RL vs +R vs generic twin (refinement ablation)
    d2 = scope(df, TREES + MLPS)
    rows = []
    for p in POLICIES:
        r = []
        for m in (p, f"rgcfrl_{p}", f"rgcfrl_{p}_r"):
            dm = d2[d2["method"] == m]
            r.append(f"{fmt(per_seed(dm, 'distance')[0])} / {fmt(per_seed(dm.assign(found=dm['found'] * 100), 'found', False)[0], 0)}")
        rows.append([p.upper()] + r)
    tabular(path.replace(".tex", "_refine.tex"), ["Policy", "Generic", "RGCF raw", "RGCF+R"], rows)


def weights_table(df, path):
    d = df[df["model"] == "forest"]
    rows = []
    for m in ("our", "rgcfrl_ppo_r"):
        base = d[(d["method"] == m) & (d["seed"] == 0) & d["dataset"].isin(["adult", "diabetes"])]
        b = base[base["found"] > 0]["distance"].mean()
        for w in ("wv", "wp", "ws", "wl"):
            cells = []
            for f in ("0.5", "2"):
                dm = d[d["method"] == f"{m}@w={w}x{f}"]
                cells.append(fmt(dm[dm["found"] > 0]["distance"].mean() / b if len(dm) and b else np.nan, 2))
            rows.append([name(m), w] + cells)
    tabular(path, ["Method", "Weight", "$\\times$0.5", "$\\times$2"], rows)


def per_dataset_table(df, path):
    d = scope(df, TREES, ["mace", "ocean", "our", "rgcfrl_ppo_r", "nice", "dice"])
    methods = [m for m in ["mace", "ocean", "our", "rgcfrl_ppo_r", "nice", "dice"] if m in set(d["method"])]
    rows = []
    for ds in sorted(d["dataset"].unique()):
        rows.append([ds] + [fmt(per_seed(d[(d["dataset"] == ds) & (d["method"] == m)], "distance")[0]) for m in methods])
    tabular(path, ["Dataset"] + [name(m) for m in methods], rows)


def edit_table(df, path):
    d = scope(df, ["forest"], ["our", "mace", "rgcfrl_ppo_r", "nice"])
    if "edit" not in d:
        tabular(path, ["Dataset", "Feature", "Method", "Edit"], [["n/a"] * 4])
        return
    recs = []
    for r in d[(d["found"] > 0) & d["edit"].notna()].itertuples():
        for feat, v in json.loads(r.edit).items():
            recs.append(dict(dataset=r.dataset, feature=feat, method=r.method, v=v))
    e = pd.DataFrame(recs, columns=["dataset", "feature", "method", "v"])
    rows = []
    for (ds, feat), g in e.groupby(["dataset", "feature"]):
        cell = lambda m: fmt(g[g["method"] == m]["v"].mean(), 3) if (g["method"] == m).any() else "--"
        rows.append([ds, feat.replace("_", r"\_"), cell("our"), cell("mace"), cell("rgcfrl_ppo_r"), cell("nice")])
    tabular(path, ["Dataset", "Feature", "Search", "MACE", "PPO+R", "NICE"], rows or [["n/a"] * 6], align="llrrrr")


def datasets_table(df, path):
    from compare import make_task
    from methods_rl import _make_env, _make_rgcf_env
    rows = []
    for ds in ["adult", "credit", "compass", "german", "bank", "diabetes", "heloc"]:
        try:
            t = make_task(ds, "tree", 5)
            a, ag = _make_rgcf_env(t).action_space.n, _make_env(t).action_space.n
            n_cat = sum(c in t.nominal_cols for c in t.input_cols)
            rows.append([ds, len(t.train_frame), len(t.input_cols), n_cat, a, ag])
            num(f"A{ds}", str(a))
            num(f"Agen{ds}", str(ag))
        except Exception as e:  # dataset unavailable on this machine
            print(f"[datasets] {ds}: {e}")
            rows.append([ds] + ["n/a"] * 5)
    tabular(path, ["Dataset", "$n_{\\mathrm{train}}$", "$d$", "Nominal", "$|\\mathcal{A}|$", "$|\\mathcal{A}_{\\mathrm{gen}}|$"], rows)


# ---------------------------------------------------------------- figures
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e5e5e5", "grid.linewidth": 0.5,
                         "axes.edgecolor": "#9c9c9c", "lines.linewidth": 2, "pdf.fonttype": 42})
    return plt


def pareto_fig(df, path):
    """Queries vs distance as two aligned dot plots (methods sorted by distance); a star marks the
    methods on the queries-distance Pareto frontier. Avoids label collisions of a dense scatter."""
    plt = _plt()
    d = scope(df, TREES, MAIN)
    rows = []
    for m in [m for m in MAIN if m in set(d["method"])]:
        dm = d[d["method"] == m]
        q, dist = per_seed(dm, "queries", False)[0], per_seed(dm, "distance")[0]
        if math.isfinite(dist):
            rows.append((m, dist, q))
    rows.sort(key=lambda r: -r[1])  # best (lowest distance) at the top
    front = {m for m, dist, q in rows if math.isfinite(q) and not any(
        d2 <= dist and q2 <= q and (d2 < dist or q2 < q) for _, d2, q2 in rows if math.isfinite(q2))}
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(3.4, 0.17 * max(len(rows), 4) + 0.6),
                                 gridspec_kw=dict(wspace=0.08))
    ys = np.arange(len(rows))
    for y, (m, dist, q) in zip(ys, rows):
        c = FAMILY_COLOR[FAMILY[m]]
        a1.plot([0, dist], [y, y], color="#e5e5e5", lw=0.8, zorder=1)
        a1.scatter(dist, y, s=22, color=c, edgecolor="white", linewidth=0.8, zorder=3)
        if math.isfinite(q) and q > 0:
            a2.scatter(q, y, s=22, color=c, edgecolor="white", linewidth=0.8, zorder=3)
    a1.set_yticks(ys)
    a1.set_yticklabels([name(m) + (" \u2605" if m in front else "") for m, _, _ in rows], fontsize=6)
    a1.set_xlabel("Distance \u2193", fontsize=6.5)
    a2.set_xscale("log")
    a2.set_xlabel("Queries \u2193 (log)", fontsize=6.5)
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="x", labelsize=6)
    a1.set_xlim(left=0)
    handles = [plt.Line2D([], [], marker="o", ms=4, ls="", color=FAMILY_COLOR[f], label=f)
               for f in dict.fromkeys(FAMILY[m] for m, _, _ in rows)]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.5, frameon=False, bbox_to_anchor=(0.55, 0.0))
    fig.subplots_adjust(left=0.3, right=0.98, top=0.98, bottom=0.05 + 0.5 / fig.get_figheight())
    fig.savefig(path)
    plt.close(fig)


def scaling_fig(df, path):
    plt = _plt()
    d = df[df["model"].astype(str).str.startswith("rf:")].copy()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.4))
    if not d.empty:
        d["trees"] = d["model"].str.split(":").str[1].astype(int)
        d["depth"] = d["model"].str.split(":").str[2]
        methods = [m for m in ("mace", "ocean", "our", "rgcfrl_ppo_r") if m in set(d["method"])]
        colors = {m: FAMILY_COLOR[FAMILY[m]] for m in methods}
        colors["ocean"] = "#6a4ce2"  # second exact method: palette slot 7 (violet) to tell it from MACE
        styles = {"4": ":", "8": "--", "none": "-"}
        for m in methods:
            for depth, ls in styles.items():
                g = d[(d["method"] == m) & (d["depth"] == depth)].groupby("trees")
                if g.ngroups == 0:
                    continue
                axes[0].plot(g["time"].mean().index, g["time"].mean().values, ls=ls, color=colors[m], marker="o", ms=4,
                             label=f"{name(m)}" if depth == "none" else None)
                axes[1].plot(g["found"].mean().index, g["found"].mean().values * 100, ls=ls, color=colors[m], marker="o", ms=4)
        axes[0].set_yscale("log")
        axes[0].legend(fontsize=6, frameon=False)
        axes[1].text(0.98, 0.02, "depth: dotted 4, dashed 8, solid none", transform=axes[1].transAxes,
                     ha="right", va="bottom", fontsize=6, color="#666666")
    for ax, yl in zip(axes, ["Time per explanation (s, log)", "Coverage (%)"]):
        ax.set_xlabel("Number of trees")
        ax.set_ylabel(yl)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cd_methods(df, metric):
    """Methods in the CD diagram; exact solvers have no query count, so they sit out the queries one."""
    cands = ["mace", "our", "rgcfrl_ppo_r", "rgcfrl_dqn_r", "nice", "dice", "ppo"]
    if metric == "queries":
        cands = [m for m in cands if m not in stats.EXACT]
    return [m for m in cands if m in set(df["method"])]


def cd_fig(df, metric, path):
    """Critical-difference diagram (Demsar 2006) over (dataset, model) settings."""
    plt = _plt()
    methods = cd_methods(df, metric)
    d = scope(df, TREES, methods)
    fig, ax = plt.subplots(figsize=(3.4, 1.6))
    ax.axis("off")
    try:
        ranks, cd, p = stats.friedman_nemenyi(d, methods, metric)
    except Exception as e:
        ranks, cd, p = {}, np.nan, np.nan
        print(f"[cd {metric}] {e}")
    if ranks and math.isfinite(cd):
        k = len(ranks)
        ax.set_xlim(0.5, k + 0.5)
        ax.set_ylim(0, 1)
        ax.hlines(0.8, 1, k, color="#333333", lw=1)
        for r in range(1, k + 1):
            ax.vlines(r, 0.78, 0.82, color="#333333", lw=1)
            ax.text(r, 0.88, str(r), ha="center", fontsize=6)
        items = sorted(ranks.items(), key=lambda kv: kv[1])
        for i, (m, r) in enumerate(items):
            y = 0.62 - 0.11 * (i % 5)
            ax.plot([r, r], [0.8, y], color=FAMILY_COLOR[FAMILY[m]], lw=1)
            ax.text(r + (0.05 if i % 2 else -0.05), y, f"{name(m)} ({r:.2f})", fontsize=6,
                    ha="left" if i % 2 else "right", va="center")
        ax.hlines(0.97, 1, 1 + cd, color="#333333", lw=2)
        ax.text(1 + cd / 2, 0.99, f"CD={cd:.2f}", ha="center", va="bottom", fontsize=6)
        num(f"cd{metric}", cd, 2)
        num(f"friedmanp{metric}", p, 4)
    else:
        ax.text(0.5, 0.5, "n/a (needs >= 2 settings)", ha="center", transform=ax.transAxes)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def mono_numbers(results):
    p = os.path.join(results, "monotonicity.csv")
    if os.path.exists(p):
        m = pd.read_csv(p)
        num("monomulti", float((m["crossings"] > 1).mean() * 100) if len(m) else np.nan, 1)
        num("monopairs", str(len(m)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "_results_ijcai"))
    ap.add_argument("--out", default=os.path.join(HERE, "..", "Paper_IJCAI"))
    ap.add_argument("--no-datasets", action="store_true", help="skip datasets.tex (needs task construction)")
    a = ap.parse_args()
    tdir, fdir = os.path.join(a.out, "tables"), os.path.join(a.out, "figs")
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    df = load(a.results)
    if not a.no_datasets:
        datasets_table(df, os.path.join(tdir, "datasets.tex"))
    ablation_table(df, os.path.join(tdir, "ablation_grid.tex"))
    results_table(df, TREES, os.path.join(tdir, "main.tex"), "tree")
    results_table(df, MLPS, os.path.join(tdir, "mlp.tex"), "mlp")
    regret_table(df, os.path.join(tdir, "regret.tex"))
    breakeven_table(df, os.path.join(tdir, "breakeven.tex"))
    plaus_table(df, os.path.join(tdir, "plaus.tex"))
    weights_table(df, os.path.join(tdir, "weights.tex"))
    per_dataset_table(df, os.path.join(tdir, "per_dataset.tex"))
    edit_table(df, os.path.join(tdir, "edit_magnitude.tex"))
    pareto_fig(df, os.path.join(fdir, "pareto.pdf"))
    scaling_fig(df, os.path.join(fdir, "scaling.pdf"))
    cd_fig(df, "distance", os.path.join(fdir, "cd_distance.pdf"))
    cd_fig(df, "queries", os.path.join(fdir, "cd_queries.pdf"))
    mono_numbers(a.results)
    with open(os.path.join(tdir, "numbers.tex"), "w", encoding="utf-8") as f:
        for k, v in sorted(NUMBERS.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    bad = [fn for fn in os.listdir(tdir) if re.search(r"\bnan\b", open(os.path.join(tdir, fn), encoding="utf-8").read(), re.I)]
    print(f"wrote {len(os.listdir(tdir))} tables, {len(os.listdir(fdir))} figures; NaN in: {bad or 'none'}")


if __name__ == "__main__":
    main()
