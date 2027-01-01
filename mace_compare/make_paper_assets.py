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
import scipy.stats as ss

HERE = os.path.dirname(os.path.abspath(__file__))
TREES = ["tree", "forest", "rf100", "xgb"]
MLPS = ["mlp", "mlp64"]
POLICIES = ["ppo", "a2c", "dqn", "ddqn", "grpo"]
MAIN = (["mace", "ocean", "our", "our_q", "our_both"] + [f"rgcfrl_{p}_r" for p in POLICIES]
        + ["nice", "nice_prox", "nice_r", "nice_prox_r", "dice", "dice_genetic", "certifai", "cfrl"] + POLICIES
        + [f"{p}_gr" for p in POLICIES])
NAMES = {"our": "RGCF-Search", "mace": "MACE", "ocean": "OCEAN", "nice": "NICE", "dice": "DiCE",
         "dice_genetic": "DiCE-gen", "certifai": "CERTIFAI", "cfrl": "CFRL",
         "our_q": "RGCF-Search (9-q)", "nice_prox": "NICE (prox.)", "our_both": "RGCF-Search (both)",
         "nice_r": "NICE+R", "nice_prox_r": "NICE (prox.)+R"}
PLABEL = {p: p.upper() for p in POLICIES} | {"ddqn": "DQN-T"}  # "ddqn" is DQN with a slow target, not double Q
NAMES.update({f"{p}_gr": f"{PLABEL[p]}+R" for p in POLICIES})
NAMES.update({p: PLABEL[p] for p in POLICIES})
NAMES.update({f"rgcfrl_{p}": f"RGCF-{PLABEL[p]}" for p in POLICIES})
NAMES.update({f"rgcfrl_{p}_r": f"RGCF-{PLABEL[p]}+R" for p in POLICIES})
FAMILY = {"mace": "Exact", "ocean": "Exact", "our": "RGCF-Search", "nice": "Heuristic", "dice": "Heuristic",
          "dice_genetic": "Heuristic", "certifai": "Heuristic", "cfrl": "Learned (CFRL)",
          "our_q": "RGCF-Search", "nice_prox": "Heuristic", "our_both": "RGCF-Search",
          "nice_r": "Heuristic", "nice_prox_r": "Heuristic"}
FAMILY.update({f"{p}_gr": "Generic-action RL" for p in POLICIES})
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
    gr = df[df["method"].astype(str).str.match(r"^(ppo|a2c|dqn|ddqn|grpo)_r@genr$")]  # refined generic policies
    return pd.concat([df, gr.assign(method=gr["method"].str.replace("_r@genr", "_gr", regex=False))], ignore_index=True)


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
    n_f = d[d["method"] == "our"].groupby(stats.CELL[:-1] if stats.CELL[-1] == "sample" else ["dataset", "model"])["sample"].nunique()
    short = n_f[n_f < 100]
    num(f"{tag}nfactmin", str(int(short.min())) if len(short) else "100")
    num(f"{tag}nfactmax", str(int(short.max())) if len(short) else "100")
    num(f"{tag}nfacttotal", str(int(n_f.sum())))
    methods = [m for m in MAIN if m in set(d["method"])]
    pairs = [(m, "our") for m in methods if m != "our"] + [("our", "mace")] * ("mace" in methods)
    sig = stats.wilcoxon_holm(d, pairs) if len(methods) > 1 else pd.DataFrame(columns=["a", "b", "p_holm"])
    sig = {(r.a, r.b): r.p_holm for r in sig.itertuples()}
    if ("our", "mace") in sig:
        num(f"{tag}pSearchMACE", sig[("our", "mace")], 2)
    sm = stats.seed_mean(d)
    tolsig = {}  # exact solvers: tie-aware test (differences within MACE's epsilon are ties)
    for ex in [e for e in ("mace", "ocean") if e in methods]:
        x = pd.concat([sm[sm["method"] == "our"].set_index(stats.CELL)["distance"],
                       sm[sm["method"] == ex].set_index(stats.CELL)["distance"]], axis=1, keys=["s", "e"], join="inner").dropna()
        diff = x["s"] - x["e"]
        num(f"{tag}SvsX{ex}n", str(len(x)))
        num(f"{tag}SvsX{ex}closer", float((diff < -1e-6).mean() * 100), 0)
        num(f"{tag}SvsX{ex}equal", float((diff.abs() <= 1e-6).mean() * 100), 0)
        num(f"{tag}SvsX{ex}farther", float((diff > 1e-6).mean() * 100), 0)
        num(f"{tag}SvsX{ex}meanS", x["s"].mean(), 4)
        num(f"{tag}SvsX{ex}meanX", x["e"].mean(), 4)
        tol = 1e-3  # MACE's epsilon: differences below it are ties
        dt = diff.where(diff.abs() > tol, 0.0)
        p_tol = ss.wilcoxon(dt[dt != 0]).pvalue if (dt != 0).sum() > 0 else 1.0
        tolsig[ex] = p_tol
        num(f"{tag}pSvsX{ex}tol", r"<10^{-4}" if p_tol < 1e-4 else f"={p_tol:.3f}")
        num(f"{tag}SvsX{ex}closertol", float((diff < -tol).mean() * 100), 0)
        num(f"{tag}SvsX{ex}fartol", float((diff > tol).mean() * 100), 0)
    for a, b, key in (("our_q", "rgcfrl_ppo_r", "QvsPPO"), ("our_q", "our", "QvsS"), ("nice_prox", "our", "NPvsS"),
                      ("our_both", "our", "BvsS"), ("nice_prox_r", "rgcfrl_ppo_r", "NPRvsPPO"),
                      ("nice_prox_r", "our", "NPRvsS"), ("ppo_gr", "rgcfrl_ppo_r", "GRvsPPO")):
        if a in methods and b in methods:
            x = pd.concat([sm[sm["method"] == a].set_index(stats.CELL)["distance"],
                           sm[sm["method"] == b].set_index(stats.CELL)["distance"]], axis=1, keys=["a", "b"], join="inner").dropna()
            diff = x["a"] - x["b"]
            num(f"{tag}{key}n", str(len(x)))
            num(f"{tag}{key}closer", float((diff < -1e-6).mean() * 100), 0)
            num(f"{tag}{key}equal", float((diff.abs() <= 1e-6).mean() * 100), 0)
            num(f"{tag}{key}farther", float((diff > 1e-6).mean() * 100), 0)
            num(f"{tag}{key}meanA", x["a"].mean(), 4)
            num(f"{tag}{key}meanB", x["b"].mean(), 4)
    for ex in [e for e in ("mace", "ocean") if e in methods]:
        de = d[d["method"] == ex]
        for mdl in sorted(set(de["model"])):
            num(f"{tag}cov{ex}{mdl}", float(de[de["model"] == mdl]["found"].mean() * 100), 0)
        if ex == "ocean":
            # "fail": older runs, cause not recorded; "rounding" / "infeasible": recorded since 2026-12-30
            for st, key in (("fail", "fail"), ("timeout", "timeout"), ("rounding", "rounding"), ("infeasible", "infeasible"), ("incumbent", "incumbent")):
                num(f"{tag}ocean{key}", str(int((de["status"] == st).sum())))
                for mdl in sorted(set(de["model"])):
                    num(f"{tag}ocean{key}{mdl}", str(int((de[de["model"] == mdl]["status"] == st).sum())))
            num(f"{tag}oceanruns", str(int(len(de))))
    rows = []
    for m in methods:
        dm = d[d["method"] == m]
        cov = per_seed(dm.assign(found=dm["found"] * 100), "found", found_only=False)
        dist = per_seed(dm, "distance")
        common = with_common(d, m)["distance"].mean() if "our" in methods else np.nan
        mark = r"$^\dagger$" if tolsig.get(m, sig.get((m, "our"), 1)) < 0.05 else ""
        mark += r"$^\ddagger$" if m == "our" and sig.get(("our", "mace"), 1) < 0.05 else ""
        train = dm.groupby(["dataset", "model", "seed"])["train_time"].first().mean()
        covcell = pm(*cov, nd=1)
        if m.startswith("rgcfrl_") and "found_rollout" in dm and dm["found_rollout"].notna().any():
            roll = float(dm.groupby(stats.CELL)["found_rollout"].mean().mean() * 100)  # without the fallback scan
            num(f"{tag}covroll{name(m)}", roll, 1)
            covcell += f" ({roll:.1f})"
        rows.append([name(m), covcell, pm(*dist, nd=4), fmt(common, 4) + mark, pm(*per_seed(dm, "sparsity"), nd=2),
                     fmt(per_seed(dm, "queries", found_only=False)[0], 0), fmt(per_seed(dm, "time", found_only=False)[0], 2),
                     fmt(train, 0)])
        num(f"{tag}cov{name(m)}", cov[0], 1)
        num(f"{tag}dist{name(m)}", dist[0], 4)
        num(f"{tag}queries{name(m)}", per_seed(dm, "queries", found_only=False)[0], 0)
    tabular(path, ["Method", "Cov.\\,(\\%)", "Dist.", "Dist.\\,$\\cap$\\,Search", "Spars.", "Queries", "Time (s)", "Train (s)"], rows)


def regret_table(df, path):
    d = scope(df, TREES + MLPS)
    d = d.assign(regret=stats.regret(d), add=stats.additive_regret(d))
    rows = []
    for m in [m for m in MAIN if m not in stats.EXACT and m in set(d["method"])]:
        r = stats.seed_mean(d[d["method"] == m])["regret"].dropna()
        a = stats.seed_mean(d[d["method"] == m])["add"].dropna()  # additive regret dist - dist*
        rows.append([name(m), fmt(r.median()), fmt(a.mean(), 4), fmt(float((r <= 1.05).mean() * 100) if len(r) else np.nan, 1), len(r)])
        num(f"regretmed{name(m)}", r.median() if len(r) else np.nan)
        num(f"regretbelow{name(m)}", float((r < 0.999).mean() * 100) if len(r) else np.nan, 1)
        num(f"regretwithin{name(m)}", float((r <= 1.05).mean() * 100) if len(r) else np.nan, 1)
        num(f"regretaddmed{name(m)}", a.median() if len(a) else np.nan, 4)
        num(f"regretaddmean{name(m)}", a.mean() if len(a) else np.nan, 4)
    ex = d[d["method"].isin(stats.EXACT) & (d["found"] > 0)].groupby(stats.CELL).size()
    allcells = d.groupby(stats.CELL).size()
    num("regretNA", str(int(len(allcells) - len(ex))))
    tabular(path, ["Method", "Med. ratio", "Mean $\\Delta$", "$\\le$1.05 (\\%)", "$n$"], rows)
    # per dataset: pooled medians hide where the gap to the exact answer is
    ms = [m for m in ("our", "rgcfrl_ppo_r", "nice_prox_r") if m in set(d["method"])]
    rows, meds = [], []
    for ds in sorted(set(d["dataset"])):
        meds.append(stats.seed_mean(d[(d["method"] == "our") & (d["dataset"] == ds)])["regret"].dropna().median())
        row = [ds.capitalize() if ds != "heloc" else "HELOC"]
        for m in ms:
            g = stats.seed_mean(d[(d["method"] == m) & (d["dataset"] == ds)])
            r, a = g["regret"].dropna(), g["add"].dropna()
            row += [fmt(r.median()), fmt(a.mean(), 4)]
        rows.append(row + [str(len(stats.seed_mean(d[(d["method"] == "our") & (d["dataset"] == ds)])["regret"].dropna()))])
    num("regretdsone", str(int(sum(m <= 1.0005 for m in meds))))  # datasets where Search's median ratio is 1
    num("regretdsn", str(len(meds)))
    num("regretdsmax", float(max(meds)))
    # reference = OCEAN's proven optima only (no MACE epsilon, no unproven incumbents)
    oc = d[(d["method"] == "ocean") & (d["found"] > 0) & ~d.get("status", pd.Series("", index=d.index)).eq("incumbent")]
    oc = oc.groupby(stats.CELL)["distance"].min().rename("d_oc")
    s_ = stats.seed_mean(d[d["method"] == "our"]).join(oc, on=stats.CELL).dropna(subset=["d_oc"])
    r = s_["distance"] / s_["d_oc"]
    num("regretocn", str(len(s_)))
    num("regretocmed", r.median())
    num("regretocwithin", float((r <= 1.05).mean() * 100), 1)
    num("regretocaddmean", float((s_["distance"] - s_["d_oc"]).mean()), 4)
    num("regretoctie", float((s_["distance"] <= s_["d_oc"] + 1e-3).mean() * 100), 1)
    hdr = ["Dataset"] + [h for m in ms for h in (f"{name(m)} ratio", "$\\Delta$")] + ["$n$"]
    tabular(path.replace(".tex", "_dataset.tex"), hdr, rows)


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
        tq = dm.groupby(["dataset", "model", "seed"])["train_queries"].first().mean()
        qs = d[d["method"] == "our"]["queries"].mean()
        beq = stats.break_even(tq, dm["queries"].mean(), qs)
        rows.append([name(m), fmt(train, 0), fmt(gen, 3)] + [fmt(v, 0) for v in be] + [fmt(tq / 1000, 1), fmt(beq, 0)])
        num(f"breakevenmace{p}", be[0], 0)
        num(f"breakevensearch{p}", be[2], 0)
        num(f"trainqueries{p}", tq / 1000, 0)
        num(f"breakevenqsearch{p}", beq, 0)
        qq = d[d["method"] == "our_q"]["queries"].mean()
        num(f"breakevenqsearchq{p}", stats.break_even(tq, dm["queries"].mean(), qq), 0)
    tabular(path, ["Policy", "Train (s)", "Gen. (s)", "vs MACE", "vs OCEAN", "vs Search", "Train q. (k)", "vs Search (q.)"], rows)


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
    label = {"uniform": "uniform (9)", "uniform_full": "uniform ($|O_j|$)", "quantile": "quantile (9)",
             "all": "all observed", "increment": "increment", "increment_reach": "full-reach incr.", "hybrid": "hybrid"}
    for src in ["uniform", "uniform_full", "quantile", "all", "increment", "increment_reach", "hybrid"]:
        cells = []
        for opt in ["exh", "greedy", "rand"]:
            dm = d[d["method"] == f"grid_{src}_{opt}"]
            cells.append(f"{fmt(per_seed(dm, 'distance')[0])} / {fmt(per_seed(dm.assign(found=dm['found'] * 100), 'found', False)[0], 0)}")
        ppo = d[d["method"] == f"rgcfrl_ppo_r@src={src}"]
        cells.append(f"{fmt(per_seed(ppo, 'distance')[0])} / {fmt(per_seed(ppo.assign(found=ppo['found'] * 100), 'found', False)[0], 0)}"
                     if not ppo.empty else "n/a")
        rows.append([label[src]] + cells)
    tabular(path, ["Value source", "Exhaustive", "Greedy", "Random", "PPO+R"], rows)
    # raw RL vs +R vs generic twin (refinement ablation)
    d2 = scope(df, TREES + MLPS, tagged=True)
    rows = []
    for p in POLICIES:
        r = []
        for m in (p, f"{p}_r@genr", f"rgcfrl_{p}", f"rgcfrl_{p}_r"):
            dm = d2[d2["method"] == m]
            dist, cov = per_seed(dm, 'distance')[0], per_seed(dm.assign(found=dm['found'] * 100), 'found', False)[0]
            r.append(f"{fmt(dist)} / {fmt(cov, 0)}" if not dm.empty else "n/a")
            if not dm.empty:
                k = {p: "gen", f"{p}_r@genr": "genR", f"rgcfrl_{p}": "rgcfraw", f"rgcfrl_{p}_r": "rgcfR"}[m]
                num(f"ref{k}dist{p}", dist, 3)
                num(f"ref{k}cov{p}", cov, 0)
        rows.append([PLABEL[p]] + r)
    tabular(path.replace(".tex", "_refine.tex"), ["Policy", "Generic", "Generic+R", "RGCF raw", "RGCF+R"], rows)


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
    rows.sort(key=lambda r: r[1])  # best (lowest distance) first
    front = {m for m, dist, q in rows if math.isfinite(q) and not any(
        d2 <= dist and q2 <= q and (d2 < dist or q2 < q) for _, d2, q2 in rows if math.isfinite(q2))}
    fig, (a1, a2) = plt.subplots(1, 2, sharey=True, figsize=(3.4, 0.15 * len(rows) + 0.75),
                                 gridspec_kw=dict(wspace=0.12))
    ys = np.arange(len(rows))
    for y, (m, dist, q) in zip(ys, rows):
        c = FAMILY_COLOR[FAMILY[m]]
        on = m in front
        if on:  # frontier rows get a light band across both panels
            for a in (a1, a2):
                a.axhspan(y - 0.45, y + 0.45, color="#eef3fb", zorder=0, lw=0)
        a1.plot([0, dist], [y, y], color="#d0d0d0", lw=0.8, zorder=1)
        a1.scatter(dist, y, s=26, color=c, edgecolor="white", linewidth=0.8, zorder=3)
        if math.isfinite(q) and q > 0:
            a2.scatter(q, y, s=26, color=c, edgecolor="white", linewidth=0.8, zorder=3)
        else:
            a2.text(1.3, y, "white-box, no queries", fontsize=5, color="#777777", va="center")
    a1.set_yticks(ys)
    a1.set_yticklabels([name(m) + (" \u2605" if m in front else "") for m, _, _ in rows], fontsize=6)
    a1.invert_yaxis()
    a1.set_xlabel("Distance \u2193", fontsize=6.5)
    a2.set_xscale("log")
    a2.set_xlim(1, None)
    a2.set_xlabel("Queries \u2193 (log)", fontsize=6.5)
    a2.set_xticks([1e1, 1e2, 1e3, 1e4])
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="x", labelsize=6)
        a.tick_params(axis="y", length=0)
    a1.set_xlim(left=0)
    order = ["Exact", "RGCF-Search", "RGCF-RL+R", "Heuristic", "Learned (CFRL)", "Generic-action RL"]
    present = {FAMILY[m] for m, _, _ in rows}
    handles = [plt.Line2D([], [], marker="o", ms=4, ls="", color=FAMILY_COLOR[f], label=f) for f in order if f in present]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=5.5, frameon=False, bbox_to_anchor=(0.55, 0.0),
               handletextpad=0.2, columnspacing=0.8)
    fig.subplots_adjust(left=0.31, right=0.98, top=0.99, bottom=0.62 / fig.get_figheight())  # longest label fits
    fig.savefig(path)
    plt.close(fig)


def scaling_fig(df, path):
    """One column per depth (4, 8, unbounded): time (log) on top, coverage below; one line per method.
    A (method, size, depth) cell with no rows is a run that never started (setup timeout): drawn as x at 0%."""
    plt = _plt()
    d = df[df["model"].astype(str).str.startswith("rf:")].copy()
    depths = [("4", "depth 4"), ("8", "depth 8"), ("none", "unbounded depth")]
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 2.9), sharex=True, sharey="row")
    if not d.empty:
        d["trees"] = d["model"].str.split(":").str[1].astype(int)
        d["depth"] = d["model"].str.split(":").str[2]
        sizes = sorted(d["trees"].unique())
        methods = [m for m in ("mace", "ocean", "our", "rgcfrl_ppo_r") if m in set(d["method"])]
        colors = {m: FAMILY_COLOR[FAMILY[m]] for m in methods}
        colors["ocean"] = "#6a4ce2"  # second exact method: palette slot 7 (violet) to tell it from MACE
        marks = dict(zip(methods, "osD^"))
        limit = d.loc[d["method"].isin(stats.EXACT), "time"].max()
        for col, (depth, title) in enumerate(depths):
            at, ac = axes[0, col], axes[1, col]
            at.set_title(title, fontsize=7)
            if math.isfinite(limit):
                at.axhline(limit, color="#9c9c9c", lw=0.8, ls="--", zorder=1)
                if col == 0:
                    at.text(sizes[0], limit * 1.25, f"{limit:.0f} s limit", fontsize=5.5, color="#777777", va="bottom")
            for m in methods:
                g = d[(d["method"] == m) & (d["depth"] == depth)].groupby("trees")
                if g.ngroups == 0:
                    continue
                kw = dict(color=colors[m], marker=marks[m], ms=3.5, lw=1.5, mec="white", mew=0.5)
                at.plot(g["time"].mean().index, g["time"].mean().values, label=name(m), **kw)
                ac.plot(g["found"].mean().index, g["found"].mean().values * 100, **kw)
                missing = [s for s in sizes if s not in g.groups]
                if missing:
                    ac.plot(missing, [0] * len(missing), ls="", marker="x", ms=5, mew=1.5, color=colors[m])
                    ac.annotate("setup\n>15 min", (missing[0], 0), xytext=(-4, 10), textcoords="offset points",
                                fontsize=5, color="#555555", ha="right")
            at.set_yscale("log")
            ac.set_ylim(-6, 106)
            ac.set_xlabel("Trees", fontsize=6.5)
            ac.set_xticks(sizes)
            for a in (at, ac):
                a.tick_params(labelsize=6)
        axes[0, 0].set_ylabel("Time (s, log)", fontsize=6.5)
        axes[1, 0].set_ylabel("Coverage (%)", fontsize=6.5)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="upper center", ncol=len(l), fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.93), h_pad=0.4, w_pad=0.6)
    fig.savefig(path)
    plt.close(fig)


def cd_methods(df, metric):
    """Methods in the CD diagram; exact solvers have no query count, so they sit out the queries one."""
    cands = ["mace", "ocean", "our", "rgcfrl_ppo_r", "nice_prox_r", "nice", "dice", "ppo"]
    if metric == "queries":
        cands = [m for m in cands if m not in stats.EXACT]
    return [m for m in cands if m in set(df["method"])]


def cd_fig(df, metric, path):
    """Critical-difference diagram (Demsar 2006) over (dataset, model) settings."""
    """Critical-difference diagram (Demsar 2006) over (dataset, model) settings: best half labelled on
    the left, the rest on the right, thick bars join methods closer than the CD (not significantly different)."""
    plt = _plt()
    methods = cd_methods(df, metric)
    d = scope(df, TREES, methods)
    try:
        ranks, cd, p = stats.friedman_nemenyi(d, methods, metric)
    except Exception as e:
        ranks, cd, p = {}, np.nan, np.nan
        print(f"[cd {metric}] {e}")
    items = sorted(ranks.items(), key=lambda kv: kv[1])
    k = len(items)
    half = (k + 1) // 2
    fig, ax = plt.subplots(figsize=(3.4, 0.55 + 0.16 * half))
    ax.axis("off")
    if ranks and math.isfinite(cd):
        line_y, step = 0.0, -1.0
        ax.set_xlim(-3.2, k + 4.2)
        ax.set_ylim(step * (half + 0.6), 1.6)
        ax.hlines(line_y, 1, k, color="#333333", lw=0.8)
        for r in range(1, k + 1):
            ax.vlines(r, line_y, line_y + 0.2, color="#333333", lw=0.8)
            ax.text(r, line_y + 0.3, str(r), ha="center", va="bottom", fontsize=6)
        for i, (m, r) in enumerate(items):  # elbow from the axis down to the label row
            left = i < half
            y = step * ((i if left else k - 1 - i) + 0.9)
            xe = 0.6 if left else k + 0.4
            ax.plot([r, r, xe], [line_y, y, y], color=FAMILY_COLOR[FAMILY[m]], lw=1)
            ax.text(xe + (-0.05 if left else 0.05), y, f"{name(m)} {r:.2f}", fontsize=6, va="center",
                    ha="right" if left else "left")
        # maximal cliques of consecutive methods within the CD
        rs = [r for _, r in items]
        cliques = []
        for i in range(k):
            j = max(j for j in range(i, k) if rs[j] - rs[i] <= cd)
            if j > i and not any(a <= i and j <= b for a, b in cliques):
                cliques.append((i, j))
        for n_, (i, j) in enumerate(cliques):
            yb = step * (0.35 + 0.22 * n_)
            ax.hlines(yb, rs[i] - 0.04, rs[j] + 0.04, color="#333333", lw=2.2)
        ax.hlines(1.3, 1, 1 + cd, color="#333333", lw=1.2)
        ax.vlines([1, 1 + cd], 1.2, 1.4, color="#333333", lw=1.2)
        ax.text(1 + cd + 0.1, 1.3, f"CD = {cd:.2f}", ha="left", va="center", fontsize=6)
        num(f"cd{metric}", cd, 2)
        num(f"cdk{metric}", str(k))
        if "our" in ranks and "rgcfrl_ppo_r" in ranks:
            gap = abs(ranks["our"] - ranks["rgcfrl_ppo_r"])
            num(f"cdgapSPPO{metric}", gap, 2)
            num(f"cdsigSPPO{metric}", "significant" if gap > cd else "not significant")
        for m_, r_ in ranks.items():
            num(f"cdrank{metric}{name(m_)}", r_, 2)
        cs = stats.common_solved(d, methods)
        num(f"cdN{metric}", str(len(cs.groupby(["dataset", "model", "method"])[metric].mean().unstack("method")[list(methods)].dropna())))
        num(f"friedmanp{metric}", r"<10^{-4}" if p < 1e-4 else f"={p:.3f}")
    else:
        ax.text(0.5, 0.5, "n/a (needs >= 2 settings)", ha="center", transform=ax.transAxes)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    fig.savefig(path)
    plt.close(fig)


def cd_nomace_numbers(df, metric="distance"):
    """Friedman-Nemenyi without MACE: its timeouts no longer drop the RF-100 and MLP settings."""
    methods = [m for m in cd_methods(df, metric) if m != "mace"]
    d = scope(df, TREES + MLPS, methods)
    ranks, cd, p = stats.friedman_nemenyi(d, methods, metric)
    cs = stats.common_solved(d, methods)
    num("cdnmN", str(len(cs.groupby(["dataset", "model", "method"])[metric].mean().unstack("method")[methods].dropna())))
    num("cdnm", cd, 2)
    for m_, r_ in ranks.items():
        num(f"cdnmrank{name(m_)}", r_, 2)
    if "our" in ranks and "rgcfrl_ppo_r" in ranks:
        num("cdnmgapSPPO", abs(ranks["our"] - ranks["rgcfrl_ppo_r"]), 2)


def pair_numbers(results, eps=1e-3):
    p = os.path.join(results, "pair_scan.csv")  # from pair_scan.py
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    e = g[g["d_exact"].notna()]
    gap = (e["distance"] - e["d_exact"]).clip(lower=0).sum()
    gap2 = (e["best_dist"] - e["d_exact"]).clip(lower=0).sum()
    multi = e["d_exact"] < e["d1_dist"] - eps
    num("pairn", str(len(e)))
    num("pairclosed", float((1 - gap2 / gap) * 100) if gap > 0 else np.nan, 1)
    num("pairmulti", float((e["best_dist"][multi] <= e["d_exact"][multi] + eps).mean() * 100), 1)
    num("pairtiebefore", float((e["distance"] <= e["d_exact"] + eps).mean() * 100), 1)
    num("pairtieafter", float((e["best_dist"] <= e["d_exact"] + eps).mean() * 100), 1)
    num("pairqmed", str(int(round(g["pair_queries"].median()))))
    num("pairqmean", str(int(round(g["pair_queries"].mean()))))
    num("pairaddafter", float((e["best_dist"] - e["d_exact"]).mean()), 4)


def mono_numbers(results):
    p = os.path.join(results, "monotonicity.csv")
    if os.path.exists(p):
        m = pd.read_csv(p)
        num("monomulti", float((m["crossings"] > 1).mean() * 100) if len(m) else np.nan, 1)
        num("monopairs", str(len(m)))
    p = os.path.join(results, "monotonicity_exact.csv")
    if os.path.exists(p):  # exact check on the full observed pool, from the model's thresholds
        m = pd.read_csv(p)
        num("monoxpairs", str(len(m)))
        num("monoxmulti", float((m["crossings"] > 1).mean() * 100), 1)
        num("monoxcond", float(m["cond"].mean() * 100), 1)
        num("monoxmulticond", float((m.loc[m["cond"], "crossings"] > 1).mean() * 100), 1)
        for mc, g in m.groupby("model"):
            num(f"monoxmulti{mc}", float((g["crossings"] > 1).mean() * 100), 1)
            num(f"monoxcond{mc}", float(g["cond"].mean() * 100), 1)


def optgap_numbers(results, eps=1e-3):
    p = os.path.join(results, "optimality_gap.csv")  # from optimality_gap.py
    if not os.path.exists(p):
        return
    g = pd.read_csv(p)
    one = g[g["search_edit"].notna() & g["d1"].notna()]
    num("optgapn", str(len(one)))
    num("optgapwithin", float((one["search_edit"] <= one["d1"] * 1.01 + 1e-4).mean() * 100), 1)
    both = g[g["d_exact"].notna() & g["d1_dist"].notna() & g["distance"].notna()]
    num("optgapexn", str(len(both)))
    num("optgapmulti", float((both["d_exact"] < both["d1_dist"] - eps).mean() * 100), 1)
    gap = (both["distance"] - both["d_exact"]).clip(lower=0).sum()
    # share of Search's additive regret due to the scan itself (its edit above the single-feature optimum)
    num("optgapscan", float((both["distance"] - both["d1_dist"]).clip(lower=0).sum() / gap * 100) if gap > 0 else np.nan, 1)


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
    optgap_numbers(a.results)
    pair_numbers(a.results)
    cd_nomace_numbers(df)
    with open(os.path.join(tdir, "numbers.tex"), "w", encoding="utf-8") as f:
        for k, v in sorted(NUMBERS.items()):
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    bad = [fn for fn in os.listdir(tdir) if re.search(r"\bnan\b", open(os.path.join(tdir, fn), encoding="utf-8").read(), re.I)]
    print(f"wrote {len(os.listdir(tdir))} tables, {len(os.listdir(fdir))} figures; NaN in: {bad or 'none'}")


if __name__ == "__main__":
    main()
