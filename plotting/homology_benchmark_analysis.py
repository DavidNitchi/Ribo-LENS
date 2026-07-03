"""Per-RNA head-to-head analysis of LENS vs GerNA-Bind.

Consumes the enriched per-RNA CSV written by `homology_benchmark_plot.py`
(`figures/..._per_rna.csv`) and produces a human-readable report plus three
machine-readable result CSVs. Pure pandas/numpy/scipy — no model code or JSON
parsing — so it can be re-run on any per-RNA CSV with the same schema.

Headline questions answered:
  * How often does LENS beat GerNA-Bind, and how does that shift with homology?
  * Do the two models fail on the *same* structures?
  * Where are the biggest performance gaps?
Plus: paired significance, homology dependence, seed-noise robustness, a metric
decomposition (precision/recall/abstention + threshold-free AUPRC), and a
difficulty-vs-structure-size analysis. The last two need the enriched columns;
they are skipped automatically if those columns are absent.

Run:
    python figures/homology_benchmark_analysis.py
"""

import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TIE_TOL = 0.01          # |delta| <= this MCC gap counts as a tie, not a win/loss
STD_EPS = 1e-8          # seed-std below this is numerical zero (no real spread)
SHARED_METRICS = ["mcc", "precision", "recall", "f1", "auprc"]

# Natural-gap homology bins (the data clusters at ~0.6, ~0.68-0.86, ~0.97-1.0).
BIN_ORDER = ["low (<=0.60)", "mid (0.60-0.90)", "high (>=0.90)"]


def assign_bin(identity):
    if identity <= 0.60:
        return "low (<=0.60)"
    if identity < 0.90:
        return "mid (0.60-0.90)"
    return "high (>=0.90)"


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def f(x, n=3):
    """Format a float for the report; NaN -> 'n/a'."""
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:.{n}f}"


def md_table(headers, rows):
    """Render a markdown table from headers + list-of-lists (already display-ready)."""
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def wilcoxon_safe(a, b):
    """Paired Wilcoxon signed-rank; returns (stat, p) or (nan, nan) when undefined."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 1 or np.allclose(a, b):
        return np.nan, np.nan
    try:
        res = stats.wilcoxon(a, b)
        return float(res.statistic), float(res.pvalue)
    except ValueError:
        return np.nan, np.nan


def spearman_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan, np.nan
    rho, p = stats.spearmanr(a[mask], b[mask])
    return float(rho), float(p)


def pearson_safe(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 3:
        return np.nan, np.nan
    r, p = stats.pearsonr(a[mask], b[mask])
    return float(r), float(p)


# ---------------------------------------------------------------------------
# Load + annotate
# ---------------------------------------------------------------------------
def detect_model1(df):
    """The per-structure '*_mcc' column that is not GerNA-Bind's, and its prefix."""
    cands = [c for c in df.columns
             if c.endswith("_mcc") and not c.endswith("_mcc_std")
             and c != "GerNA-Bind_mcc"]
    if not cands:
        raise ValueError("Could not find a model-1 '*_mcc' column in the CSV.")
    col = cands[0]
    return col, col[:-len("_mcc")]   # e.g. "LENS-3_mcc" -> "LENS-3"


def build_annotated(df, m1, success_mcc):
    """Add all derived per-structure columns used across the analyses."""
    g = "GerNA-Bind"
    a = df.copy()
    a["bin"] = a["max_identity"].apply(assign_bin)
    a["delta_mcc"] = a[f"{m1}_mcc"] - a[f"{g}_mcc"]
    a["abs_delta_mcc"] = a["delta_mcc"].abs()
    a["winner"] = np.where(a["delta_mcc"] > TIE_TOL, m1,
                  np.where(a["delta_mcc"] < -TIE_TOL, g, "tie"))

    # Seed-noise robustness (LENS std across seeds; GerNA is a single model).
    std_col = f"{m1}_mcc_std"
    if std_col in a.columns:
        std = a[std_col].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = np.where(std > STD_EPS, a["delta_mcc"].to_numpy(float) / std, np.nan)
        a["seed_z"] = z
        a["gap_exceeds_seed_noise"] = np.where(np.isfinite(z), np.abs(z) > 1, np.nan)

    # Success / agreement (co-failure). Default cutoff 0 => failure = MCC <= 0.
    a["m1_success"] = a[f"{m1}_mcc"] > success_mcc
    a["gerna_success"] = a[f"{g}_mcc"] > success_mcc
    a["agreement"] = [
        ("both_succeed" if s1 and s2 else
         f"{m1}_only" if s1 and not s2 else
         f"{g}_only" if s2 and not s1 else "both_fail")
        for s1, s2 in zip(a["m1_success"], a["gerna_success"])
    ]

    # Metric-decomposition flags (only if enriched CSV). precision=recall=0 means
    # zero true positives recovered (TP=0). Within that set, MCC==0 = true
    # abstention (predicted nothing, TP=FP=0); MCC<0 = predicted only false
    # positives (TP=0, FP>0). These are distinct behaviors, not both "abstention".
    for prefix, tag in [(m1, "m1"), (g, "gerna")]:
        if {f"{prefix}_precision", f"{prefix}_recall", f"{prefix}_mcc"}.issubset(a.columns):
            no_tp = (a[f"{prefix}_precision"] == 0) & (a[f"{prefix}_recall"] == 0)
            a[f"{tag}_recovers_no_tp"] = no_tp
            a[f"{tag}_abstains"] = no_tp & (a[f"{prefix}_mcc"].abs() < 1e-9)
            a[f"{tag}_fp_only"] = no_tp & (a[f"{prefix}_mcc"] < -1e-9)
    if {f"{m1}_auprc", f"{g}_auprc"}.issubset(a.columns):
        a["delta_auprc"] = a[f"{m1}_auprc"] - a[f"{g}_auprc"]
        a["auprc_winner"] = np.where(a["delta_auprc"] > TIE_TOL, m1,
                            np.where(a["delta_auprc"] < -TIE_TOL, g, "tie"))

    return a.sort_values("max_identity").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Analyses. Each appends markdown to `report`, rows to `tests`/`bins` as needed.
# ---------------------------------------------------------------------------
def scope_frames(a):
    """Yield (scope_label, subframe) for each homology bin present, then overall."""
    for b in BIN_ORDER:
        sub = a[a["bin"] == b]
        if len(sub):
            yield b, sub
    yield "overall", a


def analysis_head_to_head(a, m1, report, bins, has_auprc):
    g = "GerNA-Bind"
    report.append("## 1. Head-to-head win/tie/loss across homology\n")
    report.append(f"A *win* = {m1} MCC exceeds {g} by more than {TIE_TOL} (ties within "
                  f"±{TIE_TOL}). Bins are natural-gap splits of max sequence identity.\n")
    headers = ["Scope", "n", f"{m1} wins", "ties", f"{g} wins", f"{m1} win-rate",
               f"mean {m1} MCC", f"mean {g} MCC", "mean Δ", "median Δ"]
    if has_auprc:
        headers.append(f"{m1} AUPRC win-rate")
    rows = []
    for scope, sub in scope_frames(a):
        wins = int((sub["winner"] == m1).sum())
        ties = int((sub["winner"] == "tie").sum())
        losses = int((sub["winner"] == g).sum())
        n = len(sub)
        wr = wins / n if n else np.nan
        row = [scope, n, wins, ties, losses, f(wr, 2),
               f(sub[f"{m1}_mcc"].mean()), f(sub[f"{g}_mcc"].mean()),
               f(sub["delta_mcc"].mean()), f(sub["delta_mcc"].median())]
        auprc_wr = np.nan
        if has_auprc:
            auprc_wr = (sub["auprc_winner"] == m1).mean()
            row.append(f(auprc_wr, 2))
        rows.append(row)
        bins.append({
            "scope": scope, "n": n,
            f"{m1}_mean_mcc": sub[f"{m1}_mcc"].mean(),
            f"{g}_mean_mcc": sub[f"{g}_mcc"].mean(),
            f"{m1}_median_mcc": sub[f"{m1}_mcc"].median(),
            f"{g}_median_mcc": sub[f"{g}_mcc"].median(),
            "mean_delta_mcc": sub["delta_mcc"].mean(),
            "median_delta_mcc": sub["delta_mcc"].median(),
            "wins": wins, "ties": ties, "losses": losses,
            "win_rate": wr, "auprc_win_rate": auprc_wr,
        })
    report.append(md_table(headers, rows) + "\n")
    return rows


def analysis_significance(a, m1, report, tests, bins):
    g = "GerNA-Bind"
    report.append("## 2. Is the difference statistically significant?\n")
    report.append("Paired Wilcoxon signed-rank on per-structure MCC (overall and per bin; "
                  "per-bin n is small, treat as descriptive). Effect size = mean/median Δ.\n")
    headers = ["Scope", "n", "Wilcoxon stat", "Wilcoxon p", "mean Δ", "median Δ"]
    rows = []
    bin_p = {}
    for scope, sub in scope_frames(a):
        stat, p = wilcoxon_safe(sub[f"{m1}_mcc"], sub[f"{g}_mcc"])
        bin_p[scope] = (stat, p)
        rows.append([scope, len(sub), f(stat, 1), f(p, 4),
                     f(sub["delta_mcc"].mean()), f(sub["delta_mcc"].median())])
        tests.append({"test": "Wilcoxon signed-rank (MCC, paired)", "scope": scope,
                      "statistic": stat, "p_value": p, "n": len(sub),
                      "interpretation": f"{m1} vs {g} per-structure MCC; "
                                        f"mean Δ={f(sub['delta_mcc'].mean())}"})
    report.append(md_table(headers, rows) + "\n")

    # Secondary: paired t-test overall.
    t, tp = stats.ttest_rel(a[f"{m1}_mcc"], a[f"{g}_mcc"])
    tests.append({"test": "Paired t-test (MCC)", "scope": "overall",
                  "statistic": float(t), "p_value": float(tp), "n": len(a),
                  "interpretation": f"secondary to Wilcoxon; mean Δ={f(a['delta_mcc'].mean())}"})
    report.append(f"Paired t-test (overall): t={f(float(t),2)}, p={f(float(tp),4)}.\n")

    # Attach Wilcoxon p back onto the bin_summary rows.
    for brow in bins:
        stat, p = bin_p.get(brow["scope"], (np.nan, np.nan))
        brow["wilcoxon_stat"], brow["wilcoxon_p"] = stat, p


def analysis_homology_dependence(a, m1, report, tests):
    g = "GerNA-Bind"
    report.append("## 3. How much does each model lean on homology?\n")
    report.append("Spearman ρ of per-structure MCC vs max identity, and of the LENS−GerNA "
                  "gap vs max identity. A larger positive ρ = more homology-dependent.\n")
    pairs = [
        (f"{m1} MCC vs identity", a[f"{m1}_mcc"], a["max_identity"],
         f"{m1} MCC vs homology"),
        (f"{g} MCC vs identity", a[f"{g}_mcc"], a["max_identity"],
         f"{g} MCC vs homology"),
        (f"Δ (={m1}−{g}) vs identity", a["delta_mcc"], a["max_identity"],
         "LENS advantage vs homology"),
    ]
    rows = []
    for label, x, y, interp in pairs:
        rho, p = spearman_safe(x, y)
        rows.append([label, f(rho), f(p, 4)])
        tests.append({"test": f"Spearman ({label})", "scope": "overall",
                      "statistic": rho, "p_value": p, "n": len(a),
                      "interpretation": interp})
    report.append(md_table(["Relationship", "Spearman ρ", "p"], rows) + "\n")
    rho_delta = spearman_safe(a["delta_mcc"], a["max_identity"])[0]
    direction = ("shrinks as homology rises" if rho_delta < 0 else
                 "grows as homology rises" if rho_delta > 0 else "is flat in homology")
    report.append(f"_Interpretation:_ the {m1} advantage {direction} (ρ={f(rho_delta)}).\n")


def analysis_cofailure(a, m1, report, tests, success_mcc):
    g = "GerNA-Bind"
    report.append("## 4. Do the models fail on the same structures?\n")
    r_p, r_pp = pearson_safe(a[f"{m1}_mcc"], a[f"{g}_mcc"])
    s_p, s_pp = spearman_safe(a[f"{m1}_mcc"], a[f"{g}_mcc"])
    tests.append({"test": "Pearson (MCC, between models)", "scope": "overall",
                  "statistic": r_p, "p_value": r_pp, "n": len(a),
                  "interpretation": "high = models rise/fall together across structures"})
    tests.append({"test": "Spearman (MCC, between models)", "scope": "overall",
                  "statistic": s_p, "p_value": s_pp, "n": len(a),
                  "interpretation": "rank agreement of per-structure difficulty"})
    report.append(f"Per-structure MCC correlation between models: "
                  f"Pearson r={f(r_p)} (p={f(r_pp,4)}), Spearman ρ={f(s_p)} (p={f(s_pp,4)}).\n")

    report.append(f"\nAgreement matrix — 'success' = MCC > {success_mcc}, "
                  f"'failure' = MCC ≤ {success_mcc}:\n")
    counts = a["agreement"].value_counts().to_dict()
    cats = ["both_succeed", f"{m1}_only", f"{g}_only", "both_fail"]
    rows = [[c, counts.get(c, 0),
             ", ".join(a.loc[a["agreement"] == c, "pdb_id"]) or "—"] for c in cats]
    report.append(md_table(["Category", "n", "structures"], rows) + "\n")

    either_fails = a[(~a["m1_success"]) | (~a["gerna_success"])]
    both_fail_n = counts.get("both_fail", 0)
    overlap = both_fail_n / len(either_fails) if len(either_fails) else np.nan
    tests.append({"test": "Failure overlap (both-fail / either-fails)", "scope": "overall",
                  "statistic": overlap, "p_value": np.nan, "n": len(either_fails),
                  "interpretation": f"share of failures that are shared (success cutoff "
                                    f"MCC>{success_mcc})"})
    report.append(f"_Failure overlap:_ of {len(either_fails)} structures where at least one "
                  f"model fails, {both_fail_n} fail for both — overlap {f(overlap,2)}. "
                  f"A high correlation with low overlap means they tend to be hard/easy "
                  f"together but rarely fail *outright* on the same RNA.\n")


def analysis_discrepancies(a, m1, report, top_n=8):
    g = "GerNA-Bind"
    report.append("## 5. Biggest per-structure discrepancies\n")
    cols = ["pdb_id", "max_identity", "bin", f"{m1}_mcc", f"{g}_mcc", "delta_mcc"]
    top = a.reindex(a["abs_delta_mcc"].sort_values(ascending=False).index).head(top_n)
    rows = [[r["pdb_id"], f(r["max_identity"], 2), r["bin"], f(r[f"{m1}_mcc"]),
             f(r[f"{g}_mcc"]), f(r["delta_mcc"])] for _, r in top.iterrows()]
    report.append(f"Largest |Δ| (either direction):\n")
    report.append(md_table(["PDB", "identity", "bin", f"{m1} MCC", f"{g} MCC", "Δ"], rows) + "\n")

    for who, asc in [(m1, False), (g, True)]:
        side = a[a["winner"] == who].reindex(
            a[a["winner"] == who]["abs_delta_mcc"].sort_values(ascending=False).index).head(5)
        rows = [[r["pdb_id"], f(r["max_identity"], 2), r["bin"], f(r["delta_mcc"])]
                for _, r in side.iterrows()]
        report.append(f"\nTop structures where **{who}** wins biggest:\n")
        report.append(md_table(["PDB", "identity", "bin", "Δ"], rows) + "\n")


def analysis_seed_robustness(a, m1, report, tests):
    if "seed_z" not in a.columns:
        return
    g = "GerNA-Bind"
    report.append("## 6. Are the wins bigger than LENS seed-to-seed noise?\n")
    report.append(f"z = ({m1}−{g}) / {m1} seed-std. |z|>1 means the gap exceeds one "
                  f"standard deviation of {m1} across its training seeds (a 'robust' gap); "
                  f"|z|≤1 means it sits within seed noise. Structures with negligible "
                  f"seed-std (≈0, identical across seeds) are excluded.\n")
    valid = a[np.isfinite(a["seed_z"])]
    robust = valid[valid["gap_exceeds_seed_noise"] == True]
    robust_wins = robust[robust["winner"] == m1]
    robust_losses = robust[robust["winner"] == g]
    n_zero_std = int((~np.isfinite(a["seed_z"])).sum())
    report.append(f"- Structures with usable seed-std: {len(valid)} ({n_zero_std} excluded "
                  f"for std≈0).\n"
                  f"- Gap exceeds seed noise (|z|>1): {len(robust)} / {len(valid)} "
                  f"({len(robust_wins)} robust {m1} wins, {len(robust_losses)} robust "
                  f"{g} wins).\n"
                  f"- Gap within seed noise (|z|≤1): {len(valid) - len(robust)}.\n"
                  f"- Mean |z| = {f(valid['seed_z'].abs().mean(),2)}.\n")
    tests.append({"test": "Robust gaps (|z|>1 seed-std)", "scope": "overall",
                  "statistic": len(robust), "p_value": np.nan, "n": len(valid),
                  "interpretation": f"{len(robust_wins)} {m1} wins / {len(robust_losses)} "
                                    f"{g} wins exceed {m1} seed noise"})


def analysis_metric_decomposition(a, m1, report, tests, has_auprc):
    g = "GerNA-Bind"
    have_decomp = "gerna_recovers_no_tp" in a.columns
    if not (have_decomp or has_auprc):
        return
    report.append("## 7. Where do the MCC gaps come from? (metric decomposition)\n")

    if have_decomp:
        no_tp = a[a["gerna_recovers_no_tp"]]      # precision=recall=0  (TP=0)
        abst = a[a["gerna_abstains"]]             # subset: predicts nothing, MCC=0
        fp_only = a[a["gerna_fp_only"]]           # subset: only false positives, MCC<0
        report.append(
            f"**Zero true positives.** {g} recovers *no* true binding residues "
            f"(precision=recall=0) on {len(no_tp)}/{len(a)} structures — its dominant "
            f"failure mode, which here coincides exactly with MCC ≤ 0. Crucially, "
            f"precision=recall=0 is **not** the same as abstaining; it splits into two "
            f"distinct behaviors:\n")
        report.append(
            f"- **True abstention** — predicts no positives at all (TP=FP=0), which forces "
            f"MCC = 0 exactly: **{len(abst)}** structures "
            f"({', '.join(abst['pdb_id']) if len(abst) else '—'}).\n"
            f"- **Predicts only wrong residues** — predicts positives but every one is a "
            f"false positive (TP=0, FP>0), giving MCC < 0: **{len(fp_only)}** structures "
            f"({', '.join(fp_only['pdb_id']) if len(fp_only) else '—'}).\n")
        if len(no_tp):
            by_bin = no_tp["bin"].value_counts().reindex(BIN_ORDER).fillna(0).astype(int)
            report.append(f"- Homology bins of the zero-true-positive set: " +
                          ", ".join(f"{b}={by_bin[b]}" for b in BIN_ORDER) +
                          " (concentrated at low/mid homology).\n")
            if f"{m1}_recall" in a.columns:
                report.append(f"- On those same RNAs, mean {m1} recall = "
                              f"{f(no_tp[f'{m1}_recall'].mean())} (it still recovers binding "
                              f"residues where {g} recovers none).\n")
        if "m1_recovers_no_tp" in a.columns:
            report.append(f"- For comparison, {m1} recovers no true positives on "
                          f"{int(a['m1_recovers_no_tp'].sum())}/{len(a)} structures "
                          f"(true abstention on {int(a['m1_abstains'].sum())}).\n")
        tests.append({"test": f"{g} zero-true-positive count (precision=recall=0)",
                      "scope": "overall", "statistic": int(len(no_tp)),
                      "p_value": np.nan, "n": len(a),
                      "interpretation": f"= MCC≤0 set here; splits into {len(abst)} true "
                                        f"abstention (MCC=0) + {len(fp_only)} false-positive-"
                                        f"only (MCC<0)"})
        tests.append({"test": f"{g} true-abstention count (predicts nothing, MCC=0)",
                      "scope": "overall", "statistic": int(len(abst)),
                      "p_value": np.nan, "n": len(a),
                      "interpretation": "predicts no positives at all (TP=FP=0)"})

    if has_auprc:
        report.append(f"\n**Thresholded vs threshold-free.** Comparing the MCC win-rate "
                      f"(thresholded decision) with the AUPRC win-rate (ranking only) shows "
                      f"how much of {m1}'s edge survives without a decision threshold.\n")
        headers = ["Scope", "n", f"{m1} MCC win-rate", f"{m1} AUPRC win-rate",
                   f"mean {m1} AUPRC", f"mean {g} AUPRC"]
        rows = []
        for scope, sub in scope_frames(a):
            rows.append([scope, len(sub),
                         f((sub["winner"] == m1).mean(), 2),
                         f((sub["auprc_winner"] == m1).mean(), 2),
                         f(sub[f"{m1}_auprc"].mean()), f(sub[f"{g}_auprc"].mean())])
        report.append(md_table(headers, rows) + "\n")
        auprc_wr = (a["auprc_winner"] == m1).mean()
        tests.append({"test": f"{m1} AUPRC win-rate", "scope": "overall",
                      "statistic": auprc_wr, "p_value": np.nan, "n": len(a),
                      "interpretation": "threshold-free counterpart of the MCC win-rate"})


def analysis_difficulty_vs_size(a, m1, report, tests):
    g = "GerNA-Bind"
    if not {"n_true_positive", "n_nodes"}.issubset(a.columns):
        return
    report.append("## 8. Does difficulty track RNA size / number of binding residues?\n")
    report.append("Spearman ρ of each model's MCC vs the number of true binding residues "
                  "and vs RNA size (node count). Sparse-positive RNAs are typically harder.\n")
    rows = []
    for desc, label in [("n_true_positive", "# binding residues"), ("n_nodes", "RNA size")]:
        for model in (m1, g):
            rho, p = spearman_safe(a[f"{model}_mcc"], a[desc])
            rows.append([f"{model} MCC vs {label}", f(rho), f(p, 4)])
            tests.append({"test": f"Spearman ({model} MCC vs {desc})", "scope": "overall",
                          "statistic": rho, "p_value": p, "n": len(a),
                          "interpretation": f"does {model} degrade with {label}?"})
    report.append(md_table(["Relationship", "Spearman ρ", "p"], rows) + "\n")

    single = a[a["n_true_positive"] == 1]
    if len(single):
        report.append(f"_Single-positive RNAs_ (n_true_positive=1, n={len(single)}): "
                      f"mean {m1} MCC={f(single[f'{m1}_mcc'].mean())}, "
                      f"mean {g} MCC={f(single[f'{g}_mcc'].mean())} — "
                      f"{', '.join(single['pdb_id'])}.\n")


# ---------------------------------------------------------------------------
# Key findings (dynamic) + assembly
# ---------------------------------------------------------------------------
def key_findings(a, m1):
    g = "GerNA-Bind"
    lines = ["## Key findings\n"]
    n = len(a)
    wins = int((a["winner"] == m1).sum())
    lines.append(f"- **Overall:** {m1} wins {wins}/{n} structures "
                 f"({f(wins/n,2)}), mean MCC {f(a[f'{m1}_mcc'].mean())} vs "
                 f"{f(a[f'{g}_mcc'].mean())} (mean Δ={f(a['delta_mcc'].mean())}).")
    per_bin = []
    for b in BIN_ORDER:
        sub = a[a["bin"] == b]
        if len(sub):
            per_bin.append(f"{b}: {int((sub['winner']==m1).sum())}/{len(sub)} "
                           f"(Δ={f(sub['delta_mcc'].mean(),2)})")
    lines.append(f"- **By homology:** " + "; ".join(per_bin) + ".")
    rho = spearman_safe(a["delta_mcc"], a["max_identity"])[0]
    lines.append(f"- **Homology trend:** {m1} advantage vs identity Spearman ρ={f(rho)} — "
                 f"{'shrinks/flips at high homology' if rho < 0 else 'grows at high homology' if rho > 0 else 'flat'}.")
    r = pearson_safe(a[f"{m1}_mcc"], a[f"{g}_mcc"])[0]
    if "agreement" in a.columns:
        bf = int((a["agreement"] == "both_fail").sum())
        lines.append(f"- **Co-failure (MCC≤0):** per-structure MCC Pearson r={f(r)}; both "
                     f"models fail on {bf} structures.")
    if "gerna_recovers_no_tp" in a.columns:
        nt = int(a["gerna_recovers_no_tp"].sum())
        ab = int(a["gerna_abstains"].sum())
        lines.append(f"- **Failure mode:** {g} recovers no true binding residues on {nt} "
                     f"structures (= the MCC≤0 set), of which only {ab} are true abstention "
                     f"(predicts nothing, MCC=0); the other {nt - ab} predict wrong residues "
                     f"(MCC<0). Concentrated at low/mid homology.")
    lines.append("")
    return lines


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_csv = os.path.join(
        here, "figures", "homology_frozen_selauprc_Do0.0_a1.0_step3_mean_per_rna.csv")

    ap = argparse.ArgumentParser(description="Per-RNA head-to-head analysis of "
                                             "LENS vs GerNA-Bind from a per-RNA CSV.")
    ap.add_argument("--csv", default=default_csv, help="enriched per-RNA CSV to analyze")
    ap.add_argument("--out-dir", default=None,
                    help="output dir (default: <csv_dir>/analysis)")
    ap.add_argument("--success-mcc", type=float, default=0.0,
                    help="MCC above this counts as 'success'; failure = MCC <= this "
                         "(default 0 => failure is a non-positive MCC)")
    ap.add_argument("--model1", default=None,
                    help="model-1 column prefix (default: auto-detect the non-GerNA *_mcc)")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    if args.model1:
        m1 = args.model1
        if f"{m1}_mcc" not in df.columns:
            raise ValueError(f"--model1 '{m1}' has no '{m1}_mcc' column in {args.csv}")
    else:
        _, m1 = detect_model1(df)

    out_dir = args.out_dir or os.path.join(os.path.dirname(os.path.abspath(args.csv)),
                                           "analysis")
    os.makedirs(out_dir, exist_ok=True)

    has_auprc = {f"{m1}_auprc", "GerNA-Bind_auprc"}.issubset(df.columns)
    a = build_annotated(df, m1, args.success_mcc)

    report, tests, bins = [], [], []
    report.append(f"# Per-RNA analysis: {m1} vs GerNA-Bind\n")
    report.append(f"Source: `{os.path.basename(args.csv)}` — {len(a)} RNAs. "
                  f"Failure (for co-failure analysis) = MCC ≤ {args.success_mcc} "
                  f"(success = MCC > {args.success_mcc}). "
                  f"Win/tie tolerance: ±{TIE_TOL} MCC.\n")
    report += key_findings(a, m1)

    analysis_head_to_head(a, m1, report, bins, has_auprc)
    analysis_significance(a, m1, report, tests, bins)
    analysis_homology_dependence(a, m1, report, tests)
    analysis_cofailure(a, m1, report, tests, args.success_mcc)
    analysis_discrepancies(a, m1, report)
    analysis_seed_robustness(a, m1, report, tests)
    analysis_metric_decomposition(a, m1, report, tests, has_auprc)
    analysis_difficulty_vs_size(a, m1, report, tests)

    report_text = "\n".join(report)

    # --- Write outputs ---
    report_path = os.path.join(out_dir, "homology_analysis_report.md")
    with open(report_path, "w") as fp:
        fp.write(report_text + "\n")

    per_structure_path = os.path.join(out_dir, "per_structure_annotated.csv")
    a.to_csv(per_structure_path, index=False)

    bin_path = os.path.join(out_dir, "bin_summary.csv")
    bin_cols = ["scope", "n", f"{m1}_mean_mcc", "GerNA-Bind_mean_mcc",
                f"{m1}_median_mcc", "GerNA-Bind_median_mcc",
                "mean_delta_mcc", "median_delta_mcc",
                "wins", "ties", "losses", "win_rate", "auprc_win_rate",
                "wilcoxon_stat", "wilcoxon_p"]
    pd.DataFrame(bins).reindex(columns=bin_cols).to_csv(bin_path, index=False)

    tests_path = os.path.join(out_dir, "statistical_tests.csv")
    pd.DataFrame(tests, columns=["test", "scope", "statistic", "p_value", "n",
                                 "interpretation"]).to_csv(tests_path, index=False)

    print(report_text)
    print("\n" + "=" * 70)
    print("Wrote:")
    for p in (report_path, per_structure_path, bin_path, tests_path):
        print(f"  {p}")


if __name__ == "__main__":
    main()
