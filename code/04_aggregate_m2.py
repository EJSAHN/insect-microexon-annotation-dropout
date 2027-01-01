#!/usr/bin/env python3
"""Deterministic Module 2 aggregation, exact sign-flip / Wilcoxon tests,
valid multi-cluster (G=40) Liang-Zeger pair-clustered logistic regression (t(G-1) & Wald),
sensitivity regressions (5'-UTR x pipeline interaction, order fixed effects, strict dropout),
Ensembl Rapid 1-3 bp dip dissection, and conditional match-rate audit."""
import os
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm, t as t_dist, wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_M2 = os.path.join(ROOT, "data", "processed", "m2_pairs")
HMM_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
RES_DIR = os.path.join(ROOT, "results")

# ---------------------------------------------------------------------
# 1. Preserve raw 42-pair summary (never silently overwrite!) & log mirror exclusion with exact numbers
# ---------------------------------------------------------------------
raw42_path = os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary_raw42.csv")
ps41_path = os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv")
if os.path.exists(raw42_path):
    raw_ps = pd.read_csv(raw42_path)
else:
    raw_ps = pd.read_csv(ps41_path)
    # Reconstruct excluded Pediculus humanus corporis row directly from saved per-locus CSVs if already filtered
    ped_fwd_p = os.path.join(PROC_M2, "pedhuma_6295_genbank_community_fwd.csv")
    ped_rev_p = os.path.join(PROC_M2, "pedhuma_6295_genbank_community_rev.csv")
    if ("pedhuma_6295_genbank_community" not in set(raw_ps["pair_id"])) and os.path.exists(ped_fwd_p):
        pf = pd.read_csv(ped_fwd_p)
        pr = pd.read_csv(ped_rev_p)
        pm = pf[(pf["matched"]) & (pf["ref_starts_m"])]
        pm_mic = pm[pm["ref_cds1_len"] <= 15]
        pm_nrm = pm[pm["ref_cds1_len"] > 60]
        pr_mic = pr[(pr["matched"]) & (pr["ref_cds1_len"] <= 15)]
        pr_mic_m = pr_mic[pr_mic["ref_starts_m"]]
        ped_row = {
            "pair_id": "pedhuma_6295_genbank_community",
            "slug": "pedhuma_6295",
            "species": "Pediculus humanus corporis",
            "order": "Psocodea",
            "gcf": "GCF_000006295.1",
            "comparator_class": "GenBank_Community",
            "comparator_provider": "GenBank/VectorBase",
            "chrom_len_match": 1882,
            "chrom_len_mismatch": 0,
            "comp_cds_mapped_pct": 100.0,
            "n_matched_total": len(pm),
            "n_micro15_matched": len(pm_mic),
            "fwd_micro15_exact_pct": round(100.0 * (pm_mic["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
            "fwd_micro15_dropped_pct": round(100.0 * pm_mic["dropped"].mean(), 2),
            "fwd_micro15_trunc_pct": round(100.0 * (pm_mic["fate"] == "DROPPED_DOWNSTREAM_ATG_TRUNC").mean(), 2),
            "fwd_micro15_intron_ext_pct": round(100.0 * (pm_mic["fate"] == "DROPPED_INTRONIC_EXTENSION").mean(), 2),
            "n_norm60_matched": len(pm_nrm),
            "fwd_norm60_exact_pct": round(100.0 * (pm_nrm["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
            "fwd_norm60_dropped_pct": round(100.0 * pm_nrm["dropped"].mean(), 2),
            "dropout_delta_pp": round(100.0 * (pm_mic["dropped"].mean() - pm_nrm["dropped"].mean()), 2),
            "dropout_or": np.nan,
            "dropout_p": 1.0,
            "rev_micro15_all_n": len(pr_mic),
            "rev_micro15_non_m_n": int((~pr_mic["ref_starts_m"]).sum()),
            "rev_micro15_non_m_pct": round(100.0 * (~pr_mic["ref_starts_m"]).mean(), 2),
            "rev_refseq_dropped_all_pct": round(100.0 * pr_mic["dropped"].mean(), 2),
            "rev_refseq_dropped_m_only_pct": round(100.0 * pr_mic_m["dropped"].mean(), 2),
        }
        raw_ps = pd.concat([raw_ps, pd.DataFrame([ped_row])], ignore_index=True)
    raw_ps.to_csv(raw42_path, index=False)

mirrors = raw_ps[(raw_ps["fwd_micro15_exact_pct"] >= 99.9) & (raw_ps["fwd_norm60_exact_pct"] >= 99.9)].copy()
df_ps = raw_ps[~raw_ps["pair_id"].isin(set(mirrors["pair_id"]))].copy().reset_index(drop=True)

if len(mirrors):
    mirrors["exclusion_reason"] = "verbatim_refseq_import_mirror (>=99.9% coordinate identity to GenBank)"
    mirrors[[
        "pair_id", "species", "order", "gcf", "comparator_class",
        "n_micro15_matched", "fwd_micro15_exact_pct", "fwd_micro15_dropped_pct",
        "n_norm60_matched", "fwd_norm60_exact_pct", "fwd_norm60_dropped_pct",
        "exclusion_reason",
    ]].to_csv(os.path.join(RES_DIR, "m2_excluded_pairs_log.csv"), index=False)
    print(f"Excluded {len(mirrors)} verbatim RefSeq-mirror import(s): {mirrors['species'].tolist()}")

df_ps.to_csv(ps41_path, index=False)

# ---------------------------------------------------------------------
# 2. Load all 41 independent matched FWD/REV tables + record exact unrounded pair rates & match rates
# ---------------------------------------------------------------------
dfs = []
match_rate_rows = []
exact_pair_rates = {}
for _, row in df_ps.iterrows():
    p = os.path.join(PROC_M2, f"{row['pair_id']}_fwd.csv")
    d = pd.read_csv(p)
    d_m = d[d["ref_starts_m"]].copy()
    subgrp = (
        "GenBank_BGI_7" if row["comparator_provider"] == "BGI"
        else ("GenBank_NonBGI_14" if row["comparator_class"] == "GenBank_Community"
              else ("Ensembl_Rapid_BRAKER_1" if row["comparator_class"] == "Ensembl_Rapid_BRAKER"
                    else "Ensembl_Rapid_GeneBuild_19"))
    )
    mic_all = d_m[d_m["ref_cds1_len"] <= 15]
    nrm_all = d_m[d_m["ref_cds1_len"] > 60]
    match_rate_rows.append({
        "pair_id": row["pair_id"], "species": row["species"], "order": row["order"],
        "comparator_class": row["comparator_class"], "subgroup": subgrp,
        "n_ref_all": len(d_m), "n_matched_all": int(d_m["matched"].sum()),
        "pct_matched_all": round(100.0 * d_m["matched"].mean(), 2),
        "n_ref_micro15": len(mic_all), "n_matched_micro15": int(mic_all["matched"].sum()),
        "pct_matched_micro15": round(100.0 * mic_all["matched"].mean(), 2),
        "n_ref_norm60": len(nrm_all), "n_matched_norm60": int(nrm_all["matched"].sum()),
        "pct_matched_norm60": round(100.0 * nrm_all["matched"].mean(), 2),
    })

    m = d_m[d_m["matched"]].copy()
    m_mic = m[m["ref_cds1_len"] <= 15]
    m_nrm = m[m["ref_cds1_len"] > 60]
    p_rev = os.path.join(PROC_M2, f"{row['pair_id']}_rev.csv")
    d_rev = pd.read_csv(p_rev)
    r_mic = d_rev[(d_rev["matched"]) & (d_rev["ref_cds1_len"] <= 15)]
    r_mic_m = r_mic[r_mic["ref_starts_m"]]
    if "ref_start_status" in d_rev.columns:
        non_m_exact = 100.0 * float((r_mic["ref_start_status"] == "NON_M").mean()) if len(r_mic) else 0.0
    else:
        non_m_exact = 100.0 * float((~r_mic["ref_starts_m"]).mean()) if len(r_mic) else 0.0
    exact_pair_rates[row["pair_id"]] = {
        "mic_drop": 100.0 * float(m_mic["dropped"].mean()),
        "nrm_drop": 100.0 * float(m_nrm["dropped"].mean()),
        "delta_pp": 100.0 * float(m_mic["dropped"].mean() - m_nrm["dropped"].mean()),
        "rev_non_m": non_m_exact,
        "rev_drop_m": 100.0 * float(r_mic_m["dropped"].mean()) if len(r_mic_m) else 0.0,
    }

    m["pair_id"] = row["pair_id"]
    m["slug"] = row["slug"]
    m["species"] = row["species"]
    m["order"] = row["order"]
    m["comparator_class"] = row["comparator_class"]
    m["comparator_provider"] = row["comparator_provider"]
    m["subgroup"] = subgrp
    dfs.append(m)

big = pd.concat(dfs, ignore_index=True)

df_mr = pd.DataFrame(match_rate_rows)
df_mr_cls = df_mr.groupby("subgroup").agg(
    n_pairs=("pair_id", "size"),
    mean_pct_matched_all=("pct_matched_all", lambda s: round(float(s.mean()), 2)),
    mean_pct_matched_micro15=("pct_matched_micro15", lambda s: round(float(s.mean()), 2)),
    mean_pct_matched_norm60=("pct_matched_norm60", lambda s: round(float(s.mean()), 2)),
    total_unmatched_micro15=("n_ref_micro15", lambda s: int(s.sum()) - int(df_mr.loc[s.index, "n_matched_micro15"].sum())),
).reset_index()
df_mr_cls.to_csv(os.path.join(RES_DIR, "m2_match_rate_by_class.csv"), index=False)


def exact_signflip_p(diffs):
    """Exact two-sided sign-flip test: exact closed-form 2/2^K when all diffs share sign,
    exact enumeration for K <= 16, and Monte Carlo (200,000) otherwise."""
    diffs = np.asarray(diffs, dtype=float)
    K = len(diffs)
    if K == 0:
        return np.nan
    # Closed-form exact extremal probability when all differences are strictly same-sign
    if np.all(diffs > 0) or np.all(diffs < 0):
        return float(2.0 / (2.0 ** K))
    obs = abs(np.mean(diffs))
    if K <= 16:
        tot = 1 << K
        cnt = 0
        for mask in range(tot):
            signs = np.array([1.0 if (mask >> i) & 1 else -1.0 for i in range(K)])
            if abs(np.mean(signs * diffs)) >= obs - 1e-12:
                cnt += 1
        return cnt / tot
    rng = np.random.default_rng(202604)
    n_perm = 200000
    signs = rng.choice([-1.0, 1.0], size=(n_perm, K))
    null_stats = np.abs(np.mean(signs * diffs[None, :], axis=1))
    return float((np.sum(null_stats >= obs - 1e-12) + 1) / (n_perm + 1))


# ---------------------------------------------------------------------
# 3. Pipeline-class & Subgroup summaries (41 pairs across 9 orders; full-precision per-pair rates)
# ---------------------------------------------------------------------
pipe_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild", "Ensembl_Rapid_BRAKER"]:
    sub = df_ps if cls == "ALL" else df_ps[df_ps["comparator_class"] == cls]
    if not len(sub):
        continue
    mic_arr = np.array([exact_pair_rates[pid]["mic_drop"] for pid in sub["pair_id"]], dtype=float)
    nrm_arr = np.array([exact_pair_rates[pid]["nrm_drop"] for pid in sub["pair_id"]], dtype=float)
    diffs = np.array([exact_pair_rates[pid]["delta_pp"] for pid in sub["pair_id"]], dtype=float)
    nonm_arr = np.array([exact_pair_rates[pid]["rev_non_m"] for pid in sub["pair_id"]], dtype=float)
    revm_arr = np.array([exact_pair_rates[pid]["rev_drop_m"] for pid in sub["pair_id"]], dtype=float)
    k = len(sub)
    wins = int(np.sum(diffs > 0))
    p_sf = exact_signflip_p(diffs) if k >= 2 else np.nan
    p_wilc = float(wilcoxon(diffs, alternative="two-sided").pvalue) if k >= 5 else np.nan
    pipe_rows.append({
        "comparator_class": cls, "n_pairs": k, "n_orders": int(sub["order"].nunique()),
        "total_micro15_loci": int(sub["n_micro15_matched"].sum()),
        "total_norm60_loci": int(sub["n_norm60_matched"].sum()),
        "mean_micro15_drop_pct": round(float(np.mean(mic_arr)), 2),
        "median_micro15_drop_pct": round(float(np.median(mic_arr)), 2),
        "min_micro15_drop_pct": round(float(np.min(mic_arr)), 2),
        "max_micro15_drop_pct": round(float(np.max(mic_arr)), 2),
        "mean_norm60_drop_pct": round(float(np.mean(nrm_arr)), 2),
        "mean_delta_pp": round(float(np.mean(diffs)), 2),
        "median_delta_pp": round(float(np.median(diffs)), 2),
        "win_count": f"{wins}/{k}",
        "p_signflip": p_sf,
        "p_wilcoxon": p_wilc,
        "mean_comp_non_m_pct": round(float(np.mean(nonm_arr)), 2),
        "mean_rev_refseq_drop_m_only_pct": round(float(np.mean(revm_arr)), 2),
    })
df_pipe_sum = pd.DataFrame(pipe_rows)
df_pipe_sum.to_csv(os.path.join(RES_DIR, "m2_pipeline_class_summary.csv"), index=False)

sub_bgi = df_ps[df_ps["comparator_provider"] == "BGI"]
sub_nonbgi = df_ps[(df_ps["comparator_class"] == "GenBank_Community") & (df_ps["comparator_provider"] != "BGI")]
sens_rows = []
for lbl, s in [
    ("GenBank_BGI_7", sub_bgi),
    ("GenBank_NonBGI_14", sub_nonbgi),
    ("Ensembl_Rapid_GeneBuild_19", df_ps[df_ps["comparator_class"] == "Ensembl_Rapid_GeneBuild"]),
    ("Ensembl_Rapid_BRAKER_1", df_ps[df_ps["comparator_class"] == "Ensembl_Rapid_BRAKER"]),
]:
    mic_arr = np.array([exact_pair_rates[pid]["mic_drop"] for pid in s["pair_id"]], dtype=float)
    nrm_arr = np.array([exact_pair_rates[pid]["nrm_drop"] for pid in s["pair_id"]], dtype=float)
    diffs = np.array([exact_pair_rates[pid]["delta_pp"] for pid in s["pair_id"]], dtype=float)
    nonm_arr = np.array([exact_pair_rates[pid]["rev_non_m"] for pid in s["pair_id"]], dtype=float)
    revm_arr = np.array([exact_pair_rates[pid]["rev_drop_m"] for pid in s["pair_id"]], dtype=float)
    sens_rows.append({
        "subgroup": lbl, "n_pairs": len(s), "n_orders": int(s["order"].nunique()),
        "mean_micro15_drop_pct": round(float(np.mean(mic_arr)), 2),
        "median_micro15_drop_pct": round(float(np.median(mic_arr)), 2),
        "mean_norm60_drop_pct": round(float(np.mean(nrm_arr)), 2),
        "mean_delta_pp": round(float(np.mean(diffs)), 2),
        "win_count": f"{int(np.sum(diffs > 0))}/{len(s)}",
        "p_signflip": exact_signflip_p(diffs) if len(s) >= 2 else np.nan,
        "mean_comp_non_m_pct": round(float(np.mean(nonm_arr)), 2),
        "mean_rev_refseq_drop_m_only_pct": round(float(np.mean(revm_arr)), 2),
    })
df_sens = pd.DataFrame(sens_rows)
df_sens.to_csv(os.path.join(RES_DIR, "m2_pipeline_subgroup_sensitivity.csv"), index=False)

# ---------------------------------------------------------------------
# 4. Length bins, Intron 1, 5'-UTR, & Ensembl Rapid 1-3 bp Dip Dissection
# ---------------------------------------------------------------------
bin_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild", "Ensembl_Rapid_BRAKER"]:
    sub = big if cls == "ALL" else big[big["comparator_class"] == cls]
    for lb, grp in sub.groupby("len_bin"):
        bin_rows.append({
            "comparator_class": cls, "len_bin": lb, "n_loci": len(grp),
            "exact_pct": round(100.0 * (grp["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
            "dropped_pct": round(100.0 * grp["dropped"].mean(), 2),
            "trunc_pct": round(100.0 * (grp["fate"] == "DROPPED_DOWNSTREAM_ATG_TRUNC").mean(), 2),
            "intron_ext_pct": round(100.0 * (grp["fate"] == "DROPPED_INTRONIC_EXTENSION").mean(), 2),
            "other_drop_pct": round(100.0 * (grp["fate"] == "DROPPED_OTHER_UPSTREAM").mean(), 2),
        })
pd.DataFrame(bin_rows).to_csv(os.path.join(RES_DIR, "m2_dropout_by_length_bin.csv"), index=False)

# Ensembl Rapid 1-3 bp vs 4-6 bp empirical dissection (Phase-0 vs Phase-1/2, 5'-UTR, CPR PF00379)
ens_micro = big[(big["comparator_class"] == "Ensembl_Rapid_GeneBuild") & (big["ref_cds1_len"] <= 15)].copy()
cpr_by_slug = {}
for sl in ens_micro["slug"].unique():
    dom_p = os.path.join(HMM_DIR, f"{sl}_pfam20.domtblout")
    cset = set()
    if os.path.exists(dom_p):
        with open(dom_p, encoding="utf-8", errors="replace") as fh:
            for ln in fh:
                if ln and not ln.startswith("#"):
                    ps = ln.split()
                    if len(ps) >= 5 and ps[4].startswith("PF00379"):
                        cset.add(ps[0])
    cpr_by_slug[sl] = cset

ens_micro["is_phase0"] = (ens_micro["ref_cds1_len"] % 3 == 0)
ens_micro["is_cpr"] = [str(pid) in cpr_by_slug.get(sl, set()) for sl, pid in zip(ens_micro["slug"], ens_micro["ref_protein_id"])]
dissect_rows = []
for lb in ["01_1-3bp", "02_4-6bp", "03_7-9bp", "04_10-12bp", "05_13-15bp"]:
    g = ens_micro[ens_micro["len_bin"] == lb]
    g_ph0 = g[g["is_phase0"]]
    g_ph12 = g[~g["is_phase0"]]
    g_utr = g[g["ref_has_any_5utr"].astype(bool)]
    g_noutr = g[~g["ref_has_any_5utr"].astype(bool)]
    g_cpr = g[g["is_cpr"]]
    g_noncpr = g[~g["is_cpr"]]
    dissect_rows.append({
        "len_bin": lb, "n_loci": len(g),
        "dropped_pct": round(100.0 * g["dropped"].mean(), 2),
        "pct_phase0": round(100.0 * g["is_phase0"].mean(), 2),
        "drop_phase0_pct": round(100.0 * g_ph0["dropped"].mean(), 2) if len(g_ph0) else np.nan,
        "drop_phase12_pct": round(100.0 * g_ph12["dropped"].mean(), 2) if len(g_ph12) else np.nan,
        "pct_has_5utr": round(100.0 * g["ref_has_any_5utr"].astype(bool).mean(), 2),
        "drop_with_5utr_pct": round(100.0 * g_utr["dropped"].mean(), 2) if len(g_utr) else np.nan,
        "drop_no_5utr_pct": round(100.0 * g_noutr["dropped"].mean(), 2) if len(g_noutr) else np.nan,
        "pct_cpr": round(100.0 * g["is_cpr"].mean(), 2),
        "drop_cpr_pct": round(100.0 * g_cpr["dropped"].mean(), 2) if len(g_cpr) else np.nan,
        "drop_noncpr_pct": round(100.0 * g_noncpr["dropped"].mean(), 2) if len(g_noncpr) else np.nan,
        "median_intron1_bp": round(float(g["ref_intron1_len"].median()), 1),
    })
df_dissect = pd.DataFrame(dissect_rows)
df_dissect.to_csv(os.path.join(RES_DIR, "m2_ensembl_1to3_dissection.csv"), index=False)

mic_big = big[big["ref_cds1_len"] <= 15].copy()
mic_big["intron1_bin"] = pd.cut(
    mic_big["ref_intron1_len"],
    bins=[0, 100, 500, 2000, 10000, 1e9],
    labels=["20-100bp", "101-500bp", "501-2000bp", "2001-10000bp", ">10000bp"],
)
i1_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild"]:
    sub = mic_big if cls == "ALL" else mic_big[mic_big["comparator_class"] == cls]
    g = sub.groupby("intron1_bin", observed=False).agg(
        n=("dropped", "size"),
        dropped_pct=("dropped", lambda s: round(100.0 * s.mean(), 2)),
        exact_pct=("fate", lambda s: round(100.0 * (s == "EXACT_START_AND_DONOR").mean(), 2)),
        trunc_pct=("fate", lambda s: round(100.0 * (s == "DROPPED_DOWNSTREAM_ATG_TRUNC").mean(), 2)),
        intron_ext_pct=("fate", lambda s: round(100.0 * (s == "DROPPED_INTRONIC_EXTENSION").mean(), 2)),
    ).reset_index()
    g.insert(0, "comparator_class", cls)
    i1_rows.append(g)
pd.concat(i1_rows, ignore_index=True).to_csv(os.path.join(RES_DIR, "m2_dropout_by_intron1_len.csv"), index=False)

utr_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild"]:
    sub = mic_big if cls == "ALL" else mic_big[mic_big["comparator_class"] == cls]
    g = sub.groupby(["ref_has_any_5utr", "ref_has_5utr_up"]).agg(
        n=("dropped", "size"),
        dropped_pct=("dropped", lambda s: round(100.0 * s.mean(), 2)),
        exact_pct=("fate", lambda s: round(100.0 * (s == "EXACT_START_AND_DONOR").mean(), 2)),
    ).reset_index()
    g.insert(0, "comparator_class", cls)
    utr_rows.append(g)
pd.concat(utr_rows, ignore_index=True).to_csv(os.path.join(RES_DIR, "m2_dropout_by_5utr.csv"), index=False)

# ---------------------------------------------------------------------
# 5. Reusable Pair-Clustered Logistic Regression Helper (Exact IRLS + Liang-Zeger CRVE + t(G-1)!)
# ---------------------------------------------------------------------
def fit_clustered_logit(df_in, y_col, x_cols, cluster_col="pair_id"):
    X_mat = np.column_stack([np.ones(len(df_in))] + [df_in[c].to_numpy(dtype=float) for c in x_cols])
    y_vec = df_in[y_col].to_numpy(dtype=float)
    groups = pd.Categorical(df_in[cluster_col]).codes
    G = int(groups.max()) + 1
    N, p_dim = X_mat.shape

    beta = np.zeros(p_dim, dtype=float)
    for _ in range(60):
        eta = np.clip(X_mat @ beta, -30.0, 30.0)
        mu = expit(eta)
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        grad = X_mat.T @ (y_vec - mu)
        hess = (X_mat * w[:, None]).T @ X_mat
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    assert np.max(np.abs(step)) < 1e-8, f"IRLS failed to converge (max step={np.max(np.abs(step))})"

    mu = expit(np.clip(X_mat @ beta, -30.0, 30.0))
    resid = y_vec - mu
    w = np.clip(mu * (1.0 - mu), 1e-12, None)
    bread = np.linalg.inv((X_mat * w[:, None]).T @ X_mat)
    meat = np.zeros((p_dim, p_dim), dtype=float)
    scores = X_mat * resid[:, None]
    for g in range(G):
        ug = scores[groups == g].sum(axis=0)
        meat += np.outer(ug, ug)
    # Exact small-cluster finite-sample correction: (G/(G-1)) * ((N-1)/(N-p))
    dfc = (G / (G - 1.0)) * ((N - 1.0) / (N - p_dim))
    vcv_cl = dfc * (bread @ meat @ bread)
    se_cl = np.sqrt(np.diag(vcv_cl))

    df_t = G - 1
    t_crit = float(t_dist.ppf(0.975, df=df_t))
    feat_names = ["const"] + list(x_cols)
    rows = []
    for idx_f, feat in enumerate(feat_names):
        coef = float(beta[idx_f])
        se = float(se_cl[idx_f])
        tval = coef / se
        p_t = float(2.0 * t_dist.sf(abs(tval), df=df_t))
        p_z = float(2.0 * norm.sf(abs(tval)))
        rows.append({
            "predictor": feat,
            "n_loci": N,
            "n_clusters": G,
            "t_df": df_t,
            "beta": round(coef, 4),
            "se_clustered": round(se, 4),
            "t_stat": round(tval, 3),
            "odds_ratio": round(float(np.exp(coef)), 3),
            "ci95_low": round(float(np.exp(coef - t_crit * se)), 3),
            "ci95_high": round(float(np.exp(coef + t_crit * se)), 3),
            "p_value": p_t,
            "p_wald_z": p_z,
        })
    return pd.DataFrame(rows)


# Prepare covariates
reg_all = big.copy().reset_index(drop=True)
reg_all["y_drop"] = reg_all["dropped"].astype(float)
reg_all["is_micro15"] = (reg_all["ref_cds1_len"] <= 15).astype(float)
reg_all["is_short_16_30"] = ((reg_all["ref_cds1_len"] > 15) & (reg_all["ref_cds1_len"] <= 30)).astype(float)
reg_all["log10_intron1"] = np.log10(reg_all["ref_intron1_len"].clip(lower=20).astype(float))
reg_all["no_5utr_in_ref"] = (~reg_all["ref_has_any_5utr"].astype(bool)).astype(float)
reg_all["has_up_utr_exon"] = reg_all["ref_has_5utr_up"].astype(bool).astype(float)
reg_all["is_genbank_nonbgi"] = (reg_all["subgroup"] == "GenBank_NonBGI_14").astype(float)
reg_all["is_genbank_bgi"] = (reg_all["subgroup"] == "GenBank_BGI_7").astype(float)
reg_all["is_braker"] = (reg_all["comparator_class"] == "Ensembl_Rapid_BRAKER").astype(float)
reg_all["utr_x_nonbgi"] = reg_all["no_5utr_in_ref"] * reg_all["is_genbank_nonbgi"]
reg_all["utr_x_bgi"] = reg_all["no_5utr_in_ref"] * reg_all["is_genbank_bgi"]

# PRIMARY MODEL (40 multi-cluster non-BRAKER pairs: G=40, valid cluster-adjusted t(39) inference!)
reg40 = reg_all[reg_all["comparator_class"] != "Ensembl_Rapid_BRAKER"].copy().reset_index(drop=True)
primary_cols = [
    "is_micro15", "is_short_16_30", "log10_intron1", "no_5utr_in_ref",
    "has_up_utr_exon", "is_genbank_nonbgi", "is_genbank_bgi",
]
df_reg_primary = fit_clustered_logit(reg40, "y_drop", primary_cols)
df_reg_primary.to_csv(os.path.join(RES_DIR, "m2_logistic_regression_clustered.csv"), index=False)

# SENSITIVITY MODELS (Interaction, Order Fixed Effects, Strict Dropout excl. OTHER_UPSTREAM, Full 41-pair ref)
sens_models = []

# S1: no_5utr_in_ref x pipeline subgroup interaction (40 pairs)
df_s1 = fit_clustered_logit(reg40, "y_drop", primary_cols + ["utr_x_nonbgi", "utr_x_bgi"])
df_s1.insert(0, "model", "S1_UTR_x_Pipeline_Interaction_40pairs")
sens_models.append(df_s1)

# S2: Order Fixed Effects (reference order = Hymenoptera, largest order) across 40 pairs
ord_dummies = []
for ord_nm in sorted(reg40["order"].unique()):
    if ord_nm == "Hymenoptera":
        continue
    col_nm = f"ord_{ord_nm}"
    reg40[col_nm] = (reg40["order"] == ord_nm).astype(float)
    ord_dummies.append(col_nm)
df_s2 = fit_clustered_logit(reg40, "y_drop", primary_cols + ord_dummies)
df_s2.insert(0, "model", "S2_Order_Fixed_Effects_40pairs")
sens_models.append(df_s2)

# S3: Strict dropout excluding DROPPED_OTHER_UPSTREAM (only TRUNC + INTRON_EXT vs non-dropped)
reg40_strict = reg40[reg40["fate"] != "DROPPED_OTHER_UPSTREAM"].copy().reset_index(drop=True)
df_s3 = fit_clustered_logit(reg40_strict, "y_drop", primary_cols)
df_s3.insert(0, "model", "S3_Strict_Dropout_Excl_OtherUp_40pairs")
sens_models.append(df_s3)

# S4: Full 41-pair model with BRAKER (single-cluster CRVE flagged invalid for is_braker)
df_s4 = fit_clustered_logit(reg_all, "y_drop", primary_cols + ["is_braker"])
df_s4.insert(0, "model", "S4_Full41_WithSingleClusterBRAKER_RefOnly")
sens_models.append(df_s4)

df_sens_all = pd.concat(sens_models, ignore_index=True)
df_sens_all.to_csv(os.path.join(RES_DIR, "m2_logistic_sensitivity_models.csv"), index=False)

# Export compact locus-level replay table with stable locus_id (enables independent ID-joined refitting)
big["locus_id"] = big["pair_id"].astype(str) + "|" + big["ref_gene_id"].astype(str)
replay_cols = [
    c for c in [
        "locus_id", "pair_id", "ref_gene_id", "slug", "order", "comparator_class", "subgroup",
        "ref_cds1_len", "ref_intron1_len", "ref_has_any_5utr", "ref_has_5utr_up",
        "ref_cov", "comp_cov", "fate", "dropped",
    ] if c in big.columns
]
big[replay_cols].to_csv(os.path.join(RES_DIR, "m2_matched_loci_replay.csv.gz"), index=False, compression="gzip")
print(f"Exported compact locus-level replay table: m2_matched_loci_replay.csv.gz ({len(big):,} matched loci)")

print("\n=== MODULE 2 FINAL SUMMARY (41 INDEPENDENT PAIRS) ===")
print(df_pipe_sum[["comparator_class", "n_pairs", "mean_micro15_drop_pct", "mean_norm60_drop_pct", "mean_delta_pp", "win_count", "p_signflip", "p_wilcoxon"]].to_string(index=False))
print("\n=== PRIMARY CLUSTERED LOGISTIC REGRESSION (G=40 MULTI-CLUSTER PAIRS, N=", len(reg40), "loci, t(39)) ===")
print(df_reg_primary[["predictor", "beta", "se_clustered", "t_stat", "odds_ratio", "ci95_low", "ci95_high", "p_value"]].to_string(index=False))
print("\n=== SENSITIVITY: INTERACTION & ORDER FE KEY TERMS ===")
print(df_s1[df_s1["predictor"].isin(["is_micro15", "no_5utr_in_ref", "utr_x_nonbgi", "utr_x_bgi"])][["predictor", "odds_ratio", "ci95_low", "ci95_high", "p_value"]].to_string(index=False))
print(df_s2[df_s2["predictor"].isin(primary_cols)][["predictor", "odds_ratio", "ci95_low", "ci95_high", "p_value"]].to_string(index=False))
print("\n=== ENSEMBL RAPID 1-3 BP DIP DISSECTION ===")
print(df_dissect.to_string(index=False))
print("\n=== CONDITIONAL LOCUS MATCH RATES BY SUBGROUP ===")
print(df_mr_cls.to_string(index=False))
