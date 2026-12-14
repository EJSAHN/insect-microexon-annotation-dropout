#!/usr/bin/env python3
"""Module 2: Bidirectional exact same-assembly cross-pipeline annotation dropout audit
across 42 insect genome pairs (NCBI RefSeq EGAP vs GenBank Community [OGS/AUGUSTUS/MAKER/BGI]
vs Ensembl Rapid GeneBuild & BRAKER), with strict chromosome-length verification,
5'-incomplete non-M artifact auditing, species-level paired permutation tests, and
species-clustered multivariable logistic regression."""
import gzip
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import fisher_exact, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gff_parser_core import (
    build_gene_index,
    compare_directional,
    length_bin,
    load_chrom_map,
    overlap_bp,
    parse_attrs,
    parse_gff3_genes,
    read_fasta_first_aa,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
PROC_M2 = os.path.join(ROOT, "data", "processed", "m2_pairs")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(PROC_M2, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    MANIFEST = json.load(f)


def check_chrom_lengths(gff_gz_path, cmap, clens):
    match = mismatch = 0
    with gzip.open(gff_gz_path, "rt", encoding="utf-8", errors="replace") as gf:
        for line in gf:
            if line.startswith("##sequence-region"):
                ps = line.strip().split()
                if len(ps) >= 4 and ps[3].isdigit():
                    cn = cmap.get(ps[1], ps[1])
                    if cn in clens:
                        if clens[cn] == int(ps[3]):
                            match += 1
                        else:
                            mismatch += 1
            elif not line.startswith("#"):
                break
    return match, mismatch


def exact_signflip_p(diffs):
    """Exact two-sided paired sign-flip permutation P-value (enumeration for K<=18, 200k MC for K>18)."""
    diffs = np.asarray(diffs, dtype=float)
    K = len(diffs)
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


# Build task list of all exact pairs
pair_tasks = []
for sp in MANIFEST["species"]:
    f = sp["files"]
    if "refseq_gff" not in f or "assembly_report" not in f:
        continue
    if "genbank_gff" in f and "genbank_faa" in f:
        pair_tasks.append((sp, "GenBank_Community", f["genbank_gff"]["path"], f["genbank_faa"]["path"], sp.get("gca_provider", "")))
    if "rapid_gff" in f and "rapid_pep" in f:
        rpipe = sp.get("rapid_selected_pipe", "ensembl")
        plbl = "Ensembl_Rapid_BRAKER" if rpipe == "braker" else "Ensembl_Rapid_GeneBuild"
        pair_tasks.append((sp, plbl, f["rapid_gff"]["path"], f["rapid_pep"]["path"], f"Ensembl Rapid ({rpipe})"))

print(f"=== Module 2: Auditing {len(pair_tasks)} Exact Same-Assembly Cross-Pipeline Pairs ===")
pair_summary = []
excluded_pairs = []
all_fwd_matched = []

for idx, (sp, comp_class, comp_gff, comp_faa, comp_prov) in enumerate(pair_tasks, 1):
    slug = sp["slug"]
    species = sp["species"]
    order = sp["order"]
    rs_gff = sp["files"]["refseq_gff"]["path"]
    rs_faa = sp["files"]["refseq_faa"]["path"]
    asm_rep = sp["files"]["assembly_report"]["path"]

    cmap, clens = load_chrom_map(asm_rep)
    lm, lmis = check_chrom_lengths(comp_gff, cmap, clens)
    if lmis > 0:
        print(f"  [SKIP] {species} ({comp_class}): chrom length mismatch={lmis} (match={lm})")
        excluded_pairs.append({"slug": slug, "species": species, "order": order, "comparator_class": comp_class, "reason": f"chrom_length_mismatch={lmis}"})
        continue

    rs_m_map = read_fasta_first_aa(rs_faa)
    cp_m_map = read_fasta_first_aa(comp_faa)
    rs_genes, rs_map, rs_unmap = parse_gff3_genes(rs_gff, cmap, rs_m_map)
    cp_genes, cp_map, cp_unmap = parse_gff3_genes(comp_gff, cmap, cp_m_map)

    map_frac = cp_map / max(cp_map + cp_unmap, 1)
    if map_frac < 0.80:
        print(f"  [SKIP] {species} ({comp_class}): low CDS chrom mapping={100*map_frac:.1f}% ({cp_map}/{cp_map+cp_unmap})")
        excluded_pairs.append({"slug": slug, "species": species, "order": order, "comparator_class": comp_class, "reason": f"low_chrom_mapping={100*map_frac:.1f}%"})
        continue

    df_fwd = compare_directional(rs_genes, cp_genes)
    df_rev = compare_directional(cp_genes, rs_genes)

    # Save per-pair files for Module 4 (Phobius) and downstream inspection
    pair_tag = f"{slug}_{comp_class.lower()}"
    df_fwd.to_csv(os.path.join(PROC_M2, f"{pair_tag}_fwd.csv"), index=False)
    df_rev.to_csv(os.path.join(PROC_M2, f"{pair_tag}_rev.csv"), index=False)

    # FWD metrics (RefSeq M-start verified -> Comparator)
    mf = df_fwd[(df_fwd["matched"]) & (df_fwd["ref_starts_m"])].copy()
    mf["slug"] = slug; mf["species"] = species; mf["order"] = order
    mf["comparator_class"] = comp_class; mf["pair_id"] = pair_tag
    all_fwd_matched.append(mf)

    mic_f = mf[mf["ref_cds1_len"] <= 15]
    nrm_f = mf[mf["ref_cds1_len"] > 60]
    a = int(mic_f["dropped"].sum()); b = len(mic_f) - a
    c = int(nrm_f["dropped"].sum()); d = len(nrm_f) - c
    or_v, p_v = fisher_exact([[a, b], [c, d]], alternative="two-sided") if len(mic_f) > 0 else (np.nan, np.nan)

    # REV metrics (Comparator -> RefSeq): explicitly audit non-M untagged 5'-incomplete fragments & unmapped IDs!
    if len(df_rev) and "matched" in df_rev.columns:
        mr_all = df_rev[(df_rev["matched"]) & (df_rev["ref_cds1_len"] <= 15)]
    else:
        mr_all = pd.DataFrame(columns=["ref_starts_m", "ref_starts_m_status", "dropped"])
    n_rev_m = int((mr_all["ref_starts_m_status"] == "M").sum())
    n_rev_non_m = int((mr_all["ref_starts_m_status"] == "NON_M").sum())
    n_rev_unk = int((mr_all["ref_starts_m_status"] == "UNKNOWN").sum())
    pct_rev_non_m = 100.0 * n_rev_non_m / max(n_rev_m + n_rev_non_m, 1)
    mr_m = mr_all[mr_all["ref_starts_m_status"] == "M"]
    rev_drop_all = 100.0 * mr_all["dropped"].mean() if len(mr_all) else np.nan
    rev_drop_m = 100.0 * mr_m["dropped"].mean() if len(mr_m) else np.nan

    rec = {
        "pair_id": pair_tag, "slug": slug, "species": species, "order": order,
        "gcf": sp["gcf"], "comparator_class": comp_class, "comparator_provider": comp_prov,
        "chrom_len_match": lm, "chrom_len_mismatch": lmis,
        "comp_cds_mapped_pct": round(100.0 * map_frac, 2),
        "n_matched_total": len(mf),
        "n_micro15_matched": len(mic_f),
        "fwd_micro15_exact_pct": round(100.0 * (mic_f["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
        "fwd_micro15_dropped_pct": round(100.0 * mic_f["dropped"].mean(), 2),
        "fwd_micro15_trunc_pct": round(100.0 * (mic_f["fate"] == "DROPPED_DOWNSTREAM_ATG_TRUNC").mean(), 2),
        "fwd_micro15_intron_ext_pct": round(100.0 * (mic_f["fate"] == "DROPPED_INTRONIC_EXTENSION").mean(), 2),
        "n_norm60_matched": len(nrm_f),
        "fwd_norm60_exact_pct": round(100.0 * (nrm_f["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
        "fwd_norm60_dropped_pct": round(100.0 * nrm_f["dropped"].mean(), 2),
        "dropout_delta_pp": round(100.0 * (mic_f["dropped"].mean() - nrm_f["dropped"].mean()), 2),
        "dropout_or": round(or_v, 3),
        "dropout_p": p_v,
        "rev_micro15_all_n": len(mr_all),
        "rev_micro15_non_m_n": n_rev_non_m,
        "rev_micro15_unk_n": n_rev_unk,
        "rev_micro15_non_m_pct": round(pct_rev_non_m, 2),
        "rev_refseq_dropped_all_pct": round(rev_drop_all, 2),
        "rev_refseq_dropped_m_only_pct": round(rev_drop_m, 2),
    }
    pair_summary.append(rec)
    print(
        f"  [{idx:2d}/{len(pair_tasks)}] {species:28s} ({order:12s}, {comp_class:23s}): "
        f"<=15bp DROP={rec['fwd_micro15_dropped_pct']:5.1f}% vs >60bp={rec['fwd_norm60_dropped_pct']:4.1f}% "
        f"(OR={rec['dropout_or']:4.2f}) | Comp non-M={rec['rev_micro15_non_m_pct']:4.1f}% | REV_M+={rec['rev_refseq_dropped_m_only_pct']:4.1f}%"
    )

df_ps = pd.DataFrame(pair_summary).sort_values(["comparator_class", "order", "species"]).reset_index(drop=True)
df_ps.to_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary_raw42.csv"), index=False)
df_ps.to_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"), index=False)
if excluded_pairs:
    pd.DataFrame(excluded_pairs).to_csv(os.path.join(RES_DIR, "m2_excluded_pairs_log.csv"), index=False)

big = pd.concat(all_fwd_matched, ignore_index=True)

# 1. Pipeline-class summary with species-level paired Wilcoxon & exact sign-flip permutation test
pipe_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild", "Ensembl_Rapid_BRAKER"]:
    sub = df_ps if cls == "ALL" else df_ps[df_ps["comparator_class"] == cls]
    if not len(sub):
        continue
    diffs = (sub["fwd_micro15_dropped_pct"] - sub["fwd_norm60_dropped_pct"]).values
    k = len(sub)
    wins = int(np.sum(diffs > 0))
    p_sf = exact_signflip_p(diffs) if k >= 2 else np.nan
    p_wilc = float(wilcoxon(diffs, alternative="two-sided").pvalue) if k >= 5 else np.nan
    pipe_rows.append({
        "comparator_class": cls,
        "n_pairs": k,
        "n_orders": int(sub["order"].nunique()),
        "total_micro15_loci": int(sub["n_micro15_matched"].sum()),
        "total_norm60_loci": int(sub["n_norm60_matched"].sum()),
        "mean_micro15_drop_pct": round(float(sub["fwd_micro15_dropped_pct"].mean()), 2),
        "median_micro15_drop_pct": round(float(sub["fwd_micro15_dropped_pct"].median()), 2),
        "min_micro15_drop_pct": round(float(sub["fwd_micro15_dropped_pct"].min()), 2),
        "max_micro15_drop_pct": round(float(sub["fwd_micro15_dropped_pct"].max()), 2),
        "mean_norm60_drop_pct": round(float(sub["fwd_norm60_dropped_pct"].mean()), 2),
        "mean_delta_pp": round(float(np.mean(diffs)), 2),
        "median_delta_pp": round(float(np.median(diffs)), 2),
        "win_count": f"{wins}/{k}",
        "p_signflip": p_sf,
        "p_wilcoxon": p_wilc,
        "mean_comp_non_m_pct": round(float(sub["rev_micro15_non_m_pct"].mean()), 2),
        "mean_rev_refseq_drop_m_only_pct": round(float(sub["rev_refseq_dropped_m_only_pct"].mean()), 2),
    })
df_pipe_sum = pd.DataFrame(pipe_rows)
df_pipe_sum.to_csv(os.path.join(RES_DIR, "m2_pipeline_class_summary.csv"), index=False)

# 2. Length dose-response by pipeline class
bin_rows = []
for cls in ["ALL", "GenBank_Community", "Ensembl_Rapid_GeneBuild", "Ensembl_Rapid_BRAKER"]:
    sub = big if cls == "ALL" else big[big["comparator_class"] == cls]
    if not len(sub):
        continue
    for lb, grp in sub.groupby("len_bin"):
        bin_rows.append({
            "comparator_class": cls, "len_bin": lb, "n_loci": len(grp),
            "exact_pct": round(100.0 * (grp["fate"] == "EXACT_START_AND_DONOR").mean(), 2),
            "dropped_pct": round(100.0 * grp["dropped"].mean(), 2),
            "trunc_pct": round(100.0 * (grp["fate"] == "DROPPED_DOWNSTREAM_ATG_TRUNC").mean(), 2),
            "intron_ext_pct": round(100.0 * (grp["fate"] == "DROPPED_INTRONIC_EXTENSION").mean(), 2),
            "other_drop_pct": round(100.0 * (grp["fate"] == "DROPPED_OTHER_UPSTREAM").mean(), 2),
        })
df_bins = pd.DataFrame(bin_rows)
df_bins.to_csv(os.path.join(RES_DIR, "m2_dropout_by_length_bin.csv"), index=False)

# 3. Intron 1 & 5'-UTR stratification on <=15bp loci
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
df_i1 = pd.concat(i1_rows, ignore_index=True)
df_i1.to_csv(os.path.join(RES_DIR, "m2_dropout_by_intron1_len.csv"), index=False)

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
df_utr = pd.concat(utr_rows, ignore_index=True)
df_utr.to_csv(os.path.join(RES_DIR, "m2_dropout_by_5utr.csv"), index=False)

# Note: All final exclusion filtering (mirror removal -> 41 pairs), raw42 preservation,
# exact sign-flip inference, and multi-cluster (G=40) Liang-Zeger logistic regressions
# are performed deterministically in code/04_aggregate_m2.py.
print("\n=== MODULE 2 PER-PAIR PARSING COMPLETE (run 04_aggregate_m2.py for final tables & regressions) ===")
