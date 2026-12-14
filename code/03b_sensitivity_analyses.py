#!/usr/bin/env python3
"""Additional sensitivity analyses:
1. Phylogeny-aware genome-size vs Intron 1 scaling (order medians n=17 & 2,000x 1-per-order resampling) + CPR universality.
2. HISAT2 RNA-seq alignment & blind junction summary across 3 orders (dmel, tcas, pcit).
3. High-stringency DNA Donor+Kozak PWM thresholds (>=12 and >=14) across 3 orders.
4. PeptideAtlas MS-detected-only median lost aa harmonization across subsets."""
import os
import re
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
M3_DIR = os.path.join(ROOT, "data", "processed", "m3_rnaseq")

# ---------------------------------------------------------------------
# 1. Phylogeny-Aware Genome Size vs Intron 1 Scaling
# ---------------------------------------------------------------------
sp = pd.read_csv(os.path.join(RES, "m1_species_microexon_summary.csv"))
ord_df = pd.read_csv(os.path.join(RES, "m1_order_summary.csv"))

rho_sp, p_sp = spearmanr(sp["genome_mb"], sp["med_intron1_micro15"])
rho_ord, p_ord = spearmanr(ord_df["median_genome_mb"], ord_df["median_intron1_micro"])

rng = np.random.default_rng(202604)
by_ord = {o: grp[["genome_mb", "med_intron1_micro15"]].values for o, grp in sp.groupby("order")}
orders = sorted(by_ord.keys())
boot_rhos = []
boot_ps = []
for _ in range(2000):
    xs, ys = [], []
    for o in orders:
        arr = by_ord[o]
        idx = int(rng.integers(0, len(arr)))
        xs.append(arr[idx, 0])
        ys.append(arr[idx, 1])
    r, p = spearmanr(xs, ys)
    boot_rhos.append(r)
    boot_ps.append(p)
boot_rhos = np.array(boot_rhos)
boot_ps = np.array(boot_ps)

# CPR universality across 65 species & 17 orders
pf_sp = pd.read_csv(os.path.join(RES, "m1_pfam_enrichment_by_species.csv"))
cpr_sp = pf_sp[pf_sp["pfam"] == "PF00379"]
n_cpr_sig = int((cpr_sp["p_value"] < 0.05).sum())
min_cpr_row = cpr_sp.loc[cpr_sp["pct_fam_micro15"].idxmin()]

phylo_rows = [
    {
        "analysis": "Species_level_all65",
        "n_units": len(sp),
        "spearman_rho": round(float(rho_sp), 4),
        "ci95_low_or_p025": np.nan,
        "ci95_high_or_p975": np.nan,
        "p_value": float(p_sp),
        "pct_significant_p05": 100.0,
    },
    {
        "analysis": "Order_medians_all17",
        "n_units": len(ord_df),
        "spearman_rho": round(float(rho_ord), 4),
        "ci95_low_or_p025": np.nan,
        "ci95_high_or_p975": np.nan,
        "p_value": float(p_ord),
        "pct_significant_p05": 100.0,
    },
    {
        "analysis": "Balanced_1perOrder_2000x_resample",
        "n_units": len(orders),
        "spearman_rho": round(float(np.median(boot_rhos)), 4),
        "ci95_low_or_p025": round(float(np.percentile(boot_rhos, 2.5)), 4),
        "ci95_high_or_p975": round(float(np.percentile(boot_rhos, 97.5)), 4),
        "p_value": float(np.median(boot_ps)),
        "pct_significant_p05": round(100.0 * float(np.mean(boot_ps < 0.05)), 2),
    },
]
df_phylo = pd.DataFrame(phylo_rows)
df_phylo.to_csv(os.path.join(RES, "m1_phylogeny_sensitivity.csv"), index=False)
print("=== PHYLOGENY-AWARE SENSITIVITY ===")
print(df_phylo.to_string(index=False))
print(f"CPR PF00379 P<0.05 species: {n_cpr_sig}/{len(cpr_sp)} | Min CPR species: {min_cpr_row['species']} ({min_cpr_row['pct_fam_micro15']:.2f}% vs bg {min_cpr_row['bg_pct_micro15']:.2f}%)")

# ---------------------------------------------------------------------
# 2. HISAT2 Blind RNA-seq Alignment & Junction Summary
# ---------------------------------------------------------------------
rna_meta = [
    ("dmel", "Drosophila melanogaster", "Diptera", "SRR40233927, DRR1254713", 1500000),
    ("tcas", "Tribolium castaneum", "Coleoptera", "SRR37519217, DRR1227890", 1500000),
    ("pcit", "Planococcus citri", "Hemiptera", "SRR34956225, SRR34956229, SRR34956234", 1500000),
]
hisat_rows = []
for tag, sp_nm, ord_nm, runs_s, spots in rna_meta:
    sum_p = os.path.join(M3_DIR, f"hisat2_{tag}.summary.txt")
    junc_p = os.path.join(M3_DIR, f"{tag}_blind_junctions.tsv")
    txt = open(sum_p, encoding="utf-8", errors="replace").read()
    m_tot = re.search(r"(\d+)\s+reads;", txt)
    m_rate = re.search(r"([0-9.]+)%\s+overall alignment rate", txt)
    jdf = pd.read_csv(junc_p, sep="\t")
    hisat_rows.append({
        "tag": tag, "species": sp_nm, "order": ord_nm,
        "sra_runs": runs_s, "spots_per_run_cap": spots,
        "total_read_pairs": int(m_tot.group(1)) if m_tot else -1,
        "overall_alignment_pct": float(m_rate.group(1)) if m_rate else np.nan,
        "unique_blind_junctions": len(jdf),
        "total_junction_reads": int(jdf["reads"].sum()),
    })
df_hisat = pd.DataFrame(hisat_rows)
df_hisat.to_csv(os.path.join(RES, "m3_hisat2_rnaseq_summary.csv"), index=False)
print("\n=== HISAT2 BLIND RNA-SEQ SUMMARY ===")
print(df_hisat.to_string(index=False))

# ---------------------------------------------------------------------
# 3. High-Stringency PWM Thresholds (>=12 and >=14) Across 3 Orders
# ---------------------------------------------------------------------
pwm_hi_rows = []
for tag, sp_nm, ord_nm in [
    ("dmel", "Drosophila melanogaster", "Diptera"),
    ("tcas", "Tribolium castaneum", "Coleoptera"),
    ("pcit", "Planococcus citri", "Hemiptera"),
]:
    ev = pd.read_csv(os.path.join(M3_DIR, f"{tag}_benchmark_per_gene.csv"))
    pos = ev[ev["label"] == "POS"]
    neg = ev[ev["label"] == "NEG_REAL_LONG"]
    for thr in (10.0, 12.0, 14.0):
        p_call = pos["best_dna_score"] >= thr
        n_call = neg["best_dna_score"] >= thr
        tp = int(p_call.sum()); fn = len(pos) - tp
        fp = int(n_call.sum()); tn = len(neg) - fp
        etp = int((p_call & pos["best_dna_exact"].astype(bool)).sum())
        pwm_hi_rows.append({
            "tag": tag, "species": sp_nm, "order": ord_nm,
            "method": f"M2_DNA_PWM>={int(thr)}",
            "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "FPR_real_long_pct": round(100.0 * fp / max(fp + tn, 1), 2),
            "Precision_gene_pct": round(100.0 * tp / max(tp + fp, 1), 2),
            "Recall_gene_pct": round(100.0 * tp / max(tp + fn, 1), 2),
            "ExactCoord_Recall_pct": round(100.0 * etp / max(len(pos), 1), 2),
            "ExactCoord_Prec_pct": round(100.0 * etp / max(tp + fp, 1), 2),
        })
df_pwm_hi = pd.DataFrame(pwm_hi_rows)
df_pwm_hi.to_csv(os.path.join(RES, "m3_pwm_high_thresholds.csv"), index=False)
print("\n=== HIGH-STRINGENCY DNA PWM THRESHOLDS >=10 / >=12 / >=14 ===")
print(df_pwm_hi[["tag", "method", "FPR_real_long_pct", "Precision_gene_pct", "Recall_gene_pct", "ExactCoord_Prec_pct"]].to_string(index=False))

# ---------------------------------------------------------------------
# 4. PeptideAtlas MS-Detected-Only Median Lost AA Consistency
# ---------------------------------------------------------------------
pa_sum = pd.read_csv(os.path.join(RES, "m4_peptideatlas_summary.csv"))
med_ms_col = []
for _, r in pa_sum.iterrows():
    det = pd.read_csv(os.path.join(RES, f"m4_peptideatlas_{r['tag']}_detail.csv"))
    sub = det[det["n_ms_peptides"] > 0].copy()
    if r["subset"] == "MICRO_LE15_ALL":
        sub = sub[sub["cds1_len"] <= 15]
    elif r["subset"] == "MICRO_LE15_CPR":
        sub = sub[(sub["cds1_len"] <= 15) & (sub["is_cpr"].astype(bool))]
    elif r["subset"] == "MICRO_LE15_NONCPR":
        sub = sub[(sub["cds1_len"] <= 15) & (~sub["is_cpr"].astype(bool))]
    elif r["subset"] == "NORM_GT60_ALL":
        sub = sub[sub["cds1_len"] > 60]
    med_ms_col.append(round(float(sub["lost_aa"].median()), 1))
pa_sum["med_lost_aa_ms_detected"] = med_ms_col
pa_sum.to_csv(os.path.join(RES, "m4_peptideatlas_summary.csv"), index=False)
print("\n=== PEPTIDEATLAS DENOMINATOR-HARMONIZED SUMMARY ===")
print(pa_sum[["tag", "subset", "n_ms_detected", "pct_genes_lose_all_peps", "pct_ms_peps_lost", "med_lost_aa", "med_lost_aa_ms_detected"]].to_string(index=False))
