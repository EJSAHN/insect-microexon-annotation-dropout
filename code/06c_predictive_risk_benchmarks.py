#!/usr/bin/env python3
"""Module 6: Out-of-Sample Dropout Risk Prediction & Cross-Paradigm Generalization.
Evaluates strict Leave-One-Order-Out (9-fold LOOO), Leave-One-Pair-Out (40-fold LOPO),
pair-level dropout prediction, and Zero-Shot Unseen Pipeline Transfer (BRAKER + exact
27,980-locus 4-order miniprot benchmark) using frozen per-locus tables and Pfam annotations."""
import gzip
import json
import os
import warnings
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, mean_absolute_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC_M2 = os.path.join(ROOT, "data", "processed", "m2_pairs")
M1_DIR = os.path.join(ROOT, "data", "processed", "m1_canonical")
PFAM_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
MP_DIR = os.path.join(ROOT, "data", "processed", "m2_miniprot")
RES_DIR = os.path.join(ROOT, "results")

with open(os.path.join(ROOT, "data", "raw", "download_manifest.json"), encoding="utf-8") as f:
    MANIFEST = json.load(f)
SP_BY_GCF = {s["gcf"]: s for s in MANIFEST["species"]}

ps = pd.read_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"))
sp_m1 = pd.read_csv(os.path.join(RES_DIR, "m1_species_microexon_summary.csv")).set_index("slug")

# Load CPR PF00379 protein sets per slug from frozen hmmsearch domtblout
cpr_by_slug = {}
for slug in sp_m1.index:
    p = os.path.join(PFAM_DIR, f"{slug}_pfam20.domtblout")
    cpr_set = set()
    if os.path.exists(p):
        with open(p, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 5 and parts[4].startswith("PF00379"):
                    cpr_set.add(parts[0])
    cpr_by_slug[slug] = cpr_set

# Load all 41 matched per-locus tables
frames = []
for _, row in ps.iterrows():
    fp = os.path.join(PROC_M2, f"{row['pair_id']}_fwd.csv")
    d = pd.read_csv(fp)
    d = d[(d["matched"]) & (d["ref_starts_m"])].copy()
    subgrp = (
        "GenBank_BGI_7" if row["comparator_provider"] == "BGI"
        else ("GenBank_NonBGI_14" if row["comparator_class"] == "GenBank_Community"
              else ("Ensembl_Rapid_BRAKER_1" if row["comparator_class"] == "Ensembl_Rapid_BRAKER"
                    else "Ensembl_Rapid_GeneBuild_19"))
    )
    d["pair_id"] = row["pair_id"]
    d["slug"] = row["slug"]
    d["species"] = row["species"]
    d["order"] = row["order"]
    d["subgroup"] = subgrp
    cpr_set = cpr_by_slug.get(row["slug"], set())
    d["is_cpr"] = d["ref_protein_id"].isin(cpr_set).astype(int)
    frames.append(d)

full = pd.concat(frames, ignore_index=True)

# Feature engineering (strictly pre-annotation structural features + pipeline paradigm)
full["y"] = full["dropped"].astype(int)
full["is_micro15"] = (full["ref_cds1_len"] <= 15).astype(float)
full["is_short16_30"] = ((full["ref_cds1_len"] > 15) & (full["ref_cds1_len"] <= 30)).astype(float)
full["log10_cds1"] = np.log10(np.maximum(full["ref_cds1_len"].astype(float), 1.0))
full["log10_intron1"] = np.log10(np.maximum(full["ref_intron1_len"].astype(float), 1.0))
full["no_5utr_in_ref"] = (~full["ref_has_any_5utr"].astype(bool)).astype(float)
full["has_up_utr_exon"] = full["ref_has_5utr_up"].astype(float)
full["phase_0"] = ((full["ref_cds1_len"] % 3) == 0).astype(float)
full["is_nonbgi"] = (full["subgroup"] == "GenBank_NonBGI_14").astype(float)
full["is_bgi"] = (full["subgroup"] == "GenBank_BGI_7").astype(float)
full["utr_x_nonbgi"] = full["no_5utr_in_ref"] * full["is_nonbgi"]
full["utr_x_bgi"] = full["no_5utr_in_ref"] * full["is_bgi"]

STRUCT_COLS = [
    "log10_cds1", "is_micro15", "is_short16_30", "log10_intron1",
    "no_5utr_in_ref", "has_up_utr_exon", "phase_0", "is_cpr",
]
FULL_COLS = STRUCT_COLS + ["is_nonbgi", "is_bgi", "utr_x_nonbgi", "utr_x_bgi"]

df40 = full[full["subgroup"] != "Ensembl_Rapid_BRAKER_1"].copy().reset_index(drop=True)
df_brk = full[full["subgroup"] == "Ensembl_Rapid_BRAKER_1"].copy().reset_index(drop=True)

def make_lr():
    return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=500))])

def make_hgb():
    return HistGradientBoostingClassifier(max_depth=5, max_iter=150, learning_rate=0.08, random_state=202604)

def eval_preds(y_true, y_prob):
    return {
        "auroc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "auprc": round(float(average_precision_score(y_true, y_prob)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob)), 4),
        "base_rate": round(float(np.mean(y_true)), 4),
    }

# 1. Strict 9-fold Leave-One-Order-Out (LOOO) on df40
orders = sorted(df40["order"].unique())
oof_struct_lr = np.zeros(len(df40))
oof_full_lr = np.zeros(len(df40))
oof_full_hgb = np.zeros(len(df40))

order_rows = []
for ord_name in orders:
    tr = df40["order"] != ord_name
    te = df40["order"] == ord_name
    y_tr, y_te = df40.loc[tr, "y"].values, df40.loc[te, "y"].values

    p_s = make_lr().fit(df40.loc[tr, STRUCT_COLS].values, y_tr).predict_proba(df40.loc[te, STRUCT_COLS].values)[:, 1]
    p_f = make_lr().fit(df40.loc[tr, FULL_COLS].values, y_tr).predict_proba(df40.loc[te, FULL_COLS].values)[:, 1]
    p_h = make_hgb().fit(df40.loc[tr, FULL_COLS].values, y_tr).predict_proba(df40.loc[te, FULL_COLS].values)[:, 1]
    oof_struct_lr[te] = p_s
    oof_full_lr[te] = p_f
    oof_full_hgb[te] = p_h

    mic_mask = df40.loc[te, "is_micro15"].values == 1.0
    order_rows.append({
        "held_out_order": ord_name,
        "n_pairs": int(df40.loc[te, "pair_id"].nunique()),
        "n_loci": int(te.sum()),
        "n_micro15": int(mic_mask.sum()),
        "dropout_rate_all": round(float(y_te.mean()), 4),
        "dropout_rate_micro15": round(float(y_te[mic_mask].mean()), 4),
        "auroc_struct_lr_all": round(float(roc_auc_score(y_te, p_s)), 4),
        "auroc_full_lr_all": round(float(roc_auc_score(y_te, p_f)), 4),
        "auroc_full_hgb_all": round(float(roc_auc_score(y_te, p_h)), 4),
        "auroc_struct_lr_micro15": round(float(roc_auc_score(y_te[mic_mask], p_s[mic_mask])), 4),
        "auroc_full_lr_micro15": round(float(roc_auc_score(y_te[mic_mask], p_f[mic_mask])), 4),
        "auroc_full_hgb_micro15": round(float(roc_auc_score(y_te[mic_mask], p_h[mic_mask])), 4),
    })

df_ord = pd.DataFrame(order_rows)
df_ord.to_csv(os.path.join(RES_DIR, "m6_predictive_looo_by_order.csv"), index=False)

# 2. Strict 40-fold Leave-One-Pair-Out (LOPO) on df40
oof_lopo_lr = np.zeros(len(df40))
oof_lopo_struct = np.zeros(len(df40))
for pid in df40["pair_id"].unique():
    tr = df40["pair_id"] != pid
    te = df40["pair_id"] == pid
    y_tr = df40.loc[tr, "y"].values
    oof_lopo_struct[te] = make_lr().fit(df40.loc[tr, STRUCT_COLS].values, y_tr).predict_proba(df40.loc[te, STRUCT_COLS].values)[:, 1]
    oof_lopo_lr[te] = make_lr().fit(df40.loc[tr, FULL_COLS].values, y_tr).predict_proba(df40.loc[te, FULL_COLS].values)[:, 1]

# 3. Zero-Shot Transfer to Completely Unseen BRAKER Paradigm (Cydia amplana)
m_s_40 = make_lr().fit(df40[STRUCT_COLS].values, df40["y"].values)
m_h_s40 = make_hgb().fit(df40[STRUCT_COLS].values, df40["y"].values)
p_brk_lr = m_s_40.predict_proba(df_brk[STRUCT_COLS].values)[:, 1]
p_brk_hgb = m_h_s40.predict_proba(df_brk[STRUCT_COLS].values)[:, 1]

# 4. Zero-Shot Transfer to EXACT 27,980-locus 4-Order miniprot Benchmark (same match rule as 04b)
def parse_miniprot_gff(path):
    tx_cds = defaultdict(list)
    tx_meta = {}
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            chrom, _, ftype, s_s, e_s, sc, st, _, attrs_s = p
            attrs = dict(x.split("=", 1) for x in attrs_s.split(";") if "=" in x)
            if ftype == "mRNA":
                tx_meta[attrs.get("ID", "")] = (chrom, st, float(sc) if sc != "." else 0.0)
            elif ftype == "CDS":
                tid = attrs.get("Parent", "")
                if tid:
                    tx_cds[tid].append((int(s_s), int(e_s)))
    by_cs = defaultdict(list)
    for tid, cds in tx_cds.items():
        if tid not in tx_meta:
            continue
        chrom, st, sc = tx_meta[tid]
        cds_s = sorted(cds, key=lambda x: (x[0], x[1])) if st == "+" else sorted(cds, key=lambda x: (-x[1], -x[0]))
        gmin = min(x[0] for x in cds_s); gmax = max(x[1] for x in cds_s)
        tot = sum(e - s + 1 for s, e in cds_s)
        by_cs[(chrom, st)].append((gmin, gmax, tid, cds_s, tot, sc))
    for k in by_cs:
        by_cs[k].sort()
    return by_cs

def overlap_bp(a, b):
    a = sorted(a); b = sorted(b)
    i = j = tot = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0]); hi = min(a[i][1], b[j][1])
        if lo <= hi:
            tot += (hi - lo + 1)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot

TARGETS = [
    ("dmel", "GCF_000001215.4"),
    ("amel", "GCF_003254395.2"),
    ("tcas", "GCF_000002335.3"),
    ("pcit", "GCF_950023065.1"),
]
mp_loci = []
for tag, gcf in TARGETS:
    sp = SP_BY_GCF[gcf]
    gff_mp = os.path.join(MP_DIR, f"{tag}_miniprot.gff")
    if not os.path.exists(gff_mp):
        gff_mp = os.path.join(ROOT, "pilot", "results_q2", "tcas_miniprot_homology.gff")
    if not os.path.exists(gff_mp):
        continue
    mp_idx = parse_miniprot_gff(gff_mp)
    tx_cds = defaultdict(list)
    with gzip.open(sp["files"]["refseq_gff"]["path"], "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "CDS": continue
            attrs = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            for par in attrs.get("Parent", "").split(","):
                if par:
                    tx_cds[par].append((int(p[3]), int(p[4])))
    df_rs = pd.read_csv(os.path.join(M1_DIR, f"{sp['slug']}_canonical.csv"))
    df_rs = df_rs[(~df_rs["is_partial"]) & (df_rs["n_cds"] >= 2) & (df_rs["intron1_len"] >= 20)].copy()
    cpr_set = cpr_by_slug.get(sp["slug"], set())
    for _, r in df_rs.iterrows():
        tid = r["tx_id"]; chrom = r["chrom"]; st = r["strand"]
        cds_raw = sorted(set(tx_cds.get(tid, [])))
        if len(cds_raw) < 2: continue
        cds = cds_raw if st == "+" else sorted(cds_raw, key=lambda x: (-x[1], -x[0]))
        c0, c1 = cds[0], cds[1]
        c2p = cds[1:]; len2p = sum(e - s + 1 for s, e in c2p)
        rmin = min(s for s, _ in c2p); rmax = max(e for _, e in c2p)
        matches = []
        for gmin, gmax, mtid, mcds, mtot, msc in mp_idx.get((chrom, st), []):
            if gmax < rmin: continue
            if gmin > rmax: break
            if overlap_bp(c2p, mcds) >= 0.5 * min(len2p, mtot):
                matches.append(mcds)
        if not matches:
            continue
        rec_any = False
        for mcds in matches:
            if st == "+":
                if (mcds[0] == c0 and len(mcds) >= 2 and mcds[1][0] == c1[0]) or any(mcds[i][0] == c1[0] and i >= 1 for i in range(len(mcds))):
                    rec_any = True; break
            else:
                if (mcds[0] == c0 and len(mcds) >= 2 and mcds[1][1] == c1[1]) or any(mcds[i][1] == c1[1] and i >= 1 for i in range(len(mcds))):
                    rec_any = True; break
        l1 = int(r["cds1_len"])
        mp_loci.append({
            "tag": tag, "order": sp["order"], "ref_cds1_len": l1,
            "is_micro15": float(l1 <= 15), "is_short16_30": float(15 < l1 <= 30),
            "log10_cds1": np.log10(max(float(l1), 1.0)),
            "log10_intron1": np.log10(max(float(r["intron1_len"]), 1.0)),
            "no_5utr_in_ref": float(not bool(r["has_any_5utr"])),
            "has_up_utr_exon": float(int(r["n_upstream_utr_exons"]) > 0),
            "phase_0": float((l1 % 3) == 0),
            "is_cpr": float(r["protein_id"] in cpr_set),
            "y": 0 if rec_any else 1,
        })

mp_df = pd.DataFrame(mp_loci)
p_mp_lr = m_s_40.predict_proba(mp_df[STRUCT_COLS].values)[:, 1]
p_mp_hgb = m_h_s40.predict_proba(mp_df[STRUCT_COLS].values)[:, 1]
# Also CDS+Intron-only zero-shot for UTR-blind homology aligner
CDS_INT_COLS = ["log10_cds1", "is_micro15", "is_short16_30", "log10_intron1", "phase_0", "is_cpr"]
p_mp_cds = make_lr().fit(df40[CDS_INT_COLS].values, df40["y"].values).predict_proba(mp_df[CDS_INT_COLS].values)[:, 1]
print(f"EXACT miniprot loci matched={len(mp_df):,}, micro15={int(mp_df['is_micro15'].sum()):,}, "
      f"micro15_drop={100*mp_df.loc[mp_df['is_micro15']==1,'y'].mean():.2f}%")

# 5. Pair-Level LOPO Prediction (40 pairs: predict genome-wide 1-15 bp dropout % from genome metadata + pipeline class)
p40 = ps[ps["comparator_class"] != "Ensembl_Rapid_BRAKER"].copy().reset_index(drop=True)
p40["log10_genome_mb"] = np.log10(p40["slug"].map(sp_m1["genome_mb"]).astype(float))
p40["log10_med_intron1"] = np.log10(p40["slug"].map(sp_m1["med_intron1_micro15"]).astype(float))
p40["ref_pct_5utr"] = p40["slug"].map(sp_m1["pct_5utr_micro15"]).astype(float)
p40["is_nonbgi"] = ((p40["comparator_class"] == "GenBank_Community") & (p40["comparator_provider"] != "BGI")).astype(float)
p40["is_bgi"] = (p40["comparator_provider"] == "BGI").astype(float)
X_pair = p40[["log10_genome_mb", "log10_med_intron1", "ref_pct_5utr", "is_nonbgi", "is_bgi"]].values
y_pair = p40["fwd_micro15_dropped_pct"].values
yhat_pair = np.zeros(len(p40))
for i in range(len(p40)):
    mask = np.arange(len(p40)) != i
    reg = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=1.0))]).fit(X_pair[mask], y_pair[mask])
    yhat_pair[i] = float(np.clip(reg.predict(X_pair[i:i+1])[0], 0.0, 100.0))
pair_rho, pair_p = spearmanr(y_pair, yhat_pair)
pair_r2 = r2_score(y_pair, yhat_pair)
pair_mae = mean_absolute_error(y_pair, yhat_pair)
print(f"Pair-level LOPO (n=40): Spearman rho={pair_rho:.4f} (P={pair_p:.2e}), R2={pair_r2:.4f}, MAE={pair_mae:.2f} pp")
p40["pred_micro15_dropped_pct_lopo"] = np.round(yhat_pair, 2)
p40[["pair_id", "species", "order", "comparator_class", "comparator_provider",
     "fwd_micro15_dropped_pct", "pred_micro15_dropped_pct_lopo"]].to_csv(
    os.path.join(RES_DIR, "m6_pair_level_lopo_predictions.csv"), index=False
)

# Summary CSV
y40 = df40["y"].values
m40 = df40["is_micro15"].values == 1.0
y_brk = df_brk["y"].values
m_brk = df_brk["is_micro15"].values == 1.0
y_mp = mp_df["y"].values

summary_rows = []
def add_sum(protocol, subset, model_name, y_t, y_p, n_groups):
    e = eval_preds(y_t, y_p)
    summary_rows.append({
        "protocol": protocol, "subset": subset, "model": model_name,
        "n_loci": int(len(y_t)), "n_eval_groups": int(n_groups),
        "dropout_rate": e["base_rate"], "auroc": e["auroc"],
        "auprc": e["auprc"], "brier": e["brier"],
    })

add_sum("LOOO_9orders_40pairs", "ALL_loci", "Structural_LR", y40, oof_struct_lr, 9)
add_sum("LOOO_9orders_40pairs", "ALL_loci", "Full_LR_with_Interaction", y40, oof_full_lr, 9)
add_sum("LOOO_9orders_40pairs", "ALL_loci", "Full_HistGB_Nonlinear", y40, oof_full_hgb, 9)
add_sum("LOOO_9orders_40pairs", "Micro15_only", "Structural_LR", y40[m40], oof_struct_lr[m40], 9)
add_sum("LOOO_9orders_40pairs", "Micro15_only", "Full_LR_with_Interaction", y40[m40], oof_full_lr[m40], 9)
add_sum("LOOO_9orders_40pairs", "Micro15_only", "Full_HistGB_Nonlinear", y40[m40], oof_full_hgb[m40], 9)

add_sum("LOPO_40pairs", "ALL_loci", "Structural_LR", y40, oof_lopo_struct, 40)
add_sum("LOPO_40pairs", "ALL_loci", "Full_LR_with_Interaction", y40, oof_lopo_lr, 40)
add_sum("LOPO_40pairs", "Micro15_only", "Structural_LR", y40[m40], oof_lopo_struct[m40], 40)
add_sum("LOPO_40pairs", "Micro15_only", "Full_LR_with_Interaction", y40[m40], oof_lopo_lr[m40], 40)

add_sum("ZeroShot_Unseen_BRAKER", "ALL_loci", "Structural_LR_from_40pairs", y_brk, p_brk_lr, 1)
add_sum("ZeroShot_Unseen_BRAKER", "ALL_loci", "Structural_HistGB_from_40pairs", y_brk, p_brk_hgb, 1)
add_sum("ZeroShot_Unseen_BRAKER", "Micro15_only", "Structural_LR_from_40pairs", y_brk[m_brk], p_brk_lr[m_brk], 1)
add_sum("ZeroShot_Unseen_BRAKER", "Micro15_only", "Structural_HistGB_from_40pairs", y_brk[m_brk], p_brk_hgb[m_brk], 1)

add_sum("ZeroShot_Unseen_miniprot_4orders", "ALL_loci", "Structural_LR_from_40pairs", y_mp, p_mp_lr, 4)
add_sum("ZeroShot_Unseen_miniprot_4orders", "ALL_loci", "CDS_Intron_Only_LR_from_40pairs", y_mp, p_mp_cds, 4)
add_sum("ZeroShot_Unseen_miniprot_4orders", "ALL_loci", "Structural_HistGB_from_40pairs", y_mp, p_mp_hgb, 4)

df_sum = pd.DataFrame(summary_rows)
df_sum.to_csv(os.path.join(RES_DIR, "m6_predictive_cv_summary.csv"), index=False)

# Curator Triage Lift (both LOOO and LOPO)
lift_rows = []
for scope_name, mask_arr, score_name, probs in [
    ("ALL_loci_LOOO", np.ones(len(df40), dtype=bool), "Full_LR", oof_full_lr),
    ("ALL_loci_LOPO", np.ones(len(df40), dtype=bool), "Full_LR", oof_lopo_lr),
    ("Micro15_only_LOOO", m40, "Full_LR", oof_full_lr),
    ("Micro15_only_LOPO", m40, "Full_LR", oof_lopo_lr),
    ("ZeroShot_BRAKER_ALL", np.ones(len(df_brk), dtype=bool), "Structural_LR", p_brk_lr),
    ("ZeroShot_BRAKER_Micro15", m_brk, "Structural_LR", p_brk_lr),
]:
    yt = (y_brk if "BRAKER" in scope_name else y40)[mask_arr]
    yp = probs[mask_arr]
    yt_sorted = yt[np.argsort(-yp)]
    tot_pos = int(yt.sum())
    n_tot = len(yt)
    for top_pct in [5, 10, 20, 30, 50]:
        k = max(1, int(round(n_tot * top_pct / 100.0)))
        cap = int(yt_sorted[:k].sum())
        cap_pct = 100.0 * cap / tot_pos
        lift_rows.append({
            "scope": scope_name, "model": score_name, "top_pct_audited": top_pct,
            "n_audited": k, "n_dropouts_captured": cap, "total_dropouts": tot_pos,
            "recall_captured_pct": round(cap_pct, 2),
            "precision_in_top_pct": round(100.0 * cap / k, 2),
            "enrichment_lift": round(cap_pct / top_pct, 2),
        })
df_lift = pd.DataFrame(lift_rows)
df_lift.to_csv(os.path.join(RES_DIR, "m6_curator_triage_lift.csv"), index=False)

# Export compact OOF prediction & fold-assignment replay table with stable locus_id & fold keys
oof_replay = pd.DataFrame({
    "locus_id": df40["pair_id"].astype(str) + "|" + df40["ref_gene_id"].astype(str),
    "ref_gene_id": df40["ref_gene_id"].astype(str),
    "pair_id": df40["pair_id"],
    "order": df40["order"],
    "fold_lopo": df40["pair_id"],
    "fold_looo": df40["order"],
    "subgroup": df40["subgroup"],
    "y": y40.astype(int),
    "is_micro15": m40.astype(int),
    "is_cpr": df40["is_cpr"].astype(int),
    "oof_lopo_struct": np.round(oof_lopo_struct, 5),
    "oof_lopo_lr": np.round(oof_lopo_lr, 5),
    "oof_looo_struct": np.round(oof_struct_lr, 5),
    "oof_looo_lr": np.round(oof_full_lr, 5),
    "oof_looo_hgb": np.round(oof_full_hgb, 5),
})
oof_replay.to_csv(os.path.join(RES_DIR, "m6_oof_predictions_replay.csv.gz"), index=False, compression="gzip")
print(f"Exported compact M6 OOF replay table: m6_oof_predictions_replay.csv.gz ({len(oof_replay):,} loci)")

print("\n=== UPDATED PREDICTIVE CV SUMMARY ===")
print(df_sum.to_string(index=False))
print("\n=== LOPO & LOOO TRIAGE LIFT (Top 10% & 20%) ===")
print(df_lift[df_lift["top_pct_audited"].isin([10, 20])].to_string(index=False))
