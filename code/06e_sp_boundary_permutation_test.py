#!/usr/bin/env python3
"""Signal-Peptide N|H Boundary Marginal-Preserving Permutation Null Test & 5'-MEI Audit:
1. 100,000-permutation marginal-preserving null test of Exon-1 length vs. Phobius
   signal-peptide N-region length coupling (controlling marginal distributions of
   ex1_aa and n_stop). Tests both mean(|ex1_aa - n_stop|) tightness and Spearman rho
   across all SP+ strata, saving full per-protein coordinates and summary CSVs.
2. Exact 5'-MEI ceiling count and full correlation audit (all 41 pairs & excl-BGI 34 pairs,
   including comp_busco_C_pct, delta_busco_C_pp, mei_composite, mei_gff, mei_clean)."""
import json
import os
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M1_CAN = os.path.join(ROOT, "data", "processed", "m1_canonical")
M4_DIR = os.path.join(ROOT, "data", "processed", "m4_downstream")
RES_DIR = os.path.join(ROOT, "results")


def extract_nhc(entry):
    if not entry or not entry.get("signal_peptide"):
        return None
    feats = {ft["label"]: (int(ft["start"]), int(ft["stop"])) for ft in entry.get("features", []) if "label" in ft}
    if "n" not in feats or "h" not in feats:
        return None
    n_s, n_e = feats["n"]
    h_s, h_e = feats["h"]
    cs = int(entry.get("cleavage_site") or h_e + 1)
    return n_s, n_e, h_s, h_e, cs


def run_sp_nh_permutation_null():
    with open(os.path.join(M4_DIR, "phobius_full_cache.json"), encoding="utf-8") as f:
        ph_cache = json.load(f)
    ab_df = pd.read_csv(os.path.join(RES_DIR, "m4_4order_ablation_phobius_detail.csv"))
    real_df = pd.read_csv(os.path.join(RES_DIR, "m4_real_pairs_phobius_detail.csv"))

    rows = []
    for _, r in ab_df[ab_df["ref_sp"] == True].iterrows():
        nhc = extract_nhc(ph_cache.get(r["ref_key"]))
        if not nhc:
            continue
        n_s, n_e, h_s, h_e, cs = nhc
        cds1_bp = int(r["cds1_len"])
        ex1_aa = cds1_bp / 3.0
        grp = "Micro15_CPR" if (cds1_bp <= 15 and bool(r["is_cpr"])) else ("Micro15_NonCPR" if cds1_bp <= 15 else "Control_gt60bp")
        rows.append({
            "dataset": "4order_ablation", "group": grp, "species": r["species"], "order": r["order"],
            "protein_id": r["protein_id"], "is_cpr": bool(r["is_cpr"]), "cds1_bp": cds1_bp,
            "ex1_aa": round(ex1_aa, 3), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
            "abs_dist_nh": round(abs(ex1_aa - n_e), 3),
        })

    tag_to_slug = {
        "dmel": ("dromela_1215", "Drosophila melanogaster", "Diptera"),
        "amel": ("apimell_4395", "Apis mellifera", "Hymenoptera"),
        "tcas": ("tricast_2335", "Tribolium castaneum", "Coleoptera"),
        "pcit": ("placitr_3065", "Planococcus citri", "Hemiptera"),
    }
    can_cds1_by_tag = {}
    for tg, (sl, spn, ordn) in tag_to_slug.items():
        cdf = pd.read_csv(os.path.join(M1_CAN, f"{sl}_canonical.csv"), usecols=["protein_id", "cds1_len"])
        can_cds1_by_tag[tg] = dict(zip(cdf["protein_id"], cdf["cds1_len"]))
    for k, entry in ph_cache.items():
        if not k.startswith("abl|") or "|NORM60|" not in k:
            continue
        _, tg, _, pid = k.split("|", 3)
        if tg not in can_cds1_by_tag or pid not in can_cds1_by_tag[tg]:
            continue
        nhc = extract_nhc(entry)
        if not nhc:
            continue
        n_s, n_e, h_s, h_e, cs = nhc
        cds1_bp = int(can_cds1_by_tag[tg][pid])
        ex1_aa = cds1_bp / 3.0
        _, spn, ordn = tag_to_slug[tg]
        rows.append({
            "dataset": "4order_ablation", "group": "Control_gt60bp", "species": spn, "order": ordn,
            "protein_id": pid, "is_cpr": None, "cds1_bp": cds1_bp,
            "ex1_aa": round(ex1_aa, 3), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
            "abs_dist_nh": round(abs(ex1_aa - n_e), 3),
        })

    seen_real = set()
    for _, r in real_df[real_df["ref_sp"] == True].iterrows():
        if r["ref_protein_id"] in seen_real:
            continue
        seen_real.add(r["ref_protein_id"])
        nhc = extract_nhc(ph_cache.get(r["ref_key"]))
        if not nhc:
            continue
        n_s, n_e, h_s, h_e, cs = nhc
        cds1_bp = int(r["ref_cds1_len"])
        ex1_aa = cds1_bp / 3.0
        rows.append({
            "dataset": "15pair_real_9orders", "group": "Micro15_Real_9orders", "species": r["species"], "order": r["order"],
            "protein_id": r["ref_protein_id"], "is_cpr": None, "cds1_bp": cds1_bp,
            "ex1_aa": round(ex1_aa, 3), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
            "abs_dist_nh": round(abs(ex1_aa - n_e), 3),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES_DIR, "m7_sp_nh_per_protein_detail.csv"), index=False)

    rng = np.random.default_rng(202604)
    n_perm = 100000
    perm_rows = []
    strata = [
        ("4order_ablation", "Micro15_CPR", df[(df["dataset"] == "4order_ablation") & (df["group"] == "Micro15_CPR")]),
        ("4order_ablation", "Micro15_NonCPR", df[(df["dataset"] == "4order_ablation") & (df["group"] == "Micro15_NonCPR")]),
        ("4order_ablation", "Micro15_ALL", df[(df["dataset"] == "4order_ablation") & (df["group"].isin(["Micro15_CPR", "Micro15_NonCPR"]))]),
        ("15pair_real_9orders", "Micro15_Real_9orders", df[df["group"] == "Micro15_Real_9orders"]),
        ("4order_ablation", "Control_gt60bp", df[df["group"] == "Control_gt60bp"]),
    ]
    for ds, grp, sub in strata:
        x = sub["ex1_aa"].to_numpy(dtype=float)
        y = sub["n_stop"].to_numpy(dtype=float)
        bp = sub["cds1_bp"].to_numpy(dtype=int)
        obs_mad = float(np.mean(np.abs(x - y)))
        obs_within2 = float(np.mean(np.abs(x - y) <= 2.0))
        obs_le_n = float(np.mean(bp <= 3 * y))
        rho, p_rho = spearmanr(x, y)

        null_mads = np.empty(n_perm, dtype=float)
        null_within2 = np.empty(n_perm, dtype=float)
        null_le_n = np.empty(n_perm, dtype=float)
        for i in range(n_perm):
            idx = rng.permutation(len(y))
            yp = y[idx]
            diff = np.abs(x - yp)
            null_mads[i] = np.mean(diff)
            null_within2[i] = np.mean(diff <= 2.0)
            null_le_n[i] = np.mean(bp <= 3 * yp)

        p_mad_tighter = float((np.sum(null_mads <= obs_mad + 1e-12) + 1) / (n_perm + 1))
        p_within2_higher = float((np.sum(null_within2 >= obs_within2 - 1e-12) + 1) / (n_perm + 1))
        p_len_higher = float((np.sum(null_le_n >= obs_le_n - 1e-12) + 1) / (n_perm + 1))
        perm_rows.append({
            "dataset": ds, "group": grp, "n_sp_proteins": len(sub),
            "obs_mean_abs_dist_aa": round(obs_mad, 4),
            "null_mean_abs_dist_aa": round(float(np.mean(null_mads)), 4),
            "delta_mad_obs_minus_null_aa": round(obs_mad - float(np.mean(null_mads)), 4),
            "perm_p_tighter_mad": round(p_mad_tighter, 6),
            "obs_pct_within_2aa": round(100.0 * obs_within2, 2),
            "null_pct_within_2aa": round(100.0 * float(np.mean(null_within2)), 2),
            "perm_p_within_2aa": round(p_within2_higher, 6),
            "obs_pct_le_nstop": round(100.0 * obs_le_n, 2),
            "null_pct_le_nstop": round(100.0 * float(np.mean(null_le_n)), 2),
            "perm_p_le_nstop": round(p_len_higher, 6),
            "spearman_rho": round(float(rho), 4),
            "spearman_p": float(p_rho),
            "n_permutations": n_perm,
        })

    pdf = pd.DataFrame(perm_rows)
    pdf.to_csv(os.path.join(RES_DIR, "m7_sp_nh_permutation_null.csv"), index=False)
    print(f"\n=== SP N|H MARGINAL-PRESERVING PERMUTATION NULL TEST ({n_perm:,} perms) ===")
    print(pdf[["group", "n_sp_proteins", "obs_mean_abs_dist_aa", "null_mean_abs_dist_aa", "perm_p_tighter_mad", "obs_pct_le_nstop", "null_pct_le_nstop", "spearman_rho", "spearman_p"]].to_string(index=False))


def audit_5mei_ceilings():
    m5 = pd.read_csv(os.path.join(RES_DIR, "m5_busco_41pairs_summary.csv"))
    print("\n=== 5'-MEI CEILING & CORRELATION AUDIT ===")
    for col in ("mei_gff", "mei_clean", "mei_cpr", "mei_composite"):
        n_ceil = int((m5[col] >= 0.999999).sum())
        r_all, p_all = spearmanr(m5[col], m5["fwd_micro15_dropped_pct"])
        sub = m5[m5["subgroup"] != "GenBank_BGI_7"]
        r_nb, p_nb = spearmanr(sub[col], sub["fwd_micro15_dropped_pct"])
        print(f"  {col:14s}: ceiling={n_ceil:2d}/41 | all41 rho={r_all:+.4f} (P={p_all:.2e}) | exclBGI34 rho={r_nb:+.4f} (P={p_nb:.2e})")


if __name__ == "__main__":
    run_sp_nh_permutation_null()
    audit_5mei_ceilings()
