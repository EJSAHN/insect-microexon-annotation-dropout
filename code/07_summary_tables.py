#!/usr/bin/env python3
"""Generate concise, strictly reproducible summary tables for Sheets S49-S51 directly from
frozen results/*.csv, results/m2_matched_loci_replay.csv.gz, and archived official compleasm
protein-mode full_table.tsv files:
  - results/m5_marker_linkage_and_mei_ranks.csv (Sheet S49)
  - results/m2_utr_intron1_burden_summary.csv   (Sheet S50)
  - results/m4_truncation_methionine_strata.csv (Sheet S51)
Requires zero external binaries or raw genome downloads; also runnable inside analysis-replay."""
import os
import re

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FT_DIR = os.path.join(RES, "compleasm_official_full_tables")


def strip_ver(pid):
    if pd.isna(pid):
        return ""
    return re.sub(r"\.\d+$", "", str(pid).strip())


def require_flags(frame, *fields):
    for key in fields:
        if frame[key].dtype != bool or frame[key].isna().any():
            raise ValueError(f"Expected nonmissing Boolean values for {key}")


def build_s49_marker_linkage():
    det = pd.read_csv(os.path.join(RES, "m5_dropped_orthologs_detail.csv"))
    d188 = pd.read_csv(os.path.join(RES, "m5_official_compleasm_gene_level_detail_188.csv"))
    rp = pd.read_csv(os.path.join(RES, "m4_real_pairs_phobius_detail.csv"))
    m5 = pd.read_csv(os.path.join(RES, "m5_busco_41pairs_summary.csv"))

    rows = []
    require_flags(det, "still_complete")
    require_flags(d188, "python_complete", "compleasm_complete")
    require_flags(rp, "ref_sp", "comp_sp", "ref_ok", "comp_ok")
    if not rp[["ref_ok", "comp_ok"]].all().all():
        raise ValueError("Unresolved Phobius calls in real pairs")
    keys = ["pair_id", "ref_protein_id"]
    if any(frame.duplicated(keys).any() for frame in (det, d188, rp)):
        raise ValueError("Expected one record per reference protein and comparison")
    if (len(d188) != 188 or d188["proteome_tag"].nunique() != 5
            or not m5["pair_id"].is_unique or not set(det.pair_id) <= set(m5.pair_id)):
        raise ValueError("Unexpected S49 comparison set")
    # Match the independent calibration subset to the custom classifier ledger.
    detail = det[det.pair_id.isin(d188.pair_id)]
    pairs = detail.merge(d188, on=keys + ["busco_id", "comp_protein_id", "ref_cds1_len"],
                         how="outer", validate="one_to_one", indicator=True)
    if not (pairs["_merge"].eq("both").all()
            and pairs["still_complete"].eq(pairs["python_complete"]).all()
            and pairs["fate"].eq(pairs["dropout_fate"]).all()):
        raise ValueError("Inconsistent calibration subset or locus identity")
    # 1. Custom classifier marker unit counts (locus records vs unique pair x marker groups; all vs excl-BGI)
    n_loc = len(det)
    c_loc = int(det["still_complete"].astype(bool).sum())
    rows.append({
        "section": "custom_marker_units", "metric": "all_41_pairs_locus_records",
        "numerator": c_loc, "denominator": n_loc,
        "pct_or_value": round(100.0 * c_loc / n_loc, 2), "notes": "RefSeq Complete markers linked to dropped 1-15 bp loci",
    })
    dedup_all = det.groupby(["pair_id", "busco_id"], as_index=False)["still_complete"].any()
    rows.append({
        "section": "custom_marker_units", "metric": "all_41_pairs_unique_pair_x_marker",
        "numerator": int(dedup_all["still_complete"].sum()), "denominator": len(dedup_all),
        "pct_or_value": round(100.0 * dedup_all["still_complete"].mean(), 2), "notes": "One count per assembly pair x marker group",
    })
    det_nb = det[det["subgroup"] != "GenBank_BGI_7"]
    rows.append({
        "section": "custom_marker_units", "metric": "excl_BGI_34_pairs_locus_records",
        "numerator": int(det_nb["still_complete"].astype(bool).sum()), "denominator": len(det_nb),
        "pct_or_value": round(100.0 * det_nb["still_complete"].astype(bool).mean(), 2), "notes": "Excluding 7 BGI UTR-less comparisons",
    })

    # 2. Official compleasm 5-proteome protein-ID linkage directly from raw full_table.tsv files
    ft_hits = {}
    for fn in sorted(os.listdir(FT_DIR)):
        if not fn.endswith("_full_table.tsv"):
            continue
        tag = fn[:-len("_full_table.tsv")]
        by_bid = {}
        with open(os.path.join(FT_DIR, fn), encoding="utf-8") as fh:
            for ln in fh:
                if ln.startswith("#") or not ln.strip():
                    continue
                ps = ln.rstrip("\n").split("\t")
                if len(ps) < 2:
                    continue
                bid = ps[0].split("at")[0]
                st = ps[1]
                gene_id = ps[2].strip() if len(ps) > 2 else ""
                by_bid.setdefault(bid, []).append((st, gene_id))
        ft_hits[tag] = by_bid

    n_188 = len(d188)
    n_agree = int((d188["python_complete"].astype(bool) == d188["compleasm_complete"].astype(bool)).sum())
    n_comp = int(d188["compleasm_complete"].astype(bool).sum())
    dedup_188 = d188.groupby(["pair_id", "busco_id"], as_index=False)["compleasm_complete"].any()

    n_single_exact = n_single_ver = n_multi_norm = n_other_id = 0
    n_lit_any = n_norm_any = 0
    n_nb_comp = n_nb_norm = n_nb_single = 0
    pair_to_subgrp = dict(zip(m5["pair_id"], m5["subgroup"]))
    for _, r in d188.iterrows():
        bid = str(r["busco_id"]).split("at")[0]
        records = ft_hits[r["proteome_tag"]].get(bid, [])
        seqs = r["compleasm_matched_seqs"]
        archived = [] if pd.isna(seqs) else str(seqs).split(";")
        if ({status for status, _ in records} != {r["compleasm_status"]}
                or sorted(g for _, g in records if g) != sorted(archived)
                or bool(r["compleasm_complete"]) != (r["compleasm_status"] in ("Single", "Duplicated"))):
            raise ValueError(f"Official table mismatch for {r['proteome_tag']} / {bid}")
        if not r["compleasm_complete"]:
            continue
        cid = str(r["comp_protein_id"]).strip()
        cid_nv = strip_ver(cid)
        hits = [(st, g) for st, g in ft_hits[r["proteome_tag"]].get(bid, []) if st in ("Single", "Duplicated")]
        hit_ids = [g for _, g in hits]
        hit_nvs = [strip_ver(g) for g in hit_ids]
        is_single = (len(hits) == 1 and hits[0][0] == "Single")
        lit_match = cid in hit_ids
        norm_match = cid_nv in hit_nvs
        if lit_match:
            n_lit_any += 1
        if norm_match:
            n_norm_any += 1
        if is_single and lit_match:
            n_single_exact += 1
        elif is_single and norm_match:
            n_single_ver += 1
        elif norm_match:
            n_multi_norm += 1
        else:
            n_other_id += 1

        if pair_to_subgrp.get(r["pair_id"], "") != "GenBank_BGI_7":
            n_nb_comp += 1
            if norm_match:
                n_nb_norm += 1
                if is_single:
                    n_nb_single += 1

    assert n_single_exact + n_single_ver + n_multi_norm + n_other_id == n_comp

    for mname, num, den, note in [
        ("official_compleasm_binary_agreement", n_agree, n_188, "Binary Complete agreement across 5 calibrated comparator proteomes"),
        ("official_compleasm_complete_locus_records", n_comp, n_188, "Official compleasm Complete calls among 188 locus records"),
        ("official_compleasm_complete_unique_pair_x_marker", int(dedup_188["compleasm_complete"].sum()), len(dedup_188), "Unique pair x marker groups"),
        ("official_complete_single_exact_id", n_single_exact, n_comp, "Single hit with exact literal comparator protein ID"),
        ("official_complete_single_version_norm_only", n_single_ver, n_comp, "Single hit matching after stripping terminal .digits version suffix"),
        ("official_complete_single_total_norm", n_single_exact + n_single_ver, n_comp, "Single hit matching literally or after version normalization"),
        ("official_complete_multi_hit_norm", n_multi_norm, n_comp, "Multiple hits including version-normalized comparator protein ID"),
        ("official_complete_other_id_only", n_other_id, n_comp, "Complete call supplied only by non-matching protein ID(s)"),
        ("official_complete_literal_id_any", n_lit_any, n_comp, "Single + multi hits matching exact literal comparator protein ID"),
        ("official_complete_norm_id_any", n_norm_any, n_comp, "Single + multi hits matching after version normalization"),
        ("official_complete_excl_BGI_norm_id", n_nb_norm, n_nb_comp, "Non-BGI Complete calls matching comparator ID (version-normalized)"),
        ("official_complete_excl_BGI_single_norm", n_nb_single, n_nb_comp, "Non-BGI Single hits matching comparator ID (version-normalized)"),
    ]:
        rows.append({
            "section": "official_compleasm_id_linkage", "metric": mname,
            "numerator": num, "denominator": den,
            "pct_or_value": round(100.0 * num / max(den, 1), 2), "notes": note,
        })

    # 3. Marker x Phobius real-pair overlap (same assembly pair, ref/comp protein ID, ref_cds1_len, fate)
    rp_drop = rp[rp["group"] == "DROPPED_MICRO15"].copy()
    ov = det.merge(
        rp_drop,
        on=["pair_id", "ref_protein_id", "comp_protein_id", "ref_cds1_len", "fate"],
        how="inner", validate="one_to_one",
    )
    if len(ov) != len(det.merge(rp_drop, on=keys, how="inner", validate="one_to_one")):
        raise ValueError("Phobius and marker overlap disagrees on comparator, length, or fate")
    ov_sp = ov[ov["ref_sp"].astype(bool)]
    ov_sp_comp = ov_sp[ov_sp["still_complete"].astype(bool)]
    ov_sp_lost = ov_sp_comp[~ov_sp_comp["comp_sp"].astype(bool)]
    cyd_ex = ov_sp_lost[ov_sp_lost["ref_protein_id"] == "XP_063372604.1"]
    if len(cyd_ex) != 1:
        raise ValueError("Cydia example missing or ambiguous")
    cr = cyd_ex.iloc[0]
    ex = d188[(d188.pair_id == cr.pair_id) & (d188.ref_protein_id == cr.ref_protein_id)]
    if (len(ex) != 1 or ex.iloc[0].compleasm_status != "Single"
            or strip_ver(ex.iloc[0].compleasm_matched_seqs) != strip_ver(cr.comp_protein_id)):
        raise ValueError("Cydia example lacks a version-normalized single hit")
    cyd_note = (
        f"Cydia amplana {cr['ref_protein_id']} ({int(cr['ref_cds1_len'])} bp, {int(cr['ref_len'])} aa, "
        f"CS={int(cr['ref_cs'])}) vs {cr['comp_protein_id']} ({int(cr['comp_len'])} aa, SP=False), "
        f"marker {cr['busco_id']} Single hit {ex.iloc[0].compleasm_matched_seqs} after version normalization"
    )
    for mname, num, den, note in [
        ("marker_x_phobius_overlap_all", int(ov["still_complete"].astype(bool).sum()), len(ov), "Complete calls among discrepant loci present in both marker and Phobius tables"),
        ("marker_x_phobius_ref_sp_complete", len(ov_sp_comp), len(ov_sp), "RefSeq SP+ overlapping loci scored Complete in comparator"),
        ("marker_x_phobius_ref_sp_complete_and_lost", len(ov_sp_lost), len(ov_sp_comp), cyd_note),
    ]:
        rows.append({
            "section": "marker_phobius_overlap", "metric": mname,
            "numerator": num, "denominator": den,
            "pct_or_value": round(100.0 * num / max(den, 1), 2), "notes": note,
        })

    # 4. Exploratory non-BGI 10-build review budget (34 non-BGI comparisons)
    nb = m5[m5["subgroup"] != "GenBank_BGI_7"].copy()
    top10_true = set(nb.sort_values(["fwd_micro15_dropped_pct", "pair_id"], ascending=[False, True]).head(10)["pair_id"])
    low10_mei = set(nb.sort_values(["mei_composite", "pair_id"], ascending=[True, True]).head(10)["pair_id"])
    low10_gff = set(nb.sort_values(["mei_gff", "pair_id"], ascending=[True, True]).head(10)["pair_id"])
    low10_cpr = set(nb.sort_values(["comp_cpr_m15_pct", "pair_id"], ascending=[True, True]).head(10)["pair_id"])
    # Completeness has an exact tie at rank 10 (95.03% across two builds): report both min & max hits
    nb_c_sorted = nb.sort_values("comp_busco_C_pct", ascending=True)
    cutoff_c = float(nb_c_sorted.iloc[9]["comp_busco_C_pct"])
    strict_low_c = set(nb_c_sorted[nb_c_sorted["comp_busco_C_pct"] < cutoff_c]["pair_id"])
    tied_c = list(nb_c_sorted[nb_c_sorted["comp_busco_C_pct"] == cutoff_c]["pair_id"])
    rem_k = 10 - len(strict_low_c)
    from itertools import combinations
    c_hits = [len((strict_low_c | set(comb)) & top10_true) for comb in combinations(tied_c, rem_k)]
    c_ov_mei = [len((strict_low_c | set(comb)) & low10_mei) for comb in combinations(tied_c, rem_k)]
    for mname, num, den, note in [
        ("nonBGI34_top10_caught_by_5MEI_composite", len(low10_mei & top10_true), 10, "Lowest 10 of 34 non-BGI builds by 5'-MEI composite"),
        ("nonBGI34_top10_caught_by_5MEI_gff", len(low10_gff & top10_true), 10, "Lowest 10 of 34 non-BGI builds by 5'-MEI_gff"),
        ("nonBGI34_top10_caught_by_5MEI_cpr", len(low10_cpr & top10_true), 10, "Lowest 10 of 34 non-BGI builds by CPR 1-15 bp prevalence"),
        ("nonBGI34_top10_caught_by_completeness_min", min(c_hits), 10, f"Lowest 10 by completeness (tie at {cutoff_c:.2f}% -> {min(c_hits)}-{max(c_hits)}/10)"),
        ("nonBGI34_top10_caught_by_completeness_max", max(c_hits), 10, f"Upper bound at {cutoff_c:.2f}% completeness tie"),
        ("nonBGI34_overlap_5MEI_vs_completeness_lists", min(c_ov_mei), 10, f"Shared builds between lowest-10 5'-MEI and completeness lists ({min(c_ov_mei)}-{max(c_ov_mei)})"),
    ]:
        rows.append({
            "section": "exploratory_nonBGI_budget10", "metric": mname,
            "numerator": num, "denominator": den,
            "pct_or_value": round(100.0 * num / den, 2), "notes": note,
        })

    df_s49 = pd.DataFrame(rows)
    df_s49["count_unit"] = "locus record"
    df_s49.loc[df_s49.metric.str.contains("unique_pair_x_marker"), "count_unit"] = "assembly pair x marker group"
    df_s49.loc[df_s49.section.eq("exploratory_nonBGI_budget10"), "count_unit"] = "build"
    df_s49["value_unit"] = "percent"
    df_s49.to_csv(os.path.join(RES, "m5_marker_linkage_and_mei_ranks.csv"), index=False)
    return df_s49


def build_s50_utr_burden():
    m2 = pd.read_csv(os.path.join(RES, "m2_matched_loci_replay.csv.gz"))
    ens = m2[m2["subgroup"] == "Ensembl_Rapid_GeneBuild_19"].copy()
    require_flags(ens, "ref_has_any_5utr", "ref_has_5utr_up", "dropped")
    n_pairs = ens.pair_id.nunique()
    if (n_pairs != 19 or not ens.locus_id.is_unique
            or not ens.ref_intron1_len.ge(20).all() or not ens.ref_cds1_len.ge(1).all()
            or (ens.ref_has_5utr_up & ~ens.ref_has_any_5utr).any()):
        raise ValueError("Unexpected S50 panel, duplicate loci, or invalid UTR/intron fields")
    ens["utr_cat"] = np.where(
        ~ens["ref_has_any_5utr"].astype(bool), "No_RefSeq_5UTR",
        np.where(ens["ref_has_5utr_up"].astype(bool), "Separate_Upstream_5UTR_Exon", "Host_Exon1_5UTR_Only"),
    )
    ens["i1_bin"] = pd.cut(
        ens["ref_intron1_len"],
        bins=[0, 500, 2000, 10000, 1e12],
        labels=["20-500bp", "501-2000bp", "2001-10000bp", ">10000bp"],
    )

    rows = []
    # 1. UTR burden across all 19 GeneBuild pairs for matched 1-15 bp starts
    e15 = ens[ens["ref_cds1_len"] <= 15]
    tot_drop = int(e15["dropped"].sum())
    for cat in ("No_RefSeq_5UTR", "Host_Exon1_5UTR_Only", "Separate_Upstream_5UTR_Exon"):
        sub = e15[e15["utr_cat"] == cat]
        nd = int(sub["dropped"].sum())
        rows.append({
            "section": "utr_burden_19pairs", "category": cat, "intron1_bin": "ALL",
            "n_micro15_dropped": nd, "n_micro15_matched": len(sub),
            "micro15_dropout_pct": round(100.0 * nd / max(len(sub), 1), 2),
            "share_of_all_micro15_dropouts_pct": round(100.0 * nd / max(tot_drop, 1), 2),
            "n_ctrl60_matched": np.nan, "ctrl60_dropout_pct": np.nan, "delta_micro_minus_ctrl_pp": np.nan,
        })
    # Combined UTR-annotated share & per-pair <50% capture count
    n_ann_drop = int(e15[e15["ref_has_any_5utr"].astype(bool)]["dropped"].sum())
    missing_utr = ~e15.loc[e15["dropped"], "ref_has_any_5utr"]
    by_p = missing_utr.groupby(e15.loc[missing_utr.index, "pair_id"]).mean()
    if len(by_p) != n_pairs:
        raise ValueError("A pair has no micro15 dropouts, so capture is undefined")
    n_lt50 = int((by_p < 0.5).sum())
    rows.append({
        "section": "utr_burden_19pairs", "category": "Annotated_5UTR_Combined", "intron1_bin": "ALL",
        "n_micro15_dropped": n_ann_drop, "n_micro15_matched": int(e15["ref_has_any_5utr"].astype(bool).sum()),
        "micro15_dropout_pct": round(100.0 * n_ann_drop / max(int(e15["ref_has_any_5utr"].astype(bool).sum()), 1), 2),
        "share_of_all_micro15_dropouts_pct": round(100.0 * n_ann_drop / max(tot_drop, 1), 2),
        "n_ctrl60_matched": np.nan, "ctrl60_dropout_pct": np.nan, "delta_micro_minus_ctrl_pp": np.nan,
        "n_pairs": n_pairs, "n_pairs_no_utr_capture_lt50pct": n_lt50,
        "mean_pair_no_utr_capture_pct": round(100.0 * float(by_p.mean()), 2),
        "median_pair_no_utr_capture_pct": round(100.0 * float(by_p.median()), 2),
    })

    # 2. Host_Exon1_5UTR_Only & No_RefSeq_5UTR stratified by Intron 1 bins (1-15 bp vs >60 bp)
    for cat in ("Host_Exon1_5UTR_Only", "No_RefSeq_5UTR"):
        sc = ens[ens["utr_cat"] == cat]
        for b in ("20-500bp", "501-2000bp", "2001-10000bp", ">10000bp"):
            sb = sc[sc["i1_bin"] == b]
            s15 = sb[sb["ref_cds1_len"] <= 15]
            s60 = sb[sb["ref_cds1_len"] > 60]
            d15 = 100.0 * s15["dropped"].mean() if len(s15) else np.nan
            d60 = 100.0 * s60["dropped"].mean() if len(s60) else np.nan
            rows.append({
                "section": "utr_x_intron1_bins", "category": cat, "intron1_bin": b,
                "n_micro15_dropped": int(s15["dropped"].sum()), "n_micro15_matched": len(s15),
                "micro15_dropout_pct": round(d15, 2),
                "share_of_all_micro15_dropouts_pct": np.nan,
                "n_ctrl60_matched": len(s60), "ctrl60_dropout_pct": round(d60, 2),
                "delta_micro_minus_ctrl_pp": round(d15 - d60, 2),
            })

    # 3. Pair-level Host_Exon1_5UTR_Only monotonicity (>10kb vs 20-500bp & all 4 bins) and >10kb UTR-annotated share
    hu = ens[ens["utr_cat"] == "Host_Exon1_5UTR_Only"]
    if hu.pair_id.nunique() != n_pairs:
        raise ValueError("Host-only UTR stratum is missing a pair")
    n_gt_long = n_mono = 0
    for pid, gp in hu.groupby("pair_id"):
        ds = []
        for b in ("20-500bp", "501-2000bp", "2001-10000bp", ">10000bp"):
            gb = gp[gp["i1_bin"] == b]
            a15 = gb[gb["ref_cds1_len"] <= 15]["dropped"].mean()
            a60 = gb[gb["ref_cds1_len"] > 60]["dropped"].mean()
            if pd.isna(a15) or pd.isna(a60):
                raise ValueError(f"Incomplete host-only strata for {pid} / {b}")
            ds.append(100.0 * (a15 - a60))
        if ds[3] > ds[0]:
            n_gt_long += 1
        if ds[0] < ds[1] < ds[2] < ds[3]:
            n_mono += 1
    long_m15 = e15[e15["i1_bin"] == ">10000bp"]
    long_tot_drop = int(long_m15["dropped"].sum())
    long_ann_drop = int(long_m15[long_m15["ref_has_any_5utr"].astype(bool)]["dropped"].sum())
    rows.append({
        "section": "long_intron_and_pair_counts", "category": "Host_5UTR_pair_long_gt_short", "intron1_bin": ">10kb_vs_20-500bp",
        "n_pairs": n_pairs, "n_pairs_long_gt_short": n_gt_long,
        "pct_pairs_long_gt_short": round(100.0 * n_gt_long / n_pairs, 2),
        "n_pairs_strict_increase": n_mono, "pct_pairs_strict_increase": round(100.0 * n_mono / n_pairs, 2),
    })
    rows.append({
        "section": "long_intron_and_pair_counts", "category": "Long_Intron_gt10kb_UTR_Annotated_Dropouts", "intron1_bin": ">10000bp",
        "n_annotated_drops_in_bin": long_ann_drop, "n_drops_in_bin": long_tot_drop,
        "pct_annotated_drops_in_bin": round(100.0 * long_ann_drop / long_tot_drop, 2),
    })

    df_s50 = pd.DataFrame(rows)
    df_s50.to_csv(os.path.join(RES, "m2_utr_intron1_burden_summary.csv"), index=False)
    return df_s50


def build_s51_truncation_strata():
    rp = pd.read_csv(os.path.join(RES, "m4_real_pairs_phobius_detail.csv"))
    ab = pd.read_csv(os.path.join(RES, "m4_4order_ablation_phobius_detail.csv"))
    met = pd.read_csv(os.path.join(RES, "m1_methionine_depletion_by_species.csv"))
    dm = pd.read_csv(os.path.join(RES, "m4_peptideatlas_dmel_detail.csv"))
    am = pd.read_csv(os.path.join(RES, "m4_peptideatlas_amel_detail.csv"))

    rows = []
    require_flags(rp, "ref_sp", "comp_sp", "ref_ok", "comp_ok")
    require_flags(ab, "ref_sp", "trunc_sp", "ref_ok")
    if not rp[["ref_ok", "comp_ok"]].all().all() or not ab.ref_ok.all():
        raise ValueError("Unresolved reference or comparator predictions")
    # 1. Real-pair Phobius breakdown
    for grp_lbl in ("DROPPED_MICRO15", "EXACT_MICRO15"):
        sub = rp[rp["group"] == grp_lbl]
        sp = sub[sub["ref_sp"].astype(bool)]
        lost = int((~sp["comp_sp"].astype(bool)).sum())
        ret = sp[sp["comp_sp"].astype(bool)]
        anc = ret[ret["anchored_cs_shift_aa"].notna()]
        shf = int((anc["anchored_cs_shift_aa"] > 0).sum())
        unanc = len(ret) - len(anc)
        rows.append({
            "section": "real_pairs_phobius", "stratum": grp_lbl,
            "n_total": len(sp), "n_subset_a": lost, "n_subset_b": len(anc),
            "n_subset_c": shf, "n_subset_d": unanc,
            "pct_primary": round(100.0 * (lost + shf) / max(len(sp), 1), 2),
            "notes": "n_total=ref_SP+, a=lost_SP, b=retained_anchored, c=shifted, d=retained_unanchored",
        })

    # 2. 4-order ablation Phobius input vs non-positive call breakdown
    ab_sp = ab[ab["ref_sp"].astype(bool)]
    no_m = int((ab_sp["next_m_idx0"] < 0).sum())
    lt20 = int(((ab_sp["next_m_idx0"] >= 0) & ((ab_sp["full_len"] - ab_sp["next_m_idx0"]) < 20)).sum())
    subm = ab_sp[ab_sp["trunc_key"].notna() & (ab_sp["trunc_key"].astype(str) != "")]
    expected = (ab_sp.next_m_idx0 >= 0) & ((ab_sp.full_len - ab_sp.next_m_idx0) >= 20)
    if not subm.index.equals(ab_sp.index[expected]) or not subm.trunc_key.is_unique:
        raise ValueError("Ablation input keys disagree with eligibility")
    if "trunc_ok" in ab_sp:
        require_flags(ab_sp, "trunc_ok")
        if not subm.trunc_ok.all():
            raise ValueError("Resolve failed Phobius jobs before reporting outcomes")
    subm_no_sp = int((~subm["trunc_sp"].astype(bool)).sum())
    rows.append({
        "section": "ablation_phobius_decomposition", "stratum": "ALL_4orders_ref_SP_pos",
        "n_total": len(ab_sp), "n_subset_a": no_m, "n_subset_b": lt20,
        "n_subset_c": len(subm), "n_subset_d": subm_no_sp,
        "pct_primary": round(100.0 * (no_m + lt20 + subm_no_sp) / max(len(ab_sp), 1), 2),
        "notes": "a=no_eligible_M, b=rem_lt20aa, c=trunc_input_keys, d=no_recorded_positive_SP_call",
        "trunc_status": "all predictions recorded" if "trunc_ok" in ab_sp else "input keys only, trunc_ok unavailable",
    })

    # 3. 65-species methionine & species counts (65 / 64 / 65)
    for col, lbl in [
        ("med_lost_aa_other_micro", "Other_le15bp_65sp"),
        ("med_lost_aa_cpap_micro", "CPAP_PF01607_valid_sp"),
        ("med_lost_aa_cpr_micro", "CPR_PF00379_65sp"),
    ]:
        s = met[col].dropna()
        rows.append({
            "section": "methionine_65sp_medians", "stratum": lbl,
            "n_total": len(s), "n_subset_a": np.nan, "n_subset_b": np.nan,
            "n_subset_c": np.nan, "n_subset_d": np.nan,
            "pct_primary": np.nan, "median_lost_aa": round(float(s.median()), 2),
            "notes": f"Median of species medians ({len(s)} valid species)",
        })

    # 4. PeptideAtlas binary Met stratification & <20 aa residual genes
    tot_lt20_det = 0
    tot_lt20_ret = 0
    for tag, df_pa in (("dmel", dm), ("amel", am)):
        det_all = df_pa[df_pa["n_ms_peptides"] > 0]
        rem_lt20 = det_all[(det_all["lost_aa"] < det_all["prot_len"]) & ((det_all["prot_len"] - det_all["lost_aa"]) < 20)]
        tot_lt20_det += len(rem_lt20)
        tot_lt20_ret += int((~rem_lt20["all_ms_lost"].astype(bool)).sum())
        for grp_lbl, mask in [
            (f"{tag}_CPR_le15", (df_pa["group"] == "MICRO_LE15") & (df_pa["is_cpr"].astype(bool))),
            (f"{tag}_NonCPR_le15", (df_pa["group"] == "MICRO_LE15") & (~df_pa["is_cpr"].astype(bool))),
            (f"{tag}_Norm_gt60", df_pa["group"] == "NORM_GT60"),
        ]:
            sub = df_pa[mask & (df_pa["n_ms_peptides"] > 0)]
            no_m_sub = sub[sub["lost_aa"] >= sub["prot_len"]]
            has_m_sub = sub[sub["lost_aa"] < sub["prot_len"]]
            rows.append({
                "section": "peptideatlas_met_strata", "stratum": grp_lbl,
                "n_total": len(sub),
                "n_subset_a": len(no_m_sub),
                "n_subset_b": len(has_m_sub),
                "n_subset_c": int((has_m_sub["n_ms_lost"] > 0).sum()),
                "n_subset_d": int(has_m_sub["all_ms_lost"].astype(bool).sum()),
                "pct_primary": round(100.0 * sub["all_ms_lost"].astype(bool).mean(), 2),
                "notes": "n_total=MS_detected, a=no_eligible_M(all_lost), b=has_eligible_M, c=has_M_lose_ge1, d=has_M_lose_all",
            })

    rows.append({
        "section": "peptideatlas_short_remainders", "stratum": "Dmel_plus_Amel_rem_1to19aa",
        "n_total": tot_lt20_det, "n_subset_a": tot_lt20_ret,
        "n_subset_b": tot_lt20_det - tot_lt20_ret, "n_subset_c": np.nan, "n_subset_d": np.nan,
        "pct_primary": round(100.0 * tot_lt20_ret / max(tot_lt20_det, 1), 2),
        "notes": "Detected genes with 1-19 aa remaining after first eligible M (a=retained >=1 match; proves no <20aa cutoff in PeptideAtlas)",
    })

    # 5. SP N|H exact boundary counts (L <= 3N and exact +1 aa into H-region)
    sp_pp = pd.read_csv(os.path.join(RES, "m7_sp_nh_per_protein_detail.csv"))
    for ds_name, g_lbl, mask in [
        ("4order_ablation", "Micro15_CPR", (sp_pp["dataset"] == "4order_ablation") & (sp_pp["group"] == "Micro15_CPR")),
        ("4order_ablation", "Micro15_NonCPR", (sp_pp["dataset"] == "4order_ablation") & (sp_pp["group"] == "Micro15_NonCPR")),
        ("15pair_real_9orders", "Micro15_Real_9orders", (sp_pp["dataset"] == "15pair_real_9orders") & (sp_pp["group"] == "Micro15_Real_9orders")),
        ("4order_ablation", "Control_gt60bp", (sp_pp["dataset"] == "4order_ablation") & (sp_pp["group"] == "Control_gt60bp")),
    ]:
        sub = sp_pp[mask]
        n_le_n = int((sub["cds1_bp"] <= 3 * sub["n_stop"]).sum())
        if not (sub.h_start == sub.n_stop + 1).all():
            raise ValueError("Nonadjacent N and H coordinates")
        offset_nt = sub.cds1_bp - 3 * sub.n_stop
        n_1_into_h = int((offset_nt == 3).sum())
        n_full_sp = int((sub["cds1_bp"] >= 3 * sub["cs"]).sum())
        rows.append({
            "section": "sp_nh_exact_counts", "stratum": g_lbl,
            "n_total": len(sub), "n_subset_a": n_le_n, "n_subset_b": n_1_into_h,
            "n_subset_c": n_full_sp, "n_subset_d": np.nan,
            "pct_primary": round(100.0 * n_le_n / max(len(sub), 1), 2),
            "n_H_first_1to3_nt": int(offset_nt.between(1, 3).sum()),
            "n_H_first_1to2_nt": int(offset_nt.between(1, 2).sum()),
            "notes": f"dataset={ds_name}, a=(L<=3N), b=(L=3N+3, one full H codon), c=(L>=3C, entire SP in ex1)",
        })

    df_s51 = pd.DataFrame(rows)
    df_s51["pct_primary_definition"] = df_s51.section.map({
        "real_pairs_phobius": "100*(a+c)/n_total",
        "ablation_phobius_decomposition": "100*(a+b+d)/n_total",
        "peptideatlas_met_strata": "100*(a+d)/n_total",
        "peptideatlas_short_remainders": "100*a/n_total",
        "sp_nh_exact_counts": "100*a/n_total",
    })
    df_s51.to_csv(os.path.join(RES, "m4_truncation_methionine_strata.csv"), index=False)
    return df_s51


def main():
    s49 = build_s49_marker_linkage()
    s50 = build_s50_utr_burden()
    s51 = build_s51_truncation_strata()
    print("=== S49: Marker Linkage & Exploratory Non-BGI Budget ===")
    print(s49[["section", "metric", "numerator", "denominator", "pct_or_value"]].to_string(index=False))
    print("\n=== S50: Ensembl Rapid 5'-UTR Burden & Intron 1 Stratification ===")
    print(s50.to_string(index=False))
    print("\n=== S51: Phobius & PeptideAtlas Truncation/Methionine Strata ===")
    print(s51[["section", "stratum", "n_total", "n_subset_a", "n_subset_b", "n_subset_c", "n_subset_d", "pct_primary", "median_lost_aa"]].to_string(index=False))


if __name__ == "__main__":
    main()
