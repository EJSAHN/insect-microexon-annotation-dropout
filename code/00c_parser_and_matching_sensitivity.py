#!/usr/bin/env python3
"""Production-shared empirical sensitivity audit for:
  1. Module 1 strand-aware 5'/3'-partial CDS filtering (legacy vs 5'-complete-only vs
     production 5'+3'-complete vs strict any-CDS-range exclusion) and canonical tie-breaking
     (coding-exon count vs genomic span) across all 65 RefSeq insect genomes, plus an explicit
     per-gene inclusion/exclusion ledger and downstream overlap check (M3/M4/M7).
  2. Module 2 comparator protein-FASTA start-methionine mapping (M / NON_M / UNKNOWN) and
     full-precision exon-2+ matching coverage sensitivity (min-denom >=50% production baseline
     vs reference coverage >=25%, >=50%, >=75%) across all 41 independent same-assembly pairs.

Strictly imports production functions from gff_parser_core.py so audit baselines equal
Module 1 (780,704 genes / 55,183 micro-exons) and Module 2 (27,714 matched micro-exons /
+16.39 pp) identically."""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gff_parser_core import (
    compare_directional,
    load_chrom_map,
    parse_gff3_coding,
    parse_gff3_genes,
    read_fasta_first_aa,
    select_canonical,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
RES_DIR = os.path.join(ROOT, "results")


def audit_one_species_m1(sp):
    slug = sp["slug"]
    gff_p = sp["files"]["refseq_gff"]["path"]
    recs = parse_gff3_coding(gff_p)

    def summarize(partial_field, tie_break="n_cds"):
        can = select_canonical(recs, partial_field=partial_field, tie_break=tie_break)
        multi = {
            r["gene_id"]: r
            for r in can
            if (not r[partial_field]) and r["n_cds"] >= 2 and r["intron1_len"] >= 20
        }
        m15 = sum(1 for r in multi.values() if r["cds1_len"] <= 15)
        return multi, len(multi), m15

    d_leg, n_leg, m_leg = summarize("is_partial_legacy", "n_cds")
    d_5p, n_5p, m_5p = summarize("is_partial_5p", "n_cds")
    d_prod, n_prod, m_prod = summarize("is_partial", "n_cds")
    d_anyr, n_anyr, m_anyr = summarize("is_partial_any_range", "n_cds")
    d_span, n_span, m_span = summarize("is_partial", "span")

    # Exact per-gene inclusion/exclusion delta between legacy and production
    delta_rows = []
    for gid in sorted(set(d_leg.keys()) - set(d_prod.keys())):
        r = d_leg[gid]
        delta_rows.append({
            "slug": slug, "species": sp["species"], "order": sp["order"],
            "gene_id": gid, "tx_id": r["tx_id"], "protein_id": r["protein_id"],
            "strand": r["strand"], "delta_type": "EXCLUDED_BY_PRODUCTION",
            "cds1_len": int(r["cds1_len"]), "is_micro15": bool(r["cds1_len"] <= 15),
            "is_partial_5p": bool(r["is_partial_5p"]), "is_partial_3p": bool(r["is_partial_3p"]),
        })
    for gid in sorted(set(d_prod.keys()) - set(d_leg.keys())):
        r = d_prod[gid]
        delta_rows.append({
            "slug": slug, "species": sp["species"], "order": sp["order"],
            "gene_id": gid, "tx_id": r["tx_id"], "protein_id": r["protein_id"],
            "strand": r["strand"], "delta_type": "ADDED_BY_PRODUCTION",
            "cds1_len": int(r["cds1_len"]), "is_micro15": bool(r["cds1_len"] <= 15),
            "is_partial_5p": bool(r["is_partial_5p"]), "is_partial_3p": bool(r["is_partial_3p"]),
        })

    # Canonical tie-break sensitivity (n_cds vs genomic_span) on production-complete multi-CDS set
    tie_diff_tx = tie_diff_cds1 = tie_diff_m15 = 0
    for gid, r_p in d_prod.items():
        r_s = d_span.get(gid)
        if r_s and r_p["tx_id"] != r_s["tx_id"]:
            tie_diff_tx += 1
            if r_p["cds1_len"] != r_s["cds1_len"]:
                tie_diff_cds1 += 1
            if (r_p["cds1_len"] <= 15) != (r_s["cds1_len"] <= 15):
                tie_diff_m15 += 1

    # Strand-specific count of legacy-excluded vs production-excluded
    n_excl_minus_5p = sum(1 for x in delta_rows if x["delta_type"] == "EXCLUDED_BY_PRODUCTION" and x["strand"] == "-" and x["is_partial_5p"])
    n_excl_plus_3p = sum(1 for x in delta_rows if x["delta_type"] == "EXCLUDED_BY_PRODUCTION" and x["strand"] == "+" and x["is_partial_3p"])

    summary_row = {
        "slug": slug, "species": sp["species"], "order": sp["order"],
        "n_legacy": n_leg, "m15_legacy": m_leg,
        "n_5p_only": n_5p, "m15_5p_only": m_5p,
        "n_production_5p3p": n_prod, "m15_production_5p3p": m_prod,
        "pct_m15_production": round(100.0 * m_prod / max(1, n_prod), 4),
        "n_strict_any_range": n_anyr, "m15_strict_any_range": m_anyr,
        "n_excluded_by_production": sum(1 for x in delta_rows if x["delta_type"] == "EXCLUDED_BY_PRODUCTION"),
        "n_added_by_production": sum(1 for x in delta_rows if x["delta_type"] == "ADDED_BY_PRODUCTION"),
        "n_excl_minus_5p_partial": n_excl_minus_5p,
        "n_excl_plus_3p_partial": n_excl_plus_3p,
        "tie_diff_tx": tie_diff_tx, "tie_diff_cds1": tie_diff_cds1, "tie_diff_m15": tie_diff_m15,
    }
    return summary_row, delta_rows


def audit_one_pair_m2(task):
    pair_id, sp, comp_class, comp_provider, gff_key, faa_key = task
    cmap, _ = load_chrom_map(sp["files"]["assembly_report"]["path"])
    ref_faa = read_fasta_first_aa(sp["files"]["refseq_faa"]["path"])
    comp_faa = read_fasta_first_aa(sp["files"][faa_key]["path"])

    ref_genes, _, _ = parse_gff3_genes(sp["files"]["refseq_gff"]["path"], cmap, ref_faa)
    comp_genes, _, _ = parse_gff3_genes(sp["files"][gff_key]["path"], cmap, comp_faa)

    # Comparator FASTA mapping audit directly on production comp_genes
    n_comp_tx = n_m = n_non_m = n_unk = 0
    n_m15_m = n_m15_non_m = n_m15_unk = 0
    for txs in comp_genes.values():
        for t in txs:
            n_comp_tx += 1
            st = t["starts_m_status"]
            if st == "M":
                n_m += 1
            elif st == "NON_M":
                n_non_m += 1
            else:
                n_unk += 1
            if (not t["is_partial"]) and t["n_cds"] >= 2 and t["intron1_len"] >= 20 and t["cds1_len"] <= 15:
                if st == "M":
                    n_m15_m += 1
                elif st == "NON_M":
                    n_m15_non_m += 1
                else:
                    n_m15_unk += 1

    # Exact full-precision sensitivity across production min_denom_50 + ref_cov >= 25/50/75%
    mode_stats = {}
    for mode in ("min_denom_50", "ref_cov_25", "ref_cov_50", "ref_cov_75"):
        df = compare_directional(ref_genes, comp_genes, match_mode=mode)
        m_df = df[df["matched"]]
        mic = m_df[m_df["ref_cds1_len"] <= 15]
        ctl = m_df[m_df["ref_cds1_len"] > 60]
        d_mic = 100.0 * mic["dropped"].mean() if len(mic) else np.nan
        d_ctl = 100.0 * ctl["dropped"].mean() if len(ctl) else np.nan
        mode_stats[mode] = (len(mic), len(ctl), d_mic, d_ctl, d_mic - d_ctl)

    b_n_mic, b_n_ctl, b_mic, b_ctl, b_del = mode_stats["min_denom_50"]
    return {
        "pair_id": pair_id, "slug": sp["slug"], "species": sp["species"], "order": sp["order"],
        "comparator_class": comp_class, "comparator_provider": comp_provider,
        "n_comp_tx": n_comp_tx, "n_starts_m_true": n_m, "n_starts_m_false": n_non_m,
        "n_starts_m_unknown": n_unk,
        "pct_comp_tx_mapped_fasta": round(100.0 * (n_m + n_non_m) / max(1, n_comp_tx), 4),
        "n_m15_true": n_m15_m, "n_m15_false": n_m15_non_m, "n_m15_unknown": n_m15_unk,
        "base_n_m15": b_n_mic, "base_n_ctl60": b_n_ctl,
        "base_m15_drop_pct": round(b_mic, 4), "base_ctl60_drop_pct": round(b_ctl, 4),
        "base_delta_pp": round(b_del, 4),
        "ref_cov_25_n_m15": mode_stats["ref_cov_25"][0],
        "ref_cov_25_m15_drop_pct": round(mode_stats["ref_cov_25"][2], 4),
        "ref_cov_25_delta_pp": round(mode_stats["ref_cov_25"][4], 4),
        "ref_cov_50_n_m15": mode_stats["ref_cov_50"][0],
        "ref_cov_50_m15_drop_pct": round(mode_stats["ref_cov_50"][2], 4),
        "ref_cov_50_delta_pp": round(mode_stats["ref_cov_50"][4], 4),
        "ref_cov_75_n_m15": mode_stats["ref_cov_75"][0],
        "ref_cov_75_m15_drop_pct": round(mode_stats["ref_cov_75"][2], 4),
        "ref_cov_75_delta_pp": round(mode_stats["ref_cov_75"][4], 4),
    }


def main():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        manifest = json.load(f)
    sp_by_slug = {s["slug"]: s for s in manifest["species"]}

    print("=== PART 1: Shared-Parser Sensitivity & Gene-Delta Ledger across 65 RefSeq Genomes ===")
    m1_rows = []
    all_deltas = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for srow, drows in ex.map(audit_one_species_m1, manifest["species"]):
            m1_rows.append(srow)
            all_deltas.extend(drows)
    df_m1 = pd.DataFrame(m1_rows)
    df_m1.to_csv(os.path.join(RES_DIR, "m1_parser_sensitivity_65sp.csv"), index=False)

    df_delta = pd.DataFrame(all_deltas)
    df_delta.to_csv(os.path.join(RES_DIR, "m1_parser_gene_delta_manifest.csv.gz"), index=False, compression="gzip")

    # Verify exact 1:1 agreement with production Module 1 summary!
    m1_prod = pd.read_csv(os.path.join(RES_DIR, "m1_species_microexon_summary.csv")).set_index("slug")
    for _, r in df_m1.iterrows():
        sl = r["slug"]
        assert int(r["n_production_5p3p"]) == int(m1_prod.loc[sl, "n_multi_cds"]), (
            f"M1 complete mismatch for {sl}: audit={r['n_production_5p3p']} vs M1={m1_prod.loc[sl, 'n_multi_cds']}"
        )
        assert int(r["m15_production_5p3p"]) == int(m1_prod.loc[sl, "n_micro_1to15"]), (
            f"M1 micro15 mismatch for {sl}: audit={r['m15_production_5p3p']} vs M1={m1_prod.loc[sl, 'n_micro_1to15']}"
        )
    print(
        f"S43 EXACT PRODUCTION MATCH CONFIRMED across all 65/65 species: "
        f"{int(df_m1['m15_production_5p3p'].sum()):,} / {int(df_m1['n_production_5p3p'].sum()):,} "
        f"(legacy {int(df_m1['m15_legacy'].sum()):,} / {int(df_m1['n_legacy'].sum()):,}; "
        f"strict_any_range {int(df_m1['m15_strict_any_range'].sum()):,} / {int(df_m1['n_strict_any_range'].sum()):,}; "
        f"tie-break m15 diff={int(df_m1['tie_diff_m15'].sum())})"
    )
    print(f"Exported {len(df_delta)} changed gene rows to results/m1_parser_gene_delta_manifest.csv.gz")

    # Downstream overlap audit of changed genes across M3 and M4 inputs
    changed_pids = set(df_delta["protein_id"].dropna().astype(str)) - {""}
    changed_gids_by_slug = {
        sl: set(g["gene_id"].astype(str)) for sl, g in df_delta.groupby("slug")
    }
    prop_rows = []
    # M4 4-order ablation detail
    ab = pd.read_csv(os.path.join(RES_DIR, "m4_4order_ablation_phobius_detail.csv"))
    ov_ab = int(ab["protein_id"].astype(str).isin(changed_pids).sum())
    prop_rows.append({"downstream_module": "M4_4order_ablation_phobius", "n_records": len(ab), "n_overlap_changed_genes": ov_ab})
    # M4 real pairs Phobius detail
    rp = pd.read_csv(os.path.join(RES_DIR, "m4_real_pairs_phobius_detail.csv"))
    ov_rp = int(rp["ref_protein_id"].astype(str).isin(changed_pids).sum()) if "ref_protein_id" in rp.columns else 0
    prop_rows.append({"downstream_module": "M4_real_pairs_phobius", "n_records": len(rp), "n_overlap_changed_genes": ov_rp})
    # M4 PeptideAtlas Dmel & Amel
    for tg, fn, sl in [
        ("M4_PeptideAtlas_dmel", "m4_peptideatlas_dmel_detail.csv", "dromela_1215"),
        ("M4_PeptideAtlas_amel", "m4_peptideatlas_amel_detail.csv", "apimell_4395"),
    ]:
        pa = pd.read_csv(os.path.join(RES_DIR, fn))
        ov_pa = int(pa["gene_id"].astype(str).isin(changed_gids_by_slug.get(sl, set())).sum())
        prop_rows.append({"downstream_module": tg, "n_records": len(pa), "n_overlap_changed_genes": ov_pa})
    # M3 3-order species (dmel, tcas, pcit) micro-exon delta check
    for tg, sl in [("M3_dmel", "dromela_1215"), ("M3_tcas", "tricast_2335"), ("M3_pcit", "placitr_3065")]:
        sub_d = df_delta[df_delta["slug"] == sl]
        prop_rows.append({
            "downstream_module": f"{tg}_all_changed_genes",
            "n_records": int(len(sub_d)),
            "n_overlap_changed_genes": int(sub_d["is_micro15"].sum()),
        })
    df_prop = pd.DataFrame(prop_rows)
    df_prop.to_csv(os.path.join(RES_DIR, "m1_downstream_propagation_audit.csv"), index=False)
    print(f"\n=== DOWNSTREAM PROPAGATION OVERLAP AUDIT ({len(df_delta)} Changed M1 Gene Rows) ===")
    print(df_prop.to_string(index=False))

    print("\n=== PART 2: Production-Shared Matching Coverage & FASTA Sensitivity across 41 Pairs ===")
    m2_prod = pd.read_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"))
    tasks = []
    for _, r in m2_prod.iterrows():
        sl = r["slug"]
        sp = sp_by_slug[sl]
        ccls = r["comparator_class"]
        if ccls == "GenBank_Community":
            gff_k, faa_k = "genbank_gff", "genbank_faa"
        else:
            gff_k, faa_k = "rapid_gff", "rapid_pep"
        tasks.append((r["pair_id"], sp, ccls, r["comparator_provider"], gff_k, faa_k))

    m2_rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for row in ex.map(audit_one_pair_m2, tasks):
            m2_rows.append(row)
    df_m2 = pd.DataFrame(m2_rows)
    df_m2.to_csv(os.path.join(RES_DIR, "m2_matching_and_fasta_sensitivity_41pairs.csv"), index=False)

    # Verify exact 1:1 baseline agreement with production Module 2 pair summary!
    m2_idx = m2_prod.set_index("pair_id")
    for _, r in df_m2.iterrows():
        pid = r["pair_id"]
        assert int(r["base_n_m15"]) == int(m2_idx.loc[pid, "n_micro15_matched"]), (
            f"M2 baseline n_m15 mismatch for {pid}: audit={r['base_n_m15']} vs M2={m2_idx.loc[pid, 'n_micro15_matched']}"
        )
        assert abs(float(r["base_m15_drop_pct"]) - float(m2_idx.loc[pid, "fwd_micro15_dropped_pct"])) < 0.02, (
            f"M2 baseline drop% mismatch for {pid}: audit={r['base_m15_drop_pct']} vs M2={m2_idx.loc[pid, 'fwd_micro15_dropped_pct']}"
        )
    print(
        f"S44 EXACT PRODUCTION MATCH CONFIRMED across all 41/41 pairs: "
        f"baseline matched m15={int(df_m2['base_n_m15'].sum()):,}, mean delta=+{df_m2['base_delta_pp'].mean():.4f} pp | "
        f"ref_cov>=25%: +{df_m2['ref_cov_25_delta_pp'].mean():.4f} pp ({int((df_m2['ref_cov_25_delta_pp']>0).sum())}/41 wins) | "
        f"ref_cov>=50%: +{df_m2['ref_cov_50_delta_pp'].mean():.4f} pp ({int((df_m2['ref_cov_50_delta_pp']>0).sum())}/41 wins) | "
        f"ref_cov>=75%: +{df_m2['ref_cov_75_delta_pp'].mean():.4f} pp ({int((df_m2['ref_cov_75_delta_pp']>0).sum())}/41 wins)"
    )


if __name__ == "__main__":
    main()
