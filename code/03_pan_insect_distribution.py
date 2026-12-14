#!/usr/bin/env python3
"""Module 1: Pan-Insecta initial coding micro-exon (1-15 bp) genomic architecture,
20-family Pfam HMM enrichment, and CPR internal-Methionine depletion across 65 RefSeq species (17 orders)."""
import gzip
import json
import math
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gff_parser_core import parse_attrs, parse_gff3_coding, select_canonical
from shell_utils import get_tmpdir_posix, run_bio_cmd, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
PROC_DIR = os.path.join(ROOT, "data", "processed", "m1_canonical")
HMM_OUT_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(HMM_OUT_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

HMMSEARCH_BIN = os.environ.get("HMMSEARCH_BIN", "hmmsearch")

with open(os.path.join(ROOT, "protocol", "config.json"), encoding="utf-8") as f:
    CFG = json.load(f)
with open(MANIFEST_PATH, encoding="utf-8") as f:
    MANIFEST = json.load(f)

PFAM_MAP = CFG["pfam_families"]
COMBINED_HMM = MANIFEST["combined_hmm"]


def read_fasta_dict(path):
    seqs = {}
    opener = gzip.open if path.endswith(".gz") else open
    cur = None
    buf = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf).replace("*", "").strip().upper()
                cur = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            seqs[cur] = "".join(buf).replace("*", "").strip().upper()
    return seqs


def run_hmmsearch_one(sp):
    slug = sp["slug"]
    faa_gz = sp["files"]["refseq_faa"]["path"]
    tbl_path = os.path.join(HMM_OUT_DIR, f"{slug}_pfam20.domtblout")
    if os.path.exists(tbl_path) and os.path.getsize(tbl_path) > 0:
        return slug, tbl_path
    tmp_faa = os.path.join(ROOT, "data", "processed", "m1_pfam", f"{slug}.tmp.faa")
    with gzip.open(faa_gz, "rb") as fin, open(tmp_faa, "wb") as fout:
        fout.write(fin.read())
    hmm_t = to_tool_path(COMBINED_HMM)
    faa_t = to_tool_path(tmp_faa)
    tbl_t = to_tool_path(tbl_path)
    tmp_t = get_tmpdir_posix()
    res = run_bio_cmd(
        f"export TMPDIR='{tmp_t}'; {HMMSEARCH_BIN} --cut_ga --cpu 4 --domtblout '{tbl_t}' '{hmm_t}' '{faa_t}' > /dev/null",
        capture_output=True,
    )
    if os.path.exists(tmp_faa):
        os.remove(tmp_faa)
    if res.returncode != 0:
        raise RuntimeError(f"hmmsearch failed for {slug}: {res.stderr}")
    return slug, tbl_path


def parse_hmm_tbl(tbl_path):
    hits = defaultdict(set)
    with open(tbl_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.split()
            if len(p) >= 5:
                hits[p[0]].add(p[4].split(".")[0])
    return hits


valid_species = [sp for sp in MANIFEST["species"] if "refseq_gff" in sp["files"] and "refseq_faa" in sp["files"]]
print(f"=== Module 1: Running 20-Pfam hmmsearch across {len(valid_species)} RefSeq insect proteomes (4 parallel workers x 4 CPUs) ===")
hmm_paths = {}
with ThreadPoolExecutor(max_workers=4) as ex:
    futs = {ex.submit(run_hmmsearch_one, sp): sp["slug"] for sp in valid_species}
    done = 0
    for fut in as_completed(futs):
        done += 1
        slug, tbl_p = fut.result()
        hmm_paths[slug] = tbl_p
        if done % 10 == 0 or done == len(valid_species):
            print(f"  hmmsearch progress: {done}/{len(valid_species)}")

print("\n=== Parsing GFF3 architecture, Pfam enrichment, and Methionine depletion across all 65 species ===")
species_rows = []
len_dist_rows = []
enrich_sp_rows = []
met_rows = []
audit_species = {}

for idx, sp in enumerate(valid_species, 1):
    slug = sp["slug"]
    species = sp["species"]
    order = sp["order"]
    family = sp["family"]

    canon_csv = os.path.join(PROC_DIR, f"{slug}_canonical.csv")
    # Always re-parse if forced or missing (fast ~1.5s/species)
    recs = parse_gff3_coding(sp["files"]["refseq_gff"]["path"])
    canon = select_canonical(recs)
    df = pd.DataFrame(canon)
    df.to_csv(canon_csv, index=False)

    pfam_hits = parse_hmm_tbl(hmm_paths[slug])
    seqs = read_fasta_dict(sp["files"]["refseq_faa"]["path"])

    n_canon = len(df)
    df_comp = df[~df["is_partial"]].copy()
    n_comp = len(df_comp)
    n_single = int((df_comp["n_cds"] == 1).sum())
    df_multi = df_comp[(df_comp["n_cds"] >= 2) & (df_comp["intron1_len"] >= 20)].copy()
    n_multi = len(df_multi)

    audit_species[slug] = {
        "species": species, "order": order, "gcf": sp["gcf"],
        "n_canon_genes": n_canon, "n_complete": n_comp,
        "n_partial_excluded": n_canon - n_comp,
        "n_single_exon": n_single,
        "n_short_intron_lt20_excluded": int(((df_comp["n_cds"] >= 2) & (df_comp["intron1_len"] < 20)).sum()),
        "n_multi_cds_analyzed": n_multi,
    }

    df_multi["pfams"] = df_multi["protein_id"].map(lambda pid: pfam_hits.get(str(pid), set()))
    micro = df_multi[df_multi["cds1_len"] <= 15]
    ph0 = df_multi[df_multi["cds1_len"].isin([3, 6, 9, 12, 15])]
    norm60 = df_multi[df_multi["cds1_len"] > 60]

    # Exact length distribution 1..30 bp
    c_len = Counter(df_multi[df_multi["cds1_len"] <= 30]["cds1_len"].tolist())
    for L in range(1, 31):
        len_dist_rows.append({
            "slug": slug, "species": species, "order": order,
            "cds1_len": L, "phase_out": L % 3,
            "count": c_len.get(L, 0),
            "pct_of_multi": round(100.0 * c_len.get(L, 0) / max(n_multi, 1), 4),
        })

    # Intron 1 stats
    med_i1_m = float(micro["intron1_len"].median()) if len(micro) else np.nan
    q25_i1_m = float(micro["intron1_len"].quantile(0.25)) if len(micro) else np.nan
    q75_i1_m = float(micro["intron1_len"].quantile(0.75)) if len(micro) else np.nan
    med_i1_n = float(norm60["intron1_len"].median()) if len(norm60) else np.nan
    _, p_i1 = mannwhitneyu(micro["intron1_len"], norm60["intron1_len"], alternative="two-sided") if len(micro) >= 5 else (np.nan, np.nan)

    # Pfam enrichment per species
    sp_pf = {}
    for pf, pf_lbl in PFAM_MAP.items():
        has_pf = df_multi["pfams"].map(lambda s: pf in s)
        a = int((has_pf & (df_multi["cds1_len"] <= 15)).sum())
        b = int((~has_pf & (df_multi["cds1_len"] <= 15)).sum())
        c = int((has_pf & (df_multi["cds1_len"] > 15)).sum())
        d = int((~has_pf & (df_multi["cds1_len"] > 15)).sum())
        or_v, p_v = fisher_exact([[a, b], [c, d]], alternative="two-sided")
        sp_pf[pf] = (a, a + c, round(100.0 * a / max(a + c, 1), 2))
        enrich_sp_rows.append({
            "slug": slug, "species": species, "order": order,
            "pfam": pf, "family": pf_lbl,
            "micro15_in_fam": a, "total_in_fam": a + c,
            "pct_fam_micro15": round(100.0 * a / max(a + c, 1), 2),
            "bg_pct_micro15": round(100.0 * (a + b) / max(n_multi, 1), 2),
            "odds_ratio": round(or_v, 3) if np.isfinite(or_v) else np.inf,
            "p_value": p_v,
        })

    # Internal Methionine depletion & lost N-terminal AA under Exon-1 dropout across families!
    cpr_lost = []; cpap_lost = []; other_m_lost = []
    cpr_mdens = []; cpap_mdens = []; bg_mdens = []
    for _, r in df_multi.iterrows():
        pid = str(r["protein_id"])
        s = seqs.get(pid, "")
        if len(s) < 30:
            continue
        # Internal M density (excluding start M at pos 0) per 100 aa
        internal_s = s[1:]
        m_dens = 100.0 * internal_s.count("M") / len(internal_s)
        pfs = r["pfams"]
        is_cpr = "PF00379" in pfs
        is_cpap = "PF01607" in pfs
        if is_cpr:
            cpr_mdens.append(m_dens)
        elif is_cpap:
            cpap_mdens.append(m_dens)
        else:
            bg_mdens.append(m_dens)

        if int(r["cds1_len"]) <= 15:
            st_aa = int(math.ceil(int(r["cds1_len"]) / 3.0))
            nxt_m = s.find("M", st_aa)
            lost_aa = nxt_m if nxt_m > 0 else len(s)
            if is_cpr:
                cpr_lost.append(lost_aa)
            elif is_cpap:
                cpap_lost.append(lost_aa)
            else:
                other_m_lost.append(lost_aa)

    met_rows.append({
        "slug": slug, "species": species, "order": order,
        "n_cpr_micro": len(cpr_lost),
        "med_lost_aa_cpr_micro": round(float(np.median(cpr_lost)), 1) if cpr_lost else np.nan,
        "n_cpap_micro": len(cpap_lost),
        "med_lost_aa_cpap_micro": round(float(np.median(cpap_lost)), 1) if cpap_lost else np.nan,
        "n_other_micro": len(other_m_lost),
        "med_lost_aa_other_micro": round(float(np.median(other_m_lost)), 1) if other_m_lost else np.nan,
        "med_m_dens_cpr": round(float(np.median(cpr_mdens)), 3) if cpr_mdens else np.nan,
        "med_m_dens_cpap": round(float(np.median(cpap_mdens)), 3) if cpap_mdens else np.nan,
        "med_m_dens_bg": round(float(np.median(bg_mdens)), 3) if bg_mdens else np.nan,
        "pct_cpr_zero_internal_m": round(100.0 * np.mean([x == 0.0 for x in cpr_mdens]), 2) if cpr_mdens else np.nan,
        "pct_bg_zero_internal_m": round(100.0 * np.mean([x == 0.0 for x in bg_mdens]), 2) if bg_mdens else np.nan,
    })

    species_rows.append({
        "slug": slug, "species": species, "order": order, "family": family,
        "gcf": sp["gcf"], "assembly_level": sp["assembly_level"], "genome_mb": sp["genome_mb"],
        "n_canon_genes": n_canon, "n_complete_genes": n_comp, "n_multi_cds": n_multi,
        "n_micro_1to15": len(micro),
        "pct_micro_1to15": round(100.0 * len(micro) / max(n_multi, 1), 3),
        "n_any_iso_micro15": int(df_multi["any_iso_micro15"].sum()),
        "pct_any_iso_micro15": round(100.0 * df_multi["any_iso_micro15"].mean(), 3),
        "n_ph0_3to15": len(ph0),
        "pct_ph0_of_micro15": round(100.0 * len(ph0) / max(len(micro), 1), 2),
        "n_split_atg_1to2": c_len.get(1, 0) + c_len.get(2, 0),
        "n_3bp": c_len.get(3, 0), "n_6bp": c_len.get(6, 0), "n_9bp": c_len.get(9, 0),
        "n_12bp": c_len.get(12, 0), "n_15bp": c_len.get(15, 0),
        "med_intron1_micro15": round(med_i1_m, 1),
        "iqr_intron1_micro15": round(q75_i1_m - q25_i1_m, 1) if np.isfinite(q75_i1_m) else np.nan,
        "med_intron1_norm60": round(med_i1_n, 1),
        "p_intron1_mwu": p_i1,
        "pct_5utr_micro15": round(100.0 * micro["has_any_5utr"].mean(), 2) if len(micro) else np.nan,
        "pct_5utr_up_exon_micro15": round(100.0 * (micro["n_upstream_utr_exons"] > 0).mean(), 2) if len(micro) else np.nan,
        "pct_5utr_norm60": round(100.0 * norm60["has_any_5utr"].mean(), 2) if len(norm60) else np.nan,
        "cpr_micro": sp_pf["PF00379"][0], "cpr_total": sp_pf["PF00379"][1], "cpr_pct": sp_pf["PF00379"][2],
        "cpap_micro": sp_pf["PF01607"][0], "cpap_total": sp_pf["PF01607"][1], "cpap_pct": sp_pf["PF01607"][2],
        "serpin_micro": sp_pf["PF00079"][0], "serpin_total": sp_pf["PF00079"][1], "serpin_pct": sp_pf["PF00079"][2],
        "tubulin_micro": sp_pf["PF00091"][0], "tubulin_total": sp_pf["PF00091"][1], "tubulin_pct": sp_pf["PF00091"][2],
    })

    if idx % 10 == 0 or idx == len(valid_species):
        print(f"  Parsed {idx}/{len(valid_species)}: {species} ({order}) -> <=15bp={len(micro)}/{n_multi} ({100*len(micro)/n_multi:.2f}%), CPR={sp_pf['PF00379'][0]}/{sp_pf['PF00379'][1]} ({sp_pf['PF00379'][2]:.1f}%)")

df_sp = pd.DataFrame(species_rows).sort_values(["order", "species"]).reset_index(drop=True)
df_sp.to_csv(os.path.join(RES_DIR, "m1_species_microexon_summary.csv"), index=False)

df_len = pd.DataFrame(len_dist_rows)
df_len.to_csv(os.path.join(RES_DIR, "m1_length_distribution_1to30_by_species.csv"), index=False)
df_len_pool = df_len.groupby(["cds1_len", "phase_out"]).agg(
    total_count=("count", "sum"),
    mean_pct=("pct_of_multi", "mean"),
    median_pct=("pct_of_multi", "median"),
).reset_index()
df_len_pool.to_csv(os.path.join(RES_DIR, "m1_length_distribution_1to30_pooled.csv"), index=False)

df_enr_sp = pd.DataFrame(enrich_sp_rows)
df_enr_sp["q_bh"] = multipletests(df_enr_sp["p_value"], method="fdr_bh")[1]
df_enr_sp.to_csv(os.path.join(RES_DIR, "m1_pfam_enrichment_by_species.csv"), index=False)

# Pooled 65-species Pfam enrichment
tot_m = int(df_sp["n_micro_1to15"].sum())
tot_all = int(df_sp["n_multi_cds"].sum())
pool_enr = []
for pf, pf_lbl in PFAM_MAP.items():
    sub = df_enr_sp[df_enr_sp["pfam"] == pf]
    a = int(sub["micro15_in_fam"].sum())
    tot = int(sub["total_in_fam"].sum())
    c = tot - a
    b = tot_m - a
    d = (tot_all - tot_m) - c
    or_v, p_v = fisher_exact([[a, b], [c, d]], alternative="two-sided")
    # Species-level median % (among species with >=3 genes in family)
    sub_ge3 = sub[sub["total_in_fam"] >= 3]
    pool_enr.append({
        "pfam": pf, "family": pf_lbl,
        "micro15_in_fam": a, "total_in_fam": tot,
        "pct_fam_micro15": round(100.0 * a / max(tot, 1), 2),
        "bg_pct_micro15": round(100.0 * tot_m / max(tot_all, 1), 2),
        "odds_ratio": round(or_v, 3),
        "p_value": p_v,
        "n_species_ge3": len(sub_ge3),
        "median_sp_pct": round(float(sub_ge3["pct_fam_micro15"].median()), 2) if len(sub_ge3) else np.nan,
    })
df_enr_pool = pd.DataFrame(pool_enr)
df_enr_pool["q_bh"] = multipletests(df_enr_pool["p_value"], method="fdr_bh")[1]
df_enr_pool = df_enr_pool.sort_values("odds_ratio", ascending=False).reset_index(drop=True)
df_enr_pool.to_csv(os.path.join(RES_DIR, "m1_pfam_enrichment_pooled.csv"), index=False)

# Order-level summary across 17 orders
df_ord = df_sp.groupby("order").agg(
    n_species=("slug", "size"),
    total_multi_cds=("n_multi_cds", "sum"),
    total_micro15=("n_micro_1to15", "sum"),
    median_pct_micro15=("pct_micro_1to15", "median"),
    min_pct_micro15=("pct_micro_1to15", "min"),
    max_pct_micro15=("pct_micro_1to15", "max"),
    median_ph0_pct=("pct_ph0_of_micro15", "median"),
    median_intron1_micro=("med_intron1_micro15", "median"),
    cpr_micro_sum=("cpr_micro", "sum"),
    cpr_total_sum=("cpr_total", "sum"),
    median_genome_mb=("genome_mb", "median"),
).reset_index()
df_ord["pooled_pct_micro15"] = (100.0 * df_ord["total_micro15"] / df_ord["total_multi_cds"]).round(2)
df_ord["cpr_pooled_pct"] = (100.0 * df_ord["cpr_micro_sum"] / df_ord["cpr_total_sum"].replace(0, np.nan)).round(2)
df_ord = df_ord.sort_values("n_species", ascending=False).reset_index(drop=True)
df_ord.to_csv(os.path.join(RES_DIR, "m1_order_summary.csv"), index=False)

df_met = pd.DataFrame(met_rows)
df_met.to_csv(os.path.join(RES_DIR, "m1_methionine_depletion_by_species.csv"), index=False)

# Save harmonization audit
audit = {
    "n_species_analyzed": len(df_sp),
    "n_orders_analyzed": int(df_sp["order"].nunique()),
    "total_canonical_genes": int(df_sp["n_canon_genes"].sum()),
    "total_complete_multi_cds": tot_all,
    "total_micro_1to15": tot_m,
    "pooled_pct_micro_1to15": round(100.0 * tot_m / max(tot_all, 1), 3),
    "species_audit": audit_species,
}
with open(os.path.join(ROOT, "data", "processed", "harmonization_audit.json"), "w", encoding="utf-8") as f:
    json.dump(audit, f, indent=2)

# Print summary headline
rho_g, p_g = spearmanr(df_sp["genome_mb"], df_sp["med_intron1_micro15"])
print(f"\n=== MODULE 1 HEADLINE (N={len(df_sp)} species, {df_sp['order'].nunique()} orders) ===")
print(f"Total multi-CDS genes: {tot_all:,} | <=15bp initial micro-exons: {tot_m:,} ({100*tot_m/tot_all:.2f}%)")
print(f"Species range: {df_sp['pct_micro_1to15'].min():.2f}% - {df_sp['pct_micro_1to15'].max():.2f}% (median {df_sp['pct_micro_1to15'].median():.2f}%)")
print(f"Genome size vs Intron 1 median length (<=15bp): Spearman rho = {rho_g:.3f}, P = {p_g:.2e}")
print("\n=== 17-ORDER SUMMARY ===")
print(df_ord[["order", "n_species", "total_multi_cds", "total_micro15", "pooled_pct_micro15", "median_ph0_pct", "cpr_pooled_pct"]].to_string(index=False))
print("\n=== POOLED 20-PFAM ENRICHMENT ===")
print(df_enr_pool[["pfam", "family", "micro15_in_fam", "total_in_fam", "pct_fam_micro15", "odds_ratio", "q_bh"]].to_string(index=False))
print("\n=== PAN-INSECTA METHIONINE DEPLETION (MEDIAN ACROSS 65 SPECIES) ===")
print(
    f"  CPR median lost AA = {df_met['med_lost_aa_cpr_micro'].median():.1f} aa vs "
    f"CPAP = {df_met['med_lost_aa_cpap_micro'].median():.1f} aa vs "
    f"Non-CPR micro-exons = {df_met['med_lost_aa_other_micro'].median():.1f} aa"
)
print(
    f"  CPR internal M density = {df_met['med_m_dens_cpr'].median():.2f}/100aa "
    f"({df_met['pct_cpr_zero_internal_m'].median():.1f}% have ZERO internal M!) vs "
    f"Background = {df_met['med_m_dens_bg'].median():.2f}/100aa "
    f"({df_met['pct_bg_zero_internal_m'].median():.1f}% zero M)"
)
