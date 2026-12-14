#!/usr/bin/env python3
"""Module 7: Evolutionary Origin & Functional Logic of Insect Initial Coding Micro-Exons
across 400 Million Years (65 RefSeq Genomes, 17 Orders).
Part 1: Modular Signal-Peptide N-Region | H-Region boundary split at Exon 1 | Exon 2
        (from frozen 8,019-entry Phobius cache).
Part 2: Phase-0 Alternative First-Coding-Exon & Alternative 5'-Exon/TSS Switching
        across ALL 65 RefSeq GFF3 genomes (~781k genes, all annotated isoforms).
Part 3: Deep 400-Myr 1:1 Ortholog Conservation of 1-15 bp Phase-0 Architecture
        across 8 insect orders from Zygentoma (Apterygota) to Diptera via DIAMOND RBH."""
import gzip
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import run_bio_cmd, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_GEN = os.path.join(ROOT, "data", "raw", "genomes")
M1_CAN = os.path.join(ROOT, "data", "processed", "m1_canonical")
PFAM_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
M4_DIR = os.path.join(ROOT, "data", "processed", "m4_downstream")
M7_DIR = os.path.join(ROOT, "data", "processed", "m7_evolution")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(M7_DIR, exist_ok=True)

DIAMOND_BIN = os.environ.get("DIAMOND_BIN", "diamond")


def win_to_wsl(p):
    return to_tool_path(p)

# =========================================================================
# PART 1: Modular Signal-Peptide N-Region | H-Region Boundary Split
# =========================================================================
print("=== PART 1: Signal-Peptide N-Region | H-Region Boundary Geometry ===")
with open(os.path.join(M4_DIR, "phobius_full_cache.json"), encoding="utf-8") as f:
    ph_cache = json.load(f)

ab_df = pd.read_csv(os.path.join(RES_DIR, "m4_4order_ablation_phobius_detail.csv"))
real_df = pd.read_csv(os.path.join(RES_DIR, "m4_real_pairs_phobius_detail.csv"))

def extract_nhc(entry):
    if not entry or not entry.get("signal_peptide"):
        return None
    feats = {ft["label"]: (int(ft["start"]), int(ft["stop"])) for ft in entry.get("features", []) if "label" in ft}
    if "n" not in feats or "h" not in feats:
        return None
    n_s, n_e = feats["n"]
    h_s, h_e = feats["h"]
    c_s, c_e = feats.get("c", (h_e + 1, int(entry.get("cleavage_site") or h_e + 1)))
    cs = int(entry.get("cleavage_site") or c_e)
    return n_s, n_e, h_s, h_e, c_s, c_e, cs

sp_geom_rows = []

# Dataset A: 4-order ablation panel (has BOTH 1-15 bp AND >60 bp SP+ controls!)
for _, r in ab_df[ab_df["ref_sp"] == True].iterrows():
    nhc = extract_nhc(ph_cache.get(r["ref_key"]))
    if not nhc:
        continue
    n_s, n_e, h_s, h_e, c_s, c_e, cs = nhc
    cds1_bp = int(r["cds1_len"])
    ex1_aa = cds1_bp / 3.0
    ex1_aa_ceil = int(np.ceil(cds1_bp / 3.0))
    grp = "Micro15_CPR" if (cds1_bp <= 15 and bool(r["is_cpr"])) else ("Micro15_NonCPR" if cds1_bp <= 15 else "Control_gt60bp")
    sp_geom_rows.append({
        "dataset": "4order_ablation", "group": grp, "species": r["species"], "order": r["order"],
        "protein_id": r["protein_id"], "is_cpr": bool(r["is_cpr"]), "cds1_bp": cds1_bp,
        "ex1_aa": round(ex1_aa, 2), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
        "ex1_within_n_or_boundary": bool(cds1_bp <= 3 * n_e),     # Exon 1 strictly in N-region / right at N|H junction
        "no_h_codon_bases_in_ex1": bool(cds1_bp <= 3 * n_e),       # CDS1 includes no H-region bases
        "ex1_before_h_end": bool(ex1_aa_ceil <= h_e),
        "entire_sp_inside_ex1": bool(cds1_bp >= 3 * cs),
        "delta_ex1_minus_nstop": round(ex1_aa - n_e, 2),
        "abs_dist_to_nh_junction": round(abs(ex1_aa - n_e), 2),
    })

# Dataset A2: 1,200 >60 bp NORM60 controls from frozen Phobius cache (4 orders)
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
    n_s, n_e, h_s, h_e, c_s, c_e, cs = nhc
    cds1_bp = int(can_cds1_by_tag[tg][pid])
    ex1_aa = cds1_bp / 3.0
    ex1_aa_ceil = int(np.ceil(cds1_bp / 3.0))
    _, spn, ordn = tag_to_slug[tg]
    sp_geom_rows.append({
        "dataset": "4order_ablation", "group": "Control_gt60bp", "species": spn, "order": ordn,
        "protein_id": pid, "is_cpr": None, "cds1_bp": cds1_bp,
        "ex1_aa": round(ex1_aa, 2), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
        "ex1_within_n_or_boundary": bool(cds1_bp <= 3 * n_e),
        "no_h_codon_bases_in_ex1": bool(cds1_bp <= 3 * n_e),
        "ex1_before_h_end": bool(ex1_aa_ceil <= h_e),
        "entire_sp_inside_ex1": bool(cds1_bp >= 3 * cs),
        "delta_ex1_minus_nstop": round(ex1_aa - n_e, 2),
        "abs_dist_to_nh_junction": round(abs(ex1_aa - n_e), 2),
    })

# Dataset B: 15 real pairs SP+ micro15 across 9 orders (unique ref_protein_id)
seen_real = set()
for _, r in real_df[real_df["ref_sp"] == True].iterrows():
    if r["ref_protein_id"] in seen_real:
        continue
    seen_real.add(r["ref_protein_id"])
    nhc = extract_nhc(ph_cache.get(r["ref_key"]))
    if not nhc:
        continue
    n_s, n_e, h_s, h_e, c_s, c_e, cs = nhc
    cds1_bp = int(r["ref_cds1_len"])
    ex1_aa = cds1_bp / 3.0
    ex1_aa_ceil = int(np.ceil(cds1_bp / 3.0))
    sp_geom_rows.append({
        "dataset": "15pair_real_9orders", "group": "Micro15_Real_9orders", "species": r["species"], "order": r["order"],
        "protein_id": r["ref_protein_id"], "is_cpr": None, "cds1_bp": cds1_bp,
        "ex1_aa": round(ex1_aa, 2), "n_stop": n_e, "h_start": h_s, "h_stop": h_e, "cs": cs,
        "ex1_within_n_or_boundary": bool(cds1_bp <= 3 * n_e),
        "no_h_codon_bases_in_ex1": bool(cds1_bp <= 3 * n_e),
        "ex1_before_h_end": bool(ex1_aa_ceil <= h_e),
        "entire_sp_inside_ex1": bool(cds1_bp >= 3 * cs),
        "delta_ex1_minus_nstop": round(ex1_aa - n_e, 2),
        "abs_dist_to_nh_junction": round(abs(ex1_aa - n_e), 2),
    })

df_spg = pd.DataFrame(sp_geom_rows)
# Summarize cleanly
sp_sum_rows = []
for (ds, grp), g in df_spg.groupby(["dataset", "group"]):
    rho_n, p_n = (np.nan, np.nan)
    if len(g) >= 10 and g["ex1_aa"].nunique() > 1 and g["n_stop"].nunique() > 1:
        rho_n, p_n = spearmanr(g["ex1_aa"], g["n_stop"])
    sp_sum_rows.append({
        "dataset": ds, "group": grp, "n_sp_proteins": len(g),
        "med_cds1_bp": float(g["cds1_bp"].median()),
        "med_ex1_aa": round(float(g["ex1_aa"].median()), 2),
        "med_n_region_len_aa": round(float(g["n_stop"].median()), 2),
        "med_h_start_aa": round(float(g["h_start"].median()), 2),
        "med_cs_aa": round(float(g["cs"].median()), 2),
        "pct_ex1_at_or_before_NH_junction": round(100.0 * g["ex1_within_n_or_boundary"].mean(), 2),
        "pct_within_2aa_of_NH_junction": round(100.0 * (g["abs_dist_to_nh_junction"] <= 2.0).mean(), 2),
        "pct_entire_sp_inside_ex1": round(100.0 * g["entire_sp_inside_ex1"].mean(), 2),
        "spearman_ex1_vs_nlen": round(float(rho_n), 4) if not np.isnan(rho_n) else np.nan,
        "p_ex1_vs_nlen": float(p_n) if not np.isnan(p_n) else np.nan,
    })

# Also pooled 4-order Micro15 vs Control_gt60bp
ab_mic = df_spg[(df_spg["dataset"] == "4order_ablation") & (df_spg["cds1_bp"] <= 15)]
ab_ctl = df_spg[(df_spg["dataset"] == "4order_ablation") & (df_spg["cds1_bp"] > 60)]
rho_m, p_m = spearmanr(ab_mic["ex1_aa"], ab_mic["n_stop"])
sp_sum_rows.append({
    "dataset": "4order_ablation", "group": "Micro15_ALL", "n_sp_proteins": len(ab_mic),
    "med_cds1_bp": float(ab_mic["cds1_bp"].median()),
    "med_ex1_aa": round(float(ab_mic["ex1_aa"].median()), 2),
    "med_n_region_len_aa": round(float(ab_mic["n_stop"].median()), 2),
    "med_h_start_aa": round(float(ab_mic["h_start"].median()), 2),
    "med_cs_aa": round(float(ab_mic["cs"].median()), 2),
    "pct_ex1_at_or_before_NH_junction": round(100.0 * ab_mic["ex1_within_n_or_boundary"].mean(), 2),
    "pct_within_2aa_of_NH_junction": round(100.0 * (ab_mic["abs_dist_to_nh_junction"] <= 2.0).mean(), 2),
    "pct_entire_sp_inside_ex1": round(100.0 * ab_mic["entire_sp_inside_ex1"].mean(), 2),
    "spearman_ex1_vs_nlen": round(float(rho_m), 4),
    "p_ex1_vs_nlen": float(p_m),
})
df_sp_sum = pd.DataFrame(sp_sum_rows)
df_sp_sum.to_csv(os.path.join(RES_DIR, "m7_sp_nregion_modularity.csv"), index=False)
print(df_sp_sum.to_string(index=False))

# =========================================================================
# PART 2: Phase-0 Alternative First-Exon & TSS Switching Across ALL 65 RefSeq Genomes
# =========================================================================
print("\n=== PART 2: Phase-0 Alternative First-Exon & 5'-Exon Switching (65 RefSeq Genomes) ===")
sp_df = pd.read_csv(os.path.join(RES_DIR, "m1_species_microexon_summary.csv"))

def parse_gene_isoform_starts(gff_gz_path):
    """Stream RefSeq GFF3 and return per-gene counts of distinct mRNAs, distinct CDS1 spans,
    and distinct 5'-terminal exon spans (TSS/first-exon diversity)."""
    tx_to_gene = {}
    tx_cds = defaultdict(list)
    tx_exons = defaultdict(list)
    tx_strand = {}
    with gzip.open(gff_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#") or not line.strip():
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            ftype = parts[2]
            if ftype in ("mRNA", "transcript"):
                attrs = parts[8]
                tid = gid = None
                for kv in attrs.split(";"):
                    if kv.startswith("ID="):
                        tid = kv[3:]
                    elif kv.startswith("Parent="):
                        gid = kv[7:]
                if tid and gid:
                    tx_to_gene[tid] = gid
                    tx_strand[tid] = parts[6]
            elif ftype == "CDS":
                attrs = parts[8]
                s, e, st = int(parts[3]), int(parts[4]), parts[6]
                for kv in attrs.split(";"):
                    if kv.startswith("Parent="):
                        for pid in kv[7:].split(","):
                            tx_cds[pid].append((s, e))
                            if pid not in tx_strand:
                                tx_strand[pid] = st
                        break
            elif ftype == "exon":
                attrs = parts[8]
                s, e = int(parts[3]), int(parts[4])
                for kv in attrs.split(";"):
                    if kv.startswith("Parent="):
                        for pid in kv[7:].split(","):
                            tx_exons[pid].append((s, e))
                        break

    gene_txs = defaultdict(list)
    for tid, gid in tx_to_gene.items():
        if tid in tx_cds:
            gene_txs[gid].append(tid)

    out = {}
    for gid, tids in gene_txs.items():
        cds1_coords = set()
        ex1_coords = set()
        tss_coords = set()
        cds2_acc_set = set()
        for tid in tids:
            st = tx_strand.get(tid, "+")
            clist = sorted(tx_cds[tid], key=lambda x: x[0], reverse=(st == "-"))
            cds1_coords.add(clist[0])
            if len(clist) >= 2:
                cds2_acc_set.add(clist[1][0] if st == "+" else clist[1][1])
            if tid in tx_exons:
                elist = sorted(tx_exons[tid], key=lambda x: x[0], reverse=(st == "-"))
                ex1_coords.add(elist[0])
                tss_coords.add(elist[0][0] if st == "+" else elist[0][1])
        out[gid] = (len(tids), len(cds1_coords), len(ex1_coords), len(tss_coords), len(cds2_acc_set))
    return out

sp_alt_rows = []
agg_counts = defaultdict(lambda: [0, 0, 0, 0, 0, 0])  # n_all, n_multi_iso, n_alt_cds1, n_alt_ex1, n_multi_alt_cds1, n_multi_alt_ex1

for _, srow in sp_df.iterrows():
    slug = srow["slug"]
    gff_p = os.path.join(RAW_GEN, slug, f"{slug}_refseq_genomic.gff.gz")
    can_p = os.path.join(M1_CAN, f"{slug}_canonical.csv")
    if not (os.path.exists(gff_p) and os.path.exists(can_p)):
        continue
    can = pd.read_csv(can_p, usecols=["gene_id", "cds1_len", "n_cds", "is_partial"])
    can = can[(~can["is_partial"]) & (can["n_cds"] >= 2)].copy()
    gmap = parse_gene_isoform_starts(gff_p)

    # Categorize each canonical gene
    cats = {}
    for _, r in can.iterrows():
        gid = r["gene_id"]
        if gid not in gmap:
            continue
        n_iso, n_c1, n_e1, n_tss, n_acc2 = gmap[gid]
        l1 = int(r["cds1_len"])
        ph0 = (l1 % 3) == 0
        if l1 <= 15:
            cat = "Micro15_Phase0" if ph0 else "Micro15_Phase12"
        elif l1 > 60:
            cat = "Ctrl60_Phase0" if ph0 else "Ctrl60_Phase12"
        else:
            cat = "Mid16_60"
        cats.setdefault(cat, []).append((n_iso, n_c1, n_e1, n_acc2))
        st_arr = agg_counts[cat]
        st_arr[0] += 1
        if n_iso >= 2:
            st_arr[1] += 1
            if n_c1 >= 2:
                st_arr[4] += 1
            if n_e1 >= 2:
                st_arr[5] += 1
        if n_c1 >= 2:
            st_arr[2] += 1
        if n_e1 >= 2:
            st_arr[3] += 1

    def rate_alt(cat_key, idx_val, multi_only=False):
        arr = cats.get(cat_key, [])
        if multi_only:
            arr = [x for x in arr if x[0] >= 2]
        if not arr:
            return np.nan
        return round(100.0 * sum(1 for x in arr if x[idx_val] >= 2) / len(arr), 2)

    sp_alt_rows.append({
        "slug": slug, "species": srow["species"], "order": srow["order"],
        "n_m15_ph0": len(cats.get("Micro15_Phase0", [])),
        "n_m15_ph12": len(cats.get("Micro15_Phase12", [])),
        "pct_alt_cds1_m15_ph0": rate_alt("Micro15_Phase0", 1, False),
        "pct_alt_cds1_m15_ph12": rate_alt("Micro15_Phase12", 1, False),
        "pct_alt_cds1_ctrl60_ph0": rate_alt("Ctrl60_Phase0", 1, False),
        "pct_alt_cds1_ctrl60_ph12": rate_alt("Ctrl60_Phase12", 1, False),
        "pct_alt_ex1_m15_ph0": rate_alt("Micro15_Phase0", 2, False),
        "pct_alt_ex1_m15_ph12": rate_alt("Micro15_Phase12", 2, False),
        "pct_multi_alt_cds1_m15_ph0": rate_alt("Micro15_Phase0", 1, True),
        "pct_multi_alt_cds1_m15_ph12": rate_alt("Micro15_Phase12", 1, True),
        "pct_multi_alt_cds1_ctrl60_ph0": rate_alt("Ctrl60_Phase0", 1, True),
        "pct_multi_alt_cds1_ctrl60_ph12": rate_alt("Ctrl60_Phase12", 1, True),
    })

df_sp_alt = pd.DataFrame(sp_alt_rows)
df_sp_alt.to_csv(os.path.join(RES_DIR, "m7_phase0_alt_first_exon_65sp.csv"), index=False)

sum_alt_rows = []
for cat in ["Micro15_Phase0", "Micro15_Phase12", "Ctrl60_Phase0", "Ctrl60_Phase12", "Mid16_60"]:
    n_all, n_mi, n_ac1, n_ae1, n_mac1, n_mae1 = agg_counts[cat]
    sum_alt_rows.append({
        "category": cat, "n_genes": n_all, "n_multi_isoform_genes": n_mi,
        "pct_multi_isoform": round(100.0 * n_mi / max(1, n_all), 2),
        "n_alt_cds1": n_ac1, "pct_alt_cds1_all": round(100.0 * n_ac1 / max(1, n_all), 2),
        "n_alt_ex1": n_ae1, "pct_alt_ex1_all": round(100.0 * n_ae1 / max(1, n_all), 2),
        "pct_alt_cds1_given_multi_iso": round(100.0 * n_mac1 / max(1, n_mi), 2),
        "pct_alt_ex1_given_multi_iso": round(100.0 * n_mae1 / max(1, n_mi), 2),
    })
df_alt_sum = pd.DataFrame(sum_alt_rows)
df_alt_sum.to_csv(os.path.join(RES_DIR, "m7_phase0_alt_first_exon_summary.csv"), index=False)

# Paired Wilcoxon across 65 species
v_all = df_sp_alt.dropna(subset=["pct_alt_cds1_m15_ph0", "pct_alt_cds1_m15_ph12"])
_, p_w_all = wilcoxon(v_all["pct_alt_cds1_m15_ph0"] - v_all["pct_alt_cds1_m15_ph12"])
v_mi = df_sp_alt.dropna(subset=["pct_multi_alt_cds1_m15_ph0", "pct_multi_alt_cds1_m15_ph12"])
_, p_w_mi = wilcoxon(v_mi["pct_multi_alt_cds1_m15_ph0"] - v_mi["pct_multi_alt_cds1_m15_ph12"])
print(df_alt_sum.to_string(index=False))
print(f"65-species paired Wilcoxon (Micro15 Phase-0 vs Phase-1/2 alt CDS1): "
      f"ALL higher in {(v_all['pct_alt_cds1_m15_ph0'] > v_all['pct_alt_cds1_m15_ph12']).sum()}/{len(v_all)} species (P={p_w_all:.2e}); "
      f"MULTI-ISO higher in {(v_mi['pct_multi_alt_cds1_m15_ph0'] > v_mi['pct_multi_alt_cds1_m15_ph12']).sum()}/{len(v_mi)} species (P={p_w_mi:.2e})")

# =========================================================================
# PART 3: Deep 400-Myr 1:1 Ortholog Architecture Conservation (8 Divergent Orders)
# =========================================================================
print("\n=== PART 3: 400-Myr Deep Orthologous Micro-Exon Conservation (8 Orders via DIAMOND RBH) ===")
# Pick 8 iconic flagship genomes spanning Apterygota -> Palaeoptera -> Polyneoptera -> Paraneoptera -> Holometabola
target_species = [
    ("Drosophila melanogaster", "Diptera", 0),
    ("Tribolium castaneum", "Coleoptera", 310),
    ("Bombyx mori", "Lepidoptera", 290),
    ("Apis mellifera", "Hymenoptera", 345),
    ("Acyrthosiphon pisum", "Hemiptera", 370),
    ("Periplaneta americana", "Blattodea", 385),
    ("Ischnura elegans", "Odonata", 405),
    ("Thermobia domestica", "Zygentoma", 420),
]

def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


slug_by_sp = dict(zip(sp_df["species"], sp_df["slug"]))
# Write canonical-only FASTAs per species for clean 1:1 RBH (hash-verified against m1_canonical inputs!)
can_info = {}
faa_paths = {}
can_hashes = {}
for sp_name, ord_name, mya in target_species:
    slug = slug_by_sp.get(sp_name)
    if not slug:
        print(f"  WARN: missing {sp_name}")
        continue
    can_csv_p = os.path.join(M1_CAN, f"{slug}_canonical.csv")
    src_faa = os.path.join(RAW_GEN, slug, f"{slug}_refseq_protein.faa.gz")
    cur_h = f"{_file_sha256(can_csv_p)}|{_file_sha256(src_faa)}"
    can_hashes[slug] = cur_h
    can = pd.read_csv(can_csv_p)
    can = can[(~can["is_partial"]) & (can["n_cds"] >= 2)].copy()
    can_info[slug] = can.set_index("protein_id")[["cds1_len", "intron1_len"]].to_dict("index")
    keep_pids = set(can_info[slug].keys())

    out_faa = os.path.join(M7_DIR, f"{slug}_canon.faa")
    sig_p = os.path.join(M7_DIR, f"{slug}_canon.sha256")
    prev_h = open(sig_p, encoding="utf-8").read().strip() if os.path.exists(sig_p) else ""
    if (prev_h != cur_h) or (not os.path.exists(out_faa)) or (os.path.getsize(out_faa) < 10000):
        src_faa = os.path.join(RAW_GEN, slug, f"{slug}_refseq_protein.faa.gz")
        with gzip.open(src_faa, "rt", encoding="utf-8", errors="replace") as inp, open(out_faa, "w", encoding="utf-8") as out:
            write_flag = False
            for line in inp:
                if line.startswith(">"):
                    pid = line[1:].strip().split()[0]
                    write_flag = pid in keep_pids
                    if write_flag:
                        out.write(f">{pid}\n")
                elif write_flag:
                    out.write(line)
        with open(sig_p, "w", encoding="utf-8") as sf:
            sf.write(cur_h + "\n")
        # Invalidate stale DIAMOND db when input canonical set changed
        db_stale = os.path.join(M7_DIR, f"{slug}.dmnd")
        if os.path.exists(db_stale):
            os.remove(db_stale)
    faa_paths[slug] = out_faa

# Build DIAMOND dbs & run pairwise RBH against Drosophila melanogaster
def run_diamond_rbh(slug_a, slug_b):
    db_a = os.path.join(M7_DIR, f"{slug_a}.dmnd")
    db_b = os.path.join(M7_DIR, f"{slug_b}.dmnd")
    ab_tsv = os.path.join(M7_DIR, f"rbh_{slug_a}_vs_{slug_b}.tsv")
    ba_tsv = os.path.join(M7_DIR, f"rbh_{slug_b}_vs_{slug_a}.tsv")
    pair_sig_p = os.path.join(M7_DIR, f"rbh_{slug_a}_vs_{slug_b}.sha256")
    pair_sig = f"{can_hashes[slug_a]}|{can_hashes[slug_b]}"
    prev_pair_sig = open(pair_sig_p, encoding="utf-8").read().strip() if os.path.exists(pair_sig_p) else ""
    force_rbh = (prev_pair_sig != pair_sig)
    for sl, db in [(slug_a, db_a), (slug_b, db_b)]:
        if not os.path.exists(db):
            run_bio_cmd(f"{DIAMOND_BIN} makedb --in '{win_to_wsl(faa_paths[sl])}' -d '{win_to_wsl(db)}' --quiet", check=True)
    for q, db, out_t in [(slug_a, db_b, ab_tsv), (slug_b, db_a, ba_tsv)]:
        if force_rbh or (not os.path.exists(out_t)):
            run_bio_cmd(
                f"{DIAMOND_BIN} blastp -q '{win_to_wsl(faa_paths[q])}' -d '{win_to_wsl(db)}' "
                f"-o '{win_to_wsl(out_t)}' -f 6 qseqid sseqid evalue bitscore pident --max-target-seqs 1 -e 1e-10 --threads 12 --quiet",
                check=True,
            )
    if force_rbh:
        with open(pair_sig_p, "w", encoding="utf-8") as sf:
            sf.write(pair_sig + "\n")
    best_ab = {}
    with open(ab_tsv, encoding="utf-8") as f:
        for line in f:
            q, s, ev, bs, pid = line.rstrip("\n").split("\t")
            if q not in best_ab:
                best_ab[q] = (s, float(bs), float(pid))
    best_ba = {}
    with open(ba_tsv, encoding="utf-8") as f:
        for line in f:
            q, s, ev, bs, pid = line.rstrip("\n").split("\t")
            if q not in best_ba:
                best_ba[q] = (s, float(bs), float(pid))
    rbh = []
    for a_id, (b_id, bs, pid) in best_ab.items():
        if best_ba.get(b_id, (None,))[0] == a_id:
            rbh.append((a_id, b_id, bs, pid))
    return rbh

dmel_slug = slug_by_sp["Drosophila melanogaster"]
orth_rows = []
for sp_name, ord_name, mya in target_species[1:]:
    t_slug = slug_by_sp[sp_name]
    rbh = run_diamond_rbh(dmel_slug, t_slug)
    info_a = can_info[dmel_slug]
    info_b = can_info[t_slug]

    # Classify 1:1 ortholog pairs
    n_rbh = len(rbh)
    a_mic = [p for p in rbh if info_a[p[0]]["cds1_len"] <= 15]
    a_ctl = [p for p in rbh if info_a[p[0]]["cds1_len"] > 60]
    a_ph0_mic = [p for p in a_mic if (info_a[p[0]]["cds1_len"] % 3) == 0]
    a_3bp = [p for p in a_mic if info_a[p[0]]["cds1_len"] == 3]

    mic_cons = sum(1 for a, b, _, _ in a_mic if info_b[b]["cds1_len"] <= 15)
    ctl_mic = sum(1 for a, b, _, _ in a_ctl if info_b[b]["cds1_len"] <= 15)
    ph0_exact_cons = sum(1 for a, b, _, _ in a_ph0_mic if (info_b[b]["cds1_len"] <= 15 and (info_b[b]["cds1_len"] % 3) == 0))
    exact_3bp_cons = sum(1 for a, b, _, _ in a_3bp if info_b[b]["cds1_len"] == 3)
    exact_len_cons = sum(1 for a, b, _, _ in a_mic if info_b[b]["cds1_len"] == info_a[a]["cds1_len"])

    or_val, p_val = fisher_exact([[mic_cons, len(a_mic) - mic_cons], [ctl_mic, len(a_ctl) - ctl_mic]])
    orth_rows.append({
        "anchor_species": "Drosophila melanogaster",
        "target_species": sp_name, "target_order": ord_name, "approx_divergence_mya": mya,
        "n_rbh_1to1": n_rbh,
        "n_anchor_micro15": len(a_mic), "n_orth_also_micro15": mic_cons,
        "pct_micro15_conserved": round(100.0 * mic_cons / max(1, len(a_mic)), 2),
        "n_anchor_ctrl60": len(a_ctl), "n_ctrl60_is_micro15": ctl_mic,
        "pct_ctrl60_background": round(100.0 * ctl_mic / max(1, len(a_ctl)), 2),
        "conservation_or": round(float(or_val), 2), "conservation_p": float(p_val),
        "n_anchor_ph0_micro15": len(a_ph0_mic),
        "pct_ph0_micro15_conserved": round(100.0 * ph0_exact_cons / max(1, len(a_ph0_mic)), 2),
        "pct_exact_bp_conserved": round(100.0 * exact_len_cons / max(1, len(a_mic)), 2),
        "n_anchor_3bp": len(a_3bp),
        "pct_exact_3bp_conserved": round(100.0 * exact_3bp_cons / max(1, len(a_3bp)), 2),
    })

df_orth = pd.DataFrame(orth_rows)
df_orth.to_csv(os.path.join(RES_DIR, "m7_deep_ortholog_conservation.csv"), index=False)
print(df_orth.to_string(index=False))
