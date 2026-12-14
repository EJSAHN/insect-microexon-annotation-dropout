#!/usr/bin/env python3
"""Module 2B: Multi-order leave-one-order-out protein-to-genome homology (miniprot)
initial coding micro-exon dropout benchmark across 4 insect orders
(Diptera: D. melanogaster, Hymenoptera: A. mellifera, Coleoptera: T. castaneum, Hemiptera: P. citri)."""
import gzip
import json
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import run_bio_cmd, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
M1_DIR = os.path.join(ROOT, "data", "processed", "m1_canonical")
MP_DIR = os.path.join(ROOT, "data", "processed", "m2_miniprot")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(MP_DIR, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    MANIFEST = json.load(f)

SP_BY_GCF = {s["gcf"]: s for s in MANIFEST["species"]}

TARGETS = [
    ("dmel", "GCF_000001215.4", ["GCF_000002335.3", "GCF_003254395.2", "GCF_018135715.1"]),  # Diptera <- Col, Hym, Lep
    ("amel", "GCF_003254395.2", ["GCF_000001215.4", "GCF_000002335.3", "GCF_018135715.1"]),  # Hymenoptera <- Dip, Col, Lep
    ("tcas", "GCF_000002335.3", ["GCF_000001215.4", "GCF_003254395.2", "GCF_018135715.1"]),  # Coleoptera <- Dip, Hym, Lep
    ("pcit", "GCF_950023065.1", ["GCF_000001215.4", "GCF_000002335.3", "GCF_003254395.2"]),  # Hemiptera <- Dip, Col, Hym
]


def read_fasta_dict(path):
    seqs = {}
    opener = gzip.open if path.endswith(".gz") else open
    cur = None; buf = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if cur is not None:
                    seqs[cur] = "".join(buf)
                cur = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cur is not None:
            seqs[cur] = "".join(buf)
    return seqs


def write_canonical_proteome(gcf, out_faa):
    sp = SP_BY_GCF[gcf]
    canon_csv = os.path.join(M1_DIR, f"{sp['slug']}_canonical.csv")
    df = pd.read_csv(canon_csv)
    keep_pids = set(df[~df["is_partial"]]["protein_id"].dropna().astype(str))
    seqs = read_fasta_dict(sp["files"]["refseq_faa"]["path"])
    n = 0
    with open(out_faa, "a", encoding="utf-8") as fout:
        for pid in sorted(keep_pids):
            s = seqs.get(pid)
            if s and len(s) >= 30:
                fout.write(f">{sp['slug']}|{pid}\n{s}\n")
                n += 1
    return n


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
            chrom, src, ftype, s_s, e_s, sc, st, ph, attrs_s = p
            attrs = dict(x.split("=", 1) for x in attrs_s.split(";") if "=" in x)
            if ftype == "mRNA":
                tid = attrs.get("ID", "")
                tx_meta[tid] = (chrom, st, float(sc) if sc != "." else 0.0)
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


def len_bin(L):
    if L <= 3: return "01_1-3bp"
    if L <= 6: return "02_4-6bp"
    if L <= 9: return "03_7-9bp"
    if L <= 12: return "04_10-12bp"
    if L <= 15: return "05_13-15bp"
    if L <= 30: return "06_16-30bp"
    if L <= 60: return "07_31-60bp"
    if L <= 150: return "08_61-150bp"
    return "09_>150bp"


def run_miniprot_for_target(tag, gcf, query_gcfs):
    sp = SP_BY_GCF[gcf]
    out_gff = os.path.join(MP_DIR, f"{tag}_miniprot.gff")
    # Reuse pilot tcas miniprot if already computed!
    pilot_tcas = os.path.join(ROOT, "pilot", "results_q2", "tcas_miniprot_homology.gff")
    if tag == "tcas" and not os.path.exists(out_gff) and os.path.exists(pilot_tcas) and os.path.getsize(pilot_tcas) > 1e6:
        shutil.copy2(pilot_tcas, out_gff)
    if not (os.path.exists(out_gff) and os.path.getsize(out_gff) > 1e5):
        tmp_prot = os.path.join(ROOT, "data", "processed", "m2_miniprot", f"{tag}_queries.faa")
        tmp_fna = os.path.join(ROOT, "data", "processed", "m2_miniprot", f"{tag}_genome.fna")
        if os.path.exists(tmp_prot):
            os.remove(tmp_prot)
        tot_p = sum(write_canonical_proteome(qg, tmp_prot) for qg in query_gcfs)
        with gzip.open(sp["files"]["genomic_fna"]["path"], "rb") as fin, open(tmp_fna, "wb") as fout:
            shutil.copyfileobj(fin, fout)
        wsl_fna = to_tool_path(tmp_fna)
        wsl_prot = to_tool_path(tmp_prot)
        wsl_gff = to_tool_path(out_gff)
        print(f"  Running miniprot for {sp['species']} ({sp['order']}) with {tot_p} cross-order canonical proteins...")
        res = run_bio_cmd(
            f"miniprot -t 12 --gff-only '{wsl_fna}' '{wsl_prot}' > '{wsl_gff}' 2>'{wsl_gff}.log'",
            check=False, capture_output=True,
        )
        for p in (tmp_prot, tmp_fna):
            if os.path.exists(p):
                os.remove(p)
        if res.returncode != 0:
            raise RuntimeError(f"miniprot failed for {tag}: {res.stderr}")
    return out_gff


all_rows = []
sp_summary = []

for tag, gcf, qgcfs in TARGETS:
    sp = SP_BY_GCF[gcf]
    gff_mp = run_miniprot_for_target(tag, gcf, qgcfs)
    mp_idx = parse_miniprot_gff(gff_mp)

    # Parse RefSeq CDS per canonical transcript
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

    rows = []
    for _, r in df_rs.iterrows():
        tid = r["tx_id"]; chrom = r["chrom"]; st = r["strand"]
        cds_raw = sorted(set(tx_cds.get(tid, [])))
        if len(cds_raw) < 2:
            continue
        cds = cds_raw if st == "+" else sorted(cds_raw, key=lambda x: (-x[1], -x[0]))
        c0, c1 = cds[0], cds[1]
        c2p = cds[1:]; len2p = sum(e - s + 1 for s, e in c2p)
        rmin = min(s for s, _ in c2p); rmax = max(e for _, e in c2p)

        matches = []
        for gmin, gmax, mtid, mcds, mtot, msc in mp_idx.get((chrom, st), []):
            if gmax < rmin: continue
            if gmin > rmax: break
            ov = overlap_bp(c2p, mcds)
            if ov >= 0.5 * min(len2p, mtot):
                matches.append(mcds)
        if not matches:
            continue

        exact_c0 = False
        rec_any = False
        for mcds in matches:
            if st == "+":
                if mcds[0] == c0 and len(mcds) >= 2 and mcds[1][0] == c1[0]:
                    exact_c0 = True; rec_any = True; break
                if any(mcds[i][0] == c1[0] and i >= 1 for i in range(len(mcds))):
                    rec_any = True
            else:
                if mcds[0] == c0 and len(mcds) >= 2 and mcds[1][1] == c1[1]:
                    exact_c0 = True; rec_any = True; break
                if any(mcds[i][1] == c1[1] and i >= 1 for i in range(len(mcds))):
                    rec_any = True

        rows.append({
            "tag": tag, "species": sp["species"], "order": sp["order"],
            "tx_id": tid, "cds1_len": int(r["cds1_len"]),
            "len_bin": len_bin(int(r["cds1_len"])), "intron1_len": int(r["intron1_len"]),
            "exact_c0": exact_c0, "recovered_any_ex1": rec_any, "dropped": not rec_any,
        })

    rdf = pd.DataFrame(rows)
    all_rows.append(rdf)
    mic = rdf[rdf["cds1_len"] <= 15]
    nrm = rdf[rdf["cds1_len"] > 60]
    a = int(mic["dropped"].sum()); b = len(mic) - a
    c = int(nrm["dropped"].sum()); d = len(nrm) - c
    or_v, p_v = fisher_exact([[a, b], [c, d]])
    sp_summary.append({
        "tag": tag, "species": sp["species"], "order": sp["order"],
        "n_conserved_loci": len(rdf),
        "n_micro15": len(mic),
        "micro15_exact_pct": round(100.0 * mic["exact_c0"].mean(), 2),
        "micro15_dropped_pct": round(100.0 * mic["dropped"].mean(), 2),
        "n_norm60": len(nrm),
        "norm60_exact_pct": round(100.0 * nrm["exact_c0"].mean(), 2),
        "norm60_dropped_pct": round(100.0 * nrm["dropped"].mean(), 2),
        "odds_ratio": round(or_v, 2),
        "p_value": p_v,
    })
    print(f"  {sp['species']:25s} ({sp['order']:11s}): n={len(rdf):4d} | <=15bp DROP={100*mic['dropped'].mean():5.1f}% (Exact={100*mic['exact_c0'].mean():4.1f}%) vs >60bp DROP={100*nrm['dropped'].mean():4.1f}% [OR={or_v:.1f}, P={p_v:.2e}]")

df_all = pd.concat(all_rows, ignore_index=True)
df_sp_s = pd.DataFrame(sp_summary)
df_bins = df_all.groupby("len_bin").agg(
    n_loci=("dropped", "size"),
    exact_pct=("exact_c0", lambda s: round(100.0 * s.mean(), 2)),
    any_ex1_pct=("recovered_any_ex1", lambda s: round(100.0 * s.mean(), 2)),
    dropped_pct=("dropped", lambda s: round(100.0 * s.mean(), 2)),
).reset_index()

df_sp_s.to_csv(os.path.join(RES_DIR, "m2b_miniprot_4order_summary.csv"), index=False)
df_bins.to_csv(os.path.join(RES_DIR, "m2b_miniprot_4order_by_length_bin.csv"), index=False)
print("\n=== POOLED 4-ORDER MINIPROT HOMOLOGY DROPOUT BY LENGTH BIN ===")
print(df_bins.to_string(index=False))
