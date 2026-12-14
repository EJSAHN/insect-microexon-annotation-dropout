#!/usr/bin/env python3
"""Module 3: 3-Order Negative-Control FPR Audit, Multi-Evidence Rescue Benchmark
(DNA motif vs Donor+Kozak PWM vs Naive RNA-seq vs ORF-bounded Blind RNA-seq vs
Leave-One-Order-Out Ortholog Conservation), Real-World Dropped-Gene Rescue (T. castaneum),
and Bidirectional RefSeq-vs-Ensembl Discrepancy Arbitration (P. citri)."""
import gzip
import hashlib
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from Bio.Align import substitution_matrices
from Bio.Seq import Seq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import get_tmpdir_posix, run_bio_cmd, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
M1_DIR = os.path.join(ROOT, "data", "processed", "m1_canonical")
M2_DIR = os.path.join(ROOT, "data", "processed", "m2_pairs")
M3_DIR = os.path.join(ROOT, "data", "processed", "m3_rnaseq")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(M3_DIR, exist_ok=True)
os.makedirs(RES_DIR, exist_ok=True)

with open(MANIFEST_PATH, encoding="utf-8") as f:
    MANIFEST = json.load(f)
SP_BY_GCF = {s["gcf"]: s for s in MANIFEST["species"]}

STOP_CODONS = {"TAA", "TAG", "TGA"}
COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")
BLOSUM62 = substitution_matrices.load("BLOSUM62")


def revcomp(s):
    return s.translate(COMP)[::-1]


def load_genome(fna_path):
    seqs = {}
    opener = gzip.open if fna_path.endswith(".gz") else open
    cid = None; buf = []
    with opener(fna_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if cid is not None:
                    seqs[cid] = "".join(buf).upper()
                cid = line[1:].strip().split()[0]
                buf = []
            else:
                buf.append(line.strip())
        if cid is not None:
            seqs[cid] = "".join(buf).upper()
    return seqs


def dinuc_shuffle(seq, rng):
    if len(seq) < 3:
        return seq
    edges = defaultdict(list)
    for i in range(len(seq) - 1):
        edges[seq[i]].append(seq[i + 1])
    for k in edges:
        rng.shuffle(edges[k])
    stack = [seq[0]]
    path = []
    adj = {k: list(v) for k, v in edges.items()}
    while stack:
        v = stack[-1]
        if adj.get(v):
            stack.append(adj[v].pop())
        else:
            path.append(stack.pop())
    res = "".join(reversed(path))
    if len(res) == len(seq):
        return res
    arr = list(seq)
    rng.shuffle(arr)
    return "".join(arr)


def parse_gff3_all_cds(gff_gz_path, chrom_map=None):
    tx_cds = defaultdict(list)
    tx_strand = {}
    tx_chrom = {}
    with gzip.open(gff_gz_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9 or p[2] != "CDS":
                continue
            chrom = chrom_map.get(p[0], p[0]) if chrom_map else p[0]
            s, e, strand = int(p[3]), int(p[4]), p[6]
            attrs = dict(x.split("=", 1) for x in p[8].split(";") if "=" in x)
            for par in attrs.get("Parent", "").split(","):
                if par:
                    tx_cds[par].append((s, e))
                    tx_strand[par] = strand
                    tx_chrom[par] = chrom
    out = {}
    for tid, lst in tx_cds.items():
        st = tx_strand[tid]
        lst_s = sorted(set(lst), key=lambda x: (x[0], x[1])) if st == "+" else sorted(set(lst), key=lambda x: (-x[1], -x[0]))
        out[tid] = (tx_chrom[tid], st, lst_s)
    return out


def extract_upstream_window(genome, chrom, strand, exon2_acc_1based, max_dist=10000):
    seq = genome.get(chrom, "")
    L = len(seq)
    if strand == "+":
        end0 = exon2_acc_1based - 1
        start0 = max(0, end0 - max_dist)
        return seq[start0:end0]
    else:
        start0 = exon2_acc_1based
        end0 = min(L, start0 + max_dist)
        return revcomp(seq[start0:end0])


def build_donor_pwm(genome, df_train):
    counts = [Counter() for _ in range(9)]
    bg = Counter()
    for _, r in df_train.iterrows():
        chrom, st = r["chrom"], r["strand"]
        seq = genome.get(chrom, "")
        if not seq:
            continue
        if st == "+":
            d1 = int(r["cds1_end"])
            if d1 - 3 < 0 or d1 + 6 > len(seq): continue
            nine = seq[d1 - 3: d1 + 6]
        else:
            d1 = int(r["cds1_start"])
            if d1 - 7 < 0 or d1 + 2 > len(seq): continue
            nine = revcomp(seq[d1 - 7: d1 + 2])
        if len(nine) == 9 and set(nine) <= set("ACGT") and nine[3:5] == "GT":
            for j, b in enumerate(nine):
                counts[j][b] += 1
                bg[b] += 1
    tot_bg = sum(bg.values())
    bg_p = {b: (bg[b] + 1) / (tot_bg + 4) for b in "ACGT"}
    pwm = []
    for j in range(9):
        tot = sum(counts[j].values()) + 4
        pwm.append({b: math.log2(((counts[j][b] + 1) / tot) / bg_p[b]) for b in "ACGT"})
    return pwm


def score_donor_kozak(up_seq, atg_idx, donor_end_idx, pwm):
    if donor_end_idx - 3 < 0 or donor_end_idx + 6 > len(up_seq):
        return -99.0
    nine = up_seq[donor_end_idx - 3: donor_end_idx + 6]
    if any(ch not in "ACGT" for ch in nine):
        return -99.0
    d_score = sum(pwm[j][nine[j]] for j in range(9))
    k_score = 0.0
    if atg_idx >= 3 and up_seq[atg_idx - 3] in ("A", "G"):
        k_score += 1.0
    if atg_idx >= 4 and up_seq[atg_idx - 4] in ("C", "A"):
        k_score += 0.4
    if atg_idx + 3 < donor_end_idx and up_seq[atg_idx + 3] == "G":
        k_score += 0.6
    return d_score + k_score


def scan_dna_candidates(up_seq, required_phase_out, pwm, min_intron=20, max_intron=10000):
    U = len(up_seq)
    cands = []
    min_d = max(15, U - max_intron)
    max_d = U - min_intron
    if max_d <= min_d:
        return cands
    allowed_lens = [L for L in range(3, 16) if (L % 3) == required_phase_out]
    idx = up_seq.find("GT", min_d, max_d + 2)
    while idx != -1 and idx <= max_d:
        intron_len = U - idx
        for L in allowed_lens:
            atg_idx = idx - L
            if atg_idx >= 0 and up_seq[atg_idx:atg_idx + 3] == "ATG":
                up_inframe_atg_before_stop = False
                for step in range(3, min(180, atg_idx) + 1, 3):
                    cod = up_seq[atg_idx - step: atg_idx - step + 3]
                    if cod in STOP_CODONS:
                        break
                    if cod == "ATG":
                        up_inframe_atg_before_stop = True
                sc = score_donor_kozak(up_seq, atg_idx, idx, pwm)
                cands.append({
                    "atg_idx": atg_idx, "donor_end_idx": idx,
                    "cds1_len": L, "intron_len": intron_len, "score": sc,
                    "up_inframe_atg_before_stop": up_inframe_atg_before_stop,
                    "dna_exon": up_seq[atg_idx:idx],
                })
        idx = up_seq.find("GT", idx + 1, max_d + 2)
    return cands


def load_blind_junctions(junc_tsv):
    by_plus_acc = defaultdict(list)
    by_minus_acc = defaultdict(list)
    with open(junc_tsv, encoding="utf-8") as f:
        next(f)
        for line in f:
            chrom, s_s, e_s, st, r_s = line.rstrip("\n").split("\t")
            s, e, r = int(s_s), int(e_s), int(r_s)
            if st in ("+", "."):
                by_plus_acc[(chrom, e)].append((s, r))
            if st in ("-", "."):
                by_minus_acc[(chrom, s)].append((e, r))
    return by_plus_acc, by_minus_acc


def blosum_score_nterm(seq_a, seq_b):
    L = min(len(seq_a), len(seq_b))
    tot = 0.0
    for i in range(L):
        try:
            tot += BLOSUM62[seq_a[i], seq_b[i]]
        except KeyError:
            tot -= 1.0
    return tot


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_ids(id_iter):
    payload = "\n".join(str(x) for x in id_iter).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_leave_one_order_out_db(target_order, db_prefix):
    """Build a canonical-protein DIAMOND database strictly excluding target_order (across ~16 other orders!),
    invalidating cached .dmnd/_nterm.json whenever any outgroup canonical CSV or FASTA input changes."""
    dmnd_path = db_prefix + ".dmnd"
    nterm_cache = db_prefix + "_nterm.json"
    meta_path = db_prefix + "_meta.json"

    # Select up to 2 representative species per order strictly outside target_order (canonical proteins only)
    selected = []
    by_ord = defaultdict(list)
    for sp in MANIFEST["species"]:
        if sp["order"] != target_order and "refseq_faa" in sp["files"]:
            by_ord[sp["order"]].append(sp)
    for ord_name in sorted(by_ord.keys()):
        selected.extend(by_ord[ord_name][:2])  # up to 2 per order across 16 orders (~27 species)

    h_in = hashlib.sha256()
    h_in.update(f"target_order={target_order}\n".encode("utf-8"))
    for sp in selected:
        slug = sp["slug"]
        canon_csv = os.path.join(M1_DIR, f"{slug}_canonical.csv")
        faa_p = sp["files"]["refseq_faa"]["path"]
        if not os.path.exists(canon_csv):
            continue
        h_in.update(f"{slug}|canon={_sha256_file(canon_csv)}|faa={_sha256_file(faa_p)}\n".encode("utf-8"))
    input_sha256 = h_in.hexdigest()

    if os.path.exists(dmnd_path) and os.path.exists(nterm_cache) and os.path.exists(meta_path):
        try:
            with open(meta_path, encoding="utf-8") as mf:
                meta = json.load(mf)
            if meta.get("input_sha256") == input_sha256:
                with open(nterm_cache, encoding="utf-8") as f:
                    return dmnd_path, json.load(f), input_sha256
            print(f"  [Cache invalidation] Rebuilding LOOO DB for {target_order} (input SHA-256 changed)")
        except Exception:
            print(f"  [Cache invalidation] Rebuilding LOOO DB for {target_order} (metadata unreadable)")
    elif os.path.exists(dmnd_path) or os.path.exists(nterm_cache):
        print(f"  [Cache invalidation] Rebuilding LOOO DB for {target_order} (missing input-hash metadata)")

    out_faa = db_prefix + ".faa"
    nterm = {}

    with open(out_faa, "w", encoding="utf-8") as fout:
        for sp in selected:
            slug = sp["slug"]
            canon_csv = os.path.join(M1_DIR, f"{slug}_canonical.csv")
            if not os.path.exists(canon_csv):
                continue
            df_c = pd.read_csv(canon_csv)
            keep = set(df_c[~df_c["is_partial"]]["protein_id"].dropna().astype(str))
            cur = None; buf = []
            with gzip.open(sp["files"]["refseq_faa"]["path"], "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    if line.startswith(">"):
                        if cur in keep:
                            s = "".join(buf).replace("*", "")
                            if len(s) >= 30:
                                sid = f"{slug}|{cur}"
                                fout.write(f">{sid}\n{s}\n")
                                nterm[sid] = s[:35]
                        cur = line[1:].strip().split()[0]
                        buf = []
                    else:
                        if cur in keep:
                            buf.append(line.strip())
                if cur in keep:
                    s = "".join(buf).replace("*", "")
                    if len(s) >= 30:
                        sid = f"{slug}|{cur}"
                        fout.write(f">{sid}\n{s}\n")
                        nterm[sid] = s[:35]

    wsl_faa = to_tool_path(out_faa)
    wsl_db = to_tool_path(db_prefix)
    res = run_bio_cmd(
        f"diamond makedb --in '{wsl_faa}' -d '{wsl_db}' --threads 10 >/dev/null 2>&1",
        check=False, capture_output=True,
    )
    if os.path.exists(out_faa):
        os.remove(out_faa)
    if res.returncode != 0:
        raise RuntimeError(f"diamond makedb failed: {res.stderr}")
    with open(nterm_cache, "w", encoding="utf-8") as f:
        json.dump(nterm, f)
    with open(meta_path, "w", encoding="utf-8") as mf:
        json.dump({
            "target_order": target_order,
            "n_outgroup_species": len(selected),
            "n_proteins": len(nterm),
            "input_sha256": input_sha256,
        }, mf, indent=2)
    return dmnd_path, nterm, input_sha256


def run_benchmark_for_species(tag, gcf):
    sp = SP_BY_GCF[gcf]
    species = sp["species"]; order = sp["order"]; slug = sp["slug"]
    print(f"\n==================== MODULE 3 BENCHMARK: {species} ({order}) ====================")

    genome = load_genome(sp["files"]["genomic_fna"]["path"])
    all_tx_cds = parse_gff3_all_cds(sp["files"]["refseq_gff"]["path"])
    canon_csv_path = os.path.join(M1_DIR, f"{slug}_canonical.csv")
    canon_csv_sha256 = _sha256_file(canon_csv_path)
    df_canon = pd.read_csv(canon_csv_path)
    df_multi = df_canon[(~df_canon["is_partial"]) & (df_canon["n_cds"] >= 2) & (df_canon["intron1_len"] >= 20)].copy()

    valid_pos, valid_neg, pwm_train = [], [], []
    for _, r in df_multi.iterrows():
        chrom, st = r["chrom"], r["strand"]
        if chrom not in genome:
            continue
        seq = genome[chrom]
        c1s, c1e = int(r["cds1_start"]), int(r["cds1_end"])
        c2s, c2e = int(r["cds2_start"]), int(r["cds2_end"])
        i1, L1 = int(r["intron1_len"]), int(r["cds1_len"])
        if st == "+":
            ex1_dna = seq[c1s - 1: c1e]; d_di = seq[c1e: c1e + 2]; a_di = seq[c2s - 3: c2s - 1]
        else:
            ex1_dna = revcomp(seq[c1s - 1: c1e]); d_di = revcomp(seq[c1s - 3: c1s - 1]); a_di = revcomp(seq[c2e: c2e + 2])
        if d_di != "GT" or a_di != "AG" or not ex1_dna.startswith("ATG"):
            continue
        if 3 <= L1 <= 15 and 20 <= i1 <= 10000:
            valid_pos.append(r)
        elif L1 > 100 and (not bool(r["any_iso_micro15"])) and 20 <= i1 <= 10000:
            valid_neg.append(r)
        elif 30 <= L1 <= 100 and 20 <= i1 <= 10000:
            pwm_train.append(r)

    rng = np.random.default_rng(202604)
    df_pos = pd.DataFrame(valid_pos).reset_index(drop=True)
    df_neg_all = pd.DataFrame(valid_neg).reset_index(drop=True)
    neg_idx = sorted(rng.choice(len(df_neg_all), size=min(500, len(df_neg_all)), replace=False))
    df_neg = df_neg_all.iloc[neg_idx].reset_index(drop=True)
    df_pwm = pd.DataFrame(pwm_train).reset_index(drop=True)
    print(f"  POS={len(df_pos)}, NEG_REAL_LONG={len(df_neg)}, PWM_train={len(df_pwm)}")

    pwm = build_donor_pwm(genome, df_pwm)

    # Leave-one-order-out DIAMOND database (strictly excluding target's ENTIRE insect order!)
    db_pref = os.path.join(M3_DIR, f"looo_{order.lower()}")
    dmnd_db, orth_nterm, looo_input_sha256 = build_leave_one_order_out_db(order, db_pref)

    fp_row = {
        "tag": tag, "species": species, "order": order, "slug": slug,
        "canonical_csv_sha256": canon_csv_sha256,
        "looo_db_input_sha256": looo_input_sha256,
        "n_pos": len(df_pos),
        "n_neg_pool": len(df_neg_all),
        "n_neg_sampled": len(df_neg),
        "n_pwm_train": len(df_pwm),
        "rng_seed": 202604,
        "pos_gene_ids_sha256": _sha256_ids(df_pos["gene_id"].astype(str)),
        "neg_sampled_gene_ids_sha256": _sha256_ids(df_neg["gene_id"].astype(str)),
        "pwm_train_gene_ids_sha256": _sha256_ids(df_pwm["gene_id"].astype(str)),
    }
    pop_id_rows = []
    for role_lbl, sub_df in [("POS", df_pos), ("NEG_SAMPLED", df_neg), ("PWM_TRAIN", df_pwm)]:
        for _, rr in sub_df.iterrows():
            pop_id_rows.append({
                "tag": tag, "species": species, "order": order, "role": role_lbl,
                "gene_id": str(rr["gene_id"]), "tx_id": str(rr["tx_id"]),
                "protein_id": str(rr["protein_id"]),
                "cds1_len": int(rr["cds1_len"]), "intron1_len": int(rr["intron1_len"]),
            })

    bench_df = pd.concat([df_pos.assign(label="POS"), df_neg.assign(label="NEG_REAL_LONG")], ignore_index=True)
    ex2_faa = os.path.join(M3_DIR, f"{tag}_ex2plus.faa")
    ex2_seqs = {}
    with open(ex2_faa, "w", encoding="utf-8") as fout:
        for _, r in bench_df.iterrows():
            tid = r["tx_id"]
            if tid not in all_tx_cds:
                continue
            chrom, st, cds_list = all_tx_cds[tid]
            if len(cds_list) < 2:
                continue
            ph_in = int(r["cds1_len"]) % 3
            trim = (3 - ph_in) % 3
            gseq = genome[chrom]
            dna_ex2 = "".join(gseq[s - 1: e] if st == "+" else revcomp(gseq[s - 1: e]) for s, e in cds_list[1:])
            dna_f = dna_ex2[trim:]
            dna_f = dna_f[: (len(dna_f) // 3) * 3]
            prot_ex2 = str(Seq(dna_f).translate(to_stop=True))
            if len(prot_ex2) >= 20:
                qid = f"{r['label']}|{tid}"
                ex2_seqs[qid] = (prot_ex2, dna_ex2[:15])
                fout.write(f">{qid}\n{prot_ex2}\n")

    dmnd_out = os.path.join(M3_DIR, f"{tag}_ex2_vs_looo.tsv")
    wsl_q = to_tool_path(ex2_faa)
    wsl_db = to_tool_path(dmnd_db)
    wsl_out = to_tool_path(dmnd_out)
    tmp_p = get_tmpdir_posix()
    res = run_bio_cmd(
        f"diamond blastp --query '{wsl_q}' --db '{wsl_db}' --out '{wsl_out}' --sensitive --threads 10 "
        f"--tmpdir '{tmp_p}' --evalue 1e-5 --max-target-seqs 15 "
        f"--outfmt 6 qseqid sseqid pident length qstart qend sstart send evalue bitscore slen",
        check=False, capture_output=True,
    )
    if res.returncode != 0:
        raise RuntimeError(f"diamond blastp failed for {tag}: {res.stderr}")

    dmnd_hits = defaultdict(list)
    with open(dmnd_out, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            dmnd_hits[p[0]].append((float(p[9]), float(p[8]), int(p[4]), int(p[6]), p[1]))

    by_plus, by_minus = load_blind_junctions(os.path.join(M3_DIR, f"{tag}_blind_junctions.tsv"))

    # Evaluate per gene
    eval_rows = []
    shuf_rows = []
    for _, r in bench_df.iterrows():
        lbl = r["label"]; tid = r["tx_id"]; chrom = r["chrom"]; st = r["strand"]
        L1_true = int(r["cds1_len"]); i1_true = int(r["intron1_len"])
        ph_out = L1_true % 3
        ex2_acc = int(r["cds2_start"]) if st == "+" else int(r["cds2_end"])
        up_seq = extract_upstream_window(genome, chrom, st, ex2_acc, max_dist=10000)

        cands = scan_dna_candidates(up_seq, ph_out, pwm, min_intron=20, max_intron=10000)
        best_dna = max(cands, key=lambda x: x["score"]) if cands else None
        best_dna_sc = best_dna["score"] if best_dna else -99.0
        best_dna_exact = (lbl == "POS" and best_dna is not None and best_dna["intron_len"] == i1_true and best_dna["cds1_len"] == L1_true)

        if lbl == "POS":
            shuf_seq = dinuc_shuffle(up_seq, rng)
            scands = scan_dna_candidates(shuf_seq, ph_out, pwm, min_intron=20, max_intron=10000)
            sbest = max(scands, key=lambda x: x["score"]) if scands else None
            shuf_rows.append({"tx_id": tid, "n_cands": len(scands), "best_score": sbest["score"] if sbest else -99.0})

        if st == "+":
            j_list = by_plus.get((chrom, ex2_acc - 1), [])
            j_by_len = {ex2_acc - i_s: rds for i_s, rds in j_list if ex2_acc - i_s >= 20}
        else:
            j_list = by_minus.get((chrom, ex2_acc + 1), [])
            j_by_len = {i_e - ex2_acc: rds for i_e, rds in j_list if i_e - ex2_acc >= 20}
        max_j = max(j_by_len.values()) if j_by_len else 0

        def pick_rna(min_rds, orf_bound):
            matched = []
            for c in cands:
                rds = j_by_len.get(c["intron_len"], 0)
                if rds >= min_rds and ((not orf_bound) or (not c["up_inframe_atg_before_stop"])):
                    c2 = dict(c); c2["junc_reads"] = rds
                    matched.append(c2)
            return max(matched, key=lambda x: (x["junc_reads"], x["cds1_len"], x["score"])) if matched else None

        r_naive = pick_rna(2, False)
        r_orf1 = pick_rna(1, True)
        r_orf2 = pick_rna(2, True)
        r_orf5 = pick_rna(5, True)

        # Leave-one-order-out Ortholog conservation
        qid = f"{lbl}|{tid}"
        hits = sorted(dmnd_hits.get(qid, []), reverse=True)
        best_orth = None; best_orth_sc = -99.0
        if hits and qid in ex2_seqs:
            _, ex2_head_dna = ex2_seqs[qid]
            top_h = [h for h in hits if h[2] <= 8][:5]
            imp_list = []
            for bitsc, ev, qst, sst, sid in top_h:
                imp_aa = (sst - 1) - (qst - 1)
                oseq = orth_nterm.get(sid, "")
                if oseq.startswith("M"):
                    imp_list.append((imp_aa, oseq, bitsc))
            if imp_list:
                med_imp = float(np.median([x[0] for x in imp_list]))
                if 1.0 <= med_imp <= 5.5:
                    ref_prefs = [x[1][: int(max(1, round(x[0]))) + 2] for x in imp_list if 1 <= x[0] <= 6]
                    for c in cands:
                        if c["up_inframe_atg_before_stop"] or c["score"] < 4.0:
                            continue
                        cand_aa_span = int(math.ceil(c["cds1_len"] / 3.0))
                        if abs(cand_aa_span - round(med_imp)) > 1:
                            continue
                        comb_dna = c["dna_exon"] + ex2_head_dna
                        comb_dna = comb_dna[: (len(comb_dna) // 3) * 3]
                        cpep = str(Seq(comb_dna).translate())
                        if "*" in cpep:
                            continue
                        bsc = max((blosum_score_nterm(cpep[:cand_aa_span + 1], rp) for rp in ref_prefs), default=-99.0)
                        tsc = bsc + 0.5 * c["score"]
                        if bsc >= 4.0 and tsc > best_orth_sc:
                            best_orth_sc = tsc; best_orth = c

        def is_ex(cand):
            return lbl == "POS" and cand is not None and cand["intron_len"] == i1_true and cand["cds1_len"] == L1_true

        eval_rows.append({
            "tag": tag, "species": species, "order": order,
            "label": lbl, "tx_id": tid, "gene_id": r["gene_id"],
            "true_cds1_len": L1_true, "true_intron1_len": i1_true,
            "n_dna_cands": len(cands), "best_dna_score": round(best_dna_sc, 3),
            "best_dna_exact": best_dna_exact,
            "has_ex2_junc_ge2": max_j >= 2,
            "m1_dna_any": len(cands) > 0,
            "m2a_pwm6": best_dna_sc >= 6.0, "m2b_pwm8": best_dna_sc >= 8.0, "m2c_pwm10": best_dna_sc >= 10.0,
            "m3a_rna_naive": r_naive is not None, "m3a_exact": is_ex(r_naive),
            "m3b_rna_orf1": r_orf1 is not None, "m3b_orf1_exact": is_ex(r_orf1),
            "m3b_rna_orf2": r_orf2 is not None, "m3b_orf2_exact": is_ex(r_orf2),
            "m3b_rna_orf5": r_orf5 is not None, "m3b_orf5_exact": is_ex(r_orf5),
            "m4_orth": best_orth is not None, "m4_exact": is_ex(best_orth),
            "m5_comb_or": (r_orf2 is not None) or (best_orth is not None),
            "m5_exact": is_ex(r_orf2) or is_ex(best_orth),
            "m6_comb_and": (r_orf2 is not None) and (best_orth is not None),
            "m6_exact": is_ex(r_orf2) and (best_orth is not None),
        })

    df_ev = pd.DataFrame(eval_rows)
    df_sh = pd.DataFrame(shuf_rows)
    df_ev.to_csv(os.path.join(M3_DIR, f"{tag}_benchmark_per_gene.csv"), index=False)

    pos = df_ev[df_ev["label"] == "POS"]
    neg = df_ev[df_ev["label"] == "NEG_REAL_LONG"]
    pos_exp = pos[pos["has_ex2_junc_ge2"]]
    neg_exp = neg[neg["has_ex2_junc_ge2"]]

    methods = [
        ("M1_DNA_any_10kb", "m1_dna_any", "best_dna_exact", (df_sh["n_cands"] > 0).mean() * 100),
        ("M2a_DNA_PWM>=6", "m2a_pwm6", "best_dna_exact", (df_sh["best_score"] >= 6.0).mean() * 100),
        ("M2b_DNA_PWM>=8", "m2b_pwm8", "best_dna_exact", (df_sh["best_score"] >= 8.0).mean() * 100),
        ("M2c_DNA_PWM>=10", "m2c_pwm10", "best_dna_exact", (df_sh["best_score"] >= 10.0).mean() * 100),
        ("M3a_RNAseq_Naive_ge2", "m3a_rna_naive", "m3a_exact", 0.0),
        ("M3b_RNAseq_ORF_ge1", "m3b_rna_orf1", "m3b_orf1_exact", 0.0),
        ("M3b_RNAseq_ORF_ge2", "m3b_rna_orf2", "m3b_orf2_exact", 0.0),
        ("M3b_RNAseq_ORF_ge5", "m3b_rna_orf5", "m3b_orf5_exact", 0.0),
        ("M4_Ortholog_LOOO", "m4_orth", "m4_exact", 0.0),
        ("M5_RNAseq_OR_Orth", "m5_comb_or", "m5_exact", 0.0),
        ("M6_RNAseq_AND_Orth", "m6_comb_and", "m6_exact", 0.0),
    ]
    rows_s = []
    for mname, col, ecol, sfpr in methods:
        tp = int(pos[col].sum()); fn = len(pos) - tp
        fp = int(neg[col].sum()); tn = len(neg) - fp
        prec = 100.0 * tp / max(tp + fp, 1)
        rec = 100.0 * tp / max(tp + fn, 1)
        fpr = 100.0 * fp / max(fp + tn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-9)
        etp = int((pos[col] & pos[ecol]).sum())
        erec = 100.0 * etp / max(len(pos), 1)
        eprec = 100.0 * etp / max(tp + fp, 1)
        rows_s.append({
            "tag": tag, "species": species, "order": order,
            "n_pos": len(pos), "n_neg_long": len(neg),
            "pos_expressed_pct": round(100.0 * len(pos_exp) / max(len(pos), 1), 2),
            "method": mname, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "FPR_real_long_pct": round(fpr, 2),
            "FPR_dinuc_shuf_pct": round(sfpr, 2),
            "Precision_gene_pct": round(prec, 2),
            "Recall_gene_pct": round(rec, 2),
            "F1_gene": round(f1, 2),
            "ExactCoord_TP": etp,
            "ExactCoord_Recall_pct": round(erec, 2),
            "ExactCoord_Prec_pct": round(eprec, 2),
        })

    # Expressed-only RNA-seq stats
    tp_e = int(pos_exp["m3b_rna_orf2"].sum())
    ex_e = int(pos_exp["m3b_orf2_exact"].sum())
    fp_e = int(neg_exp["m3b_rna_orf2"].sum())
    exp_row = {
        "tag": tag, "species": species, "order": order,
        "n_pos_expressed": len(pos_exp), "n_neg_expressed": len(neg_exp),
        "TP_expressed": tp_e, "ExactCoord_TP_expressed": ex_e, "FP_expressed": fp_e,
        "Recall_expressed_pct": round(100.0 * tp_e / max(len(pos_exp), 1), 2),
        "ExactCoord_Recall_expressed_pct": round(100.0 * ex_e / max(len(pos_exp), 1), 2),
        "Precision_expressed_pct": round(100.0 * tp_e / max(tp_e + fp_e, 1), 2),
        "ExactCoord_Prec_expressed_pct": round(100.0 * ex_e / max(tp_e + fp_e, 1), 2),
        "FPR_expressed_pct": round(100.0 * fp_e / max(len(neg_exp), 1), 2),
    }
    print(f"  Expressed-only M3b (n_pos={len(pos_exp)}, n_neg={len(neg_exp)}): Recall={exp_row['Recall_expressed_pct']:.1f}% (Exact={exp_row['ExactCoord_Recall_expressed_pct']:.1f}%), Precision={exp_row['Precision_expressed_pct']:.1f}%, FPR={exp_row['FPR_expressed_pct']:.2f}%")
    sdf = pd.DataFrame(rows_s)
    print(sdf[["method", "FPR_real_long_pct", "FPR_dinuc_shuf_pct", "Precision_gene_pct", "Recall_gene_pct", "ExactCoord_Prec_pct"]].to_string(index=False))
    return sdf, exp_row, df_ev, genome, by_plus, by_minus, pwm, fp_row, pop_id_rows


# =====================================================================
# Execute 3-Order Benchmark (Diptera, Coleoptera, Hemiptera)
# =====================================================================
summary_all = []
expressed_all = []
fp_all = []
pop_ids_all = []
ev_by_tag = {}
aux_by_tag = {}

for tag, gcf in [
    ("dmel", "GCF_000001215.4"),
    ("tcas", "GCF_000002335.3"),
    ("pcit", "GCF_950023065.1"),
]:
    sdf, exp_row, df_ev, genome, by_plus, by_minus, pwm, fp_row, pop_id_rows = run_benchmark_for_species(tag, gcf)
    summary_all.append(sdf)
    expressed_all.append(exp_row)
    fp_all.append(fp_row)
    pop_ids_all.extend(pop_id_rows)
    ev_by_tag[tag] = df_ev
    aux_by_tag[tag] = (genome, by_plus, by_minus, pwm)

df_sum_all = pd.concat(summary_all, ignore_index=True)
df_sum_all.to_csv(os.path.join(RES_DIR, "m3_rescue_benchmark_3orders.csv"), index=False)
pd.DataFrame(expressed_all).to_csv(os.path.join(RES_DIR, "m3_rescue_expressed_only.csv"), index=False)
pd.DataFrame(fp_all).to_csv(os.path.join(RES_DIR, "m3_benchmark_population_fingerprint.csv"), index=False)
pd.DataFrame(pop_ids_all).to_csv(os.path.join(RES_DIR, "m3_benchmark_population_ids.csv.gz"), index=False, compression="gzip")

# =====================================================================
# Real-World Validation 1: Rescuing REAL GenBank-OGS3 Dropped Micro-Exons in T. castaneum
# =====================================================================
print("\n=== REAL-WORLD RESCUE: T. castaneum RefSeq <=15bp Dropped by GenBank KSU OGS3 ===")
tcas_sp = SP_BY_GCF["GCF_000002335.3"]
tcas_fwd_p = os.path.join(M2_DIR, f"{tcas_sp['slug']}_genbank_community_fwd.csv")
tcas_real_rows = []
if os.path.exists(tcas_fwd_p):
    t_fwd = pd.read_csv(tcas_fwd_p)
    t_drop = t_fwd[(t_fwd["matched"]) & (t_fwd["ref_cds1_len"] <= 15) & (t_fwd["dropped"])]
    t_ev = ev_by_tag["tcas"]
    t_ev_pos = t_ev[t_ev["label"] == "POS"].set_index("tx_id")
    in_bench = t_drop[t_drop["ref_tx_id"].isin(t_ev_pos.index)]
    sub = t_ev_pos.loc[in_bench["ref_tx_id"]]
    n_tot = len(sub)
    n_exp = int(sub["has_ex2_junc_ge2"].sum())
    n_rna = int(sub["m3b_rna_orf2"].sum())
    n_rna_ex = int(sub["m3b_orf2_exact"].sum())
    n_orth = int(sub["m4_orth"].sum())
    n_comb = int(sub["m5_comb_or"].sum())
    n_comb_ex = int(sub["m5_exact"].sum())
    print(f"  Real OGS3-dropped canonical ATG+GT-AG (<=10kb) loci: n={n_tot} (expressed={n_exp})")
    print(f"  Rescued by Blind RNA-seq (M3b): {n_rna}/{n_tot} ({100*n_rna/max(n_tot,1):.1f}%; ExactCoord={n_rna_ex}, {100*n_rna_ex/max(n_exp,1):.1f}% of expressed!)")
    print(f"  Rescued by Out-of-Coleoptera Orthologs (M4): {n_orth}/{n_tot} ({100*n_orth/max(n_tot,1):.1f}%)")
    print(f"  Rescued by Combined M5 (RNA-seq OR Ortholog): {n_comb}/{n_tot} ({100*n_comb/max(n_tot,1):.1f}%; ExactCoord={n_comb_ex})")
    tcas_real_rows.append({
        "validation": "Tcas_OGS3_dropped_rescue", "n_dropped_evaluated": n_tot,
        "n_expressed_ex2": n_exp, "rescued_rna_n": n_rna, "rescued_rna_exact_n": n_rna_ex,
        "rescued_orth_n": n_orth, "rescued_comb_n": n_comb, "rescued_comb_exact_n": n_comb_ex,
        "rescued_rna_pct": round(100.0 * n_rna / max(n_tot, 1), 2),
        "rescued_rna_exact_pct": round(100.0 * n_rna_ex / max(n_tot, 1), 2),
        "rescued_orth_pct": round(100.0 * n_orth / max(n_tot, 1), 2),
        "rescued_comb_pct": round(100.0 * n_comb / max(n_tot, 1), 2),
        "rescued_comb_exact_pct": round(100.0 * n_comb_ex / max(n_tot, 1), 2),
        "rescued_rna_of_expressed_pct": round(100.0 * n_rna / max(n_exp, 1), 2),
        "rescued_rna_exact_of_expressed_pct": round(100.0 * n_rna_ex / max(n_exp, 1), 2),
    })

# =====================================================================
# Real-World Validation 2: Blind RNA-seq Arbitration of Bidirectional
# RefSeq vs Ensembl Rapid Discrepancies in P. citri!
# =====================================================================
print("\n=== REAL-WORLD ARBITRATION: P. citri RefSeq vs Ensembl Rapid Bidirectional Discrepancies ===")
pcit_sp = SP_BY_GCF["GCF_950023065.1"]
p_fwd_p = os.path.join(M2_DIR, f"{pcit_sp['slug']}_ensembl_rapid_genebuild_fwd.csv")
p_rev_p = os.path.join(M2_DIR, f"{pcit_sp['slug']}_ensembl_rapid_genebuild_rev.csv")
arb_rows = []
if os.path.exists(p_fwd_p) and os.path.exists(p_rev_p):
    p_genome, p_plus, p_minus, _ = aux_by_tag["pcit"]
    # Load chrom map to parse Ensembl Rapid GFF3 exact coordinates
    cmap = {}
    with open(pcit_sp["files"]["assembly_report"]["path"], encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"): continue
            ps = line.rstrip("\r\n").split("\t")
            if len(ps) >= 7:
                canon = ps[6] if ps[6] != "na" else ps[4]
                for a in (ps[0], ps[2] if ps[1] == "assembled-molecule" else "", ps[4], ps[6]):
                    if a and a != "na":
                        cmap[a] = canon
    rs_cds = parse_gff3_all_cds(pcit_sp["files"]["refseq_gff"]["path"], cmap)
    en_cds = parse_gff3_all_cds(pcit_sp["files"]["rapid_gff"]["path"], cmap)

    def check_intron1_blind_junc(tid, cds_dict):
        if tid not in cds_dict:
            return False, 0
        chrom, st, cds_l = cds_dict[tid]
        if len(cds_l) < 2:
            return False, 0
        c0, c1 = cds_l[0], cds_l[1]
        if st == "+":
            i_s, i_e = c0[1] + 1, c1[0] - 1
            j_list = p_plus.get((chrom, i_e), [])
            rds = sum(r for s0, r in j_list if s0 == i_s)
            any_rds = sum(r for _, r in j_list)
        else:
            i_s, i_e = c1[1] + 1, c0[0] - 1
            j_list = p_minus.get((chrom, i_s), [])
            rds = sum(r for e0, r in j_list if e0 == i_e)
            any_rds = sum(r for _, r in j_list)
        return (rds >= 2), any_rds

    for grp_lbl, csv_p, cds_d, filt_m in [
        ("RefSeq_only_dropped_by_Ensembl", p_fwd_p, rs_cds, True),
        ("Ensembl_only_M+_dropped_by_RefSeq", p_rev_p, en_cds, True),
        ("Ensembl_only_nonM_dropped_by_RefSeq", p_rev_p, en_cds, False),
        ("Concordant_EXACT_control", p_fwd_p, rs_cds, True),
    ]:
        df_x = pd.read_csv(csv_p)
        if grp_lbl == "Concordant_EXACT_control":
            sub = df_x[(df_x["matched"]) & (df_x["ref_cds1_len"] <= 15) & (df_x["fate"] == "EXACT_START_AND_DONOR") & (df_x["ref_starts_m"])]
        elif filt_m:
            sub = df_x[(df_x["matched"]) & (df_x["ref_cds1_len"] <= 15) & (df_x["dropped"]) & (df_x["ref_starts_m"])]
        else:
            sub = df_x[(df_x["matched"]) & (df_x["ref_cds1_len"] <= 15) & (df_x["dropped"]) & (~df_x["ref_starts_m"])]

        n_tot = len(sub)
        n_sup = 0
        n_exp_acc = 0
        for tid in sub["ref_tx_id"]:
            sup, any_r = check_intron1_blind_junc(tid, cds_d)
            if sup:
                n_sup += 1
            if any_r >= 2:
                n_exp_acc += 1
        arb_rows.append({
            "category": grp_lbl, "n_loci": n_tot,
            "n_expressed_acc": n_exp_acc,
            "n_blind_junc_supported_ge2": n_sup,
            "pct_all_supported": round(100.0 * n_sup / max(n_tot, 1), 2),
            "pct_expressed_supported": round(100.0 * n_sup / max(n_exp_acc, 1), 2),
        })
        print(f"  {grp_lbl:38s}: n={n_tot:3d} | Blind RNA-seq Intron1 supported={n_sup:3d} ({100*n_sup/max(n_tot,1):5.1f}% of all; {100*n_sup/max(n_exp_acc,1):5.1f}% of expressed n={n_exp_acc})")

pd.DataFrame(tcas_real_rows).to_csv(os.path.join(RES_DIR, "m3_tcas_real_dropped_rescue.csv"), index=False)
pd.DataFrame(arb_rows).to_csv(os.path.join(RES_DIR, "m3_pcit_bidirectional_arbitration.csv"), index=False)
print("\nMODULE 3 COMPLETE!")
