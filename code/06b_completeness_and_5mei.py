#!/usr/bin/env python3
"""Module 5: Protein-Mode insecta_odb10 (1,367 OrthoDB v10.1 HMMs) Completeness
Resolution Audit Across All 41 Same-Assembly Pairs (82 Canonical Proteomes) and
Validation of the Reference-Free 5'-Micro-Exon Integrity (5'-MEI) Diagnostic.

Computes:
1. Custom Python protein-mode insecta_odb10 completeness classifier (using official
   insecta_odb10 HMMs, scores_cutoff, and lengths_cutoff plus a custom 0.85x best-score
   paralog filter, calibrated head-to-head against official compleasm protein mode).
2. Gene-level resolution analysis:
   - Family-exclusion gap: CPR PF00379 representation inside insecta_odb10.
   - HMM length-tolerance gap: fraction of Exon-1-dropped insecta_odb10
     1-15 bp micro-exon orthologs still classified as 'Complete'.
3. Reference-free 5'-MEI diagnostic (requiring zero RefSeq twin or RNA-seq):
   - 5'-MEI_gff: comparator M+ 1-15 bp prevalence relative to 65-species RefSeq median.
   - 5'-MEI_clean: 5'-MEI_gff adjusted for untagged non-Met 5'-incomplete fragments.
   - 5'-MEI_CPR: comparator PF00379 (CPR) 1-15 bp capture rate relative to pan-insect baseline."""
import gzip
import os
import re
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import bio_path_prefix, run_bio_script, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_GEN = os.path.join(ROOT, "data", "raw", "genomes")
PFAM_HMM = os.path.join(ROOT, "data", "raw", "pfam", "insect_panel_20.hmm")
M1_CAN = os.path.join(ROOT, "data", "processed", "m1_canonical")
PFAM_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
M2_DIR = os.path.join(ROOT, "data", "processed", "m2_pairs")
BUSCO_LIN = os.path.join(ROOT, "data", "raw", "busco_insecta_odb10", "insecta_odb10")
OUT_DIR = os.path.join(ROOT, "data", "processed", "m5_busco")
RES_DIR = os.path.join(ROOT, "results")
os.makedirs(OUT_DIR, exist_ok=True)

HMMSEARCH = os.environ.get("HMMSEARCH_BIN", "hmmsearch")
DIAMOND = os.environ.get("DIAMOND_BIN", "diamond")


def wsl(p):
    return to_tool_path(p)


def load_fasta_dict(faa_path):
    seqs = {}
    opener = gzip.open if faa_path.endswith(".gz") else open
    pid = None
    buf = []
    with opener(faa_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith(">"):
                if pid is not None:
                    seqs[pid] = "".join(buf).strip()
                hdr = line[1:].strip().split()[0]
                pid = hdr
                buf = []
            else:
                buf.append(line.strip())
        if pid is not None:
            seqs[pid] = "".join(buf).strip()
    return seqs


def extract_comp_canonical(gff_path, faa_path):
    """Parse comparator GFF3 + FAA into 1 canonical (longest complete CDS) protein per gene,
    returning DataFrame with gene_id, tx_id, protein_id, n_cds, total_cds_len, cds1_len,
    starts_m, is_phase0, and seq."""
    seqs = load_fasta_dict(faa_path)
    # Also map versionless IDs for Ensembl/BRAKER matching
    seqs_nover = {k.split(".")[0]: k for k in seqs}

    tx_to_gene = {}
    tx_strand = {}
    tx_cds = defaultdict(list)
    tx_pid = {}
    tx_partial = set()

    opener = gzip.open if gff_path.endswith(".gz") else open
    with opener(gff_path, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) < 9:
                continue
            ftype, s_s, e_s, st, attrs_s = p[2], p[3], p[4], p[6], p[8]
            if ftype in ("mRNA", "transcript"):
                tid = gid = None
                for kv in attrs_s.split(";"):
                    if kv.startswith("ID="):
                        tid = kv[3:]
                    elif kv.startswith("Parent="):
                        gid = kv[7:]
                if tid:
                    tx_to_gene[tid] = gid or tid
                    tx_strand[tid] = st
            elif ftype == "CDS":
                s, e = int(s_s), int(e_s)
                pars = []
                pid = None
                is_part = False
                for kv in attrs_s.split(";"):
                    if kv.startswith("Parent="):
                        pars = kv[7:].split(",")
                    elif kv.startswith("protein_id="):
                        pid = kv[11:]
                    elif kv.startswith("ID=cds-") and pid is None:
                        pid = kv[7:]
                    elif kv.startswith("ID=CDS:") and pid is None:
                        pid = kv[7:]
                    elif kv.startswith("Name=") and pid is None:
                        pid = kv[5:]
                    elif kv.startswith("partial=true"):
                        is_part = True
                for par in pars:
                    tx_cds[par].append((s, e))
                    if par not in tx_strand:
                        tx_strand[par] = st
                    if pid and par not in tx_pid:
                        tx_pid[par] = pid
                    if is_part:
                        tx_partial.add(par)

    def resolve_seq(tid, pid):
        cands = []
        if pid:
            cands.extend([pid, pid.split(".")[0]])
        tclean = tid.replace("transcript:", "").replace("rna-", "")
        cands.extend([tid, tclean, tclean.split(".")[0]])
        for c in cands:
            if c in seqs:
                return c, seqs[c]
            if c in seqs_nover:
                k = seqs_nover[c]
                return k, seqs[k]
        return None, None

    gene_best = {}
    for tid, clist in tx_cds.items():
        gid = tx_to_gene.get(tid, tid)
        st = tx_strand.get(tid, "+")
        c_dedup = sorted(set(clist))
        c_ord = c_dedup if st == "+" else sorted(c_dedup, key=lambda x: (-x[1], -x[0]))
        tot_len = sum(e - s + 1 for s, e in c_ord)
        cds1_len = c_ord[0][1] - c_ord[0][0] + 1
        pid_key, seq = resolve_seq(tid, tx_pid.get(tid))
        if not seq or len(seq) < 10:
            continue
        starts_m = seq.upper().startswith("M")
        cds_partial = tid in tx_partial
        rec = (not cds_partial, tot_len, len(c_ord), tid, pid_key, gid, cds1_len, starts_m, cds_partial, seq)
        if gid not in gene_best or rec[:2] > gene_best[gid][:2]:
            gene_best[gid] = rec

    rows = []
    for gid, (_, tot_len, n_cds, tid, pid_key, _, cds1_len, starts_m, cds_partial, seq) in gene_best.items():
        rows.append({
            "gene_id": gid, "tx_id": tid, "protein_id": pid_key,
            "n_cds": n_cds, "total_cds_len": tot_len, "cds1_len": cds1_len,
            "starts_m": starts_m, "cds_partial": cds_partial, "is_phase0": (cds1_len % 3) == 0, "seq": seq,
        })
    return pd.DataFrame(rows)


def find_pair_files(slug, comp_class):
    d = os.path.join(RAW_GEN, slug)
    files = os.listdir(d)
    rgff = os.path.join(d, [f for f in files if f.endswith("refseq_genomic.gff.gz")][0])
    rfaa = os.path.join(d, [f for f in files if f.endswith("refseq_protein.faa.gz")][0])
    if comp_class == "GenBank_Community":
        cgff = os.path.join(d, [f for f in files if f.endswith("genbank_genomic.gff.gz")][0])
        cfaa = os.path.join(d, [f for f in files if f.endswith("genbank_protein.faa.gz")][0])
    elif comp_class == "Ensembl_Rapid_BRAKER":
        cgff = os.path.join(d, [f for f in files if "braker" in f and ".gff" in f][0])
        cfaa = os.path.join(d, [f for f in files if "braker" in f and (".faa" in f or ".fa" in f or ".pep" in f)][0])
    else:
        cgff = os.path.join(d, [f for f in files if "ensembl" in f and "braker" not in f and ".gff" in f][0])
        cfaa = os.path.join(d, [f for f in files if "ensembl" in f and "braker" not in f and (".faa" in f or ".fa" in f or ".pep" in f)][0])
    return rgff, rfaa, cgff, cfaa


def main():
    t_start = time.time()
    ps = pd.read_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"))
    sp65 = pd.read_csv(os.path.join(RES_DIR, "m1_species_microexon_summary.csv"))

    # Pan-insect 65-species RefSeq reference baselines (strictly from Module 1)
    # S30 used the original three-decimal percentage calibration. S1 now
    # exports six decimals for species-level reporting. Keep the S30 scale
    # stable and leave the higher-precision input file untouched.
    ref65_med_m15 = round(float(sp65["pct_micro_1to15"].median()), 3)
    ref65_med_ph0_m15 = float((100.0 * sp65["n_ph0_3to15"] / sp65["n_multi_cds"]).median())
    ref65_med_cpr_m15 = float(sp65["cpr_pct"].median())
    print(f"Pan-insect 65-species RefSeq baselines: m15={ref65_med_m15:.2f}%, ph0_m15={ref65_med_ph0_m15:.2f}%, CPR_m15={ref65_med_cpr_m15:.2f}%")

    # Step 1: Build unified 82-proteome canonical FASTA + per-comparator metadata cache
    all82_faa = os.path.join(OUT_DIR, "all82_canonical.faa")
    comp_meta_csv = os.path.join(OUT_DIR, "comp41_canonical_meta.csv.gz")
    comp_faa_41 = os.path.join(OUT_DIR, "comp41_canonical.faa")

    pair_idx_map = {p_idx: row["pair_id"] for p_idx, row in ps.iterrows()}
    comp_dfs = {}

    if os.path.exists(all82_faa) and os.path.getsize(all82_faa) > 400_000_000 and os.path.exists(comp_meta_csv):
        print("Step 1: Reusing cached all82_canonical.faa & comp41_canonical_meta.csv.gz!")
        meta_all = pd.read_csv(comp_meta_csv)
        for pid_str, g in meta_all.groupby("pair_id"):
            comp_dfs[pid_str] = g.copy()
    elif os.path.exists(all82_faa) and os.path.getsize(all82_faa) > 400_000_000 and os.path.exists(comp_faa_41):
        print("Step 1: Reusing cached all82_canonical.faa; extracting comparator GFF3/FAA metadata cache...")
        meta_frames = []
        for p_idx, row in ps.iterrows():
            pid_str = row["pair_id"]
            _, _, cgff, cfaa = find_pair_files(row["slug"], row["comparator_class"])
            cdf = extract_comp_canonical(cgff, cfaa).drop(columns=["seq"])
            cdf["pair_id"] = pid_str
            comp_dfs[pid_str] = cdf
            meta_frames.append(cdf)
            if (p_idx + 1) % 10 == 0 or p_idx == len(ps) - 1:
                print(f"  Cached comparator metadata {p_idx+1}/41 pairs")
        pd.concat(meta_frames, ignore_index=True).to_csv(comp_meta_csv, index=False, compression="gzip")
    else:
        print("Step 1: Extracting canonical 1-per-gene proteomes for all 41 same-assembly pairs (82 proteomes)...")
        meta_frames = []
        tmp_all = all82_faa + ".tmp"
        tmp_cmp = comp_faa_41 + ".tmp"
        with open(tmp_all, "w", encoding="utf-8") as fout_all, open(tmp_cmp, "w", encoding="utf-8") as fout_cmp:
            for p_idx, row in ps.iterrows():
                pid_str = row["pair_id"]
                slug = row["slug"]
                rgff, rfaa, cgff, cfaa = find_pair_files(slug, row["comparator_class"])

                rcan = pd.read_csv(os.path.join(M1_CAN, f"{slug}_canonical.csv"))
                rseqs = load_fasta_dict(rfaa)
                n_r = 0
                for _, rr in rcan.iterrows():
                    prot = rr["protein_id"]
                    seq = rseqs.get(prot)
                    if seq and len(seq) >= 10:
                        fout_all.write(f">P{p_idx:02d}|R|{prot}\n{seq}\n")
                        n_r += 1

                cdf = extract_comp_canonical(cgff, cfaa)
                assert n_r >= 5000, f"Low/empty RefSeq canonical proteome for {pid_str}: {n_r}"
                assert len(cdf) >= 5000, f"Low/empty comparator canonical proteome for {pid_str}: {len(cdf)}"
                for _, cr in cdf.iterrows():
                    hdr = f"P{p_idx:02d}|C|{cr['protein_id']}"
                    fout_all.write(f">{hdr}\n{cr['seq']}\n")
                    fout_cmp.write(f">{hdr}\n{cr['seq']}\n")
                cdf_m = cdf.drop(columns=["seq"]).copy()
                cdf_m["pair_id"] = pid_str
                comp_dfs[pid_str] = cdf_m
                meta_frames.append(cdf_m)
                if (p_idx + 1) % 10 == 0 or p_idx == len(ps) - 1:
                    print(f"  Prepared {p_idx+1}/41 pairs (latest {slug}: ref={n_r}, comp={len(cdf)})")
        os.replace(tmp_all, all82_faa)
        os.replace(tmp_cmp, comp_faa_41)
        pd.concat(meta_frames, ignore_index=True).to_csv(comp_meta_csv, index=False, compression="gzip")
        print(f"Built all82_canonical.faa ({os.path.getsize(all82_faa)/1e6:.1f} MB) in {time.time()-t_start:.1f}s")

    # Step 2: Run fast hmmsearch --cut_ga against pfam20.hmm on all 41 comparator proteomes (for reference-free CPR 5'-MEI!)
    comp_pfam_dom = os.path.join(OUT_DIR, "comp41_pfam20.domtblout")
    if not (os.path.exists(comp_pfam_dom) and os.path.getsize(comp_pfam_dom) > 10000):
        print("Step 2: Running hmmsearch --cut_ga (pfam20.hmm) on all 41 comparator proteomes in RAM /dev/shm...")
        t_pf = time.time()
        sh_pf = os.path.join(OUT_DIR, "_run_pfam41.sh")
        with open(sh_pf, "w", encoding="utf-8", newline="\n") as sf:
            sf.write("#!/usr/bin/env bash\nset -e\n")
            if bio_path_prefix():
                sf.write(bio_path_prefix() + "\n")
            sf.write("SHM_BASE=$([ -d /dev/shm ] && echo /dev/shm || echo \"${TMPDIR:-/tmp}\")\n")
            sf.write("WORK_PF=$(mktemp -d \"$SHM_BASE/pf41_XXXXXX\")\n")
            sf.write("trap 'rm -rf \"$WORK_PF\"' EXIT\n")
            sf.write(f"cp '{wsl(PFAM_HMM)}' \"$WORK_PF/p.hmm\"\n")
            sf.write(f"cp '{wsl(comp_faa_41)}' \"$WORK_PF/c.faa\"\n")
            sf.write(f"{HMMSEARCH} --cpu 12 --noali --cut_ga --domtblout \"$WORK_PF/out.dom\" \"$WORK_PF/p.hmm\" \"$WORK_PF/c.faa\" > /dev/null\n")
            sf.write(f"cp \"$WORK_PF/out.dom\" '{wsl(comp_pfam_dom)}'\n")
        run_bio_script(sh_pf, check=True)
        print(f"  Comparator pfam20 scan completed in {time.time()-t_pf:.1f}s")

    comp_cpr_by_pidx = defaultdict(set)
    comp_s6e_by_pidx = defaultdict(set)
    with open(comp_pfam_dom, encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            pts = line.split()
            if len(pts) < 5:
                continue
            tag_id, pf_acc = pts[0], pts[4]
            if not tag_id.startswith("P"):
                continue
            p_idx = int(tag_id[1:3])
            prot_id = tag_id.split("|", 2)[2]
            if pf_acc.startswith("PF00379"):
                comp_cpr_by_pidx[p_idx].add(prot_id)
            elif pf_acc.startswith("PF01092"):
                comp_s6e_by_pidx[p_idx].add(prot_id)

    # Step 3: Run OFFICIAL insecta_odb10 (1,367 HMMs) across ALL 82 proteomes using
    # DIAMOND --sensitive -e 1e-2 pre-routing against official ancestral_variants +
    # 12-worker parallel targeted hmmsearch (-Z 20000 -E 1e-3) in RAM /dev/shm!
    # (Applies official bitscore & length cutoff math with temporary scratch directory cleanup.)
    busco_dom_gz = os.path.join(OUT_DIR, "all82_insecta_odb10.domtblout.gz")
    if not (os.path.exists(busco_dom_gz) and os.path.getsize(busco_dom_gz) > 1_000_000):
        print("Step 3: Running DIAMOND ancestral_variants routing + 12-worker RAM /dev/shm targeted insecta_odb10 hmmsearch...")
        t_b = time.time()
        anc_var = os.path.join(BUSCO_LIN, "ancestral_variants")
        hmms_dir = os.path.join(BUSCO_LIN, "hmms")
        py_worker = os.path.join(OUT_DIR, "_run_targeted_hmm.py")
        with open(py_worker, "w", encoding="utf-8", newline="\n") as wf:
            wf.write("""#!/usr/bin/env python3
import concurrent.futures, gzip, os, subprocess, sys, tempfile
from collections import defaultdict

work = sys.argv[4] if len(sys.argv) > 4 else os.path.join("/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir(), "busco82")
faa_p = os.path.join(work, "all82.faa")
tsv_p = os.path.join(work, "routes.tsv")
hmm_dir = sys.argv[1]
hmmsearch = sys.argv[2]
out_gz = sys.argv[3]

# Read all82 sequences into RAM
seqs = {}
cur = None; buf = []
with open(faa_p, "r", encoding="utf-8", errors="replace") as f:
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

# Map each busco_id -> set of candidate protein IDs routed by DIAMOND (E <= 1e-2)
busco_cands = defaultdict(set)
with open(tsv_p, "r", encoding="utf-8") as f:
    for line in f:
        q, s = line.rstrip("\\n").split("\\t")[:2]
        bid = s.split("_")[0]
        busco_cands[bid].add(q)

print(f"  Routed {len(busco_cands)}/1367 BUSCOs (mean {sum(len(v) for v in busco_cands.values())/max(1,len(busco_cands)):.1f} candidate proteins/BUSCO)", flush=True)

def run_one(item):
    bid, pids = item
    hmm_p = os.path.join(hmm_dir, f"{bid}.hmm")
    if not os.path.exists(hmm_p) or not pids:
        return ""
    cfaa = os.path.join(work, f"c_{bid}.faa")
    cdom = os.path.join(work, f"c_{bid}.dom")
    with open(cfaa, "w", encoding="utf-8") as f:
        for pid in pids:
            s = seqs.get(pid)
            if s:
                f.write(f">{pid}\\n{s}\\n")
    subprocess.run(
        [hmmsearch, "--cpu", "1", "--noali", "-Z", "20000", "-E", "1e-3", "--domtblout", cdom, hmm_p, cfaa],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True,
    )
    txt = ""
    if os.path.exists(cdom):
        with open(cdom, "r", encoding="utf-8", errors="replace") as f:
            txt = "".join(ln for ln in f if not ln.startswith("#"))
        os.remove(cdom)
    if os.path.exists(cfaa):
        os.remove(cfaa)
    return txt

items = sorted(busco_cands.items())
with gzip.open(out_gz, "wt", encoding="utf-8") as gz_out:
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for chunk in ex.map(run_one, items):
            if chunk:
                gz_out.write(chunk)
print("  Targeted 1,367-HMM hmmsearch complete!", flush=True)
""")
        sh_b = os.path.join(OUT_DIR, "_run_busco82.sh")
        with open(sh_b, "w", encoding="utf-8", newline="\n") as sf:
            sf.write("#!/usr/bin/env bash\nset -e\n")
            if bio_path_prefix():
                sf.write(bio_path_prefix() + "\n")
            sf.write("SHM_BASE=$([ -d /dev/shm ] && echo /dev/shm || echo \"${TMPDIR:-/tmp}\")\n")
            sf.write("WORK=$(mktemp -d \"$SHM_BASE/busco82_XXXXXX\")\n")
            sf.write("export TMPDIR=\"$WORK\"\n")
            sf.write("mkdir -p \"$WORK/hmms\"\n")
            sf.write("trap 'rm -rf \"$WORK\"' EXIT\n")
            sf.write(f"cp '{wsl(all82_faa)}' \"$WORK/all82.faa\"\n")
            sf.write(f"cp '{wsl(anc_var)}' \"$WORK/anc_var.faa\"\n")
            sf.write(f"cp '{wsl(hmms_dir)}'/*.hmm \"$WORK/hmms/\"\n")
            sf.write(f"{DIAMOND} makedb --in \"$WORK/anc_var.faa\" -d \"$WORK/anc.dmnd\" --quiet\n")
            sf.write(
                f"{DIAMOND} blastp -q \"$WORK/all82.faa\" -d \"$WORK/anc.dmnd\" "
                f"-o \"$WORK/routes.tsv\" -f 6 qseqid sseqid evalue --sensitive -e 1e-2 "
                f"--max-target-seqs 20 --threads 12 --quiet\n"
            )
            sf.write(
                f"python3 '{wsl(py_worker)}' \"$WORK/hmms\" '{HMMSEARCH}' \"$WORK/all82.dom.gz\" \"$WORK\"\n"
            )
            sf.write(f"cp \"$WORK/all82.dom.gz\" '{wsl(busco_dom_gz)}'\n")
        run_bio_script(sh_b, check=True)
        print(f"  Completed 82-proteome insecta_odb10 hmmsearch in {time.time()-t_b:.1f}s "
              f"({os.path.getsize(busco_dom_gz)/1e6:.1f} MB gzipped)")

    # Step 4: Score official insecta_odb10 BUSCO v5 completeness for all 82 proteomes
    print("Step 4: Parsing official insecta_odb10 cutoffs and scoring all 82 proteomes + marker-group completeness...")
    scores_cut = {}
    with open(os.path.join(BUSCO_LIN, "scores_cutoff")) as f:
        for line in f:
            b, sc = line.strip().split()
            scores_cut[b] = float(sc)
    lengths_cut = {}
    with open(os.path.join(BUSCO_LIN, "lengths_cutoff")) as f:
        for line in f:
            pts = line.strip().split()
            lengths_cut[pts[0]] = (max(float(pts[2]), 1.0), float(pts[3]))
    n_busco_tot = len(scores_cut)

    # hits[(p_idx, role)][busco_id][prot_id] = [full_score, [(h_from, h_to)]]
    hits = defaultdict(lambda: defaultdict(dict))
    with gzip.open(busco_dom_gz, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                continue
            pts = line.split()
            if len(pts) < 22:
                continue
            tag_id, busco = pts[0], pts[3]
            if busco not in scores_cut:
                continue
            full_sc = float(pts[7])
            if full_sc < scores_cut[busco]:
                continue
            p_idx = int(tag_id[1:3])
            role = tag_id[4]
            prot_id = tag_id.split("|", 2)[2]
            h_from, h_to = int(pts[15]), int(pts[16])
            d = hits[(p_idx, role)][busco]
            if prot_id not in d:
                d[prot_id] = [full_sc, []]
            d[prot_id][1].append((h_from, h_to))

    def merged_len(ivs):
        ivs = sorted(ivs)
        tot = 0
        cs, ce = ivs[0]
        for s, e in ivs[1:]:
            if s <= ce + 1:
                ce = max(ce, e)
            else:
                tot += ce - cs + 1
                cs, ce = s, e
        tot += ce - cs + 1
        return tot

    def score_proteome(hmap):
        s_cnt = d_cnt = f_cnt = 0
        prot_status = {}  # prot_id -> (busco_id, status)
        busco_status = {}  # busco_id -> (status, best_prot_id)
        for b, sc_cut in scores_cut.items():
            if b not in hmap:
                busco_status[b] = ("Missing", None)
                continue
            sig, mu = lengths_cut[b]
            best_sc = max(v[0] for v in hmap[b].values())
            comp_p = []
            frag_p = []
            for pid, (fsc, ivs) in hmap[b].items():
                if fsc < 0.85 * best_sc:
                    continue
                ml = merged_len(ivs)
                if ml >= mu - 2.0 * sig:
                    comp_p.append((fsc, pid))
                    prot_status[pid] = (b, "Complete")
                else:
                    frag_p.append((fsc, pid))
                    if pid not in prot_status:
                        prot_status[pid] = (b, "Fragmented")
            if len(comp_p) == 1:
                s_cnt += 1
                busco_status[b] = ("Single", comp_p[0][1])
            elif len(comp_p) > 1:
                d_cnt += 1
                comp_p.sort(reverse=True)
                busco_status[b] = ("Duplicated", comp_p[0][1])
            elif frag_p:
                f_cnt += 1
                frag_p.sort(reverse=True)
                busco_status[b] = ("Fragmented", frag_p[0][1])
            else:
                busco_status[b] = ("Missing", None)
        m_cnt = n_busco_tot - s_cnt - d_cnt - f_cnt
        return {
            "C_pct": round(100.0 * (s_cnt + d_cnt) / n_busco_tot, 2),
            "S_pct": round(100.0 * s_cnt / n_busco_tot, 2),
            "D_pct": round(100.0 * d_cnt / n_busco_tot, 2),
            "F_pct": round(100.0 * f_cnt / n_busco_tot, 2),
            "M_pct": round(100.0 * m_cnt / n_busco_tot, 2),
            "prot_status": prot_status,
            "busco_status": busco_status,
        }

    # Load RefSeq CPR sets from m1_pfam
    ref_cpr_by_slug = {}
    for slug in ps["slug"].unique():
        s = set()
        fp = os.path.join(PFAM_DIR, f"{slug}_pfam20.domtblout")
        if os.path.exists(fp):
            with open(fp, encoding="utf-8", errors="replace") as f:
                for line in f:
                    if not line.startswith("#"):
                        pts = line.split()
                        if len(pts) >= 5 and pts[4].startswith("PF00379"):
                            s.add(pts[0])
        ref_cpr_by_slug[slug] = s

    pair_rows = []
    gene_blind_records = []

    for p_idx, row in ps.iterrows():
        pid_str = row["pair_id"]
        slug = row["slug"]
        subgrp = (
            "GenBank_BGI_7" if row["comparator_provider"] == "BGI"
            else ("GenBank_NonBGI_14" if row["comparator_class"] == "GenBank_Community"
                  else ("Ensembl_Rapid_BRAKER_1" if row["comparator_class"] == "Ensembl_Rapid_BRAKER"
                        else "Ensembl_Rapid_GeneBuild_19"))
        )

        ref_sc = score_proteome(hits[(p_idx, "R")])
        cmp_sc = score_proteome(hits[(p_idx, "C")])

        # Reference-free 5'-MEI strictly from comparator canonical table + comparator PF00379
        cdf = comp_dfs[pid_str]
        c_comp = cdf[~cdf["cds_partial"]] if "cds_partial" in cdf.columns else cdf
        c_multi = c_comp[c_comp["n_cds"] >= 2]
        c_multi_m = c_multi[c_multi["starts_m"]]
        c_m15_all = c_multi[c_multi["cds1_len"] <= 15]
        c_m15_m = c_multi_m[c_multi_m["cds1_len"] <= 15]
        c_ph0_m = c_m15_m[c_m15_m["is_phase0"]]

        comp_m15_mplus_pct = round(100.0 * len(c_m15_m) / max(1, len(c_multi_m)), 2)
        comp_ph0_m15_pct = round(100.0 * len(c_ph0_m) / max(1, len(c_multi_m)), 2)
        comp_non_m_m15_pct = round(100.0 * (len(c_m15_all) - len(c_m15_m)) / max(1, len(c_m15_all)), 2)

        cpr_set = comp_cpr_by_pidx[p_idx]
        c_cpr_multi_m = c_multi_m[c_multi_m["protein_id"].isin(cpr_set)]
        comp_cpr_n = len(c_cpr_multi_m)
        comp_cpr_m15_pct = round(100.0 * (c_cpr_multi_m["cds1_len"] <= 15).mean(), 2) if comp_cpr_n > 0 else np.nan

        mei_gff = round(min(1.0, comp_m15_mplus_pct / ref65_med_m15), 4)
        mei_ph0 = round(min(1.0, comp_ph0_m15_pct / ref65_med_ph0_m15), 4)
        mei_cpr = round(min(1.0, comp_cpr_m15_pct / ref65_med_cpr_m15), 4) if not np.isnan(comp_cpr_m15_pct) else np.nan
        mei_clean = round(mei_gff * (1.0 - comp_non_m_m15_pct / 100.0), 4)
        mei_composite = round(0.5 * mei_gff + 0.5 * mei_cpr, 4) if not np.isnan(mei_cpr) else mei_gff

        # Gene-level cross-reference of RefSeq insecta_odb10 Complete genes with m2_pairs/{pair_id}_fwd.csv
        fwd = pd.read_csv(os.path.join(M2_DIR, f"{pid_str}_fwd.csv"))
        fwd_m = fwd[fwd["ref_starts_m"]].copy()
        ref_busco_prots = {pid: b for pid, (b, st) in ref_sc["prot_status"].items() if st == "Complete"}
        ref_cpr_set = ref_cpr_by_slug[slug]

        fwd_busco = fwd_m[fwd_m["ref_protein_id"].isin(ref_busco_prots)].copy()
        n_busco_in_fwd = len(fwd_busco)
        n_busco_cpr = int(fwd_busco["ref_protein_id"].isin(ref_cpr_set).sum())
        n_busco_micro15 = int((fwd_busco["ref_cds1_len"] <= 15).sum())

        # Check every matched RefSeq BUSCO gene: if it's a 1-15 bp micro-exon AND DROPPED in comparator,
        # record BUSCO-group level status (cmp_sc["busco_status"][busco_id]) for that BUSCO group in comparator
        # (a Complete call at the BUSCO-group level does not necessarily identify the same matched comparator protein).
        b_drop_mic = fwd_busco[(fwd_busco["matched"]) & (fwd_busco["ref_cds1_len"] <= 15) & (fwd_busco["dropped"])]
        for _, br in b_drop_mic.iterrows():
            b_id = ref_busco_prots[br["ref_protein_id"]]
            c_st, _ = cmp_sc["busco_status"].get(b_id, ("Missing", None))
            gene_blind_records.append({
                "pair_id": pid_str, "species": row["species"], "order": row["order"], "subgroup": subgrp,
                "busco_id": b_id, "ref_protein_id": br["ref_protein_id"], "comp_protein_id": br["comp_protein_id"],
                "ref_cds1_len": int(br["ref_cds1_len"]), "fate": br["fate"],
                "comp_busco_status": c_st,
                "still_complete": c_st in ("Single", "Duplicated"),
            })

        pair_rows.append({
            "pair_id": pid_str, "slug": slug, "species": row["species"], "order": row["order"],
            "comparator_class": row["comparator_class"], "comparator_provider": row["comparator_provider"],
            "subgroup": subgrp,
            "ref_busco_C_pct": ref_sc["C_pct"], "ref_busco_S_pct": ref_sc["S_pct"],
            "ref_busco_D_pct": ref_sc["D_pct"], "ref_busco_F_pct": ref_sc["F_pct"], "ref_busco_M_pct": ref_sc["M_pct"],
            "comp_busco_C_pct": cmp_sc["C_pct"], "comp_busco_S_pct": cmp_sc["S_pct"],
            "comp_busco_D_pct": cmp_sc["D_pct"], "comp_busco_F_pct": cmp_sc["F_pct"], "comp_busco_M_pct": cmp_sc["M_pct"],
            "delta_busco_C_pp": round(cmp_sc["C_pct"] - ref_sc["C_pct"], 2),
            "fwd_micro15_dropped_pct": row["fwd_micro15_dropped_pct"],
            "fwd_norm60_dropped_pct": row["fwd_norm60_dropped_pct"],
            "dropout_delta_pp": row["dropout_delta_pp"],
            "comp_m15_mplus_pct": comp_m15_mplus_pct,
            "comp_ph0_m15_pct": comp_ph0_m15_pct,
            "comp_non_m_m15_pct": comp_non_m_m15_pct,
            "comp_cpr_n": comp_cpr_n,
            "comp_cpr_m15_pct": comp_cpr_m15_pct,
            "mei_gff": mei_gff, "mei_clean": mei_clean, "mei_cpr": mei_cpr, "mei_composite": mei_composite,
            "n_busco_matched_fwd": n_busco_in_fwd,
            "n_busco_cpr_pf00379": n_busco_cpr,
            "n_busco_micro15": n_busco_micro15,
            "pct_busco_micro15": round(100.0 * n_busco_micro15 / max(1, n_busco_in_fwd), 2),
            "n_busco_micro15_dropped": len(b_drop_mic),
        })

    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(os.path.join(RES_DIR, "m5_busco_41pairs_summary.csv"), index=False)

    df_gb = pd.DataFrame(gene_blind_records)
    df_gb.to_csv(os.path.join(RES_DIR, "m5_dropped_orthologs_detail.csv"), index=False)
    # Summarize marker-group completeness retention by subgroup AND by failure mode
    gb_sum_rows = []
    for grp_type, col in [("ALL", None), ("subgroup", "subgroup"), ("fate", "fate")]:
        if col is None:
            n_tot = len(df_gb)
            n_comp = int(df_gb["still_complete"].sum())
            n_frag = int((df_gb["comp_busco_status"] == "Fragmented").sum())
            n_miss = int((df_gb["comp_busco_status"] == "Missing").sum())
            gb_sum_rows.append({
                "stratum_type": "ALL", "stratum": "ALL_41_pairs",
                "n_dropped_busco_micro15": n_tot,
                "n_still_complete": n_comp, "pct_still_complete": round(100.0 * n_comp / max(1, n_tot), 2),
                "n_fragmented": n_frag, "pct_fragmented": round(100.0 * n_frag / max(1, n_tot), 2),
                "n_missing": n_miss, "pct_missing": round(100.0 * n_miss / max(1, n_tot), 2),
            })
        else:
            for val, g in df_gb.groupby(col):
                n_tot = len(g)
                n_comp = int(g["still_complete"].sum())
                n_frag = int((g["comp_busco_status"] == "Fragmented").sum())
                n_miss = int((g["comp_busco_status"] == "Missing").sum())
                gb_sum_rows.append({
                    "stratum_type": grp_type, "stratum": val,
                    "n_dropped_busco_micro15": n_tot,
                    "n_still_complete": n_comp, "pct_still_complete": round(100.0 * n_comp / max(1, n_tot), 2),
                    "n_fragmented": n_frag, "pct_fragmented": round(100.0 * n_frag / max(1, n_tot), 2),
                    "n_missing": n_miss, "pct_missing": round(100.0 * n_miss / max(1, n_tot), 2),
                })
    df_gb_sum = pd.DataFrame(gb_sum_rows)
    df_gb_sum.to_csv(os.path.join(RES_DIR, "m5_busco_gene_level_blindness.csv"), index=False)

    # Benchmark BUSCO vs Reference-Free 5'-MEI for detecting true 1-15 bp dropout across 41 pairs!
    bench_rows = []
    for metric_col, label in [
        ("comp_busco_C_pct", "Comparator BUSCO Complete (%)"),
        ("delta_busco_C_pp", "Delta BUSCO Complete (Comp - RefSeq, pp)"),
        ("comp_m15_mplus_pct", "Reference-free M+ 1-15 bp prevalence (%)"),
        ("comp_ph0_m15_pct", "Reference-free M+ Phase-0 3-15 bp prevalence (%)"),
        ("comp_cpr_m15_pct", "Reference-free CPR PF00379 1-15 bp rate (%)"),
        ("mei_gff", "5'-MEI_gff (zero-dependency GFF3+FASTA)"),
        ("mei_clean", "5'-MEI_clean (GFF3+FASTA, non-M penalized)"),
        ("mei_cpr", "5'-MEI_CPR (PF00379-targeted)"),
        ("mei_composite", "5'-MEI_composite (0.5 GFF + 0.5 CPR)"),
    ]:
        sub = df_pair.dropna(subset=[metric_col, "fwd_micro15_dropped_pct", "dropout_delta_pp"])
        rho_drop, p_drop = spearmanr(sub[metric_col], sub["fwd_micro15_dropped_pct"])
        rho_del, p_del = spearmanr(sub[metric_col], sub["dropout_delta_pp"])
        # Also Spearman within non-BGI pairs (34 pairs) to prove it's not driven solely by BGI!
        sub_nb = sub[sub["subgroup"] != "GenBank_BGI_7"]
        rho_nb, p_nb = spearmanr(sub_nb[metric_col], sub_nb["fwd_micro15_dropped_pct"])
        bench_rows.append({
            "metric": metric_col, "label": label, "n_pairs": len(sub),
            "spearman_vs_micro15_dropout": round(float(rho_drop), 4),
            "p_vs_micro15_dropout": float(p_drop),
            "spearman_vs_dropout_delta_pp": round(float(rho_del), 4),
            "p_vs_dropout_delta_pp": float(p_del),
            "spearman_excl_BGI_34pairs": round(float(rho_nb), 4),
            "p_excl_BGI_34pairs": float(p_nb),
        })
    df_bench = pd.DataFrame(bench_rows)
    df_bench.to_csv(os.path.join(RES_DIR, "m5_busco_vs_5mei_benchmark.csv"), index=False)

    print("\n=== SUBGROUP SUMMARY: BUSCO vs TRUE DROPOUT vs 5'-MEI ===")
    print(df_pair.groupby("subgroup")[[
        "ref_busco_C_pct", "comp_busco_C_pct", "delta_busco_C_pp",
        "fwd_micro15_dropped_pct", "dropout_delta_pp", "comp_m15_mplus_pct", "comp_cpr_m15_pct", "mei_composite"
    ]].mean().round(2).to_string())
    print(f"\nTotal RefSeq BUSCO orthologs with PF00379 CPR across all 41 pairs: {int(df_pair['n_busco_cpr_pf00379'].sum())}")
    print(f"Mean % of RefSeq BUSCO orthologs with 1-15 bp start: {df_pair['pct_busco_micro15'].mean():.2f}%")
    print("\n=== MARKER-GROUP COMPLETENESS (Exon-1-Dropped insecta_odb10 1-15 bp Orthologs) ===")
    print(df_gb_sum.to_string(index=False))
    print("\n=== DIAGNOSTIC BENCHMARK: BUSCO vs REFERENCE-FREE 5'-MEI (41 PAIRS) ===")
    print(df_bench[["metric", "spearman_vs_micro15_dropout", "p_vs_micro15_dropout", "spearman_vs_dropout_delta_pp", "spearman_excl_BGI_34pairs"]].to_string(index=False))


if __name__ == "__main__":
    main()
