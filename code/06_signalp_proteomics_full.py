#!/usr/bin/env python3
"""Module 4: Downstream Biological Consequences of Initial Coding Micro-Exon Dropout:
(A) Phobius Signal Peptide Loss, Spurious TM Conversion, & Downstream-Anchored Cleavage Site Shift
    across Real Cross-Pipeline Dropped Pairs (Multi-Order Panel B) + 4-Order Systematic Exon-1 Ablation,
(B) Experimental MS/MS Proteomics Peptide & Whole-Protein Disappearance in PeptideAtlas
    D. melanogaster (202604, 536,704 peptides) and A. mellifera (201309, 35,074 peptides),
    highlighting CPR internal-Methionine depletion amplification."""
import argparse
import gzip
import hashlib
import json
import math
import os
import tempfile
import time
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
M1_DIR = os.path.join(ROOT, "data", "processed", "m1_canonical")
HMM_DIR = os.path.join(ROOT, "data", "processed", "m1_pfam")
M2_DIR = os.path.join(ROOT, "data", "processed", "m2_pairs")
M4_DIR = os.path.join(ROOT, "data", "processed", "m4_downstream")
RES_DIR = os.path.join(ROOT, "results")


def read_fasta_dict(path):
    seqs = {}
    opener = gzip.open if path.endswith(".gz") else open
    cur_keys = []
    chunks = []
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                if cur_keys:
                    s = "".join(chunks).replace("*", "").strip().upper()
                    for k in cur_keys:
                        seqs[k] = s
                hdr = line[1:].strip()
                tok0 = hdr.split()[0]
                cur_keys = [tok0]
                if "." in tok0:
                    cur_keys.append(tok0.split(".")[0])
                for tok in hdr.split()[1:]:
                    if tok.startswith("transcript:"):
                        tval = tok[len("transcript:"):]
                        cur_keys.append(tval)
                        if "." in tval:
                            cur_keys.append(tval.split(".")[0])
                chunks = []
            else:
                chunks.append(line.strip())
        if cur_keys:
            s = "".join(chunks).replace("*", "").strip().upper()
            for k in cur_keys:
                seqs[k] = s
    return seqs


def lookup_seq(seq_dict, pid, tid, gid):
    cands = [str(pid), str(tid), str(gid)]
    for c in list(cands):
        if not c or c == "nan":
            continue
        for pref in ("CDS:", "transcript:", "rna-"):
            if c.startswith(pref):
                cands.append(c[len(pref):])
        if "." in c:
            cands.append(c.split(".")[0])
    for c in cands:
        if c in seq_dict:
            return seq_dict[c]
    return None


def run_phobius_batch(seq_dict, cache_path, batch_size=80):
    # Build a fresh view of the active requests. The last complete cache stays
    # on disk until the current run has a validated answer for every input.
    previous = {}
    cache = {}
    if os.path.exists(cache_path):
        with open(cache_path, encoding="utf-8") as f:
            previous = json.load(f)

    def valid_prediction(rec, expected_len):
        if not isinstance(rec, dict) or rec.get("length") != expected_len:
            return False
        if type(rec.get("signal_peptide")) is not bool:
            return False
        tm = rec.get("transmembrane_count")
        if type(tm) is not int or tm < 0:
            return False
        site = rec.get("cleavage_site")
        if rec["signal_peptide"]:
            if type(site) is not int or not 1 <= site <= expected_len:
                return False
            feats = rec.get("features")
            if not isinstance(feats, list) or any(not isinstance(f, dict) for f in feats):
                return False
            for label in ("n", "h"):
                parts = [f for f in feats if f.get("label") == label]
                if len(parts) != 1:
                    return False
                start, stop = parts[0].get("start"), parts[0].get("stop")
                if type(start) is not int or type(stop) is not int or not 1 <= start <= stop <= site:
                    return False
        return True

    valid_aa = set("ACDEFGHIKLMNPQRSTVWY")
    def clean_seq(s):
        return "".join(ch if ch in valid_aa else "A" for ch in s[:1500])

    def seq_sig(s_clean):
        return hashlib.sha256(f"phobius_v1|cap=1500|nonstd=A|{s_clean}".encode("utf-8")).hexdigest()

    # Key-and-sequence-hash validated cache: invalidates whenever sequence content changes under the same ID!
    todo = []
    for k, v in seq_dict.items():
        cs = clean_seq(v)
        if len(cs) < 20:
            raise ValueError(f"Unexpected short Phobius input: {k}")
        sig = seq_sig(cs)
        cached = previous.get(k)
        if valid_prediction(cached, len(cs)) and cached.get("_seq_sha256") == sig:
            cache[k] = cached
            continue
        todo.append((k, cs))
    # Deduplicate identical sequences to minimize API traffic
    by_seq = defaultdict(list)
    for k, s in todo:
        by_seq[s].append(k)
    unique_items = [(ks[0], s) for s, ks in by_seq.items()]
    print(f"  Phobius API: {len(seq_dict)} requested, {len(seq_dict)-len(todo)} cached, {len(unique_items)} unique sequences to query")

    def query_one(items):
        lines = [f">{sid}\n{s}" for sid, s in items]
        body = json.dumps({"sequence": "\n".join(lines) + "\n"}).encode("utf-8")
        req = urllib.request.Request(
            "https://phobius.sbc.su.se/api/predict",
            data=body,
            headers={"Content-Type": "application/json", "User-Agent": "InsectMicroexonStudy/1.0"},
        )
        for att in range(3):
            try:
                with urllib.request.urlopen(req, timeout=90) as resp:
                    res = json.loads(resp.read().decode("utf-8"))
                expected = dict(items)
                received = {}
                for pred in res["predictions"]:
                    pid = pred["id"]
                    if pid not in expected or pid in received:
                        raise ValueError("Unexpected or duplicate Phobius ID")
                    if not valid_prediction(pred, len(expected[pid])):
                        raise ValueError(f"Incomplete or malformed Phobius prediction: {pid}")
                    received[pid] = pred
                if received.keys() != expected.keys():
                    raise ValueError("Incomplete Phobius batch")
                for pid, pred in received.items():
                    s_orig = expected[pid]
                    sig_orig = seq_sig(s_orig)
                    for alias_k in by_seq[s_orig]:
                        rec = dict(pred)
                        rec["id"] = alias_k
                        rec["_seq_sha256"] = sig_orig
                        cache[alias_k] = rec
                return True
            except (OSError, ValueError, KeyError, TypeError) as e:
                if att == 2:
                    print(f"    Phobius batch failed (n={len(items)}): {e}")
                    return False
                time.sleep(2 * (att + 1))
        return False

    for i in range(0, len(unique_items), batch_size):
        chunk = unique_items[i:i+batch_size]
        ok = query_one(chunk)
        if not ok and len(chunk) > 10:
            for j in range(0, len(chunk), 10):
                if not query_one(chunk[j:j+10]):
                    raise RuntimeError("Unresolved Phobius sub-batch. Scoring aborted.")
        elif not ok:
            raise RuntimeError("Unresolved Phobius batch. Scoring aborted.")
        if (i // batch_size + 1) % 5 == 0:
            print(f"    Phobius queried {min(i+batch_size, len(unique_items))}/{len(unique_items)}...")
        time.sleep(0.3)
    if cache.keys() != seq_dict.keys():
        raise RuntimeError("Incomplete Phobius cache. Scoring aborted.")
    # Restore request order after deduplication and partial cache hits.
    cache = {key: cache[key] for key in seq_dict}
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(cache_path))) as tmp:
        staging = os.path.join(tmp, "complete.json")
        with open(staging, "w", encoding="utf-8") as f:
            json.dump(cache, f)
        os.replace(staging, cache_path)
    return cache


def find_downstream_anchored_cs_shift(ref_seq, comp_seq, ref_cs, comp_cs):
    """Align mature downstream sequence using first shared 12-aa anchor strictly downstream of SP cleavage,
    making cleavage-site shift 100% invariant to C-terminal alternative splicing."""
    if pd.isna(ref_cs) or pd.isna(comp_cs):
        return np.nan
    r_cs = int(ref_cs); c_cs = int(comp_cs)
    start_search = max(r_cs + 3, 30)
    for pos in range(start_search, len(ref_seq) - 12 + 1):
        kmer = ref_seq[pos: pos + 12]
        c_pos = comp_seq.find(kmer)
        if c_pos != -1:
            return abs((pos - r_cs) - (c_pos - c_cs))
    return np.nan


def find_first_downstream_m(seq, cds1_len):
    st_aa = int(math.ceil(cds1_len / 3.0))
    if st_aa >= len(seq):
        return -1
    return seq.find("M", st_aa)




# Order and membership are part of the published Phobius analysis. The ID panel
# contains no model outputs. New surveys can opt into the original random draws.
def read_frozen_panel(path):
    with gzip.open(path, "rb") as infile:
        data = infile.read()
    if hashlib.sha256(data).hexdigest() != "8973c56ba3b5ff533d6f35326714f216d09a901e200764b664ccefa7edc6cccc":
        raise ValueError("Incorrect frozen Phobius panel. Check the release checksum.")
    import io
    return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)


def select_frozen(frame, panel, block, arm):
    wanted = panel.loc[(panel.block == block) & (panel.arm == arm)]
    pairs = arm in ("DROPPED_MICRO15", "EXACT_MICRO15")
    id_col = "ref_protein_id" if pairs else "protein_id"
    ids = wanted.protein.tolist()
    pick = frame[frame[id_col].astype(str).isin(ids)].copy()
    pick.index = pick[id_col].astype(str)
    if not ids or pick.index.has_duplicates or set(pick.index) != set(ids):
        raise ValueError(f"Frozen IDs missing, ineligible or ambiguous in {block} / {arm}")
    pick = pick.loc[ids]
    if pairs:
        if (pick.comp_protein_id.astype(str).tolist() != wanted.comp.tolist()
                or pick.fate.tolist() != wanted.fate.tolist()):
            raise ValueError(f"Comparator or fate changed in {block} / {arm}")
    if arm != "NORM60":
        column = "ref_cds1_len" if pairs else "cds1_len"
        if pick[column].astype(int).tolist() != wanted.cds1.astype(int).tolist():
            raise ValueError(f"First coding length changed in {block} / {arm}")
    return pick.reset_index(drop=True)


def check_panel_inputs(panel, seqs):
    sizes = {}
    for r in panel.itertuples(index=False):
        if r.arm in ("INTACT", "NORM60"):
            sizes[f"abl|{r.block}|{r.arm}|{r.protein}"] = int(r.length)
            if int(r.other_length):
                sizes[f"abl|{r.block}|TRUNC|{r.protein}"] = int(r.other_length)
        else:
            sizes[f"{r.block}|REF|{r.protein}"] = int(r.length)
            sizes[f"{r.block}|CMP|{r.protein}"] = int(r.other_length)
    if len(sizes) != 8019 or sizes.keys() != seqs.keys():
        raise ValueError("Phobius input keys differ from the published panel")
    if any(min(1500, len(seqs[k])) != n for k, n in sizes.items()):
        raise ValueError("Unexpected Phobius input length")
    print(f"Confirmed {len(panel)} panel rows and {len(sizes)} request IDs and sizes.")


def main():
    os.makedirs(M4_DIR, exist_ok=True)
    os.makedirs(RES_DIR, exist_ok=True)

    with open(MANIFEST_PATH, encoding="utf-8") as f:
        MANIFEST = json.load(f)
    SP_BY_SLUG = {s["slug"]: s for s in MANIFEST["species"]}
    SP_BY_GCF = {s["gcf"]: s for s in MANIFEST["species"]}

    _PARSER = argparse.ArgumentParser(description="Module 4 Phobius + PeptideAtlas downstream analysis")
    _PARSER.add_argument(
        "--peptideatlas-only",
        action="store_true",
        help="Re-run Part B (PeptideAtlas MS/MS proteomics audit) only, preserving Part A Phobius outputs.",
    )
    _PARSER.add_argument("--frozen-panel", action="store_true", help="Use the published IDs and order.")
    _PARSER.add_argument("--check-panel-only", action="store_true", help="Validate panel membership and input sizes without contacting Phobius or changing results.")
    _ARGS, _ = _PARSER.parse_known_args()
    if _ARGS.peptideatlas_only and (_ARGS.frozen_panel or _ARGS.check_panel_only):
        _PARSER.error("Choose either Phobius panel selection or PeptideAtlas only.")
    panel = None
    if _ARGS.frozen_panel or _ARGS.check_panel_only:
        panel = read_frozen_panel(os.path.join(RES_DIR, "m4_phobius_panel.csv.gz"))


    # =====================================================================
    # PART A1: Real Cross-Pipeline Dropped Pairs across Diverse Multi-Order Panel B
    # =====================================================================
    df_a1 = None
    df_a2 = None
    if not _ARGS.peptideatlas_only:
        print("=== PART A1: Collecting Real Cross-Pipeline Dropped Pairs across Multi-Order Panel B ===")
        m2_sum = pd.read_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"))

        # Select up to 2 pairs per (comparator_class, order) covering all orders & pipeline classes (~16 diverse pairs!)
        selected_pairs = []
        for (cls, order), grp in m2_sum.groupby(["comparator_class", "order"]):
            # Prioritize key model species and BRAKER
            grp_s = grp.sort_values("n_micro15_matched", ascending=False)
            selected_pairs.append(grp_s.iloc[0])
        df_sel_pairs = pd.DataFrame(selected_pairs).drop_duplicates(subset=["pair_id"]).reset_index(drop=True)
        if panel is not None:
            order = panel.loc[panel.comp.ne(""), "block"].drop_duplicates().tolist()
            if set(order) != set(df_sel_pairs.pair_id):
                raise ValueError("Selected comparisons changed since the published analysis")
            df_sel_pairs = df_sel_pairs.set_index("pair_id", drop=False).loc[order]
        print(f"Selected {len(df_sel_pairs)} representative cross-pipeline pairs across {df_sel_pairs['order'].nunique()} orders for Phobius audit.")

        pair_records = []
        seqs_to_query = {}

        for _, prow in df_sel_pairs.iterrows():
            pair_id = prow["pair_id"]; slug = prow["slug"]; cls = prow["comparator_class"]
            sp = SP_BY_SLUG[slug]
            ref_faa_p = sp["files"]["refseq_faa"]["path"]
            comp_faa_p = sp["files"]["genbank_faa"]["path"] if cls == "GenBank_Community" else sp["files"]["rapid_pep"]["path"]

            fwd_csv = os.path.join(M2_DIR, f"{pair_id}_fwd.csv")
            df_f = pd.read_csv(fwd_csv)
            df_m = df_f[(df_f["matched"]) & (df_f["ref_starts_m"])].copy()

            ref_seqs = read_fasta_dict(ref_faa_p)
            comp_seqs = read_fasta_dict(comp_faa_p)

            # All dropped <=15bp pairs (cap at 100/pair to keep API polite & balanced across orders) + 25 exact controls
            drop_df = df_m[(df_m["ref_cds1_len"] <= 15) & (df_m["dropped"])]
            if panel is not None:
                drop_df = select_frozen(drop_df, panel, pair_id, "DROPPED_MICRO15")
            elif len(drop_df) > 100:
                drop_df = drop_df.sample(n=100, random_state=202604)
            exact_df = df_m[(df_m["ref_cds1_len"] <= 15) & (df_m["fate"] == "EXACT_START_AND_DONOR")]
            if panel is not None:
                exact_df = select_frozen(exact_df, panel, pair_id, "EXACT_MICRO15")
            else:
                exact_df = exact_df.sample(n=min(25, len(exact_df)), random_state=202604)

            for grp_lbl, sub in [("DROPPED_MICRO15", drop_df), ("EXACT_MICRO15", exact_df)]:
                for _, r in sub.iterrows():
                    r_pid = str(r["ref_protein_id"])
                    r_seq = lookup_seq(ref_seqs, r_pid, r["ref_tx_id"], r["ref_gene_id"])
                    c_seq = lookup_seq(comp_seqs, r["comp_protein_id"], r["comp_tx_id"], r["comp_gene_id"])
                    if not r_seq or not c_seq or len(r_seq) < 30 or len(c_seq) < 25:
                        continue
                    rk = f"{pair_id}|REF|{r_pid}"
                    ck = f"{pair_id}|CMP|{r_pid}"
                    seqs_to_query[rk] = r_seq
                    seqs_to_query[ck] = c_seq
                    pair_records.append({
                        "pair_id": pair_id, "slug": slug, "species": prow["species"], "order": prow["order"],
                        "comparator_class": cls, "group": grp_lbl, "fate": r["fate"],
                        "ref_cds1_len": int(r["ref_cds1_len"]), "ref_intron1_len": int(r["ref_intron1_len"]),
                        "ref_protein_id": r_pid, "comp_protein_id": str(r["comp_protein_id"]),
                        "ref_len": len(r_seq), "comp_len": len(c_seq),
                        "ref_key": rk, "comp_key": ck,
                        "ref_seq": r_seq, "comp_seq": c_seq,
                    })

        # =====================================================================
        # PART A2: 4-Order Systematic Exon-1 Ablation (Dmel, Amel, Tcas, Pcit)
        # =====================================================================
        print("=== PART A2: Collecting 4-Order Systematic Exon-1 Ablation & Normal >60bp Controls ===")
        ablation_records = []
        norm_ctrl_records = []

        for tag, gcf in [
            ("dmel", "GCF_000001215.4"),
            ("amel", "GCF_003254395.2"),
            ("tcas", "GCF_000002335.3"),
            ("pcit", "GCF_950023065.1"),
        ]:
            sp = SP_BY_GCF[gcf]
            slug = sp["slug"]
            df_c = pd.read_csv(os.path.join(M1_DIR, f"{slug}_canonical.csv"))
            df_m = df_c[(~df_c["is_partial"]) & (df_c["n_cds"] >= 2) & (df_c["intron1_len"] >= 20)].copy()
            seqs = read_fasta_dict(sp["files"]["refseq_faa"]["path"])

            # Load CPR Pfam IDs
            cpr_pids = set()
            with open(os.path.join(HMM_DIR, f"{slug}_pfam20.domtblout")) as fh:
                for line in fh:
                    if line and not line.startswith("#"):
                        ps = line.split()
                        if len(ps) >= 5 and ps[4].startswith("PF00379"):
                            cpr_pids.add(ps[0])

            # Sample up to 350 <=15bp (all eligible Dmel loci: 704 canonical, 703 >=30 aa) + 300 >60bp normal controls per order
            mic_df = df_m[df_m["cds1_len"] <= 15]
            nrm_df = df_m[df_m["cds1_len"] > 60]
            if panel is not None:
                mic_df = select_frozen(mic_df, panel, tag, "INTACT")
                nrm_df = select_frozen(nrm_df, panel, tag, "NORM60")
            else:
                if tag != "dmel" and len(mic_df) > 350:
                    mic_df = mic_df.sample(n=350, random_state=202604)
                nrm_df = nrm_df.sample(n=min(300, len(nrm_df)), random_state=202604)

            for _, r in mic_df.iterrows():
                pid = str(r["protein_id"])
                s = seqs.get(pid)
                if not s or len(s) < 30:
                    continue
                m_idx = find_first_downstream_m(s, int(r["cds1_len"]))
                t_seq = s[m_idx:] if (m_idx > 0 and len(s) - m_idx >= 20) else ""
                rk = f"abl|{tag}|INTACT|{pid}"
                tk = f"abl|{tag}|TRUNC|{pid}"
                seqs_to_query[rk] = s
                if t_seq:
                    seqs_to_query[tk] = t_seq
                ablation_records.append({
                    "tag": tag, "species": sp["species"], "order": sp["order"],
                    "gene_id": r["gene_id"], "protein_id": pid, "is_cpr": pid in cpr_pids,
                    "cds1_len": int(r["cds1_len"]), "intron1_len": int(r["intron1_len"]),
                    "full_len": len(s), "next_m_idx0": m_idx, "lost_aa": m_idx if m_idx > 0 else len(s),
                    "ref_key": rk, "trunc_key": tk if t_seq else "",
                })

            for _, r in nrm_df.iterrows():
                pid = str(r["protein_id"])
                s = seqs.get(pid)
                if s and len(s) >= 30:
                    nk = f"abl|{tag}|NORM60|{pid}"
                    seqs_to_query[nk] = s
                    norm_ctrl_records.append({"tag": tag, "species": sp["species"], "order": sp["order"], "key": nk})

        if panel is not None:
            check_panel_inputs(panel, seqs_to_query)
            if _ARGS.check_panel_only:
                return

        # Query Phobius API with disk cache
        cache_path = os.path.join(M4_DIR, "phobius_full_cache.json")
        phob = run_phobius_batch(seqs_to_query, cache_path, batch_size=80)

        # Score Part A1 (Real Cross-Pipeline Pairs)
        pdf = pd.DataFrame(pair_records)
        for side, col in [("ref", "ref_key"), ("comp", "comp_key")]:
            pdf[f"{side}_sp"] = pdf[col].map(lambda k: bool(phob.get(k, {}).get("signal_peptide", False)))
            pdf[f"{side}_tm"] = pdf[col].map(lambda k: int(phob.get(k, {}).get("transmembrane_count", 0)))
            pdf[f"{side}_cs"] = pdf[col].map(lambda k: phob.get(k, {}).get("cleavage_site"))
            pdf[f"{side}_ok"] = pdf[col].map(lambda k: k in phob)

        pdf = pdf[pdf["ref_ok"] & pdf["comp_ok"]].copy()
        pdf["anchored_cs_shift_aa"] = pdf.apply(
            lambda r: find_downstream_anchored_cs_shift(r["ref_seq"], r["comp_seq"], r["ref_cs"], r["comp_cs"])
            if (r["ref_sp"] and r["comp_sp"]) else np.nan,
            axis=1,
        )
        pdf.drop(columns=["ref_seq", "comp_seq"]).to_csv(os.path.join(RES_DIR, "m4_real_pairs_phobius_detail.csv"), index=False)

        a1_rows = []
        for grp_lbl in ["DROPPED_MICRO15", "EXACT_MICRO15"]:
            sub = pdf[pdf["group"] == grp_lbl]
            for mode_lbl, mdf in [("ALL", sub)] + [(f, g) for f, g in sub.groupby("fate") if grp_lbl == "DROPPED_MICRO15"]:
                rsp = mdf[mdf["ref_sp"]]
                rnosp = mdf[~mdf["ref_sp"]]
                sp_loss_n = int((~rsp["comp_sp"]).sum())
                sp_ret = rsp[rsp["comp_sp"] & rsp["anchored_cs_shift_aa"].notna()]
                cs_shift_n = int((sp_ret["anchored_cs_shift_aa"] > 0).sum())
                sp_to_tm = int(((~rsp["comp_sp"]) & (rsp["ref_tm"] == 0) & (rsp["comp_tm"] >= 1)).sum())
                sp_gain_n = int(rnosp["comp_sp"].sum())
                disrupted_n = sp_loss_n + cs_shift_n
                a1_rows.append({
                    "group": grp_lbl, "dropout_mode": mode_lbl, "n_pairs": len(mdf),
                    "ref_sp_n": len(rsp), "ref_sp_pct": round(100.0 * len(rsp) / max(len(mdf), 1), 2),
                    "sp_loss_n": sp_loss_n, "sp_loss_pct": round(100.0 * sp_loss_n / max(len(rsp), 1), 2),
                    "sp_to_tm_n": sp_to_tm,
                    "sp_retained_anchored_n": len(sp_ret),
                    "cs_shifted_n": cs_shift_n, "cs_shifted_pct_of_retained": round(100.0 * cs_shift_n / max(len(sp_ret), 1), 2),
                    "any_sp_disruption_pct": round(100.0 * disrupted_n / max(len(rsp), 1), 2),
                    "ref_nosp_n": len(rnosp), "sp_gain_n": sp_gain_n,
                    "sp_gain_pct": round(100.0 * sp_gain_n / max(len(rnosp), 1), 2),
                })
        df_a1 = pd.DataFrame(a1_rows)
        df_a1.to_csv(os.path.join(RES_DIR, "m4_real_pairs_phobius_summary.csv"), index=False)

        # Score Part A2 (4-Order Systematic Exon-1 Ablation)
        adf = pd.DataFrame(ablation_records)
        adf["ref_ok"] = adf["ref_key"].map(lambda k: k in phob)
        adf = adf[adf["ref_ok"]].copy()
        adf["ref_sp"] = adf["ref_key"].map(lambda k: bool(phob[k].get("signal_peptide", False)))
        adf["ref_tm"] = adf["ref_key"].map(lambda k: int(phob[k].get("transmembrane_count", 0)))
        adf["ref_cs"] = adf["ref_key"].map(lambda k: phob[k].get("cleavage_site"))
        adf["trunc_ok"] = adf["trunc_key"].map(lambda k: (k in phob) if k else False)
        adf["trunc_sp"] = adf["trunc_key"].map(lambda k: bool(phob.get(k, {}).get("signal_peptide", False)) if k else False)
        adf["trunc_tm"] = adf["trunc_key"].map(lambda k: int(phob.get(k, {}).get("transmembrane_count", 0)) if k else 0)
        adf["next_m_past_cs"] = adf.apply(lambda r: pd.notna(r["ref_cs"]) and (r["lost_aa"] >= int(r["ref_cs"])), axis=1)
        adf.to_csv(os.path.join(RES_DIR, "m4_4order_ablation_phobius_detail.csv"), index=False)

        ncdf = pd.DataFrame(norm_ctrl_records)
        ncdf["sp"] = ncdf["key"].map(lambda k: bool(phob.get(k, {}).get("signal_peptide", False)))
        ncdf = ncdf[ncdf["key"].map(lambda k: k in phob)].copy()

        a2_rows = []
        for tag, gdf in adf.groupby("tag"):
            nc = ncdf[ncdf["tag"] == tag]
            a = int(gdf["ref_sp"].sum()); b = len(gdf) - a
            c = int(nc["sp"].sum()); d = len(nc) - c
            or_v, p_v = fisher_exact([[a, b], [c, d]])
            sp_pos = gdf[gdf["ref_sp"]]
            loss_n = int((~sp_pos["trunc_sp"]).sum())
            past_cs_n = int(sp_pos["next_m_past_cs"].sum())
            cpr_sub = gdf[gdf["is_cpr"]]
            cpr_sp = cpr_sub[cpr_sub["ref_sp"]]
            a2_rows.append({
                "tag": tag, "species": gdf["species"].iloc[0], "order": gdf["order"].iloc[0],
                "n_micro15": len(gdf), "micro15_sp_n": a, "micro15_sp_pct": round(100.0 * a / len(gdf), 2),
                "n_norm60": len(nc), "norm60_sp_n": c, "norm60_sp_pct": round(100.0 * c / len(nc), 2),
                "sp_enrichment_or": round(or_v, 3), "sp_enrichment_p": p_v,
                "ablation_sp_loss_n": loss_n, "ablation_sp_loss_pct": round(100.0 * loss_n / max(len(sp_pos), 1), 2),
                "next_m_past_cs_n": past_cs_n, "next_m_past_cs_pct": round(100.0 * past_cs_n / max(len(sp_pos), 1), 2),
                "med_lost_aa_all": round(float(gdf["lost_aa"].median()), 1),
                "cpr_sp_pct": round(100.0 * cpr_sub["ref_sp"].mean(), 2) if len(cpr_sub) else np.nan,
                "cpr_ablation_sp_loss_pct": round(100.0 * (~cpr_sp["trunc_sp"]).mean(), 2) if len(cpr_sp) else np.nan,
                "med_lost_aa_cpr": round(float(cpr_sub["lost_aa"].median()), 1) if len(cpr_sub) else np.nan,
            })
        df_a2 = pd.DataFrame(a2_rows)
        df_a2.to_csv(os.path.join(RES_DIR, "m4_4order_ablation_phobius_summary.csv"), index=False)

    # =====================================================================
    # PART B: PeptideAtlas Experimental MS/MS Proteomics Audit (Dmel & Amel)
    # =====================================================================
    print("\n=== PART B: PeptideAtlas Experimental MS/MS Audit (D. melanogaster & A. mellifera) ===")
    pa_sum_rows = []
    for tag, gcf, pa_fn in [
        ("dmel", "GCF_000001215.4", "APD_Dm_all_202604.fasta"),
        ("amel", "GCF_003254395.2", "APD_Apis_all_201309.fasta"),
    ]:
        sp = SP_BY_GCF[gcf]
        slug = sp["slug"]
        df_c = pd.read_csv(os.path.join(M1_DIR, f"{slug}_canonical.csv"))
        df_m = df_c[(~df_c["is_partial"]) & (df_c["n_cds"] >= 2) & (df_c["intron1_len"] >= 20)].copy()
        seqs = read_fasta_dict(sp["files"]["refseq_faa"]["path"])
        peps = read_fasta_dict(os.path.join(ROOT, "data", "raw", "peptideatlas", pa_fn))
        pep_list = sorted(set(p for p in peps.values() if len(p) >= 6))

        pep_by_kmer = defaultdict(list)
        for p in pep_list:
            pep_by_kmer[p[:6]].append(p)

        cpr_pids = set(); cpap_pids = set()
        with open(os.path.join(HMM_DIR, f"{slug}_pfam20.domtblout")) as fh:
            for line in fh:
                if line and not line.startswith("#"):
                    ps = line.split()
                    if len(ps) >= 5:
                        if ps[4].startswith("PF00379"): cpr_pids.add(ps[0])
                        if ps[4].startswith("PF01607"): cpap_pids.add(ps[0])

        rows = []
        for grp_lbl, sub_df in [("MICRO_LE15", df_m[df_m["cds1_len"] <= 15]), ("NORM_GT60", df_m[df_m["cds1_len"] > 60])]:
            for _, r in sub_df.iterrows():
                pid = str(r["protein_id"])
                seq = seqs.get(pid)
                if not seq or len(seq) < 20:
                    continue
                c1 = int(r["cds1_len"])
                ex2_aa0 = int(math.ceil(c1 / 3.0))
                nxt_m = find_first_downstream_m(seq, c1)
                lost_cut = nxt_m if nxt_m > 0 else len(seq)

                matched = []; seen = set()
                L = len(seq)
                for pos in range(0, L - 5):
                    km = seq[pos:pos+6]
                    if km in pep_by_kmer:
                        for p in pep_by_kmer[km]:
                            if p not in seen and seq.startswith(p, pos):
                                seen.add(p)
                                matched.append((pos, pos + len(p)))

                n_p = len(matched)
                n_l = sum(1 for st, en in matched if st < lost_cut)
                n_j = sum(1 for st, en in matched if st < ex2_aa0 < en)
                rows.append({
                    "tag": tag, "species": sp["species"], "group": grp_lbl,
                    "gene_id": r["gene_id"], "protein_id": pid,
                    "is_cpr": pid in cpr_pids, "is_cpap": pid in cpap_pids,
                    "cds1_len": c1, "prot_len": L, "lost_aa": lost_cut,
                    "n_ms_peptides": n_p, "n_ms_lost": n_l, "n_ms_span_junc": n_j,
                    "all_ms_lost": (n_p > 0 and n_l == n_p),
                })

        rdf = pd.DataFrame(rows)
        rdf.to_csv(os.path.join(RES_DIR, f"m4_peptideatlas_{tag}_detail.csv"), index=False)

        for sub_lbl, gdf in [
            ("MICRO_LE15_ALL", rdf[rdf["group"] == "MICRO_LE15"]),
            ("MICRO_LE15_CPR", rdf[(rdf["group"] == "MICRO_LE15") & (rdf["is_cpr"])]),
            ("MICRO_LE15_NONCPR", rdf[(rdf["group"] == "MICRO_LE15") & (~rdf["is_cpr"])]),
            ("NORM_GT60_ALL", rdf[rdf["group"] == "NORM_GT60"]),
        ]:
            det = gdf[gdf["n_ms_peptides"] > 0]
            lg = det[det["n_ms_lost"] > 0]
            alg = det[det["all_ms_lost"]]
            tp = int(det["n_ms_peptides"].sum())
            tl = int(det["n_ms_lost"].sum())
            tj = int(det["n_ms_span_junc"].sum())
            pa_sum_rows.append({
                "tag": tag, "species": sp["species"], "pa_total_unique_peptides": len(pep_list),
                "subset": sub_lbl, "n_genes": len(gdf), "n_ms_detected": len(det),
                "pct_ms_detected": round(100.0 * len(det) / max(len(gdf), 1), 2),
                "n_genes_lose_ge1_pep": len(lg), "pct_genes_lose_ge1_pep": round(100.0 * len(lg) / max(len(det), 1), 2),
                "n_genes_lose_all_peps": len(alg), "pct_genes_lose_all_peps": round(100.0 * len(alg) / max(len(det), 1), 2),
                "total_ms_peps": tp, "total_ms_peps_lost": tl,
                "pct_ms_peps_lost": round(100.0 * tl / max(tp, 1), 2),
                "n_peps_span_ex1_ex2_junc": tj,
                "med_lost_aa": round(float(gdf["lost_aa"].median()), 1),
                "iqr_lost_aa": f"{int(gdf['lost_aa'].quantile(0.25))}-{int(gdf['lost_aa'].quantile(0.75))}",
            })

    df_pa = pd.DataFrame(pa_sum_rows)
    df_pa.to_csv(os.path.join(RES_DIR, "m4_peptideatlas_summary.csv"), index=False)

    if df_a1 is not None and df_a2 is not None:
        print("\n=== PART A1 SUMMARY: REAL CROSS-PIPELINE DROPPED PAIRS (ANCHORED CLEAVAGE SHIFT!) ===")
        print(df_a1[["group", "dropout_mode", "n_pairs", "ref_sp_n", "sp_loss_pct", "cs_shifted_pct_of_retained", "any_sp_disruption_pct", "sp_gain_pct"]].to_string(index=False))
        print("\n=== PART A2 SUMMARY: 4-ORDER EXON-1 ABLATION (PHOBIUS) ===")
        print(df_a2[["species", "order", "micro15_sp_pct", "norm60_sp_pct", "sp_enrichment_or", "ablation_sp_loss_pct", "next_m_past_cs_pct", "med_lost_aa_cpr"]].to_string(index=False))
    print("\n=== PART B SUMMARY: PEPTIDEATLAS MS/MS DISTORTION ===")
    print(df_pa[["species", "subset", "n_ms_detected", "pct_genes_lose_ge1_pep", "pct_genes_lose_all_peps", "pct_ms_peps_lost", "med_lost_aa"]].to_string(index=False))


if __name__ == "__main__":
    main()
