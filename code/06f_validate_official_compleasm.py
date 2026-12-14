#!/usr/bin/env python3
"""Head-to-head calibration of the Python insecta_odb10 protein-mode completeness classifier
against official compleasm (Huang & Li 2023, Bioinformatics 39:btad595) protein mode
across 7 representative proteomes spanning all 5 annotation classes (RefSeq, Ensembl Rapid
GeneBuild, GenBank Non-BGI, GenBank BGI UTR-less, and Ensembl Rapid BRAKER).
Uses fast RAM tmpfs (/dev/shm when available, falling back to $TMPDIR/tmp) with automatic cleanup."""
import hashlib
import os
import re
import sys
import time
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import bio_path_prefix, run_bio_script, to_tool_path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M5_DIR = os.path.join(ROOT, "data", "processed", "m5_busco")
BUSCO_BASE = os.path.join(ROOT, "data", "raw", "busco_insecta_odb10")
RES_DIR = os.path.join(ROOT, "results")

COMPLEASM_BIN = os.environ.get("COMPLEASM_BIN", "compleasm")
HMMSEARCH_BIN = os.environ.get("HMMSEARCH_BIN", "hmmsearch")


def win_to_wsl(p):
    return to_tool_path(p)


def parse_compleasm_summary(path):
    res = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            m = re.match(r"^([SDFMI]):([0-9.]+)%,\s*(\d+)", line.strip())
            if m:
                res[m.group(1)] = (float(m.group(2)), int(m.group(3)))
    s_pct, s_n = res.get("S", (0.0, 0))
    d_pct, d_n = res.get("D", (0.0, 0))
    f_pct, f_n = res.get("F", (0.0, 0))
    i_pct, i_n = res.get("I", (0.0, 0))
    m_pct, m_n = res.get("M", (0.0, 0))
    c_n = s_n + d_n
    c_pct = round(100.0 * c_n / 1367.0, 2)
    return {
        "compleasm_C_pct": c_pct, "compleasm_S_pct": s_pct, "compleasm_D_pct": d_pct,
        "compleasm_F_pct": round(100.0 * (f_n + i_n) / 1367.0, 2),
        "compleasm_M_pct": m_pct, "compleasm_C_n": c_n,
    }


def main():
    m2 = pd.read_csv(os.path.join(RES_DIR, "m2_cross_pipeline_pair_summary.csv"))
    m5 = pd.read_csv(os.path.join(RES_DIR, "m5_busco_41pairs_summary.csv")).set_index("pair_id")

    # Identify target proteomes spanning ALL 5 classes
    targets = [
        ("dromela_1215", "R", "RefSeq (Diptera benchmark)", os.path.join(M5_DIR, "dromela_1215_ref_canon.faa")),
    ]
    pair_specs = [
        ("trasept_4115", "R", "RefSeq (Hymenoptera)"),
        ("trasept_4115", "C", "GenBank BGI UTR-less (71.8% drop)"),
        ("hablabo_3275", "C", "GenBank BGI UTR-less (84.9% drop)"),
        ("cydampl_4715", "C", "Ensembl Rapid BRAKER (49.9% drop)"),
        ("placitr_3065", "C", "Ensembl Rapid GeneBuild (20.8% drop)"),
        ("tricast_2335", "C", "GenBank Non-BGI OGS3 (21.7% drop)"),
    ]

    # Map slug -> (p_idx, pair_id) in m2 order (identical to 06b)
    slug_to_pidx = {}
    for p_idx, row in m2.iterrows():
        if row["slug"] not in slug_to_pidx:
            slug_to_pidx[row["slug"]] = (p_idx, row["pair_id"], row["species"], row["comparator_class"])

    needed_prefixes = {}
    for slug, side, label in pair_specs:
        p_idx, pair_id, sp, ccls = slug_to_pidx[slug]
        pref = f"P{p_idx:02d}|{side}|"
        out_faa = os.path.join(M5_DIR, f"val_{slug}_{side}.faa")
        needed_prefixes[pref] = (slug, side, label, pair_id, sp, out_faa)

    # Extract target FASTAs from all82_canonical.faa only when running official compleasm
    reparse_only = "--reparse-only" in sys.argv
    if not reparse_only:
        handles = {pref: open(info[5], "w", encoding="utf-8", newline="\n") for pref, info in needed_prefixes.items()}
        counts = {pref: 0 for pref in needed_prefixes}
        cur_pref = None
        with open(os.path.join(M5_DIR, "all82_canonical.faa"), encoding="utf-8") as fin:
            for line in fin:
                if line.startswith(">"):
                    cur_pref = None
                    for pref in needed_prefixes:
                        if line.startswith(">" + pref):
                            cur_pref = pref
                            counts[pref] += 1
                            pid = line[1 + len(pref):].strip()
                            handles[pref].write(f">{pid}\n")
                            break
                elif cur_pref is not None:
                    handles[cur_pref].write(line)
        for h in handles.values():
            h.close()
        print("Extracted 6 validation proteomes from all82_canonical.faa:", {needed_prefixes[k][0] + "_" + needed_prefixes[k][1]: v for k, v in counts.items()})

    # Run official compleasm protein inside /dev/shm on all 7 proteomes!
    run_list = [("dromela_1215", "R", "RefSeq (Diptera benchmark)", "dromela_1215_ref", "Drosophila melanogaster", os.path.join(M5_DIR, "dromela_1215_ref_canon.faa"))]
    for pref, (slug, side, label, pair_id, sp, faa_p) in needed_prefixes.items():
        run_list.append((slug, side, label, pair_id, sp, faa_p))

    sh_path = os.path.join(M5_DIR, "_run_compleasm_val.sh")
    out_val_dir = os.path.join(M5_DIR, "compleasm_val_out")
    os.makedirs(out_val_dir, exist_ok=True)
    with open(sh_path, "w", encoding="utf-8", newline="\n") as sf:
        sf.write("#!/usr/bin/env bash\nset -e\n")
        if bio_path_prefix():
            sf.write(bio_path_prefix() + "\n")
        sf.write("SHM_BASE=$([ -d /dev/shm ] && echo /dev/shm || echo \"${TMPDIR:-/tmp}\")\n")
        sf.write("CVAL=\"$SHM_BASE/cval\"\n")
        sf.write("mkdir -p \"$CVAL/lib\"\n")
        sf.write("trap 'rm -rf \"$CVAL\"' EXIT\n")
        sf.write(f"cp -r '{win_to_wsl(os.path.join(BUSCO_BASE, 'insecta_odb10'))}' \"$CVAL/lib/insecta_odb10\"\n")
        for slug, side, label, pair_id, sp, faa_p in run_list:
            tag = f"{slug}_{side}"
            sf.write(f"echo '>>> compleasm protein: {tag}'\n")
            sf.write(f"cp '{win_to_wsl(faa_p)}' \"$CVAL/{tag}.faa\"\n")
            sf.write(
                f"{COMPLEASM_BIN} protein -p \"$CVAL/{tag}.faa\" -l insecta_odb10 --odb odb10 "
                f"-L \"$CVAL/lib\" -o \"$CVAL/out_{tag}\" -t 12 --hmmsearch_execute_path {HMMSEARCH_BIN}\n"
            )
            sf.write(f"cp \"$CVAL/out_{tag}/summary.txt\" '{win_to_wsl(os.path.join(out_val_dir, f'{tag}_summary.txt'))}'\n")
            sf.write(f"FT=$(find \"$CVAL/out_{tag}\" -name 'full_table.tsv' | head -n 1)\n")
            sf.write(f"if [ -n \"$FT\" ]; then cp \"$FT\" '{win_to_wsl(os.path.join(out_val_dir, f'{tag}_full_table.tsv'))}'; fi\n")
            sf.write(f"rm -rf \"$CVAL/{tag}.faa\" \"$CVAL/out_{tag}\"\n")

    t0 = time.time()
    if "--reparse-only" in sys.argv and all(
        os.path.exists(os.path.join(out_val_dir, f"{slug}_{side}_summary.txt")) for slug, side, *_ in run_list
    ):
        print("Reusing cached official compleasm summaries and full_table.tsv outputs (--reparse-only)...")
    else:
        print("Running official compleasm protein (-l insecta_odb10 --odb odb10 -t 12)...")
        run_bio_script(sh_path, check=True)
        print(f"Completed 7 official compleasm protein runs in {time.time() - t0:.1f}s")

    # Assemble comparison table vs our Python insecta_odb10 implementation
    rows = []
    for slug, side, label, pair_id, sp, faa_p in run_list:
        tag = f"{slug}_{side}"
        csum = parse_compleasm_summary(os.path.join(out_val_dir, f"{tag}_summary.txt"))
        if slug == "dromela_1215":
            # From our calibration benchmark: D. melanogaster RefSeq C=99.71% (S=98.98%, D=0.73%)
            py_c, py_s, py_d, py_f, py_m = 99.71, 98.98, 0.73, 0.22, 0.07
        else:
            r5 = m5.loc[pair_id]
            if side == "R":
                py_c, py_s, py_d, py_f, py_m = r5["ref_busco_C_pct"], r5["ref_busco_S_pct"], r5["ref_busco_D_pct"], r5["ref_busco_F_pct"], r5["ref_busco_M_pct"]
            else:
                py_c, py_s, py_d, py_f, py_m = r5["comp_busco_C_pct"], r5["comp_busco_S_pct"], r5["comp_busco_D_pct"], r5["comp_busco_F_pct"], r5["comp_busco_M_pct"]
        rows.append({
            "proteome_tag": tag, "species": sp, "role": label,
            "python_C_pct": round(float(py_c), 2),
            "compleasm_C_pct": csum["compleasm_C_pct"],
            "delta_C_pp": round(float(py_c) - csum["compleasm_C_pct"], 2),
            "python_S_pct": round(float(py_s), 2), "compleasm_S_pct": csum["compleasm_S_pct"],
            "python_D_pct": round(float(py_d), 2), "compleasm_D_pct": csum["compleasm_D_pct"],
            "python_F_pct": round(float(py_f), 2), "compleasm_F_pct": csum["compleasm_F_pct"],
            "python_M_pct": round(float(py_m), 2), "compleasm_M_pct": csum["compleasm_M_pct"],
        })
        # Clean up extracted temp faa on D:
        if slug != "dromela_1215" and os.path.exists(faa_p):
            os.remove(faa_p)

    vdf = pd.DataFrame(rows)
    out_csv = os.path.join(RES_DIR, "m5_official_compleasm_validation.csv")
    vdf.to_csv(out_csv, index=False)
    print("\n=== HEAD-TO-HEAD CALIBRATION: PYTHON insecta_odb10 vs OFFICIAL compleasm protein ===")
    print(vdf[["proteome_tag", "role", "python_C_pct", "compleasm_C_pct", "delta_C_pp", "python_M_pct", "compleasm_M_pct"]].to_string(index=False))
    print(f"Max |delta_C_pp| = {vdf['delta_C_pp'].abs().max():.2f} pp | Mean |delta_C_pp| = {vdf['delta_C_pp'].abs().mean():.2f} pp")

    # Gene-level verification of Exon-1-dropped insecta_odb10 orthologs directly against official compleasm full_table.tsv!
    # Also publish the 5 official comparator full_table.tsv files + SHA256SUMS + full 188-row join table for independent verification!
    det_p = os.path.join(RES_DIR, "m5_dropped_orthologs_detail.csv")
    ft_pub_dir = os.path.join(RES_DIR, "compleasm_official_full_tables")
    os.makedirs(ft_pub_dir, exist_ok=True)
    if os.path.exists(det_p):
        det = pd.read_csv(det_p)
        gcheck_rows = []
        detail_188_rows = []
        sha_lines = []
        for slug, side, label, pair_id, sp, _ in run_list:
            if side != "C":
                continue
            ft_p = os.path.join(out_val_dir, f"{slug}_{side}_full_table.tsv")
            if not os.path.exists(ft_p):
                ft_p = os.path.join(ft_pub_dir, f"{slug}_{side}_full_table.tsv")
            if not os.path.exists(ft_p):
                continue
            # Copy official full_table.tsv (LF normalized) into results/compleasm_official_full_tables/
            pub_ft = os.path.join(ft_pub_dir, f"{slug}_{side}_full_table.tsv")
            with open(ft_p, encoding="utf-8", errors="replace") as f_in:
                raw_txt = f_in.read().replace("\r\n", "\n")
            with open(pub_ft, "w", encoding="utf-8", newline="\n") as f_out:
                f_out.write(raw_txt)
            sha_hex = hashlib.sha256(raw_txt.encode("utf-8")).hexdigest()
            sha_lines.append(f"{sha_hex}  {slug}_{side}_full_table.tsv")

            c_stat = {}
            c_seqs = {}
            for ln in raw_txt.splitlines():
                if not ln or ln.startswith("#") or ln.startswith("Gene"):
                    continue
                ps = ln.split("\t")
                if len(ps) >= 2:
                    key = ps[0].split("at")[0]
                    c_stat[key] = ps[1]
                    if len(ps) >= 3:
                        c_seqs.setdefault(key, []).append(ps[2])

            sub = det[det["pair_id"] == pair_id]
            n_tot = len(sub)
            n_py_c = int(sub["still_complete"].sum())
            n_cm_c = 0
            n_agree = 0
            for _, dr in sub.iterrows():
                bid_full = str(dr["busco_id"])
                bid_num = bid_full.split("at")[0]
                st_cm = c_stat.get(bid_num, "Missing")
                cm_complete = st_cm in ("Single", "Duplicated")
                py_complete = bool(dr["still_complete"])
                agree = (cm_complete == py_complete)
                if cm_complete:
                    n_cm_c += 1
                if agree:
                    n_agree += 1
                detail_188_rows.append({
                    "pair_id": pair_id,
                    "proteome_tag": f"{slug}_{side}",
                    "species": sp,
                    "role": label,
                    "busco_id": bid_full,
                    "ref_protein_id": dr["ref_protein_id"],
                    "comp_protein_id": dr["comp_protein_id"],
                    "ref_cds1_len": int(dr["ref_cds1_len"]),
                    "dropout_fate": dr["fate"],
                    "python_status": dr["comp_busco_status"],
                    "python_complete": py_complete,
                    "compleasm_status": st_cm,
                    "compleasm_complete": cm_complete,
                    "compleasm_matched_seqs": ";".join(c_seqs.get(bid_num, [])),
                    "complete_agreement": agree,
                })
            gcheck_rows.append({
                "pair_id": pair_id, "proteome_tag": f"{slug}_{side}", "species": sp, "role": label,
                "full_table_file": f"compleasm_official_full_tables/{slug}_{side}_full_table.tsv",
                "full_table_sha256": sha_hex,
                "n_dropped_orthologs": n_tot,
                "python_still_complete_n": n_py_c,
                "python_still_complete_pct": round(100.0 * n_py_c / max(1, n_tot), 2),
                "compleasm_still_complete_n": n_cm_c,
                "compleasm_still_complete_pct": round(100.0 * n_cm_c / max(1, n_tot), 2),
                "complete_call_concordance_n": n_agree,
                "complete_call_concordance_pct": round(100.0 * n_agree / max(1, n_tot), 2),
            })
        if gcheck_rows:
            with open(os.path.join(ft_pub_dir, "SHA256SUMS.txt"), "w", encoding="utf-8", newline="\n") as sf:
                sf.write("\n".join(sorted(sha_lines)) + "\n")
            gdf = pd.DataFrame(gcheck_rows)
            gdf.to_csv(os.path.join(RES_DIR, "m5_official_compleasm_gene_level_check.csv"), index=False)
            ddf = pd.DataFrame(detail_188_rows)
            ddf.to_csv(os.path.join(RES_DIR, "m5_official_compleasm_gene_level_detail_188.csv"), index=False)
            tot_n = int(len(ddf))
            tot_py = int(ddf["python_complete"].sum())
            tot_cm = int(ddf["compleasm_complete"].sum())
            tot_ag = int(ddf["complete_agreement"].sum())
            print("\n=== GENE-LEVEL DROPPED ORTHOLOG CONCORDANCE: PYTHON vs OFFICIAL compleasm ===")
            print(gdf[["pair_id", "n_dropped_orthologs", "python_still_complete_pct", "compleasm_still_complete_pct", "complete_call_concordance_pct"]].to_string(index=False))
            print(f"POOLED (5 comparators, n={tot_n} rows in detail_188): Python={tot_py}/{tot_n} ({100*tot_py/tot_n:.2f}%) vs Official compleasm={tot_cm}/{tot_n} ({100*tot_cm/tot_n:.2f}%) | Concordance={tot_ag}/{tot_n} ({100*tot_ag/tot_n:.2f}%)")


if __name__ == "__main__":
    main()
