#!/usr/bin/env python3
"""Unified analysis entry point for pan-insect initial coding micro-exon annotation dropout.

Modes:
  --mode figure-replay   : (Default; alias: --mode offline-replay) Regenerates all 7 publication
                           figures directly from frozen results/*.csv and runs integrity tests
                           with zero network calls.
  --mode analysis-replay : Independently refits M2 clustered logistic regression and verifies M6
                           out-of-sample AUROCs joined strictly by stable locus_id from frozen
                           compact replay tables (results/*.csv.gz), independently verifies the
                           188-row official compleasm concordance from raw full_table.tsv files
                           and SHA256SUMS, then regenerates figures and runs tests. Fails loudly
                           if any required replay artifact is missing.
  --mode raw-collect     : Executes the frozen SHA-256-verified 65-species download
                           (02_download_full_panel.py --mode frozen) and full bioinformatics
                           pipeline in strict dependency order (requires network access and
                           Linux/WSL binaries: hmmsearch, hisat2, samtools, fastq-dump, diamond,
                           miniprot, compleasm). Add --resurvey-panel only to re-query live NCBI
                           RefSeq and Ensembl directories instead of reproducing the frozen panel.
"""
import argparse
import hashlib
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shell_utils import run_bio_script

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE_DIR = os.path.join(ROOT, "code")
RES_DIR = os.path.join(ROOT, "results")
PYTHON = sys.executable


def run_step(script_name, extra_args=None):
    script_path = os.path.join(CODE_DIR, script_name)
    if not os.path.exists(script_path):
        raise FileNotFoundError(f"Required pipeline script not found: {script_path}")
    print(f"\n>>> Running {script_name} {' '.join(extra_args or [])}")
    if script_name.endswith(".sh"):
        run_bio_script(script_path, check=True)
        return
    cmd = [PYTHON, "-B", script_path] + (extra_args or [])
    res = subprocess.run(cmd, cwd=ROOT)
    if res.returncode != 0:
        raise RuntimeError(f"Step {script_name} failed with exit code {res.returncode}")


def verify_analysis_replay():
    """Strictly verify M2 logistic regression, ID-joined M6 OOF AUROCs, and 188-row official
    compleasm concordance directly from frozen compact replay tables & raw full_table.tsv files.
    Fails loudly if any required input is missing."""
    import numpy as np
    import pandas as pd
    from scipy.special import expit
    from sklearn.metrics import roc_auc_score

    m2_gz = os.path.join(RES_DIR, "m2_matched_loci_replay.csv.gz")
    m6_gz = os.path.join(RES_DIR, "m6_oof_predictions_replay.csv.gz")
    det_csv = os.path.join(RES_DIR, "m5_dropped_orthologs_detail.csv")
    c188_csv = os.path.join(RES_DIR, "m5_official_compleasm_gene_level_detail_188.csv")
    ft_dir = os.path.join(RES_DIR, "compleasm_official_full_tables")
    for req_p in (m2_gz, m6_gz, det_csv, c188_csv, os.path.join(ft_dir, "SHA256SUMS.txt")):
        if not os.path.exists(req_p):
            raise FileNotFoundError(f"Required analysis-replay input missing: {req_p}")

    # 1. Refit G=40 multivariable logistic regression directly from m2_matched_loci_replay.csv.gz
    big = pd.read_csv(m2_gz)
    assert "locus_id" in big.columns and big["locus_id"].is_unique, "m2_matched_loci_replay.csv.gz missing unique locus_id"
    reg40 = big[big["comparator_class"] != "Ensembl_Rapid_BRAKER"].copy().reset_index(drop=True)
    reg40["y_drop"] = reg40["dropped"].astype(float)
    reg40["is_micro15"] = (reg40["ref_cds1_len"] <= 15).astype(float)
    reg40["is_short_16_30"] = ((reg40["ref_cds1_len"] > 15) & (reg40["ref_cds1_len"] <= 30)).astype(float)
    reg40["log10_intron1"] = np.log10(reg40["ref_intron1_len"].clip(lower=20).astype(float))
    reg40["no_5utr_in_ref"] = (~reg40["ref_has_any_5utr"].astype(bool)).astype(float)
    reg40["has_up_utr_exon"] = reg40["ref_has_5utr_up"].astype(bool).astype(float)
    reg40["is_genbank_nonbgi"] = (reg40["subgroup"] == "GenBank_NonBGI_14").astype(float)
    reg40["is_genbank_bgi"] = (reg40["subgroup"] == "GenBank_BGI_7").astype(float)
    xcols = [
        "is_micro15", "is_short_16_30", "log10_intron1", "no_5utr_in_ref",
        "has_up_utr_exon", "is_genbank_nonbgi", "is_genbank_bgi",
    ]
    X = np.column_stack([np.ones(len(reg40))] + [reg40[c].to_numpy(dtype=float) for c in xcols])
    y = reg40["y_drop"].to_numpy(dtype=float)
    beta = np.zeros(X.shape[1], dtype=float)
    for _ in range(50):
        mu = expit(np.clip(X @ beta, -30.0, 30.0))
        w = np.clip(mu * (1.0 - mu), 1e-12, None)
        step = np.linalg.solve((X * w[:, None]).T @ X, X.T @ (y - mu))
        beta += step
        if np.max(np.abs(step)) < 1e-10:
            break
    ref_reg = pd.read_csv(os.path.join(RES_DIR, "m2_logistic_regression_clustered.csv")).set_index("predictor")
    for i, nm in enumerate(["const"] + xcols):
        diff = abs(float(beta[i]) - float(ref_reg.loc[nm, "beta"]))
        assert diff < 1e-3, f"M2 replay beta mismatch for {nm}: {beta[i]:.4f} vs {ref_reg.loc[nm, 'beta']:.4f}"
    print(f"ANALYSIS REPLAY VERIFIED: M2 G=40 logistic regression refit matched frozen CSV across {len(reg40):,} loci!")

    # 2. Verify M6 OOF AUROCs joined strictly by unique locus_id (zero row-order reliance)
    oof = pd.read_csv(m6_gz)
    assert "locus_id" in oof.columns and oof["locus_id"].is_unique, "m6_oof_predictions_replay.csv.gz missing unique locus_id"
    joined = reg40[["locus_id", "y_drop", "is_micro15"]].merge(oof, on="locus_id", how="inner", validate="one_to_one")
    assert len(joined) == len(reg40) == len(oof), f"locus_id join mismatch: {len(joined)} vs {len(reg40)} / {len(oof)}"
    assert (joined["y_drop"].astype(int) == joined["y"].astype(int)).all(), "M2/M6 outcome mismatch on locus_id join"

    cv = pd.read_csv(os.path.join(RES_DIR, "m6_predictive_cv_summary.csv"))
    m15 = joined["is_micro15_y"] == 1
    checks = [
        ("LOPO_40pairs", "ALL_loci", "Full_LR_with_Interaction", joined["y"], joined["oof_lopo_lr"]),
        ("LOPO_40pairs", "Micro15_only", "Full_LR_with_Interaction", joined.loc[m15, "y"], joined.loc[m15, "oof_lopo_lr"]),
        ("LOOO_9orders_40pairs", "ALL_loci", "Full_LR_with_Interaction", joined["y"], joined["oof_looo_lr"]),
        ("LOOO_9orders_40pairs", "Micro15_only", "Full_LR_with_Interaction", joined.loc[m15, "y"], joined.loc[m15, "oof_looo_lr"]),
    ]
    for prot, sub, mod, yt, yp in checks:
        obs_auc = float(roc_auc_score(yt, yp))
        exp_auc = float(cv[(cv["protocol"] == prot) & (cv["subset"] == sub) & (cv["model"] == mod)]["auroc"].iloc[0])
        assert abs(obs_auc - exp_auc) < 5e-4, f"M6 replay AUROC mismatch for {prot}/{sub}: {obs_auc:.4f} vs {exp_auc:.4f}"
    print(f"ANALYSIS REPLAY VERIFIED: M6 LOPO/LOOO AUROCs (strict locus_id join) matched across {len(joined):,} loci!")

    # 3. Independently verify 188-row official compleasm gene-level concordance from raw full_table.tsv files + SHA-256
    with open(os.path.join(ft_dir, "SHA256SUMS.txt"), encoding="utf-8") as sf:
        for ln in sf:
            if not ln.strip():
                continue
            exp_h, fn = ln.strip().split(None, 1)
            fp = os.path.join(ft_dir, fn)
            assert os.path.exists(fp), f"Missing official compleasm full_table.tsv: {fn}"
            got_h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
            assert got_h == exp_h, f"SHA-256 mismatch on {fn}: {got_h} != {exp_h}"

    d188 = pd.read_csv(c188_csv)
    det = pd.read_csv(det_csv)
    c_tables = {}
    for fn in os.listdir(ft_dir):
        if fn.endswith("_full_table.tsv"):
            tag = fn[:-len("_full_table.tsv")]
            m_st = {}
            with open(os.path.join(ft_dir, fn), encoding="utf-8") as fh:
                for ln in fh:
                    if ln.startswith("#") or not ln.strip():
                        continue
                    ps = ln.rstrip("\n").split("\t")
                    if len(ps) >= 2:
                        m_st[ps[0].split("at")[0]] = ps[1]
            c_tables[tag] = m_st

    recomp_cm = recomp_ag = 0
    for _, r in d188.iterrows():
        bid = str(r["busco_id"]).split("at")[0]
        st_cm = c_tables[r["proteome_tag"]].get(bid, "Missing")
        cm_c = st_cm in ("Single", "Duplicated")
        assert st_cm == str(r["compleasm_status"]), f"Status drift for {r['pair_id']}/{r['busco_id']}"
        assert cm_c == bool(r["compleasm_complete"])
        if cm_c:
            recomp_cm += 1
        if cm_c == bool(r["python_complete"]):
            recomp_ag += 1
    assert len(d188) == 188 and recomp_cm == 178 and recomp_ag == 188, (
        f"Unexpected compleasm 188-row replay counts: n={len(d188)}, cm={recomp_cm}, agree={recomp_ag}"
    )
    print(f"ANALYSIS REPLAY VERIFIED: Official compleasm full_table.tsv (5 SHA-256 verified files) reproduced {recomp_cm}/188 Complete & {recomp_ag}/188 (100.0%) concordance!")


def main():
    parser = argparse.ArgumentParser(description="Pan-insect initial coding micro-exon dropout pipeline")
    parser.add_argument(
        "--mode",
        choices=["figure-replay", "offline-replay", "analysis-replay", "raw-collect"],
        default="figure-replay",
        help="Execution mode (default: figure-replay; offline-replay is an alias for figure-replay)",
    )
    parser.add_argument(
        "--resurvey-panel",
        action="store_true",
        help="With --mode raw-collect, also re-query live NCBI RefSeq/Ensembl (00_/00b_/01_ and refresh download) instead of frozen SHA-256 manifest",
    )
    args = parser.parse_args()

    if args.mode == "raw-collect":
        steps = []
        if args.resurvey_panel:
            steps.extend([
                ("00_survey_full_insect_panel.py", None),
                ("00b_resolve_taxonomy.py", None),
                ("01_build_full_panel_manifest.py", None),
                ("02_download_full_panel.py", ["--mode", "refresh"]),
            ])
        else:
            print("Using frozen 65-species panel and SHA-256 manifest (protocol/raw_data_manifest.csv). Pass --resurvey-panel to re-query live NCBI/Ensembl.")
            steps.append(("02_download_full_panel.py", ["--mode", "frozen"]))
        steps.extend([
            ("03_pan_insect_distribution.py", None),
            ("04_cross_pipeline_dropout.py", None),
            ("04_aggregate_m2.py", None),
            ("00c_parser_and_matching_sensitivity.py", None),
            ("04b_miniprot_multiorder.py", None),
            ("05a_prepare_rnaseq_3orders.sh", None),
            ("05_rnaseq_ortholog_rescue_3orders.py", None),
            ("06_signalp_proteomics_full.py", None if args.resurvey_panel else ["--frozen-panel"]),
            ("03b_sensitivity_analyses.py", None),
            ("06a_download_insecta_odb10.py", None),
            ("06b_completeness_and_5mei.py", None),
            ("06c_predictive_risk_benchmarks.py", None),
            ("06d_evolutionary_origin_and_modularity.py", None),
            ("06e_sp_boundary_permutation_test.py", None),
            ("06f_validate_official_compleasm.py", None),
            ("07_summary_tables.py", None),
            ("08_generate_figures.py", None),
        ])
        for sc, sc_args in steps:
            run_step(sc, sc_args)
    else:
        raw_only_steps = [
            "02_download_full_panel.py .. 06_signalp_proteomics_full.py (raw genome/RNA/HMM/Phobius collection)",
            "06a_download_insecta_odb10.py .. 06f_validate_official_compleasm.py (HMMER/DIAMOND/compleasm compute)",
        ]
        if args.mode == "analysis-replay":
            m2_pairs_dir = os.path.join(ROOT, "data", "processed", "m2_pairs")
            if os.path.isdir(m2_pairs_dir) and any(f.endswith("_fwd.csv") for f in os.listdir(m2_pairs_dir)):
                run_step("04_aggregate_m2.py")
            verify_analysis_replay()
            if os.path.exists(os.path.join(CODE_DIR, "07_summary_tables.py")):
                run_step("07_summary_tables.py")
        else:
            print("SKIPPED (figure-replay uses frozen results/*.csv; pass --mode analysis-replay or --mode raw-collect for recomputation):")
            for st in raw_only_steps:
                print(f"  - SKIPPED: {st}")

        run_step("08_generate_figures.py")
        unit_test = os.path.join(ROOT, "tests", "test_pipeline_integrity.py")
        if os.path.exists(unit_test):
            cmd = [PYTHON, "-B", unit_test]
            print(f"\n>>> Running {os.path.relpath(unit_test, ROOT)}")
            res = subprocess.run(cmd, cwd=ROOT)
            if res.returncode != 0:
                raise RuntimeError(f"Integrity test failed with exit code {res.returncode}")

    print("\nPipeline execution completed cleanly.")


if __name__ == "__main__":
    main()
