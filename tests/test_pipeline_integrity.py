#!/usr/bin/env python3
"""Unit, parser-symmetry, portability, and numerical-integrity test suite
for the pan-insect initial coding micro-exon pipeline."""
import gzip
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
sys.path.insert(0, os.path.join(ROOT, "code"))
from gff_parser_core import parse_gff3_coding
from shell_utils import to_tool_path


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
    return res if len(res) == len(seq) else seq


def _load_m4_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "m4_phobius", os.path.join(ROOT, "code", "06_signalp_proteomics_full.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dinucleotide_shuffle_invariants():
    rng = np.random.default_rng(12345)
    seq = "ATGCAGGTACGTTACGTAGCTAGCTAGCATGCATGCTAGCTAGCATGCGTACGTAGCTAGGCTA"
    shuf = dinuc_shuffle(seq, rng)
    assert len(shuf) == len(seq), "Length changed under dinucleotide shuffle"
    assert shuf[0] == seq[0] and shuf[-1] == seq[-1], "Endpoints changed under Eulerian shuffle"
    orig_di = Counter(seq[i : i + 2] for i in range(len(seq) - 1))
    shuf_di = Counter(shuf[i : i + 2] for i in range(len(shuf) - 1))
    assert orig_di == shuf_di, "Dinucleotide composition not preserved"


def test_anchored_cleavage_shift_invariance():
    """Call production find_downstream_anchored_cs_shift() directly on invariance and boundary cases."""
    m4 = _load_m4_module()
    shift_fn = m4.find_downstream_anchored_cs_shift

    mature_core = "ACDEFGHIKLMNPQRSTVWY" * 4
    ref_seq = "MLLLLLLLLLLLLLLLLALA" + "QWER" + mature_core
    comp_seq = "MLLLLLLLLLLLLLLLLALA" + "QWER" + mature_core + "GGGGGGGGGGGGGGGGGGGG"
    shift_same = shift_fn(ref_seq, comp_seq, 20, 20)
    assert shift_same == 0, f"Expected 0 shift under C-terminal extension, got {shift_same}"
    comp_shifted = "MKKKKKKKKKKKKKKKKALA" + mature_core
    shift_true = shift_fn(ref_seq, comp_shifted, 20, 20)
    assert shift_true == 4, f"Expected 4 aa true shift, got {shift_true}"


def test_anchored_cleavage_shift_boundaries():
    """Verify exact terminal 12-aa anchor boundary (pos == len(ref_seq) - 12) and edge cases."""
    m4 = _load_m4_module()
    shift_fn = m4.find_downstream_anchored_cs_shift

    # 1. Anchor occurs strictly at the final 12-aa window (pos = 30, len = 42)
    anchor = "CDEFGHIKLMNP"
    ref_end = "A" * 30 + anchor
    comp_end = "G" * 26 + anchor
    assert shift_fn(ref_end, comp_end, 18, 18) == 4, "Missed terminal 12-aa anchor at len(ref_seq) - 12"

    # 2. Exact match at terminal 12-aa window when start_search = r_cs + 3 > 30
    ref_end2 = "A" * 35 + anchor
    comp_end2 = "G" * 35 + anchor
    assert shift_fn(ref_end2, comp_end2, 32, 32) == 0, "Missed terminal 12-aa anchor when r_cs + 3 > 30"

    # 3. Sequence too short to contain any 12-aa window at or after start_search -> NaN
    assert np.isnan(shift_fn("A" * 41, "A" * 41, 18, 18)), "Expected NaN when len(ref_seq) < start_search + 12"

    # 4. Missing cleavage site or no shared 12-aa anchor -> NaN
    assert np.isnan(shift_fn(ref_end, comp_end, np.nan, 18)), "Expected NaN for NaN ref_cs"
    assert np.isnan(shift_fn("A" * 30 + "C" * 12, "G" * 42, 18, 18)), "Expected NaN when no 12-aa anchor matches"


def test_production_strand_aware_partial_symmetry():
    """Call production parse_gff3_coding() on symmetric + and - strand 5'/3'-partial GFF3 fixtures."""
    gff_lines = [
        "##gff-version 3",
        "chr1\tRefSeq\tCDS\t100\t105\t.\t+\t0\tID=c1;Parent=tx_plus_5p;start_range=.,100;partial=true",
        "chr1\tRefSeq\tCDS\t500\t700\t.\t+\t0\tID=c2;Parent=tx_plus_5p",
        "chr1\tRefSeq\tCDS\t1500\t1505\t.\t-\t0\tID=c3;Parent=tx_minus_5p;end_range=1505,.;partial=true",
        "chr1\tRefSeq\tCDS\t1100\t1300\t.\t-\t0\tID=c4;Parent=tx_minus_5p",
        "chr1\tRefSeq\tCDS\t2100\t2105\t.\t+\t0\tID=c5;Parent=tx_plus_3p",
        "chr1\tRefSeq\tCDS\t2500\t2700\t.\t+\t0\tID=c6;Parent=tx_plus_3p;end_range=2700,.;partial=true",
        "chr1\tRefSeq\tCDS\t3500\t3505\t.\t-\t0\tID=c7;Parent=tx_minus_3p",
        "chr1\tRefSeq\tCDS\t3100\t3300\t.\t-\t0\tID=c8;Parent=tx_minus_3p;start_range=.,3100;partial=true",
        "chr1\tRefSeq\tCDS\t4100\t4105\t.\t+\t0\tID=c9;Parent=tx_ok",
        "chr1\tRefSeq\tCDS\t4500\t4700\t.\t+\t0\tID=c10;Parent=tx_ok",
    ]
    with tempfile.TemporaryDirectory(prefix="ut_parser_") as td:
        gp = os.path.join(td, "f.gff.gz")
        with gzip.open(gp, "wt", encoding="utf-8") as gz:
            gz.write("\n".join(gff_lines) + "\n")
        recs = {r["tx_id"]: r for r in parse_gff3_coding(gp)}
    assert recs["tx_plus_5p"]["is_partial_5p"] and not recs["tx_plus_5p"]["is_partial_3p"]
    assert recs["tx_minus_5p"]["is_partial_5p"] and not recs["tx_minus_5p"]["is_partial_3p"]
    assert not recs["tx_plus_3p"]["is_partial_5p"] and recs["tx_plus_3p"]["is_partial_3p"]
    assert not recs["tx_minus_3p"]["is_partial_5p"] and recs["tx_minus_3p"]["is_partial_3p"]
    assert not recs["tx_ok"]["is_partial"]


def test_portable_tool_path():
    """Verify POSIX absolute paths are preserved untouched (never sliced by p[3:])."""
    assert to_tool_path("/data/genomes/sample.fna") == "/data/genomes/sample.fna"


def test_results_schema_and_internal_consistency():
    required_csvs = [
        "m1_species_microexon_summary.csv",
        "m1_order_summary.csv",
        "m1_length_distribution_1to30_pooled.csv",
        "m1_pfam_enrichment_pooled.csv",
        "m1_methionine_depletion_by_species.csv",
        "m2_cross_pipeline_pair_summary.csv",
        "m2_pipeline_class_summary.csv",
        "m2_pipeline_subgroup_sensitivity.csv",
        "m2_dropout_by_length_bin.csv",
        "m2_dropout_by_intron1_len.csv",
        "m2_dropout_by_5utr.csv",
        "m2_logistic_regression_clustered.csv",
        "m2_excluded_pairs_log.csv",
        "m2b_miniprot_4order_summary.csv",
        "m2b_miniprot_4order_by_length_bin.csv",
        "m3_rescue_benchmark_3orders.csv",
        "m3_rescue_expressed_only.csv",
        "m3_tcas_real_dropped_rescue.csv",
        "m3_pcit_bidirectional_arbitration.csv",
        "m3_benchmark_population_fingerprint.csv",
        "m4_real_pairs_phobius_summary.csv",
        "m4_4order_ablation_phobius_summary.csv",
        "m4_peptideatlas_summary.csv",
        "m5_busco_41pairs_summary.csv",
        "m5_busco_gene_level_blindness.csv",
        "m5_busco_vs_5mei_benchmark.csv",
        "m5_official_compleasm_validation.csv",
        "m6_predictive_cv_summary.csv",
        "m6_predictive_looo_by_order.csv",
        "m6_curator_triage_lift.csv",
        "m6_pair_level_lopo_predictions.csv",
        "m7_deep_ortholog_conservation.csv",
        "m7_phase0_alt_first_exon_65sp.csv",
        "m7_phase0_alt_first_exon_summary.csv",
        "m7_sp_nregion_modularity.csv",
        "m7_sp_nh_permutation_null.csv",
        "m1_parser_sensitivity_65sp.csv",
        "m2_matching_and_fasta_sensitivity_41pairs.csv",
        "raw_data_provenance_manifest.csv",
        "m5_official_compleasm_gene_level_check.csv",
        "m5_official_compleasm_gene_level_detail_188.csv",
        "m5_marker_linkage_and_mei_ranks.csv",
        "m2_utr_intron1_burden_summary.csv",
        "m4_truncation_methionine_strata.csv",
    ]
    for fn in required_csvs:
        p = os.path.join(RES, fn)
        assert os.path.exists(p), f"Missing required results table: {fn}"
        df = pd.read_csv(p)
        assert len(df) > 0, f"Empty results table: {fn}"

    # Module 1 consistency: 65 species, 17 orders, exact sum of species micro-exons
    sp = pd.read_csv(os.path.join(RES, "m1_species_microexon_summary.csv"))
    ord_df = pd.read_csv(os.path.join(RES, "m1_order_summary.csv"))
    assert len(sp) == 65, f"Expected 65 species, got {len(sp)}"
    assert len(ord_df) == 17, f"Expected 17 orders, got {len(ord_df)}"
    assert int(ord_df["n_species"].sum()) == 65, "Order species counts do not sum to 65"
    assert int(sp["n_micro_1to15"].sum()) == int(ord_df["total_micro15"].sum()), "Species vs order micro15 sum mismatch"
    assert int(sp["n_multi_cds"].sum()) == int(ord_df["total_multi_cds"].sum()), "Species vs order multi_cds sum mismatch"

    # Module 2 consistency: 41 independent pairs, all 41/41 higher dropout for <=15bp vs >60bp
    m2 = pd.read_csv(os.path.join(RES, "m2_cross_pipeline_pair_summary.csv"))
    assert len(m2) == 41, f"Expected 41 independent same-assembly pairs, got {len(m2)}"
    assert int((m2["fwd_micro15_dropped_pct"] > m2["fwd_norm60_dropped_pct"]).sum()) == 41

    # Clustered logistic regression consistency
    reg = pd.read_csv(os.path.join(RES, "m2_logistic_regression_clustered.csv"))
    assert np.all(np.isfinite(reg[["beta", "se_clustered", "odds_ratio", "ci95_low", "ci95_high"]].values))
    assert (reg["ci95_low"] < reg["odds_ratio"]).all() and (reg["odds_ratio"] < reg["ci95_high"]).all()

    # Module 5/6/7 consistency checks
    m5 = pd.read_csv(os.path.join(RES, "m5_busco_41pairs_summary.csv"))
    assert len(m5) == 41, f"Expected 41 completeness pairs, got {len(m5)}"
    assert (m5["ref_busco_C_pct"] > 80.0).all() and (m5["comp_busco_C_pct"] > 70.0).all(), "Completeness sanity failed"
    m5_gb = pd.read_csv(os.path.join(RES, "m5_busco_gene_level_blindness.csv")).set_index("stratum")
    assert m5_gb.loc["ALL_41_pairs", "pct_still_complete"] > 90.0, "Unexpected dropped-ortholog Complete rate"

    m6_cv = pd.read_csv(os.path.join(RES, "m6_predictive_cv_summary.csv"))
    assert (m6_cv["auroc"] > 0.5).all(), "Predictive AUROC <= 0.5"

    m7_o = pd.read_csv(os.path.join(RES, "m7_deep_ortholog_conservation.csv"))
    assert len(m7_o) == 7 and (m7_o["pct_exact_3bp_conserved"] > 50.0).all(), "Deep 3-bp conservation check failed"
    m7_p = pd.read_csv(os.path.join(RES, "m7_sp_nh_permutation_null.csv")).set_index("group")
    assert m7_p.loc["Micro15_CPR", "perm_p_tighter_mad"] < 0.01, "CPR permutation null check failed"
    assert "obs_pct_le_nstop" in m7_p.columns and 50.0 < float(m7_p.loc["Micro15_CPR", "obs_pct_le_nstop"]) < 55.0, (
        f"Unexpected CPR strict L<=3N boundary pct: {m7_p.loc['Micro15_CPR'].to_dict()}"
    )
    m5_cv = pd.read_csv(os.path.join(RES, "m5_official_compleasm_validation.csv"))
    assert len(m5_cv) == 7 and (m5_cv["delta_C_pp"].abs() < 2.0).all(), "Official compleasm calibration check failed"

    # Canonical-to-M3/M4 population linkage guard
    m3_b = pd.read_csv(os.path.join(RES, "m3_rescue_benchmark_3orders.csv"))
    m3_fp = pd.read_csv(os.path.join(RES, "m3_benchmark_population_fingerprint.csv")).set_index("tag")
    for tag in ("dmel", "tcas", "pcit"):
        sub_b = m3_b[m3_b["tag"] == tag]
        assert (sub_b["n_pos"] == int(m3_fp.loc[tag, "n_pos"])).all(), f"M3 n_pos mismatch vs fingerprint for {tag}"
    m4_sum = pd.read_csv(os.path.join(RES, "m4_peptideatlas_summary.csv"))
    for tag in ("dmel", "amel"):
        det_p = os.path.join(RES, f"m4_peptideatlas_{tag}_detail.csv")
        assert os.path.exists(det_p), f"Missing {det_p}"
        det = pd.read_csv(det_p)
        row_nrm = m4_sum[(m4_sum["tag"] == tag) & (m4_sum["subset"] == "NORM_GT60_ALL")].iloc[0]
        sub_nrm = det[det["group"] == "NORM_GT60"]
        assert int(row_nrm["n_genes"]) == len(sub_nrm), f"M4 {tag} NORM_GT60 n_genes mismatch"
        assert int(row_nrm["n_ms_detected"]) == int((sub_nrm["n_ms_peptides"] > 0).sum()), f"M4 {tag} NORM_GT60 n_ms_detected mismatch"
    delta_p = os.path.join(RES, "m1_parser_gene_delta_manifest.csv.gz")
    if os.path.exists(delta_p):
        delta = pd.read_csv(delta_p)
        excl = set(
            zip(
                delta.loc[delta["delta_type"] == "EXCLUDED_BY_PRODUCTION", "slug"].astype(str),
                delta.loc[delta["delta_type"] == "EXCLUDED_BY_PRODUCTION", "gene_id"].astype(str),
            )
        )
        for tag, slug in (("dmel", "dromela_1215"), ("amel", "apimell_4395")):
            det = pd.read_csv(os.path.join(RES, f"m4_peptideatlas_{tag}_detail.csv"))
            bad = [g for g in det["gene_id"].astype(str) if (slug, g) in excl]
            assert len(bad) == 0, f"M4 {tag} detail retains excluded genes: {bad}"
        pop_ids_p = os.path.join(RES, "m3_benchmark_population_ids.csv.gz")
        assert os.path.exists(pop_ids_p), "Missing m3_benchmark_population_ids.csv.gz"
        pop_ids = pd.read_csv(pop_ids_p)
        for tag, slug in (("dmel", "dromela_1215"), ("tcas", "tricast_2335"), ("pcit", "placitr_3065")):
            sub_p = pop_ids[pop_ids["tag"] == tag]
            bad = [g for g in sub_p["gene_id"].astype(str) if (slug, g) in excl]
            assert len(bad) == 0, f"M3 {tag} population retains excluded genes: {bad}"
            assert int((sub_p["role"] == "POS").sum()) == int(m3_fp.loc[tag, "n_pos"]), f"M3 {tag} POS ID count mismatch"

    # Figure geometry audit consistency (if figures have been rendered)
    audit_p = os.path.join(FIG, "figure_pdf_audit.json")
    if os.path.exists(audit_p):
        with open(audit_p, encoding="utf-8") as fh:
            aud = json.load(fh)
        assert len(aud) == 7, f"Expected 7 audited figures, got {len(aud)}"
        for item in aud:
            assert item["width_ok"] and item["font_ok"], f"Figure geometry check failed: {item}"


def test_phobius_cache_same_id_sequence_change():
    """Verify production run_phobius_batch rejects cached predictions on same-ID modified sequences
    AND fails closed (never reusing stale cached predictions or mutating disk cache) on empty,
    incomplete, malformed, or failed API responses."""
    import importlib.util
    from unittest import mock
    from urllib.error import URLError

    spec = importlib.util.spec_from_file_location(
        "m4_phobius", os.path.join(ROOT, "code", "06_signalp_proteomics_full.py")
    )
    m4 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m4)

    calls = []

    class _FakeResp:
        def __init__(self, body):
            self._b = body.encode("utf-8")
        def read(self):
            return self._b
        def __enter__(self):
            return self
        def __exit__(self, *a):
            return False

    def fake_urlopen(req, timeout=90):
        calls.append(req.data.decode("utf-8"))
        # First call returns SP=True with valid n/h features; second returns SP=False (same ID & length!)
        if len(calls) == 1:
            payload = {
                "predictions": [{
                    "id": "TEST_PROT", "length": 40,
                    "signal_peptide": True, "transmembrane_count": 0, "cleavage_site": 18,
                    "features": [
                        {"type": "SIGNAL", "start": 1, "stop": 18, "description": ""},
                        {"type": "DOMAIN", "start": 1, "stop": 4, "description": "N-REGION.", "label": "n"},
                        {"type": "DOMAIN", "start": 5, "stop": 13, "description": "H-REGION.", "label": "h"},
                        {"type": "DOMAIN", "start": 14, "stop": 18, "description": "C-REGION.", "label": "c"},
                    ],
                }]
            }
        else:
            payload = {
                "predictions": [{
                    "id": "TEST_PROT", "length": 40,
                    "signal_peptide": False, "transmembrane_count": 0, "cleavage_site": None,
                    "features": [{"type": "DOMAIN", "start": 1, "stop": 40, "description": "NON CYTOPLASMIC."}],
                }]
            }
        return _FakeResp(json.dumps(payload))

    seq_a = "MLLLLLLLLLLLLLLLLALAAAAAAAAAAAAAAAAAAAAA"  # len 40
    seq_b = "MKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKKK"  # len 40, same ID!
    seq_c = "MDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDDD"  # len 40, fail-closed probe!
    with tempfile.TemporaryDirectory(prefix="ut_phobius_cache_") as td:
        cache_p = os.path.join(td, "phobius_cache.json")
        with mock.patch("urllib.request.urlopen", side_effect=fake_urlopen), mock.patch.object(m4.time, "sleep"):
            c1 = m4.run_phobius_batch({"TEST_PROT": seq_a}, cache_p)
            assert len(calls) == 1 and c1["TEST_PROT"]["signal_peptide"] is True
            # Same ID + same sequence -> cache hit (0 new HTTP requests!)
            c2 = m4.run_phobius_batch({"TEST_PROT": seq_a}, cache_p)
            assert len(calls) == 1 and c2["TEST_PROT"]["signal_peptide"] is True
            # Same ID + SAME LENGTH + DIFFERENT SEQUENCE -> must invalidate cache and re-query!
            c3 = m4.run_phobius_batch({"TEST_PROT": seq_b}, cache_p)
            assert len(calls) == 2 and c3["TEST_PROT"]["signal_peptide"] is False, (
                f"Phobius cache failed to invalidate same-ID modified sequence! calls={len(calls)}, entry={c3['TEST_PROT']}"
            )
            disk_before = open(cache_p, "rb").read()

        # Fail-closed checks: empty predictions, network exception, incomplete record, missing n/h, short <20 aa
        fail_modes = [
            ("empty_predictions", lambda req, timeout=90: _FakeResp(json.dumps({"predictions": []}))),
            ("network_error", lambda req, timeout=90: (_ for _ in ()).throw(URLError("offline"))),
            ("incomplete_record", lambda req, timeout=90: _FakeResp(json.dumps({"predictions": [{"id": "TEST_PROT"}]}))),
            ("missing_nh_feats", lambda req, timeout=90: _FakeResp(json.dumps({"predictions": [{"id": "TEST_PROT", "length": 40, "signal_peptide": True, "transmembrane_count": 0, "cleavage_site": 18, "features": []}]}))),
        ]
        for lbl, side_eff in fail_modes:
            with mock.patch("urllib.request.urlopen", side_effect=side_eff), mock.patch.object(m4.time, "sleep"):
                raised = False
                try:
                    m4.run_phobius_batch({"TEST_PROT": seq_c}, cache_p)
                except (RuntimeError, ValueError):
                    raised = True
                assert raised, f"Fail-closed Phobius check failed to abort on {lbl}"
                assert open(cache_p, "rb").read() == disk_before, f"Disk cache mutated on failed {lbl}"

        # Unexpected <20 aa input must raise ValueError immediately without network calls
        with mock.patch("urllib.request.urlopen", side_effect=AssertionError("should not query")), mock.patch.object(m4.time, "sleep"):
            raised_short = False
            try:
                m4.run_phobius_batch({"TEST_PROT": "A" * 19}, cache_p)
            except ValueError:
                raised_short = True
            assert raised_short, "Short (<20 aa) Phobius input did not raise ValueError"


def main():
    tests = [
        test_dinucleotide_shuffle_invariants,
        test_anchored_cleavage_shift_invariance,
        test_anchored_cleavage_shift_boundaries,
        test_production_strand_aware_partial_symmetry,
        test_portable_tool_path,
        test_phobius_cache_same_id_sequence_change,
        test_results_schema_and_internal_consistency,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} INTEGRITY TESTS PASSED.")


if __name__ == "__main__":
    main()
