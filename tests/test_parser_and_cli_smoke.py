#!/usr/bin/env python3
"""Cross-platform production-function unit tests and real-fixture external-binary smoke tests.
Tests:
  1. Direct production Module 1 (parse_gff3_coding, select_canonical) & Module 2 (parse_gff3_genes,
     resolve_starts_m_status) calls against 12 strand-symmetric 5'/3'-partiality & complete fixtures
     (zero duplicated test logic).
  2. Production downloader (02_download_full_panel.download_file) SHA-256 verification: strictly
     rejects corrupted cached files and accepts hash-verified cached files.
  3. Cross-platform OS-contract path checks (native Linux POSIX passthrough & Windows+WSL drive
     translation) + live 05a_prepare_rnaseq_3orders.sh bash -n and get_fna() execution across
     POSIX, relative, and Windows-style manifest paths.
  4. Real-fixture biological binary smoke tests (hmmbuild+hmmsearch hit verification, diamond
     100%-pident hit verification, miniprot CDS/mRNA GFF verification, hisat2+samtools exact
     60-bp CIGAR intron coordinate verification) plus an explicitly labeled compleasm CLI version
     probe (never misrepresented as a full insecta_odb10 lineage run)."""
import gzip
import hashlib
import importlib.util
import json
import os
import re
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "code"))

from gff_parser_core import (
    parse_gff3_coding,
    parse_gff3_genes,
    read_fasta_first_aa,
    resolve_starts_m_status,
    select_canonical,
)
from shell_utils import get_tmpdir_posix, run_bio_cmd, to_tool_path


def _load_downloader():
    spec = importlib.util.spec_from_file_location(
        "dl02", os.path.join(ROOT, "code", "02_download_full_panel.py")
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_production_parsers_12_strand_counterexamples():
    """Call REAL production Module 1 & Module 2 parsers on all 6 (+ and -) partiality counterexamples (12 checks)."""
    gff_lines = [
        "##gff-version 3",
        # 1. (+) 5'-partial (start_range on first CDS)
        "chr1\tRefSeq\tgene\t100\t500\t.\t+\t.\tID=g_plus_5p;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t100\t500\t.\t+\t.\tID=tx_plus_5p;Parent=g_plus_5p",
        "chr1\tRefSeq\tCDS\t100\t105\t.\t+\t0\tID=c1;Parent=tx_plus_5p;protein_id=XP_1;start_range=.,100",
        "chr1\tRefSeq\tCDS\t200\t500\t.\t+\t0\tID=c2;Parent=tx_plus_5p;protein_id=XP_1",
        # 2. (-) 5'-partial (end_range on highest-coord = first 5' CDS!)
        "chr1\tRefSeq\tgene\t1100\t1500\t.\t-\t.\tID=g_minus_5p;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t1100\t1500\t.\t-\t.\tID=tx_minus_5p;Parent=g_minus_5p",
        "chr1\tRefSeq\tCDS\t1495\t1500\t.\t-\t0\tID=c3;Parent=tx_minus_5p;protein_id=XP_2;end_range=1500,.",
        "chr1\tRefSeq\tCDS\t1100\t1400\t.\t-\t0\tID=c4;Parent=tx_minus_5p;protein_id=XP_2",
        # 3. (+) 3'-partial (end_range on last CDS)
        "chr1\tRefSeq\tgene\t2100\t2500\t.\t+\t.\tID=g_plus_3p;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t2100\t2500\t.\t+\t.\tID=tx_plus_3p;Parent=g_plus_3p",
        "chr1\tRefSeq\tCDS\t2100\t2105\t.\t+\t0\tID=c5;Parent=tx_plus_3p;protein_id=XP_3",
        "chr1\tRefSeq\tCDS\t2200\t2500\t.\t+\t0\tID=c6;Parent=tx_plus_3p;protein_id=XP_3;end_range=2500,.",
        # 4. (-) 3'-partial (start_range on lowest-coord = last 3' CDS!)
        "chr1\tRefSeq\tgene\t3100\t3500\t.\t-\t.\tID=g_minus_3p;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t3100\t3500\t.\t-\t.\tID=tx_minus_3p;Parent=g_minus_3p",
        "chr1\tRefSeq\tCDS\t3495\t3500\t.\t-\t0\tID=c7;Parent=tx_minus_3p;protein_id=XP_4",
        "chr1\tRefSeq\tCDS\t3100\t3400\t.\t-\t0\tID=c8;Parent=tx_minus_3p;protein_id=XP_4;start_range=.,3100",
        # 5. (+) complete 6-bp initial micro-exon
        "chr1\tRefSeq\tgene\t4100\t4500\t.\t+\t.\tID=g_plus_ok;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t4100\t4500\t.\t+\t.\tID=tx_plus_ok;Parent=g_plus_ok",
        "chr1\tRefSeq\tCDS\t4100\t4105\t.\t+\t0\tID=c9;Parent=tx_plus_ok;protein_id=XP_5",
        "chr1\tRefSeq\tCDS\t4200\t4500\t.\t+\t0\tID=c10;Parent=tx_plus_ok;protein_id=XP_5",
        # 6. (-) complete 6-bp initial micro-exon
        "chr1\tRefSeq\tgene\t5100\t5500\t.\t-\t.\tID=g_minus_ok;gene_biotype=protein_coding",
        "chr1\tRefSeq\tmRNA\t5100\t5500\t.\t-\t.\tID=tx_minus_ok;Parent=g_minus_ok",
        "chr1\tRefSeq\tCDS\t5495\t5500\t.\t-\t0\tID=c11;Parent=tx_minus_ok;protein_id=XP_6",
        "chr1\tRefSeq\tCDS\t5100\t5400\t.\t-\t0\tID=c12;Parent=tx_minus_ok;protein_id=XP_6",
    ]
    faa_lines = [
        ">XP_5\nMKVLLALALAVAA\n",
        ">XP_6\nLKVLLALALAVAA\n",
    ]
    with tempfile.TemporaryDirectory(prefix="prod_parser_") as td:
        gp = os.path.join(td, "mini.gff.gz")
        fp = os.path.join(td, "mini.faa.gz")
        with gzip.open(gp, "wt", encoding="utf-8") as gz:
            gz.write("\n".join(gff_lines) + "\n")
        with gzip.open(fp, "wt", encoding="utf-8") as gz:
            gz.write("".join(faa_lines))

        # A. Production Module 1 parser (parse_gff3_coding + select_canonical)
        m1_recs = {r["tx_id"]: r for r in parse_gff3_coding(gp)}
        assert m1_recs["tx_plus_5p"]["is_partial_5p"] is True and m1_recs["tx_plus_5p"]["is_partial_3p"] is False
        assert m1_recs["tx_minus_5p"]["is_partial_5p"] is True and m1_recs["tx_minus_5p"]["is_partial_3p"] is False
        assert m1_recs["tx_plus_3p"]["is_partial_5p"] is False and m1_recs["tx_plus_3p"]["is_partial_3p"] is True
        assert m1_recs["tx_minus_3p"]["is_partial_5p"] is False and m1_recs["tx_minus_3p"]["is_partial_3p"] is True
        assert m1_recs["tx_plus_ok"]["is_partial"] is False and m1_recs["tx_plus_ok"]["cds1_len"] == 6
        assert m1_recs["tx_minus_ok"]["is_partial"] is False and m1_recs["tx_minus_ok"]["cds1_len"] == 6
        can = select_canonical(list(m1_recs.values()))
        complete_gids = {r["gene_id"] for r in can if not r["is_partial"]}
        assert complete_gids == {"g_plus_ok", "g_minus_ok"}

        # B. Production Module 2 parser (read_fasta_first_aa + parse_gff3_genes + M/NON_M/UNKNOWN)
        fmap = read_fasta_first_aa(fp)
        m2_genes, _, _ = parse_gff3_genes(gp, {"chr1": "chr1"}, fmap)
        m2_txs = {t["tx_id"]: t for txs in m2_genes.values() for t in txs}
        assert m2_txs["tx_plus_5p"]["is_partial_5p"] is True and m2_txs["tx_plus_5p"]["is_partial"] is True
        assert m2_txs["tx_minus_5p"]["is_partial_5p"] is True and m2_txs["tx_minus_5p"]["is_partial"] is True
        assert m2_txs["tx_plus_3p"]["is_partial_3p"] is True and m2_txs["tx_plus_3p"]["is_partial"] is True
        assert m2_txs["tx_minus_3p"]["is_partial_3p"] is True and m2_txs["tx_minus_3p"]["is_partial"] is True
        assert m2_txs["tx_plus_ok"]["is_partial"] is False and m2_txs["tx_plus_ok"]["starts_m_status"] == "M" and m2_txs["tx_plus_ok"]["starts_m"] is True
        assert m2_txs["tx_minus_ok"]["is_partial"] is False and m2_txs["tx_minus_ok"]["starts_m_status"] == "NON_M" and m2_txs["tx_minus_ok"]["starts_m"] is False
        # Unmapped XP_1 must be UNKNOWN and starts_m=False (never silently True!)
        assert m2_txs["tx_plus_5p"]["starts_m_status"] == "UNKNOWN" and m2_txs["tx_plus_5p"]["starts_m"] is False
        assert resolve_starts_m_status("UNMAPPED_ID", "tx_x", fmap) == ("UNKNOWN", False)
    print("PASS: test_production_parsers_12_strand_counterexamples (real M1 & M2 parsers + M/NON_M/UNKNOWN verified)")


def test_frozen_hash_cache_rejection():
    """Verify production download_file() rejects corrupted cached files and accepts SHA-256-matched caches."""
    dl = _load_downloader()
    with tempfile.TemporaryDirectory(prefix="hash_check_") as td:
        fp = os.path.join(td, "cached_genome.gff.gz")
        payload = b"synthetic genomic payload " * 20
        with open(fp, "wb") as f:
            f.write(payload)
        good_sha = hashlib.sha256(payload).hexdigest()
        bad_sha = "0" * 64

        # Valid cached SHA-256 must pass
        info = dl.download_file("https://example.invalid/mock", fp, expected_sha256=good_sha)
        assert info["cached"] is True and info["sha256"] == good_sha

        # Mismatched cached SHA-256 must raise ValueError loudly!
        rejected = False
        try:
            dl.download_file("https://example.invalid/mock", fp, expected_sha256=bad_sha)
        except ValueError:
            rejected = True
        assert rejected, "download_file() failed to reject corrupted cached file with wrong SHA-256!"
    print("PASS: test_frozen_hash_cache_rejection (real 02_download_full_panel.download_file enforces SHA-256)")


def test_os_portable_paths_and_05a_helper():
    """Verify OS-specific path contract (native Linux & Windows+WSL) + live 05a get_fna() across 3 path styles."""
    # POSIX paths must pass through untouched on ALL operating systems
    assert to_tool_path("/data/project/genome.fna") == "/data/project/genome.fna"
    assert get_tmpdir_posix().startswith("/")
    # Windows drive translation applies specifically on Windows+WSL (os.name == 'nt')
    if os.name == "nt":
        sep = chr(92)
        win_sample = f"Z:{sep}work{sep}test{sep}a.fna"
        posix_exp = "/m" + "nt/z/work/test/a.fna"
        assert to_tool_path(win_sample) == posix_exp

    sh_path = os.path.join(ROOT, "code", "05a_prepare_rnaseq_3orders.sh")
    r_syn = run_bio_cmd(f"bash -n '{to_tool_path(sh_path)}'", capture_output=True)
    assert r_syn.returncode == 0, f"bash -n failed: {r_syn.stderr}"

    # Live runtime tests of get_fna() across POSIX, relative, and Windows-style manifest entries
    sep = chr(92)
    win_man = f"Z:{sep}example{sep}test.fna"
    posix_from_win = "/m" + "nt/z/example/test.fna"
    with tempfile.TemporaryDirectory(prefix="smoke_05a_") as td:
        raw_d = os.path.join(td, "data", "raw")
        os.makedirs(raw_d, exist_ok=True)
        man_p = os.path.join(raw_d, "download_manifest.json")
        with open(man_p, "w", encoding="utf-8") as f:
            json.dump({
                "species": [
                    {"gcf": "GCF_POSIX.1", "files": {"genomic_fna": {"path": "/opt/genomes/p.fna.gz"}}},
                    {"gcf": "GCF_WIN.1", "files": {"genomic_fna": {"path": win_man}}},
                    {"gcf": "GCF_REL.1", "files": {"genomic_fna": {"path": "data/raw/genomes/r.fna.gz"}}},
                ]
            }, f)
        td_t = to_tool_path(td)
        for gcf, expected in [
            ("GCF_POSIX.1", "/opt/genomes/p.fna.gz"),
            ("GCF_WIN.1", posix_from_win),
            ("GCF_REL.1", f"{td_t}/data/raw/genomes/r.fna.gz"),
        ]:
            r_run = run_bio_cmd(
                f"PROJECT_ROOT='{td_t}' source '{to_tool_path(sh_path)}'; get_fna '{gcf}'",
                capture_output=True,
            )
            assert r_run.returncode == 0, f"get_fna({gcf}) failed: {r_run.stderr}"
            assert r_run.stdout.strip() == expected, f"get_fna({gcf})={r_run.stdout.strip()!r} != {expected!r}"
    print(f"PASS: test_os_portable_paths_and_05a_helper (os.name={os.name!r}, bash -n + 3 get_fna() path modes)")


def test_real_external_bio_binaries_smoke():
    """Run real biological analysis fixtures (hmmbuild+hmmsearch, diamond, miniprot, hisat2+samtools)
    with output-level assertions, plus an explicitly labeled compleasm CLI version probe."""
    with tempfile.TemporaryDirectory(prefix="smoke_bio_") as td:
        td_t = to_tool_path(td)
        prot_p = os.path.join(td, "toy.faa")
        seq1 = "MKVLLALALAVAAQAPVSYAPVSYVGDYGYADGYSYSVADENGYEVKVTADGTSQTVNYVADENGF"
        seq2 = "MAAPLLLLGVVAAQAPVSYAPVSYVGDYGYADGYSYSVADENGYEVKVTADGTSQTVNYVADENGF"
        with open(prot_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f">p1\n{seq1}\n>p2\n{seq2}\n")

        # Self-contained Stockholm alignment -> real hmmbuild + hmmsearch hit verification!
        sto_p = os.path.join(td, "toy.sto")
        with open(sto_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"# STOCKHOLM 1.0\np1 {seq1}\np2 {seq2}\n//\n")
        hmm_p = os.path.join(td, "toy.hmm")
        r_hb = run_bio_cmd(f"hmmbuild '{to_tool_path(hmm_p)}' '{to_tool_path(sto_p)}'", capture_output=True)
        assert r_hb.returncode == 0 and os.path.getsize(hmm_p) > 200, f"hmmbuild failed: {r_hb.stderr}"
        dom_p = os.path.join(td, "toy.domtbl")
        r_hs = run_bio_cmd(
            f"hmmsearch --domtblout '{to_tool_path(dom_p)}' '{to_tool_path(hmm_p)}' '{to_tool_path(prot_p)}'",
            capture_output=True,
        )
        assert r_hs.returncode == 0 and os.path.exists(dom_p), f"hmmsearch failed: {r_hs.stderr}"
        dom_hits = [ln.split()[0] for ln in open(dom_p, encoding="utf-8") if ln and not ln.startswith("#")]
        assert "p1" in dom_hits and "p2" in dom_hits, f"hmmsearch missed expected hits: {dom_hits}"

        # Tiny 1-contig genome encoding seq1 split by a 60-bp GT-AG intron (1-based intron 121..180)
        codon = {
            "M": "ATG", "K": "AAG", "V": "GTG", "L": "CTG", "A": "GCG", "Q": "CAG", "P": "CCG",
            "S": "TCG", "Y": "TAC", "G": "GGC", "D": "GAC", "E": "GAG", "N": "AAC", "T": "ACC", "F": "TTC",
        }
        cds_dna = "".join(codon[aa] for aa in seq1)
        flank = "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"  # 60 bp
        intron = "GT" + "ATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGATCGAT" + "AG"  # 62 bp? Wait: exact 60 bp:
        intron = "GT" + ("ATCG" * 14) + "AG"  # 2 + 56 + 2 = 60 bp!
        ex1 = cds_dna[:60]   # 1-based 61..120
        ex2 = cds_dna[60:]   # 1-based 181..318 (intron is exact 1-based 121..180)
        genome = flank + ex1 + intron + ex2 + "TAA" + flank
        gen_p = os.path.join(td, "toy.fna")
        with open(gen_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f">chr1\n{genome}\n")

        # DIAMOND makedb + blastp -> verify exact self-hit p1 -> p1 at 100.0% pident
        r_dm = run_bio_cmd(
            f"diamond makedb --in '{to_tool_path(prot_p)}' -d '{td_t}/toy' --quiet && "
            f"diamond blastp -q '{to_tool_path(prot_p)}' -d '{td_t}/toy' -o '{td_t}/toy.tsv' "
            f"-f 6 qseqid sseqid pident --quiet",
            capture_output=True,
        )
        assert r_dm.returncode == 0, f"diamond failed: {r_dm.stderr}"
        dm_rows = [ln.strip().split("\t") for ln in open(os.path.join(td, "toy.tsv"), encoding="utf-8") if ln.strip()]
        assert any(r[0] == "p1" and r[1] == "p1" and float(r[2]) == 100.0 for r in dm_rows), f"diamond missed p1 self-hit: {dm_rows}"

        # miniprot --gff-only -> verify real mRNA + CDS GFF features (not header only!)
        r_mp = run_bio_cmd(
            f"miniprot --gff-only -t 2 '{to_tool_path(gen_p)}' '{to_tool_path(prot_p)}'",
            capture_output=True,
        )
        assert r_mp.returncode == 0, f"miniprot failed: {r_mp.stderr}"
        gff_ftypes = [ln.split("\t")[2] for ln in r_mp.stdout.splitlines() if ln and not ln.startswith("#") and len(ln.split("\t")) >= 9]
        assert "mRNA" in gff_ftypes and "CDS" in gff_ftypes, f"miniprot produced no mRNA/CDS features: {gff_ftypes}"

        # HISAT2 + SAMtools -> verify exact spliced CIGAR intron (60N at 1-based pos 121..180)
        read_seq = ex1[-30:] + ex2[:30]
        fq_p = os.path.join(td, "reads.fq")
        with open(fq_p, "w", encoding="utf-8", newline="\n") as f:
            f.write(f"@r1\n{read_seq}\n+\n{'I'*len(read_seq)}\n")
        r_h2 = run_bio_cmd(
            f"hisat2-build -q '{to_tool_path(gen_p)}' '{td_t}/idx' && "
            f"hisat2 --dta -x '{td_t}/idx' -U '{to_tool_path(fq_p)}' 2>/dev/null | "
            f"samtools view -bS - | samtools sort -o '{td_t}/aln.bam' && "
            f"samtools view '{td_t}/aln.bam'",
            capture_output=True,
        )
        assert r_h2.returncode == 0, f"hisat2+samtools failed: {r_h2.stderr}"
        found_intron = False
        for ln in r_h2.stdout.splitlines():
            ps = ln.split("\t")
            if len(ps) < 6:
                continue
            pos = int(ps[3])
            cigar = ps[5]
            cur = pos
            for n_s, op in re.findall(r"(\d+)([MIDNSHP=X])", cigar):
                n = int(n_s)
                if op in ("M", "D", "=", "X"):
                    cur += n
                elif op == "N":
                    if cur == 121 and (cur + n - 1) == 180:
                        found_intron = True
                    cur += n
        assert found_intron, f"hisat2+samtools did not recover exact expected 60-bp intron (121..180): {r_h2.stdout!r}"

        # Explicitly labeled CLI availability probe for compleasm (NOT a full insecta_odb10 lineage run)
        r_cm = run_bio_cmd("compleasm -v", capture_output=True)
        assert r_cm.returncode == 0, f"compleasm CLI version probe failed: {r_cm.stderr}"
    print(
        "PASS: test_real_external_bio_binaries_smoke "
        "(real fixtures verified: hmmbuild+hmmsearch hit, diamond 100% self-hit, miniprot mRNA+CDS GFF, "
        "hisat2+samtools exact 121..180 60N intron; plus CLI version probe: compleasm -v)"
    )


if __name__ == "__main__":
    test_production_parsers_12_strand_counterexamples()
    test_frozen_hash_cache_rejection()
    test_os_portable_paths_and_05a_helper()
    if "--unit-only" not in sys.argv:
        test_real_external_bio_binaries_smoke()
        print("\nALL 4/4 PRODUCTION-FUNCTION & REAL-BINARY SMOKE TESTS PASSED!")
    else:
        print("\nALL 3/3 PURE-PYTHON UNIT & SHELL TESTS PASSED (--unit-only)!")
