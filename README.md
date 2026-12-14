# Ortholog Completeness and Short First Coding Exons in Insects

Reproducible comparative genomics, deep ortholog length conservation, cross-pipeline annotation auditing, protein-mode `insecta_odb10` completeness auditing (calibrated against official `compleasm`), reference-free `5'-MEI` diagnostics, out-of-sample risk prediction, multi-evidence rescue, and downstream signal-peptide/proteomics modeling pipeline examining ultra-short (1-15 bp) initial coding segments across Class Insecta.

## Study Scope

- **Pan-insect architecture (`results/m1_*.csv`)**: 65 NCBI RefSeq insect genomes spanning all 17 available RefSeq insect orders (780,704 complete multi-CDS canonical genes; 55,183 1-15 bp initial coding segments under strict strand-aware complete-CDS filtering), 20 Pfam domain profiles (`hmmsearch --cut_ga`), phylogeny-balanced genome-size vs. Intron 1 scaling (`n=65` species, `n=17` order medians, 2,000x balanced resampling), pan-insect internal methionine depletion, and per-species shared-parser & tie-break sensitivity (`results/m1_parser_sensitivity_65sp.csv`, `results/m1_parser_gene_delta_manifest.csv.gz`).
- **420-Myr evolutionary length conservation and signal-peptide boundary analysis (`results/m7_*.csv`)**: Strict 1:1 DIAMOND reciprocal-best-hit ortholog conservation from *Drosophila melanogaster* across 7 divergent orders to wingless Zygentoma (*Thermobia domestica*, ~420 Myr), 65-species all-isoform alternative first-coding-segment switching (`782,780` genes), and marginal-preserving 100,000-permutation null testing of Phobius signal-peptide N-region|H-region boundaries (`L <= 3N` strict boundary and mean absolute distance).
- **Exact same-assembly cross-pipeline dropout (`results/m2_*.csv`, `results/m2b_*.csv`, `results/m2_matched_loci_replay.csv.gz`)**: 41 independent same-assembly RefSeq-vs.-comparator pairs spanning 9 insect orders (excluding 1 verbatim RefSeq mirror *Pediculus humanus corporis*, preserved in `m2_cross_pipeline_pair_summary_raw42.csv`), multi-cluster (`G=40`, `t(39)`) multivariable logistic regression (398,853 matched loci), 19-pair Ensembl Rapid 5'-UTR burden & `Host_Exon1_5UTR x Intron 1` stratification (`results/m2_utr_intron1_burden_summary.csv`), 5'-UTR-by-pipeline interaction, order fixed-effects, strict-dropout, and full-precision matching-coverage sensitivity (`results/m2_matching_and_fasta_sensitivity_41pairs.csv`), Ensembl Rapid 1-3 bp dissection, and 4-order leave-one-order-out `miniprot` protein-to-genome homology benchmarks.
- **Protein-mode `insecta_odb10` completeness and reference-free `5'-MEI` (`results/m5_*.csv`, `results/compleasm_official_full_tables/`)**: Custom Python protein-mode `insecta_odb10` (2024-01-08; 1,367 OrthoDB v10.1 HMMs) completeness classifier across all 82 canonical proteomes of the 41 pairs (calibrated head-to-head against official `compleasm protein` across 7 proteomes spanning all 5 annotation classes in `m5_official_compleasm_validation.csv`, with full 188-row ortholog-by-ortholog comparison table in `m5_official_compleasm_gene_level_detail_188.csv`, marker-linkage summary in `m5_marker_linkage_and_mei_ranks.csv`, and raw SHA-256-verified official `full_table.tsv` files in `results/compleasm_official_full_tables/` confirming 188/188 binary Complete agreement and 135/178 exact literal Single-hit comparator protein ID matches [128/135 from the two BGI pairs; among the three non-BGI comparisons, 7/42 literal Single-hit rising to 31/42 version-normalized Single-hit and 39/42 including multi-hit, 159/178 pooled version-normalized Single-hit]), marker-group status for 826 Exon-1-discrepant `insecta_odb10` locus records (95.0% belonging to groups scored Complete; 780/821 unique pair x marker groups), and evaluation of the complementary reference-free 5'-Micro-Exon Integrity index (`5'-MEI`).
- **Out-of-sample risk prediction and curator triage (`results/m6_*.csv`, `results/m6_oof_predictions_replay.csv.gz`)**: Strictly pooled out-of-sample 40-fold leave-one-pair-out (LOPO), 9-fold leave-one-order-out (LOOO), pair-level Ridge LOPO, and zero-shot cross-paradigm transfer from 40 Ensembl/GenBank pairs to unseen BRAKER and 4-order `miniprot` alignments, plus top-decile curator triage lift (replay tables keyed by unique `locus_id` and fold identifiers).
- **Negative-control FPR audit and multi-evidence rescue (`results/m3_*.csv`)**: Sequence-only DNA motif and species-specific Donor+Kozak PWM (thresholds >=6 through >=14 bits) false positive rates against >100 bp long-exon and dinucleotide-shuffled controls vs. ORF-bounded blind HISAT2 RNA-seq splice junctions (1.5M spots/run subsampling; 3.0M-4.5M read pairs/species) and leave-one-order-out DIAMOND ortholog alignment across Diptera (*D. melanogaster*), Coleoptera (*T. castaneum*), and Hemiptera (*P. citri*), plus real-world OGS3 rescue and RefSeq-vs.-Ensembl bidirectional arbitration. Note on SRA selection: initial *P. citri* SRA candidates `SRR36220381`, `SRR36220387`, and `SRR36220379` proved to be mitochondrial MSR-Seq tRNA libraries yielding 0% nuclear genomic alignment and were replaced prior to benchmarking with verified poly(A)+ body, bacteriome, and gut mRNA-seq runs (`SRR34956225`, `SRR34956229`, `SRR34956234`, recorded in `protocol/config.json`).
- **Downstream signal peptides and simulated truncation modeling (`results/m4_*.csv`)**: Fail-closed sequence-hashed Phobius signal peptide loss, downstream-anchored cleavage-site shifts, and predicted SP gain across 1,442 discrepant pairs and 375 controls, 4-species simulated downstream-start outcomes (`results/m4_truncation_methionine_strata.csv`, separating 265 absent truncated inputs from 241 non-positive predictions among 309 submitted inputs), and modeled removal of first-occurrence PeptideAtlas peptide match positions (*D. melanogaster* and *A. mellifera*, stratified by downstream methionine availability).

## Repository Layout

- `code/` — Shared production parser core (`gff_parser_core.py`), portable command wrapper (`shell_utils.py`), analysis scripts (`00_` through `07_summary_tables.py`), figure generator (`08_generate_figures.py`), and unified entry point (`run_all.py`).
- `protocol/` — Study configuration (`config.json`), 65-species accession manifest (`full_panel_manifest.csv`), 309-file raw provenance manifest with SHA-256 checksums (`raw_data_manifest.csv`; 287 genome/GFF/FAA/report + 20 Pfam + 2 PeptideAtlas builds), and exact package/binary lock (`environment_lock.txt`).
- `results/` — Frozen summary CSV tables backing every figure and reported statistic, locus-ID-keyed compact replay tables (`m2_matched_loci_replay.csv.gz`, `m6_oof_predictions_replay.csv.gz`), per-gene parser delta manifest (`m1_parser_gene_delta_manifest.csv.gz`), and raw official `compleasm` `full_table.tsv` outputs (`compleasm_official_full_tables/`).
- `figures/` — Publication-resolution vector PDFs and 320-DPI PNGs (7 figures) plus automated geometry/font audit (`figure_pdf_audit.json`).
- `tests/` — Cross-platform production-function unit, SHA-256 cache-rejection (including fail-closed Phobius same-ID sequence-content invalidation and failure-path cache preservation), real-fixture binary smoke, and numerical-integrity test suites (`test_pipeline_integrity.py`, `test_parser_and_cli_smoke.py`).

## Quick Start

Install Python dependencies (`pip install -r requirements.txt`; exact tested versions are locked in `protocol/environment_lock.txt`) and run:

```bash
# 1. Figure replay + unit/integrity tests from frozen results/*.csv (zero network)
python -B code/run_all.py --mode figure-replay

# 2. Analysis replay (strict locus_id join: refits G=40 logistic regression, verifies M6 OOF AUROCs,
#    verifies 188-row official compleasm join from raw full_table.tsv + SHA-256, recomputes S49-S51
#    summary tables via 07_summary_tables.py, regenerates 7 figures & runs tests)
python -B code/run_all.py --mode analysis-replay

# 3. Cross-platform production-function & SHA-256 cache-rejection unit tests (add --unit-only without bio binaries)
python -B tests/test_parser_and_cli_smoke.py --unit-only
```

To execute the frozen SHA-256-verified raw download and full bioinformatics pipeline (`--mode raw-collect`, which reads `protocol/raw_data_manifest.csv` in `--mode frozen` and verifies SHA-256 checksums on both cached and downloaded files, including direct PeptideAtlas HTTPS downloads or `--peptideatlas-dir` / `PEPTIDEATLAS_DIR` preflight), run on Linux or Windows+WSL with `hmmbuild`, `hmmsearch`, `hisat2`, `samtools`, `fastq-dump`, `diamond`, `miniprot`, and `compleasm` on `PATH` (or via `BIO_BIN_DIR`; `06b`/`06f` use `/dev/shm` when available and fall back to `$TMPDIR`/`/tmp`). Pass `--resurvey-panel` alongside `--mode raw-collect` only if you wish to re-query live NCBI RefSeq and Ensembl Rapid directories (`--mode refresh`) instead of reproducing the frozen SHA-256 panel.

The published Phobius analysis uses the original sample. The sampling frame changed during annotation filtering, so the seed alone does not reproduce it. In frozen raw collection, step 06 selects the ordered identifiers in `results/m4_phobius_panel.csv.gz` within the current eligible sets. With raw inputs prepared, run `python -B code/06_signalp_proteomics_full.py --check-panel-only` to check request IDs and lengths without contacting the server. Use `--frozen-panel` for a stand-alone run of step 06 on the published sample. A refreshed survey draws a new sample. New predictions can change when a remote service changes.

## Authors and Contact

Ezekiel Ahn (ezekiel.ahn@usda.gov), Insuck Baek, Moon S. Kim, and Lyndel W. Meinhardt.

## License

Released under the MIT License (see `LICENSE`).
