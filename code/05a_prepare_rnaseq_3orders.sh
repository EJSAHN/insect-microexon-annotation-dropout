#!/usr/bin/env bash
set -euo pipefail

# Preserve existing PATH (including conda/mamba environments); optionally prepend BIO_BIN_DIR
if [ -n "${BIO_BIN_DIR:-}" ]; then
    export PATH="${BIO_BIN_DIR}:${PATH}"
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE="${PROJECT_ROOT:-$(cd "$SCRIPT_DIR/.." && pwd)}"
export TMPDIR="${TMPDIR:-$BASE/.tmp}"
mkdir -p "$TMPDIR"

RAW_RNA="$BASE/data/raw/rnaseq"
Q3="$BASE/data/processed/m3_rnaseq"
mkdir -p "$RAW_RNA" "$Q3"

PYTHON_BIN="${PYTHON_BIN:-$(command -v python3 || command -v python)}"

# Helper to build HISAT2 index, stream RNA-seq reads, align blindly (ZERO GFF3 hints), and extract splice junctions
run_species_rnaseq() {
    local TAG="$1"
    local FNA_GZ="$2"
    local RUNS="$3"
    local SPOTS="$4"

    echo "============================================================"
    echo "[$(date)] Preparing blind HISAT2 splice junctions for $TAG"
    echo "============================================================"

    local IDX_DIR="$Q3/hisat2_${TAG}"
    local JUNC="$Q3/${TAG}_blind_junctions.tsv"
    if [ -s "$JUNC" ]; then
        echo "  Already exists: $JUNC"
        return 0
    fi

    # Reuse pilot Dmel blind junctions directly if TAG == dmel
    if [ "$TAG" = "dmel" ] && [ -s "$BASE/pilot/results_q3/dmel_blind_junctions.tsv" ]; then
        cp "$BASE/pilot/results_q3/dmel_blind_junctions.tsv" "$JUNC"
        cp "$BASE/pilot/results_q3/hisat2_dmel.summary.txt" "$Q3/hisat2_dmel.summary.txt"
        echo "  Reused pilot dmel blind junctions: $JUNC"
        return 0
    fi

    mkdir -p "$IDX_DIR"
    if [ ! -s "$IDX_DIR/${TAG}_idx.8.ht2" ]; then
        echo "  Decompressing genome and building HISAT2 index for $TAG..."
        gunzip -c "$FNA_GZ" > "$IDX_DIR/${TAG}.fna"
        hisat2-build -p "${THREADS:-12}" "$IDX_DIR/${TAG}.fna" "$IDX_DIR/${TAG}_idx" > "$IDX_DIR/build.log" 2>&1
        rm -f "$IDX_DIR/${TAG}.fna"
    fi

    local R1_LIST=""
    local R2_LIST=""
    for RUN in $RUNS; do
        if [ ! -s "$RAW_RNA/${RUN}_1.fastq.gz" ] || [ "$(stat -c%s "$RAW_RNA/${RUN}_1.fastq.gz")" -lt 2000000 ]; then
            echo "  [$(date)] Streaming $SPOTS spots for $RUN..."
            fastq-dump --split-files -X "$SPOTS" --gzip -O "$RAW_RNA" "$RUN" 2>"$RAW_RNA/${RUN}.log"
        fi
        if [ -s "$RAW_RNA/${RUN}_1.fastq.gz" ] && [ -s "$RAW_RNA/${RUN}_2.fastq.gz" ]; then
            R1_LIST="${R1_LIST:+${R1_LIST},}$RAW_RNA/${RUN}_1.fastq.gz"
            R2_LIST="${R2_LIST:+${R2_LIST},}$RAW_RNA/${RUN}_2.fastq.gz"
        else
            echo "ERROR: Missing paired FASTQ files for $RUN in $RAW_RNA" >&2
            return 1
        fi
    done

    local BAM="$Q3/${TAG}_blind_rnaseq.bam"
    echo "  [$(date)] Running blind HISAT2 alignment for $TAG..."
    hisat2 -p "${THREADS:-12}" --dta --max-intronlen 50000 \
        -x "$IDX_DIR/${TAG}_idx" \
        -1 "$R1_LIST" -2 "$R2_LIST" \
        2>"$Q3/hisat2_${TAG}.summary.txt" \
    | samtools view -bS -q 20 -F 260 - \
    | samtools sort -@ 4 -T "$TMPDIR/${TAG}_sort" -o "$BAM"
    samtools index "$BAM"
    cat "$Q3/hisat2_${TAG}.summary.txt"

    echo "  [$(date)] Extracting blind spliced junctions for $TAG..."
    samtools view "$BAM" | "$PYTHON_BIN" -c '
import sys, re
from collections import Counter
cigar_re = re.compile(r"(\d+)([MIDNSHP=X])")
counts = Counter()
for line in sys.stdin:
    parts = line.split("\t")
    if len(parts) < 11: continue
    cigar = parts[5]
    if "N" not in cigar: continue
    chrom = parts[2]; pos = int(parts[3]); xs = "."
    for tag in parts[11:]:
        if tag.startswith("XS:A:"):
            xs = tag[5:6]; break
    cur = pos
    for n_s, op in cigar_re.findall(cigar):
        n = int(n_s)
        if op in ("M", "D", "=", "X"): cur += n
        elif op == "N":
            counts[(chrom, cur, cur + n - 1, xs)] += 1
            cur += n
with open(sys.argv[1], "w") as out:
    out.write("chrom\tintron_start\tintron_end\tstrand\treads\n")
    for (c, s, e, st), cnt in sorted(counts.items()):
        out.write(f"{c}\t{s}\t{e}\t{st}\t{cnt}\n")
print(f"Extracted {len(counts)} unique blind junctions (total reads={sum(counts.values())})")
' "$JUNC"
}

get_fna() {
    "$PYTHON_BIN" - "$BASE/data/raw/download_manifest.json" "$1" <<'PYEOF'
import json
import os
import re
import sys

manifest_path, gcf = sys.argv[1], sys.argv[2]
with open(manifest_path, encoding="utf-8") as fh:
    m = json.load(fh)
matches = [s["files"]["genomic_fna"]["path"] for s in m["species"] if s["gcf"] == gcf]
if not matches:
    raise SystemExit(f"GCF not found in download_manifest.json: {gcf}")
p = matches[0]
# Convert Windows drive-letter paths to POSIX WSL mount paths ONLY when present; leave POSIX paths untouched
m_win = re.match(r"^([A-Za-z]):[\\/](.*)$", p)
if m_win:
    p = f"/mnt/{m_win.group(1).lower()}/{m_win.group(2).replace(chr(92), '/')}"
elif not os.path.isabs(p):
    p = os.path.normpath(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(manifest_path))), p))
print(p)
PYEOF
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then
    run_species_rnaseq "dmel" "$(get_fna GCF_000001215.4)" "SRR40233927 DRR1254713" 1500000
    run_species_rnaseq "tcas" "$(get_fna GCF_000002335.3)" "SRR37519217 DRR1227890" 1500000
    run_species_rnaseq "pcit" "$(get_fna GCF_950023065.1)" "SRR34956225 SRR34956229 SRR34956234" 1500000
    echo "[$(date)] ALL 3-ORDER BLIND RNA-SEQ JUNCTIONS COMPLETE!"
fi
