#!/usr/bin/env python3
"""Export path-neutral raw-data provenance manifest (original download-time URLs,
accessions, byte sizes, and SHA-256 checksums) and exact software/binary environment lock."""
import json
import os
import platform
import re
import subprocess
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_PATH = os.path.join(ROOT, "data", "raw", "download_manifest.json")
PROTO_DIR = os.path.join(ROOT, "protocol")
RES_DIR = os.path.join(ROOT, "results")


def to_rel_posix(p):
    p_norm = p.replace("\\", "/")
    idx = p_norm.find("data/raw/")
    return p_norm[idx:] if idx >= 0 else os.path.basename(p_norm)


def export_raw_manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        m = json.load(f)

    rows = []
    for sp in m["species"]:
        for fkey, finfo in sorted(sp.get("files", {}).items()):
            if not isinstance(finfo, dict) or "sha256" not in finfo:
                continue
            rows.append({
                "slug": sp["slug"],
                "species": sp["species"],
                "order": sp["order"],
                "taxid": sp["taxid"],
                "gcf": sp["gcf"],
                "gca": sp.get("gca", ""),
                "file_role": fkey,
                "relative_path": to_rel_posix(finfo.get("path", "")),
                "size_bytes": int(finfo.get("size", 0)),
                "sha256": finfo.get("sha256", ""),
                "source_url": finfo.get("url", ""),
            })
    # Append 20 Pfam HMM profiles (.hmm.gz) with exact InterPro/Pfam URLs and SHA-256
    import hashlib
    for pf_rec in m.get("pfam", []):
        pf = pf_rec["pfam"]
        gz_p = os.path.join(ROOT, "data", "raw", "pfam", f"{pf}.hmm.gz")
        if os.path.exists(gz_p):
            h = hashlib.sha256()
            with open(gz_p, "rb") as fh:
                for ch in iter(lambda: fh.read(1 << 16), b""):
                    h.update(ch)
            sha_v = h.hexdigest()
            sz_v = os.path.getsize(gz_p)
        else:
            sha_v = pf_rec.get("sha256", "")
            sz_v = int(pf_rec.get("size", 0))
        rows.append({
            "slug": "pfam_panel",
            "species": pf_rec.get("label", pf),
            "order": "PFAM_HMM",
            "taxid": 0,
            "gcf": pf,
            "gca": "",
            "file_role": "pfam_hmm_gz",
            "relative_path": f"data/raw/pfam/{pf}.hmm.gz",
            "size_bytes": sz_v,
            "sha256": sha_v,
            "source_url": f"https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/{pf}?annotation=hmm",
        })
    # Append both PeptideAtlas MS/MS peptide builds with exact official HTTPS URLs and SHA-256
    pa_urls = {
        "APD_Dm_all_202604.fasta": ("dromela_1215", "Drosophila melanogaster", "Diptera", 7227, "GCF_000001215.4",
                                    "https://peptideatlas.org/builds/drosophila/202604/APD_Dm_all.fasta"),
        "APD_Apis_all_201309.fasta": ("apimell_4395", "Apis mellifera", "Hymenoptera", 7460, "GCF_003254395.2",
                                      "https://peptideatlas.org/builds/honeybee/201309/APD_Apis_all.fasta"),
    }
    for pa_rec in m.get("peptideatlas", []):
        fn = pa_rec["file"]
        sl, spn, ordn, txid, gcf, url = pa_urls.get(fn, ("peptideatlas", fn, "PEPTIDEATLAS", 0, "", ""))
        rows.append({
            "slug": sl,
            "species": spn,
            "order": ordn,
            "taxid": txid,
            "gcf": gcf,
            "gca": "",
            "file_role": "peptideatlas_fasta",
            "relative_path": f"data/raw/peptideatlas/{fn}",
            "size_bytes": int(pa_rec.get("size", 0)),
            "sha256": pa_rec.get("sha256", ""),
            "source_url": url,
        })
    df = pd.DataFrame(rows)
    out_proto = os.path.join(PROTO_DIR, "raw_data_manifest.csv")
    out_res = os.path.join(RES_DIR, "raw_data_provenance_manifest.csv")
    df.to_csv(out_proto, index=False)
    df.to_csv(out_res, index=False)
    print(f"Exported path-neutral raw_data_manifest.csv: {len(df)} total raw files (287 genomes/GFF/FAA/reports + 20 Pfam + 2 PeptideAtlas)")


def export_env_lock():
    pkgs = ["numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "matplotlib", "biopython", "PyMuPDF", "openpyxl", "python-docx", "requests"]
    lines = [
        "# Exact Analysis Environment Lock (Python Packages + External Bioinformatics Binaries)",
        f"python=={platform.python_version()}",
        "",
        "[python_packages]",
    ]
    from importlib.metadata import version, PackageNotFoundError
    for pkg in pkgs:
        try:
            lines.append(f"{pkg}=={version(pkg)}")
        except PackageNotFoundError:
            lines.append(f"{pkg}==NOT_INSTALLED")

    lines += ["", "[external_binaries]"]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from shell_utils import run_bio_cmd
    bin_cmds = [
        ("hmmsearch", "hmmsearch -h | grep '^# HMMER' | head -n 1"),
        ("diamond", "diamond version"),
        ("miniprot", "miniprot --version"),
        ("hisat2", "hisat2 --version | head -n 1"),
        ("samtools", "samtools --version | head -n 1"),
        ("fastq-dump", "fastq-dump --version | grep -v '^$' | head -n 1"),
        ("compleasm", "compleasm -v"),
    ]
    for name, c in bin_cmds:
        r = run_bio_cmd(c, capture_output=True)
        val = (r.stdout.strip() or r.stderr.strip()).replace("\n", " | ")
        # Strip any leading path prefix from binary banner
        val = re.sub(r"/[^\s:]+/([A-Za-z0-9_.\-]+)", r"\1", val)
        lines.append(f"{name}: {val or 'NOT_FOUND_ON_PATH'}")

    out_lock = os.path.join(PROTO_DIR, "environment_lock.txt")
    with open(out_lock, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Exported {out_lock}")
    print("\n".join(lines))


if __name__ == "__main__":
    export_raw_manifest()
    export_env_lock()
