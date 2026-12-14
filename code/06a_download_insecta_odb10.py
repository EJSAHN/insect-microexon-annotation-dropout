#!/usr/bin/env python3
"""Download official insecta_odb10.2024-01-08 lineage under data/raw/busco_insecta_odb10
and build a single concatenated HMM file for hmmsearch."""
import os
import tarfile
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "data", "raw", "busco_insecta_odb10")
os.makedirs(OUT_DIR, exist_ok=True)
TAR_PATH = os.path.join(OUT_DIR, "insecta_odb10.2024-01-08.tar.gz")
URL = "https://busco-data.ezlab.org/v5/data/lineages/insecta_odb10.2024-01-08.tar.gz"

if not os.path.exists(TAR_PATH) or os.path.getsize(TAR_PATH) < 90_000_000:
    print(f"Downloading {URL} -> {TAR_PATH} ...")
    urllib.request.urlretrieve(URL, TAR_PATH)
    print(f"Downloaded {os.path.getsize(TAR_PATH):,} bytes.")
else:
    print(f"Already downloaded: {TAR_PATH} ({os.path.getsize(TAR_PATH):,} bytes)")

LIN_DIR = os.path.join(OUT_DIR, "insecta_odb10")
if not os.path.isdir(LIN_DIR):
    print("Extracting tarball...")
    with tarfile.open(TAR_PATH, "r:gz") as tf:
        tf.extractall(OUT_DIR)
    print("Extracted cleanly.")

hmms_dir = os.path.join(LIN_DIR, "hmms")
hmm_files = sorted(f for f in os.listdir(hmms_dir) if f.endswith(".hmm"))
print(f"Found {len(hmm_files)} official insecta_odb10 HMMs.")

cat_hmm = os.path.join(LIN_DIR, "insecta_odb10_all.hmm")
if not os.path.exists(cat_hmm) or os.path.getsize(cat_hmm) < 10_000_000:
    with open(cat_hmm, "wb") as out:
        for fn in hmm_files:
            with open(os.path.join(hmms_dir, fn), "rb") as inp:
                out.write(inp.read())
    print(f"Built concatenated HMM database: {cat_hmm} ({os.path.getsize(cat_hmm):,} bytes)")

for meta in ["scores_cutoff", "lengths_cutoff", "dataset.cfg"]:
    p = os.path.join(LIN_DIR, meta)
    with open(p, encoding="utf-8") as f:
        lines = [f.readline().strip() for _ in range(5)]
    print(f"--- {meta} ---")
    for ln in lines:
        print(" ", ln)
