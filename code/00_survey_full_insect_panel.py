#!/usr/bin/env python3
"""Full census of 341 RefSeq Insecta by taxonomic order + all exact same-assembly cross-pipeline pairs
(GenBank Community GCA + Ensembl Rapid ensembl/braker)."""
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PILOT_CENSUS = os.path.join(ROOT, "pilot", "insect_dual_annotation_census.csv")
OUT_CSV = os.path.join(ROOT, "data", "processed", "full_insect_panel_catalog.csv")

HEADERS = {"User-Agent": "InsectMicroexonStudy/1.0 (USDA-ARS)"}

def fetch_text(url, timeout=20):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")

with open(PILOT_CENSUS, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

print(f"Loaded {len(rows)} RefSeq Insecta assemblies from census.")

# 1. Fetch NCBI taxonomy order for all unique taxids in batches via E-utilities efetch xml
taxids = sorted(set(str(r["taxid"]) for r in rows if r.get("taxid")))
taxid_to_order = {}
taxid_to_family = {}
for i in range(0, len(taxids), 100):
    batch = taxids[i:i+100]
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=taxonomy&retmode=xml&id=" + ",".join(batch)
    try:
        xml = fetch_text(url, timeout=30)
        for taxon_blk in re.findall(r"<Taxon>(.*?)</Taxon>\s*(?=<Taxon>|</TaxaSet>)", xml, re.S):
            m_id = re.search(r"<TaxId>(\d+)</TaxId>", taxon_blk)
            if not m_id:
                continue
            tid = m_id.group(1)
            # Find LineageEx ranks
            ord_m = re.search(r"<Taxon>\s*<TaxId>\d+</TaxId>\s*<ScientificName>([^<]+)</ScientificName>\s*<Rank>order</Rank>\s*</Taxon>", taxon_blk)
            fam_m = re.search(r"<Taxon>\s*<TaxId>\d+</TaxId>\s*<ScientificName>([^<]+)</ScientificName>\s*<Rank>family</Rank>\s*</Taxon>", taxon_blk)
            if ord_m:
                taxid_to_order[tid] = ord_m.group(1)
            if fam_m:
                taxid_to_family[tid] = fam_m.group(1)
    except Exception as e:
        print(f"Tax batch {i} err: {e}")
    time.sleep(0.4)

print(f"Resolved insect order for {len(taxid_to_order)}/{len(taxids)} taxids.")

# 2. Check Ensembl Rapid Release index for exact same-assembly matches across ALL overlapping RefSeq species
idx = fetch_text("https://ftp.ensembl.org/pub/rapid-release/species/", timeout=30)
rapid_dirs = set(re.findall(r'href="([A-Z][a-zA-Z0-9_]+)/"', idx))

def check_rapid_one(row):
    sp_dir = row["species"].replace(" ", "_")
    gca = row["gca"]
    if sp_dir not in rapid_dirs or not gca:
        return row["gcf"], "", ""
    try:
        sub = fetch_text(f"https://ftp.ensembl.org/pub/rapid-release/species/{sp_dir}/", timeout=15)
        accs = re.findall(r'href="(GCA_[0-9]+\.[0-9]+)/"', sub)
        # Prefer exact version match, else same base accession
        exact = [a for a in accs if a == gca]
        if not exact:
            return row["gcf"], "", ""
        acc = exact[0]
        sub2 = fetch_text(f"https://ftp.ensembl.org/pub/rapid-release/species/{sp_dir}/{acc}/", timeout=15)
        pipes = [p for p in re.findall(r'href="([a-zA-Z0-9_-]+)/"', sub2) if p not in ("genome", "rnaseq", "homologies")]
        non_rs = [p for p in pipes if p.lower() not in ("refseq", "flybase")]
        return row["gcf"], acc if non_rs else "", ";".join(sorted(non_rs))
    except Exception:
        return row["gcf"], "", ""

rapid_exact = {}
with ThreadPoolExecutor(max_workers=10) as ex:
    futs = [ex.submit(check_rapid_one, r) for r in rows]
    for fut in as_completed(futs):
        gcf, acc, pipes = fut.result()
        if acc:
            rapid_exact[gcf] = (acc, pipes)

print(f"Exact version-matched RefSeq + Ensembl Rapid (non-RefSeq pipeline) pairs: {len(rapid_exact)}")

# 3. Enrich and save catalog
order_counts = {}
dual_gb_counts = {}
dual_rapid_counts = {}

out_rows = []
for r in rows:
    tid = str(r["taxid"])
    order = taxid_to_order.get(tid, "Unknown")
    family = taxid_to_family.get(tid, "Unknown")
    r_acc, r_pipes = rapid_exact.get(r["gcf"], ("", ""))
    rec = dict(r)
    rec["order"] = order
    rec["family"] = family
    rec["rapid_exact_acc"] = r_acc
    rec["rapid_exact_pipes"] = r_pipes
    out_rows.append(rec)
    order_counts[order] = order_counts.get(order, 0) + 1
    if r["gca_has_ann"] == "True" and r["gca_provider"] != "FlyBase" and int(r["gca_pc"]) >= 5000:
        dual_gb_counts[order] = dual_gb_counts.get(order, 0) + 1
    if r_acc:
        dual_rapid_counts[order] = dual_rapid_counts.get(order, 0) + 1

with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
    w.writeheader()
    w.writerows(out_rows)

print("\n=== ORDER BREAKDOWN OF 341 REFSEQ INSECTA ===")
for ord_name, cnt in sorted(order_counts.items(), key=lambda x: -x[1]):
    print(f"  {ord_name:20s}: total={cnt:3d} | dual_GenBank={dual_gb_counts.get(ord_name,0):2d} | exact_Rapid={dual_rapid_counts.get(ord_name,0):2d}")

# Show any Rapid braker matches!
braker_hits = [r for r in out_rows if "braker" in r["rapid_exact_pipes"].lower()]
print(f"\nRapid exact pairs with BRAKER pipeline: {len(braker_hits)}")
for b in braker_hits[:15]:
    print(f"  {b['species']:30s} ({b['order']:12s}) {b['gcf']} <-> {b['rapid_exact_acc']} [{b['rapid_exact_pipes']}]")
