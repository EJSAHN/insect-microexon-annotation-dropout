#!/usr/bin/env python3
"""Resolve exact NCBI Taxonomy order & family for all 341 RefSeq Insecta using xml.etree.ElementTree."""
import csv
import os
import time
import urllib.request
import xml.etree.ElementTree as ET

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT_CSV = os.path.join(ROOT, "data", "processed", "full_insect_panel_catalog.csv")

with open(CAT_CSV, encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

taxids = sorted(set(str(r["taxid"]) for r in rows if r.get("taxid")))
tax_ord = {}
tax_fam = {}

for i in range(0, len(taxids), 100):
    batch = taxids[i:i+100]
    url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=taxonomy&retmode=xml&id=" + ",".join(batch)
    req = urllib.request.Request(url, headers={"User-Agent": "InsectMicroexonStudy/1.0"})
    xml_bytes = urllib.request.urlopen(req, timeout=30).read()
    root = ET.fromstring(xml_bytes)
    for taxon in root.findall("Taxon"):
        tid = taxon.findtext("TaxId")
        for lin in taxon.findall("./LineageEx/Taxon"):
            rk = lin.findtext("Rank")
            sn = lin.findtext("ScientificName")
            if rk == "order":
                tax_ord[tid] = sn
            elif rk == "family":
                tax_fam[tid] = sn
    time.sleep(0.4)

ord_tot = {}
ord_gb = {}
ord_rap = {}
for r in rows:
    tid = str(r["taxid"])
    o = tax_ord.get(tid, "Unknown")
    r["order"] = o
    r["family"] = tax_fam.get(tid, "Unknown")
    ord_tot[o] = ord_tot.get(o, 0) + 1
    if r["gca_has_ann"] == "True" and r["gca_provider"] != "FlyBase" and int(r["gca_pc"]) >= 5000:
        ord_gb[o] = ord_gb.get(o, 0) + 1
    if r["rapid_exact_acc"]:
        ord_rap[o] = ord_rap.get(o, 0) + 1

with open(CAT_CSV, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

print(f"Resolved order for {len(tax_ord)}/{len(taxids)} species across {len(ord_tot)} insect orders!")
print(f"{'Order':20s} | {'Total':>5s} | {'Dual_GB':>7s} | {'Exact_Rapid':>11s}")
print("-" * 52)
for o, cnt in sorted(ord_tot.items(), key=lambda x: -x[1]):
    print(f"{o:20s} | {cnt:5d} | {ord_gb.get(o,0):7d} | {ord_rap.get(o,0):11d}")
