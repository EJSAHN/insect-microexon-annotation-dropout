#!/usr/bin/env python3
"""Select and freeze the pre-specified Pan-Insecta study panel across all 17 RefSeq insect orders:
- Panel A (Reference Distribution & Pfam Enrichment): 50 RefSeq insect genomes spanning all 17 orders
- Panel B (Exact Same-Assembly Cross-Pipeline Audit):
    * B1: All exact version-matched RefSeq EGAP vs GenBank Community (pc >= 8,000, non-FlyBase)
    * B2: Stratified exact version-matched RefSeq EGAP vs Ensembl Rapid (ensembl + braker) spanning all available orders
- Panel C (3-Order Blind RNA-seq + Ortholog Rescue & Discrepancy Arbitration): D. melanogaster, T. castaneum, P. citri
- Panel D (Downstream Phobius Signal Peptide + PeptideAtlas MS/MS Proteomics)."""
import json
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAT = pd.read_csv(os.path.join(ROOT, "data", "processed", "full_insect_panel_catalog.csv"))

# Clean boolean / string columns
CAT["gca_has_ann"] = CAT["gca_has_ann"].astype(str).str.lower() == "true"
CAT["rapid_exact_acc"] = CAT["rapid_exact_acc"].fillna("")
CAT["rapid_exact_pipes"] = CAT["rapid_exact_pipes"].fillna("")
CAT["gca_provider"] = CAT["gca_provider"].fillna("")
CAT["same_ver_gb"] = (
    CAT["gcf"].astype(str).str.split(".").str[1] == CAT["gca"].astype(str).str.split(".").str[1]
)

# --- Panel B1: ALL exact version-matched RefSeq vs GenBank Community (pc >= 8000, non-FlyBase) ---
b1 = CAT[
    (CAT["gca_has_ann"]) &
    (CAT["gca_provider"] != "FlyBase") &
    (CAT["gca_pc"] >= 8000) &
    (CAT["same_ver_gb"])
].copy()
# Also add Tribolium castaneum Tcas5.2 (GCF_000002335.3 <-> GCA_000002335.3, older RefSeq release not in default 341 latest-only)
tcas_row = {
    "species": "Tribolium castaneum", "taxid": 7070, "gcf": "GCF_000002335.3", "gca": "GCA_000002335.3",
    "assembly_name": "Tcas5.2", "assembly_level": "Chromosome", "genome_mb": 165.9,
    "gcf_provider": "NCBI RefSeq", "gcf_ann_name": "NCBI Tribolium castaneum Annotation Release 103",
    "gcf_pc": 12875, "gca_has_ann": True, "gca_pc": 16590, "gca_provider": "Kansas State University",
    "gca_pipeline": "BeetleBase OGS3 / AUGUSTUS", "order": "Coleoptera", "family": "Tenebrionidae",
    "rapid_exact_acc": "", "rapid_exact_pipes": "", "same_ver_gb": True,
}
b1 = pd.concat([b1, pd.DataFrame([tcas_row])], ignore_index=True)
b1 = b1.drop_duplicates(subset=["gcf"]).sort_values(["order", "species"]).reset_index(drop=True)

print(f"=== PANEL B1: Exact Same-Assembly RefSeq vs GenBank Community (n={len(b1)} across {b1['order'].nunique()} orders) ===")
print(b1[["species", "order", "gcf", "gca", "gcf_pc", "gca_pc", "gca_provider"]].to_string(index=False))

# --- Panel B2: Exact Version-Matched RefSeq vs Ensembl Rapid (stratified across all 8 orders, incl. braker) ---
rap_all = CAT[CAT["rapid_exact_acc"] != ""].copy()
# Prioritize:
# 1. Initial reference species (Planococcus citri, Bombus terrestris, Danaus plexippus)
# 2. Official BRAKER pipeline (Cydia amplana)
# 3. ALL non-mega orders in full (Odonata, Ephemeroptera, Neuroptera, Hemiptera, Coleoptera)
# 4. Up to 4 chromosome-level species per mega-order (Diptera, Hymenoptera, Lepidoptera) by smallest compact genome for clean verification
selected_b2_gcfs = set()
must_have = {"GCF_950023065.1", "GCF_910591885.1", "GCF_018135715.1", "GCF_948474715.1"}
for gcf in must_have:
    if gcf in set(rap_all["gcf"]):
        selected_b2_gcfs.add(gcf)

for order, grp in rap_all.groupby("order"):
    grp_s = grp.sort_values(["assembly_level", "genome_mb", "species"])  # Chromosome sorts before Scaffold
    cap = 10 if order in ("Odonata", "Ephemeroptera", "Neuroptera", "Hemiptera", "Coleoptera") else 4
    picked = [g for g in grp_s["gcf"] if g in selected_b2_gcfs]
    for g in grp_s["gcf"]:
        if len(picked) >= cap:
            break
        if g not in selected_b2_gcfs:
            selected_b2_gcfs.add(g)
            picked.append(g)

b2 = rap_all[rap_all["gcf"].isin(selected_b2_gcfs)].sort_values(["order", "species"]).reset_index(drop=True)
print(f"\n=== PANEL B2: Exact Same-Assembly RefSeq vs Ensembl Rapid (n={len(b2)} across {b2['order'].nunique()} orders) ===")
print(b2[["species", "order", "gcf", "rapid_exact_acc", "rapid_exact_pipes", "genome_mb"]].to_string(index=False))

# --- Panel A: Comprehensive Pan-Insecta Reference Panel across ALL 17 Orders ---
# Include:
# 1. All species in B1 and B2 (avoiding duplicate species, keeping Tcas5.2 for T. castaneum so Q1/Q2 match exact assembly!)
# 2. All canonical model insects (D. melanogaster, A. mellifera, A. pisum, B. mori, A. gambiae, A. aegypti)
# 3. ALL species in minor/basal orders (orders with <=3 total RefSeq species: Blattodea, Odonata, Zygentoma, Ephemeroptera, Thysanoptera, Neuroptera, Phasmatodea, Psocodea, Siphonaptera, Embioptera)
# 4. Up to 3 chromosome-level species from Orthoptera and Trichoptera
panel_a_rows = {}
def add_row(r_dict, role):
    sp = r_dict["species"]
    if sp not in panel_a_rows:
        d = dict(r_dict)
        d["panel_roles"] = [role]
        panel_a_rows[sp] = d
    else:
        if role not in panel_a_rows[sp]["panel_roles"]:
            panel_a_rows[sp]["panel_roles"].append(role)

# Models first
models = [
    "Drosophila melanogaster", "Apis mellifera", "Acyrthosiphon pisum",
    "Bombyx mori", "Anopheles gambiae", "Aedes aegypti",
]
for m in models:
    sub = CAT[CAT["species"] == m]
    if len(sub):
        add_row(sub.iloc[0].to_dict(), "Model_Ref")

# All B1 (GenBank pairs)
for _, r in b1.iterrows():
    add_row(r.to_dict(), "PanelB1_GenBank")

# All B2 (Ensembl Rapid pairs)
for _, r in b2.iterrows():
    add_row(r.to_dict(), "PanelB2_EnsemblRapid")

# All minor/basal orders (all orders with <=3 species) + Orthoptera (3) + Trichoptera (3)
order_counts = CAT["order"].value_counts()
for order, cnt in order_counts.items():
    sub = CAT[CAT["order"] == order].sort_values(["assembly_level", "genome_mb", "species"])
    if cnt <= 3:
        for _, r in sub.iterrows():
            add_row(r.to_dict(), "MinorOrder_Ref")
    elif order in ("Orthoptera", "Trichoptera"):
        for _, r in sub.head(3).iterrows():
            add_row(r.to_dict(), "MinorOrder_Ref")

panel_a = pd.DataFrame(list(panel_a_rows.values()))
panel_a["panel_roles"] = panel_a["panel_roles"].map(lambda x: ";".join(x))
panel_a = panel_a.sort_values(["order", "species"]).reset_index(drop=True)

print(f"\n=== PANEL A: Full Pan-Insecta Reference Panel (N={len(panel_a)} species across {panel_a['order'].nunique()} orders!) ===")
print(panel_a["order"].value_counts().to_string())

out_panel = os.path.join(ROOT, "protocol", "full_panel_manifest.csv")
panel_a.to_csv(out_panel, index=False)
print(f"\nSaved -> {out_panel}")
