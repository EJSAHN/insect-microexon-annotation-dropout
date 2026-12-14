#!/usr/bin/env python3
"""Download full 65-species, 17-order pan-Insecta RefSeq + cross-pipeline GFF3/FAA/assembly reports,
20 Pfam HMM profiles, and PeptideAtlas MS/MS peptide builds under data/raw/.

Modes:
  --mode frozen  (Default): Strictly reads protocol/raw_data_manifest.csv (309 raw files:
                 287 genome/GFF/FAA/report files + 20 Pfam HMMs + 2 PeptideAtlas builds),
                 downloads from the frozen source_url, and verifies SHA-256 checksums BOTH
                 before reusing any cached file AND after downloading (never accepts an
                 unverified or corrupted cache file).
  --mode refresh : Queries live NCBI RefSeq/GenBank and Ensembl Rapid directories (including
                 latest Ensembl date) without enforcing historical frozen hashes.

PeptideAtlas builds (APD_Dm_all_202604.fasta, APD_Apis_all_201309.fasta) are preflight-checked
and downloaded directly from official peptideatlas.org HTTPS URLs (or copied and SHA-256-verified
from --peptideatlas-dir / PEPTIDEATLAS_DIR) upfront before genome downloads."""
import argparse
import gzip
import hashlib
import json
import os
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FULL_RAW = os.path.join(ROOT, "data", "raw", "genomes")
PFAM_DIR = os.path.join(ROOT, "data", "raw", "pfam")
PA_DIR = os.path.join(ROOT, "data", "raw", "peptideatlas")

HEADERS = {"User-Agent": "InsectMicroexonStudy/1.0 (USDA-ARS)"}

NEED_FNA_GCFS = {
    "GCF_000001215.4",  # D. melanogaster
    "GCF_003254395.2",  # A. mellifera
    "GCF_000002335.3",  # T. castaneum
    "GCF_950023065.1",  # P. citri
    "GCF_918797505.1",  # B. tabaci
    "GCF_910591885.1",  # B. terrestris
    "GCF_018135715.1",  # D. plexippus
    "GCF_948474715.1",  # C. amplana (official Ensembl Rapid BRAKER)
}

PEPTIDEATLAS_SPECS = [
    (
        "APD_Dm_all_202604.fasta",
        "https://peptideatlas.org/builds/drosophila/202604/APD_Dm_all.fasta",
        "2a4bfb7255de92852f7e869b3a2fe6869b12a7a0073b3b3d91328902b917b4fe",
    ),
    (
        "APD_Apis_all_201309.fasta",
        "https://peptideatlas.org/builds/honeybee/201309/APD_Apis_all.fasta",
        "df09396abbfa08723231ef72be35c59c219d58ae3f459080f8f3bbeb0cd9b39a",
    ),
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_text(url, timeout=25):
    req = urllib.request.Request(url, headers=HEADERS)
    for att in range(3):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except Exception:
            if att == 2:
                raise
            time.sleep(2 * (att + 1))


def download_file(url, dest, timeout=240, expected_sha256=None):
    """Download url to dest (or reuse existing dest) with mandatory SHA-256 verification
    whenever expected_sha256 is supplied. Rejects corrupted/mismatched cached files loudly."""
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        got_h = sha256_file(dest)
        if expected_sha256:
            if got_h.lower() != expected_sha256.lower():
                raise ValueError(
                    f"Cached file SHA-256 mismatch for {dest}: got {got_h}, expected {expected_sha256}. "
                    f"Delete the corrupted file or pass --mode refresh."
                )
        elif os.path.getsize(dest) <= 100:
            raise ValueError(f"Cached file too small (<=100 B) and unverified: {dest}")
        return {"url": url, "path": dest, "size": os.path.getsize(dest), "sha256": got_h, "cached": True}

    tmp = dest + ".part"
    req = urllib.request.Request(url, headers=HEADERS)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
                while True:
                    chunk = resp.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
            got_h = sha256_file(tmp)
            if expected_sha256 and got_h.lower() != expected_sha256.lower():
                os.remove(tmp)
                raise ValueError(
                    f"Downloaded file SHA-256 mismatch for {dest} from {url}: got {got_h}, expected {expected_sha256}"
                )
            os.replace(tmp, dest)
            return {"url": url, "path": dest, "size": os.path.getsize(dest), "sha256": got_h, "cached": False}
        except ValueError:
            raise
        except Exception:
            if os.path.exists(tmp):
                os.remove(tmp)
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def ncbi_ftp_dir(acc):
    prefix, num = acc.split("_")
    digits = num.split(".")[0]
    base_url = f"https://ftp.ncbi.nlm.nih.gov/genomes/all/{prefix}/{digits[0:3]}/{digits[3:6]}/{digits[6:9]}/"
    idx = fetch_text(base_url)
    matches = re.findall(rf'href="({re.escape(acc)}_[^"]+)/"', idx)
    if not matches:
        raise RuntimeError(f"FTP dir not found for {acc} at {base_url}")
    asm_dir = sorted(matches)[-1]
    return f"{base_url}{asm_dir}/", asm_dir


def make_slug(species, gcf):
    parts = re.sub(r"[^a-zA-Z ]", "", species).lower().split()
    base = (parts[0][:3] + parts[1][:4]) if len(parts) >= 2 else parts[0][:7]
    return f"{base}_{gcf.split('_')[1].split('.')[0][-4:]}"


def load_frozen_manifest(root_dir):
    mf_path = os.path.join(root_dir, "protocol", "raw_data_manifest.csv")
    if not os.path.exists(mf_path):
        raise FileNotFoundError(f"Frozen provenance manifest not found: {mf_path}")
    df = pd.read_csv(mf_path)
    by_slug_role = {}
    pfam_frozen = {}
    pa_frozen = {}
    for _, r in df.iterrows():
        role = str(r["file_role"])
        entry = {
            "url": str(r["source_url"]),
            "rel_path": str(r["relative_path"]),
            "size": int(r["size_bytes"]),
            "sha256": str(r["sha256"]),
        }
        if role == "pfam_hmm_gz":
            pfam_frozen[str(r["gcf"])] = entry
        elif role == "peptideatlas_fasta":
            pa_frozen[os.path.basename(entry["rel_path"])] = entry
        else:
            by_slug_role.setdefault(str(r["slug"]), {})[role] = entry
    return by_slug_role, pfam_frozen, pa_frozen


def preflight_peptideatlas(pa_dir, mode, pa_frozen, external_pa_dir=None):
    """Verify or download both PeptideAtlas FASTA builds UPFRONT before downloading genomes."""
    os.makedirs(pa_dir, exist_ok=True)
    pa_recs = []
    for fn, default_url, default_sha in PEPTIDEATLAS_SPECS:
        f_info = pa_frozen.get(fn, {})
        url = f_info.get("url") or default_url
        exp_sha = (f_info.get("sha256") or default_sha) if mode == "frozen" else None
        dst = os.path.join(pa_dir, fn)
        if not os.path.exists(dst) and external_pa_dir:
            ext_src = os.path.join(external_pa_dir, fn)
            if os.path.exists(ext_src):
                shutil.copy2(ext_src, dst)
        try:
            info = download_file(url, dst, timeout=240, expected_sha256=exp_sha)
        except Exception as e:
            raise RuntimeError(
                f"PeptideAtlas preflight failed for {fn} ({url}). "
                f"Provide the verified file via --peptideatlas-dir / PEPTIDEATLAS_DIR "
                f"(expected SHA-256: {exp_sha or default_sha}). Underlying error: {e}"
            ) from e
        pa_recs.append({"file": fn, "path": dst, "url": url, "size": info["size"], "sha256": info["sha256"]})
    return pa_recs


def process_one_species(row, mode, frozen_by_slug, full_raw_dir):
    species = row["species"]
    order = row["order"]
    family = row["family"]
    gcf = row["gcf"]
    gca = str(row["gca"]) if pd.notna(row["gca"]) else ""
    roles = str(row["panel_roles"])
    rapid_acc = str(row["rapid_exact_acc"]) if pd.notna(row["rapid_exact_acc"]) else ""
    rapid_pipes = str(row["rapid_exact_pipes"]) if pd.notna(row["rapid_exact_pipes"]) else ""

    slug = make_slug(species, gcf)
    sp_dir = os.path.join(full_raw_dir, slug)
    os.makedirs(sp_dir, exist_ok=True)

    rec = {
        "slug": slug,
        "species": species,
        "order": order,
        "family": family,
        "taxid": int(row["taxid"]),
        "gcf": gcf,
        "gca": gca,
        "assembly_level": row["assembly_level"],
        "genome_mb": float(row["genome_mb"]),
        "panel_roles": roles,
        "gca_provider": str(row["gca_provider"]) if pd.notna(row["gca_provider"]) else "",
        "rapid_exact_acc": rapid_acc,
        "rapid_exact_pipes": rapid_pipes,
        "files": {},
        "errors": [],
    }
    if "PanelB2_EnsemblRapid" in roles and rapid_acc:
        pipes = [p for p in rapid_pipes.split(";") if p in ("ensembl", "braker")]
        if pipes:
            rec["rapid_selected_pipe"] = "braker" if "braker" in pipes else "ensembl"

    if mode == "frozen":
        f_map = frozen_by_slug.get(slug, {})
        if not f_map:
            rec["errors"].append(f"Missing frozen manifest entries for {slug}")
            return rec
        for role_k, finfo in sorted(f_map.items()):
            dest = os.path.join(ROOT, *finfo["rel_path"].split("/"))
            try:
                rec["files"][role_k] = download_file(
                    finfo["url"], dest, timeout=360, expected_sha256=finfo["sha256"]
                )
            except Exception as e:
                rec["errors"].append(f"{role_k}: {e}")
        return rec

    # Refresh mode: live NCBI / Ensembl Rapid directory lookup
    try:
        gcf_url, gcf_dir = ncbi_ftp_dir(gcf)
        for suffix, key in [
            ("_genomic.gff.gz", "refseq_gff"),
            ("_protein.faa.gz", "refseq_faa"),
            ("_assembly_report.txt", "assembly_report"),
        ]:
            dest = os.path.join(sp_dir, f"{slug}_refseq{suffix}")
            rec["files"][key] = download_file(gcf_url + gcf_dir + suffix, dest)
        if gcf in NEED_FNA_GCFS:
            dest = os.path.join(sp_dir, f"{slug}_genomic.fna.gz")
            rec["files"]["genomic_fna"] = download_file(gcf_url + gcf_dir + "_genomic.fna.gz", dest, timeout=360)
    except Exception as e:
        rec["errors"].append(f"RefSeq: {e}")

    if "PanelB1_GenBank" in roles and gca:
        try:
            gca_url, gca_dir = ncbi_ftp_dir(gca)
            for suffix, key in [("_genomic.gff.gz", "genbank_gff"), ("_protein.faa.gz", "genbank_faa")]:
                dest = os.path.join(sp_dir, f"{slug}_genbank{suffix}")
                rec["files"][key] = download_file(gca_url + gca_dir + suffix, dest)
        except Exception as e:
            rec["errors"].append(f"GenBank: {e}")

    if "rapid_selected_pipe" in rec:
        pipe = rec["rapid_selected_pipe"]
        try:
            dest_g = os.path.join(sp_dir, f"{slug}_rapid_{pipe}.gff3.gz")
            dest_p = os.path.join(sp_dir, f"{slug}_rapid_{pipe}_pep.fa.gz")
            sp_dir_url = species.replace(" ", "_")
            base_r = f"https://ftp.ensembl.org/pub/rapid-release/species/{sp_dir_url}/{rapid_acc}/{pipe}/geneset/"
            idx_r = fetch_text(base_r)
            dates = sorted(re.findall(r'href="(\d{4}_\d{2})/"', idx_r))
            latest = dates[-1]
            sub_r = fetch_text(f"{base_r}{latest}/")
            gff_m = re.findall(r'href="([^"]+\.gff3\.gz)"', sub_r)
            pep_m = re.findall(r'href="([^"]+-pep\.fa\.gz)"', sub_r)
            if gff_m:
                rec["files"]["rapid_gff"] = download_file(f"{base_r}{latest}/{gff_m[0]}", dest_g)
            if pep_m:
                rec["files"]["rapid_pep"] = download_file(f"{base_r}{latest}/{pep_m[0]}", dest_p)
        except Exception as e:
            rec["errors"].append(f"Rapid({pipe}): {e}")
    return rec


def main():
    parser = argparse.ArgumentParser(description="Download pan-insect raw genomes, Pfam HMMs, and PeptideAtlas builds")
    parser.add_argument("--mode", choices=["frozen", "refresh"], default="frozen",
                        help="frozen (default): strictly verify against protocol/raw_data_manifest.csv SHA-256s; refresh: query live NCBI/Ensembl")
    parser.add_argument("--peptideatlas-dir", default=os.environ.get("PEPTIDEATLAS_DIR", ""),
                        help="Optional local directory containing pre-downloaded PeptideAtlas FASTA builds")
    args = parser.parse_args()

    os.makedirs(FULL_RAW, exist_ok=True)
    os.makedirs(PFAM_DIR, exist_ok=True)
    os.makedirs(PA_DIR, exist_ok=True)

    with open(os.path.join(ROOT, "protocol", "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    panel_df = pd.read_csv(os.path.join(ROOT, "protocol", "full_panel_manifest.csv"))
    frozen_by_slug, pfam_frozen, pa_frozen = load_frozen_manifest(ROOT) if args.mode == "frozen" else ({}, {}, {})

    # 1. Upfront PeptideAtlas preflight/download (fails fast before large genome downloads!)
    print(f"Preflight verifying/downloading PeptideAtlas MS/MS builds (mode={args.mode})...")
    pa_recs = preflight_peptideatlas(PA_DIR, args.mode, pa_frozen, external_pa_dir=args.peptideatlas_dir or None)
    for pr in pa_recs:
        print(f"  PeptideAtlas OK: {pr['file']} ({pr['size']/1e6:.2f} MB, sha256={pr['sha256'][:12]}...)")

    # 2. Download/verify 65-species genomes, GFF3s, FAAs, assembly reports
    print(f"\nStarting concurrent download/verification for {len(panel_df)} insect species (mode={args.mode})...")
    records = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = {
            ex.submit(process_one_species, row, args.mode, frozen_by_slug, FULL_RAW): row["species"]
            for _, row in panel_df.iterrows()
        }
        done = 0
        for fut in as_completed(futs):
            done += 1
            rec = fut.result()
            records.append(rec)
            err_s = f" ERR={rec['errors']}" if rec["errors"] else ""
            keys = ",".join(sorted(rec["files"].keys()))
            print(f"  [{done:2d}/{len(panel_df)}] {rec['species']:30s} ({rec['order']:13s}) files=[{keys}]{err_s}")

    records.sort(key=lambda x: (x["order"], x["species"]))

    # 3. Download/verify 20 Pfam HMM profiles
    print("\nBuilding 20-family Pfam HMM library...")
    combined_hmm = os.path.join(PFAM_DIR, "insect_panel_20.hmm")
    pfam_recs = []
    with open(combined_hmm, "wb") as out_hmm:
        for pf, label in cfg["pfam_families"].items():
            f_pf = pfam_frozen.get(pf, {})
            u = f_pf.get("url") or f"https://www.ebi.ac.uk/interpro/wwwapi//entry/pfam/{pf}?annotation=hmm"
            exp_sha = f_pf.get("sha256") if args.mode == "frozen" else None
            gz_p = os.path.join(PFAM_DIR, f"{pf}.hmm.gz")
            info = download_file(u, gz_p, expected_sha256=exp_sha)
            with gzip.open(gz_p, "rb") as g:
                data = g.read()
            out_hmm.write(data)
            if not data.endswith(b"\n"):
                out_hmm.write(b"\n")
            pfam_recs.append({"pfam": pf, "label": label, "size": len(data), "sha256": info["sha256"]})
    print(f"Combined 20-Pfam HMM library: {os.path.getsize(combined_hmm)/1e3:.1f} KB")

    manifest = {
        "mode": args.mode,
        "n_species": len(records),
        "n_orders": len(set(r["order"] for r in records)),
        "species": records,
        "pfam": pfam_recs,
        "peptideatlas": pa_recs,
        "combined_hmm": combined_hmm,
    }
    out_man = os.path.join(ROOT, "data", "raw", "download_manifest.json")
    with open(out_man, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    n_err = sum(1 for r in records if r["errors"])
    print(f"\nFULL DOWNLOAD COMPLETE: {len(records)} species, {n_err} with errors -> {out_man}")
    if n_err > 0:
        raise RuntimeError(f"Download finished with {n_err} species errors.")


if __name__ == "__main__":
    main()
