#!/usr/bin/env python3
"""Shared production GFF3, FASTA start-methionine, canonical-isoform, and exon-2+ matching core.
Imported directly by Module 1 (03_pan_insect_distribution.py), Module 2 (04_cross_pipeline_dropout.py),
sensitivity audits (00c_parser_and_matching_sensitivity.py), and unit/smoke tests so production
and audit/test code paths share identical definitions with zero duplicated logic."""
import gzip
from collections import defaultdict

import pandas as pd


def load_chrom_map(asm_report_path):
    """Map RefSeq/GenBank/UCSC/assembled-molecule sequence aliases to canonical sequence IDs."""
    cmap = {}
    clens = {}
    with open(asm_report_path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\r\n").split("\t")
            if len(parts) < 9:
                continue
            seq_name = parts[0].strip()
            seq_role = parts[1].strip()
            assigned_mol = parts[2].strip()
            gb_acc = parts[4].strip()
            rs_acc = parts[6].strip()
            seq_len = int(parts[8].strip()) if parts[8].strip().isdigit() else -1
            ucsc = parts[9].strip() if len(parts) > 9 else ""
            canon = rs_acc if (rs_acc and rs_acc != "na") else gb_acc
            if seq_len > 0:
                clens[canon] = seq_len
            aliases = [seq_name, gb_acc, rs_acc, ucsc]
            if seq_role == "assembled-molecule" and assigned_mol and assigned_mol != "na":
                aliases.append(assigned_mol)
                if assigned_mol == "MT":
                    aliases.append("MtDNA")
            for alias in aliases:
                if alias and alias != "na":
                    cmap[alias] = canon
                    if "." in alias:
                        cmap[alias.split(".")[0]] = canon
    return cmap, clens


def parse_attrs(attr_str):
    out = {}
    for item in attr_str.strip().split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def read_fasta_first_aa(path):
    """Map protein/transcript ID (and stripped variants) -> first amino acid character."""
    first_aa = {}
    opener = gzip.open if path.endswith(".gz") else open
    cur_keys = []
    got = False
    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith(">"):
                hdr = line[1:].strip()
                tok0 = hdr.split()[0]
                cur_keys = [tok0]
                if "." in tok0:
                    cur_keys.append(tok0.split(".")[0])
                for tok in hdr.split()[1:]:
                    if tok.startswith("transcript:"):
                        tval = tok[len("transcript:"):]
                        cur_keys.append(tval)
                        if "." in tval:
                            cur_keys.append(tval.split(".")[0])
                got = False
            elif not got and line.strip():
                ch = line.strip()[0].upper()
                for k in cur_keys:
                    first_aa[k] = ch
                got = True
    return first_aa


def resolve_starts_m_status(pid_str, tid, first_aa_map):
    """Classify protein start-methionine status cleanly as 'M', 'NON_M', or 'UNKNOWN'."""
    if first_aa_map is None:
        return "UNKNOWN", False
    cands = [
        pid_str,
        tid,
        pid_str.replace("CDS:", ""),
        tid.replace("transcript:", ""),
        tid.replace("rna-", ""),
    ]
    cands += [c.split(".")[0] for c in list(cands) if "." in c]
    found_ch = None
    for c in cands:
        if c in first_aa_map:
            found_ch = first_aa_map[c]
            break
    if found_ch is None:
        return "UNKNOWN", False
    status = "M" if (found_ch == "M") else "NON_M"
    return status, (status == "M")


def parse_gff3_coding(gff_gz_path):
    """Production Module 1 GFF3 parser with strict strand-aware NCBI 5'/3'-partiality flags.
    Also records legacy_partial and any_cds_range flags for exact same-record sensitivity audits."""
    gene_biotype = {}
    gene_name = {}
    tx_to_gene = {}
    tx_product = {}
    tx_protein_id = {}
    tx_strand = {}
    tx_chrom = {}
    tx_exons = defaultdict(list)
    tx_cds = defaultdict(list)
    tx_has_internal_part = set()
    tx_has_any_range = set()

    opener = gzip.open if gff_gz_path.endswith(".gz") else open
    with opener(gff_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom, source, ftype, start_s, end_s, score, strand, phase, attrs_s = parts
            attrs = parse_attrs(attrs_s)
            if ftype == "gene":
                gid = attrs.get("ID", "")
                if gid:
                    gene_biotype[gid] = attrs.get("gene_biotype", attrs.get("biotype", ""))
                    gene_name[gid] = attrs.get("Name", attrs.get("gene", gid))
            elif ftype in ("mRNA", "transcript"):
                tid = attrs.get("ID", "")
                pid = attrs.get("Parent", "").split(",")[0]
                if tid and pid:
                    tx_to_gene[tid] = pid
                    tx_strand[tid] = strand
                    tx_chrom[tid] = chrom
                    if "product" in attrs:
                        tx_product[tid] = attrs["product"]
            elif ftype == "exon":
                s, e = int(start_s), int(end_s)
                for p in attrs.get("Parent", "").split(","):
                    if p:
                        tx_exons[p].append((s, e))
            elif ftype == "CDS":
                s, e = int(start_s), int(end_s)
                ph = int(phase) if phase in ("0", "1", "2") else -1
                prot_id = attrs.get("protein_id", attrs.get("Name", ""))
                prod = attrs.get("product", "")
                has_sr = "start_range" in attrs
                has_er = "end_range" in attrs
                is_int_part = (attrs.get("partial", "").lower() == "true" and ph != 0)
                for p in attrs.get("Parent", "").split(","):
                    if p:
                        tx_cds[p].append((s, e, ph, has_sr, has_er))
                        if p not in tx_strand:
                            tx_strand[p] = strand
                            tx_chrom[p] = chrom
                        if prot_id and p not in tx_protein_id:
                            tx_protein_id[p] = prot_id
                        if prod and p not in tx_product:
                            tx_product[p] = prod
                        if is_int_part:
                            tx_has_internal_part.add(p)
                        if has_sr or has_er:
                            tx_has_any_range.add(p)

    records = []
    for tid, cds_list in tx_cds.items():
        gid = tx_to_gene.get(tid, tid)
        biotype = gene_biotype.get(gid, "")
        if biotype and biotype != "protein_coding":
            continue
        strand = tx_strand.get(tid, "+")
        chrom = tx_chrom.get(tid, "")
        if strand == "+":
            cds_s = sorted(cds_list, key=lambda x: (x[0], x[1]))
            ex_s = sorted(tx_exons.get(tid, []), key=lambda x: (x[0], x[1]))
        else:
            cds_s = sorted(cds_list, key=lambda x: (-x[1], -x[0]))
            ex_s = sorted(tx_exons.get(tid, []), key=lambda x: (-x[1], -x[0]))
        dedup = []
        for seg in cds_s:
            if not dedup or (seg[0], seg[1]) != (dedup[-1][0], dedup[-1][1]):
                dedup.append(seg)
            else:
                prev = dedup[-1]
                dedup[-1] = (prev[0], prev[1], prev[2], prev[3] or seg[3], prev[4] or seg[4])
        cds_s = dedup
        if not cds_s:
            continue

        total_cds = sum(e - s + 1 for s, e, _, _, _ in cds_s)
        n_cds = len(cds_s)
        c0_s, c0_e, c0_ph, c0_sr, c0_er = cds_s[0]
        _, _, _, cl_sr, cl_er = cds_s[-1]
        cds1_len = c0_e - c0_s + 1
        intron1_len = -1
        if n_cds >= 2:
            c1_s, c1_e, _, _, _ = cds_s[1]
            intron1_len = (c1_s - c0_e - 1) if strand == "+" else (c0_s - c1_e - 1)

        host_exon_len = cds1_len
        n_up_utr = 0
        has_5utr_host = False
        if ex_s:
            for idx, (es, ee) in enumerate(ex_s):
                if es <= c0_s and ee >= c0_e:
                    host_exon_len = ee - es + 1
                    n_up_utr = idx
                    has_5utr_host = (c0_s > es) if strand == "+" else (ee > c0_e)
                    break

        # Production strict strand-aware partiality (NCBI GFF3 spec):
        # '+' strand: 5'-partial = start_range on first CDS; 3'-partial = end_range on last CDS
        # '-' strand: 5'-partial = end_range on first CDS;   3'-partial = start_range on last CDS
        is_partial_5p = (c0_sr if strand == "+" else c0_er) or (c0_ph != 0)
        is_partial_3p = (cl_er if strand == "+" else cl_sr)
        is_partial_internal = (tid in tx_has_internal_part)
        is_partial = is_partial_5p or is_partial_3p or is_partial_internal
        # Sensitivity reference flags computed on the exact same CDS tuple list
        is_partial_legacy = any(seg[3] for seg in cds_list) or (c0_ph != 0) or is_partial_internal
        is_partial_any_range = (tid in tx_has_any_range) or (c0_ph != 0) or is_partial_internal
        gmin = min(s for s, _, _, _, _ in cds_s)
        gmax = max(e for _, e, _, _, _ in cds_s)

        records.append({
            "gene_id": gid,
            "gene_name": gene_name.get(gid, gid),
            "tx_id": tid,
            "protein_id": tx_protein_id.get(tid, ""),
            "product": tx_product.get(tid, ""),
            "chrom": chrom,
            "strand": strand,
            "n_cds": n_cds,
            "total_cds_len": total_cds,
            "cds1_len": cds1_len,
            "intron1_len": intron1_len,
            "host_exon1_len": host_exon_len,
            "n_upstream_utr_exons": n_up_utr,
            "has_5utr_on_host": has_5utr_host,
            "has_any_5utr": (n_up_utr > 0) or has_5utr_host,
            "cds1_start": c0_s,
            "cds1_end": c0_e,
            "cds2_start": cds_s[1][0] if n_cds >= 2 else -1,
            "cds2_end": cds_s[1][1] if n_cds >= 2 else -1,
            "genomic_span": gmax - gmin + 1,
            "is_partial_5p": is_partial_5p,
            "is_partial_3p": is_partial_3p,
            "is_partial_internal": is_partial_internal,
            "is_partial_legacy": is_partial_legacy,
            "is_partial_any_range": is_partial_any_range,
            "is_partial": is_partial,
        })
    return records


def select_canonical(records, partial_field="is_partial", tie_break="n_cds"):
    """Production Module 1 canonical isoform selector (longest complete CDS; tie-break n_cds or genomic_span)."""
    by_gene = defaultdict(list)
    for r in records:
        by_gene[r["gene_id"]].append(r)
    canon = []
    for gid, rlist in by_gene.items():
        any_m15 = any(
            (not r[partial_field]) and r["n_cds"] >= 2 and r["intron1_len"] >= 20 and r["cds1_len"] <= 15
            for r in rlist
        )
        if tie_break == "span":
            rlist_s = sorted(
                rlist,
                key=lambda x: (1 if x[partial_field] else 0, -x["total_cds_len"], -x["genomic_span"], x["tx_id"]),
            )
        else:
            rlist_s = sorted(
                rlist,
                key=lambda x: (1 if x[partial_field] else 0, -x["total_cds_len"], -x["n_cds"], x["tx_id"]),
            )
        best = dict(rlist_s[0])
        best["any_iso_micro15"] = any_m15
        canon.append(best)
    return canon


def parse_gff3_genes(gff_gz_path, chrom_map, first_aa_map=None):
    """Production Module 2 GFF3 parser with strict strand-aware 5'/3'-partiality & M/NON_M/UNKNOWN mapping."""
    gene_biotype = {}
    tx_to_gene = {}
    tx_strand = {}
    tx_chrom = {}
    tx_protein_id = {}
    tx_cds = defaultdict(list)
    tx_exons = defaultdict(list)
    tx_has_internal_part = set()
    mapped_cds = unmapped_cds = 0

    opener = gzip.open if gff_gz_path.endswith(".gz") else open
    with opener(gff_gz_path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue
            chrom_raw, source, ftype, start_s, end_s, score, strand, phase, attrs_s = parts
            attrs = parse_attrs(attrs_s)
            if ftype == "gene":
                gid = attrs.get("ID", "")
                if gid:
                    gene_biotype[gid] = attrs.get("gene_biotype", attrs.get("biotype", ""))
            elif ftype in ("mRNA", "transcript"):
                tid = attrs.get("ID", "")
                pid = attrs.get("Parent", "").split(",")[0]
                if tid:
                    tx_to_gene[tid] = pid or tid
                    tx_strand[tid] = strand
                    tx_chrom[tid] = chrom_map.get(chrom_raw, chrom_raw)
            elif ftype == "exon":
                s, e = int(start_s), int(end_s)
                for p in attrs.get("Parent", "").split(","):
                    if p:
                        tx_exons[p].append((s, e))
            elif ftype == "CDS":
                s, e = int(start_s), int(end_s)
                ph = int(phase) if phase in ("0", "1", "2") else -1
                c_norm = chrom_map.get(chrom_raw, None)
                if c_norm is not None:
                    mapped_cds += 1
                else:
                    unmapped_cds += 1
                    c_norm = chrom_raw
                prot_id = attrs.get("protein_id", attrs.get("Name", attrs.get("ID", "")))
                has_sr = "start_range" in attrs
                has_er = "end_range" in attrs
                is_int_part = (attrs.get("partial", "").lower() == "true" and ph != 0)
                for p in attrs.get("Parent", "").split(","):
                    if p:
                        tx_cds[p].append((s, e, ph, has_sr, has_er))
                        if p not in tx_strand:
                            tx_strand[p] = strand
                            tx_chrom[p] = c_norm
                        if prot_id and p not in tx_protein_id:
                            tx_protein_id[p] = prot_id
                        if is_int_part:
                            tx_has_internal_part.add(p)

    genes = defaultdict(list)
    for tid, cds_raw in tx_cds.items():
        gid = tx_to_gene.get(tid, tid)
        biotype = gene_biotype.get(gid, "")
        if biotype and biotype != "protein_coding":
            continue
        strand = tx_strand.get(tid, "+")
        chrom = tx_chrom.get(tid, "")
        if strand == "+":
            cds_s = sorted(cds_raw, key=lambda x: (x[0], x[1]))
            ex_s = sorted(tx_exons.get(tid, []), key=lambda x: (x[0], x[1]))
        else:
            cds_s = sorted(cds_raw, key=lambda x: (-x[1], -x[0]))
            ex_s = sorted(tx_exons.get(tid, []), key=lambda x: (-x[1], -x[0]))
        dedup = []
        for seg in cds_s:
            if not dedup or (seg[0], seg[1]) != (dedup[-1][0], dedup[-1][1]):
                dedup.append(seg)
            else:
                prev = dedup[-1]
                dedup[-1] = (prev[0], prev[1], prev[2], prev[3] or seg[3], prev[4] or seg[4])
        cds_s = dedup
        if not cds_s:
            continue

        c0_s, c0_e, c0_ph, c0_sr, c0_er = cds_s[0]
        _, _, _, cl_sr, cl_er = cds_s[-1]
        cds1_len = c0_e - c0_s + 1
        n_cds = len(cds_s)
        total_cds = sum(e - s + 1 for s, e, _, _, _ in cds_s)
        intron1_len = -1
        if n_cds >= 2:
            c1_s, c1_e, _, _, _ = cds_s[1]
            intron1_len = (c1_s - c0_e - 1) if strand == "+" else (c0_s - c1_e - 1)

        has_5utr_up = False
        has_5utr_host = False
        if ex_s:
            for idx, (es, ee) in enumerate(ex_s):
                if es <= c0_s and ee >= c0_e:
                    has_5utr_up = (idx > 0)
                    has_5utr_host = (c0_s > es) if strand == "+" else (ee > c0_e)
                    break

        pid_str = tx_protein_id.get(tid, tid)
        starts_m_status, starts_m = resolve_starts_m_status(pid_str, tid, first_aa_map)

        is_partial_5p = (c0_sr if strand == "+" else c0_er) or (c0_ph != 0)
        is_partial_3p = (cl_er if strand == "+" else cl_sr)
        is_partial_internal = (tid in tx_has_internal_part)
        is_partial = is_partial_5p or is_partial_3p or is_partial_internal

        genes[gid].append({
            "gene_id": gid, "tx_id": tid, "protein_id": pid_str,
            "chrom": chrom, "strand": strand,
            "cds": [(s, e) for s, e, _, _, _ in cds_s],
            "n_cds": n_cds, "total_cds": total_cds,
            "cds1_len": cds1_len, "intron1_len": intron1_len,
            "has_5utr_up": has_5utr_up, "has_5utr_host": has_5utr_host,
            "has_any_5utr": has_5utr_up or has_5utr_host,
            "is_partial_5p": is_partial_5p, "is_partial_3p": is_partial_3p,
            "is_partial_internal": is_partial_internal,
            "is_partial": is_partial,
            "starts_m": starts_m,
            "starts_m_status": starts_m_status,
        })
    return genes, mapped_cds, unmapped_cds


def overlap_bp(a, b):
    a = sorted(a)
    b = sorted(b)
    i = j = tot = 0
    while i < len(a) and j < len(b):
        lo = max(a[i][0], b[j][0])
        hi = min(a[i][1], b[j][1])
        if lo <= hi:
            tot += (hi - lo + 1)
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def build_gene_index(genes_dict):
    by_cs = defaultdict(list)
    for gid, txs in genes_dict.items():
        all_coords = [c for t in txs for c in t["cds"]]
        if not all_coords:
            continue
        chrom, strand = txs[0]["chrom"], txs[0]["strand"]
        gmin = min(s for s, _ in all_coords)
        gmax = max(e for _, e in all_coords)
        by_cs[(chrom, strand)].append((gmin, gmax, gid, txs))
    for k in by_cs:
        by_cs[k].sort()
    return by_cs


def length_bin(L):
    if L <= 3:
        return "01_1-3bp"
    if L <= 6:
        return "02_4-6bp"
    if L <= 9:
        return "03_7-9bp"
    if L <= 12:
        return "04_10-12bp"
    if L <= 15:
        return "05_13-15bp"
    if L <= 30:
        return "06_16-30bp"
    if L <= 60:
        return "07_31-60bp"
    if L <= 150:
        return "08_61-150bp"
    return "09_>150bp"


def classify_initial_exon_fate(ref, best_txs):
    """Classify comparator initial-exon recovery vs dropout against a reference multi-CDS model."""
    rank_map = {
        "EXACT_START_AND_DONOR": 0,
        "EXACT_DONOR_DIFF_START": 1,
        "DIFF_UPSTREAM_INITIAL_EXON": 2,
        "DROPPED_INTRONIC_EXTENSION": 3,
        "DROPPED_DOWNSTREAM_ATG_TRUNC": 4,
        "DROPPED_OTHER_UPSTREAM": 5,
    }
    strand = ref["strand"]
    c0, c1 = ref["cds"][0], ref["cds"][1]
    best_cls = None
    best_t = None
    for t in best_txs:
        tc = t["cds"]
        tc0 = tc[0]
        if strand == "+":
            ref_donor, ref_acc = c0[1], c1[0]
            has_acc = [i for i, (s, e) in enumerate(tc) if s == ref_acc]
            if tc0 == c0 and len(tc) >= 2 and tc[1][0] == ref_acc:
                cls = "EXACT_START_AND_DONOR"
            elif tc0[1] == ref_donor and len(tc) >= 2 and tc[1][0] == ref_acc:
                cls = "EXACT_DONOR_DIFF_START"
            elif has_acc and has_acc[0] >= 1:
                cls = "DIFF_UPSTREAM_INITIAL_EXON"
            elif tc0[0] < ref_acc <= tc0[1]:
                cls = "DROPPED_INTRONIC_EXTENSION"
            elif tc0[0] >= ref_acc:
                cls = "DROPPED_DOWNSTREAM_ATG_TRUNC"
            else:
                cls = "DROPPED_OTHER_UPSTREAM"
        else:
            ref_donor, ref_acc = c0[0], c1[1]
            has_acc = [i for i, (s, e) in enumerate(tc) if e == ref_acc]
            if tc0 == c0 and len(tc) >= 2 and tc[1][1] == ref_acc:
                cls = "EXACT_START_AND_DONOR"
            elif tc0[0] == ref_donor and len(tc) >= 2 and tc[1][1] == ref_acc:
                cls = "EXACT_DONOR_DIFF_START"
            elif has_acc and has_acc[0] >= 1:
                cls = "DIFF_UPSTREAM_INITIAL_EXON"
            elif tc0[0] <= ref_acc < tc0[1]:
                cls = "DROPPED_INTRONIC_EXTENSION"
            elif tc0[1] <= ref_acc:
                cls = "DROPPED_DOWNSTREAM_ATG_TRUNC"
            else:
                cls = "DROPPED_OTHER_UPSTREAM"
        if best_cls is None or rank_map[cls] < rank_map[best_cls]:
            best_cls = cls
            best_t = t
    return best_cls, best_t


def compare_directional(ref_genes, comp_genes, match_mode="min_denom_50"):
    """Production Module 2 directional exon-2+ matching and initial-exon fate classifier.
    match_mode: 'min_denom_50' (production), 'ref_cov_25', 'ref_cov_50', or 'ref_cov_75' (full precision)."""
    comp_idx = build_gene_index(comp_genes)
    rows = []
    for gid, txs in ref_genes.items():
        txs_s = sorted(
            txs,
            key=lambda x: (1 if x["is_partial"] else 0, 0 if x["starts_m"] else 1, -x["total_cds"], -x["n_cds"], x["tx_id"]),
        )
        ref = txs_s[0]
        if ref["is_partial"] or ref["n_cds"] < 2 or ref["intron1_len"] < 20:
            continue
        chrom, strand = ref["chrom"], ref["strand"]
        cds2plus = ref["cds"][1:]
        len2p = sum(e - s + 1 for s, e in cds2plus)
        rmin = min(s for s, _ in cds2plus)
        rmax = max(e for _, e in cds2plus)

        best_gid = None
        best_ov = 0
        best_txs = None
        for gmin, gmax, cgid, ctxs in comp_idx.get((chrom, strand), []):
            if gmax < rmin:
                continue
            if gmin > rmax:
                break
            ov = max(overlap_bp(cds2plus, t["cds"]) for t in ctxs)
            if ov > best_ov:
                best_ov = ov
                best_gid = cgid
                best_txs = ctxs

        max_comp_cds = max((t["total_cds"] for t in best_txs), default=0) if best_txs else 0
        ref_cov_exact = (best_ov / max(len2p, 1)) if best_gid is not None else 0.0
        comp_cov_exact = (best_ov / max(max_comp_cds, 1)) if (best_gid is not None and max_comp_cds > 0) else 0.0

        if match_mode == "min_denom_50":
            matched = (best_gid is not None) and (best_ov >= 0.5 * min(len2p, max_comp_cds))
        elif match_mode == "ref_cov_25":
            matched = (best_gid is not None) and (best_ov >= 0.25 * len2p)
        elif match_mode == "ref_cov_50":
            matched = (best_gid is not None) and (best_ov >= 0.50 * len2p)
        elif match_mode == "ref_cov_75":
            matched = (best_gid is not None) and (best_ov >= 0.75 * len2p)
        else:
            raise ValueError(f"Unknown match_mode: {match_mode}")

        if not matched:
            fate = "UNMATCHED_LOCUS"
            comp_tx_id = comp_prot_id = ""
            comp_cds1_len = -1
        else:
            fate, best_t = classify_initial_exon_fate(ref, best_txs)
            comp_tx_id = best_t["tx_id"]
            comp_prot_id = best_t["protein_id"]
            comp_cds1_len = best_t["cds1_len"]

        rows.append({
            "ref_gene_id": gid, "ref_tx_id": ref["tx_id"], "ref_protein_id": ref["protein_id"],
            "ref_starts_m": ref["starts_m"], "ref_starts_m_status": ref["starts_m_status"],
            "chrom": chrom, "strand": strand,
            "ref_cds1_len": ref["cds1_len"], "len_bin": length_bin(ref["cds1_len"]),
            "ref_intron1_len": ref["intron1_len"],
            "ref_has_5utr_up": ref["has_5utr_up"], "ref_has_any_5utr": ref["has_any_5utr"],
            "ref_cov": round(ref_cov_exact, 4), "comp_cov": round(comp_cov_exact, 4),
            "ref_cov_exact": ref_cov_exact, "comp_cov_exact": comp_cov_exact,
            "matched": matched, "fate": fate, "dropped": fate.startswith("DROPPED_"),
            "comp_gene_id": best_gid or "", "comp_tx_id": comp_tx_id,
            "comp_protein_id": comp_prot_id, "comp_cds1_len": comp_cds1_len,
        })
    return pd.DataFrame(rows)
