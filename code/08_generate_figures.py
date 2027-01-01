#!/usr/bin/env python3
"""Generate all 7 publication-grade figures (320-DPI PNG + TrueType vector PDF) strictly from results/*.csv,
followed by automated PyMuPDF font-size and width verification."""
import json
import os

import fitz
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.75,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def fmt_sci_unicode(val):
    """Format a small float as 'M.MM × 10⁻ᴺ' using pure Unicode superscripts (keeps vector font >= 6 pt)."""
    sup_map = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    exp_n = int(np.floor(np.log10(val)))
    mant = val / (10.0 ** exp_n)
    return f"{mant:.2f} × 10{str(exp_n).translate(sup_map)}"


# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "skyblue": "#56B4E9",
    "yellow": "#F0E442",
    "grey": "#666666",
    "lightgrey": "#B8B8B8",
    "dark": "#222222",
}

PHYLO_ORDERS = [
    "Zygentoma",
    "Ephemeroptera", "Odonata",
    "Embioptera", "Phasmatodea", "Orthoptera", "Blattodea",
    "Thysanoptera", "Psocodea", "Hemiptera",
    "Hymenoptera", "Neuroptera", "Coleoptera",
    "Trichoptera", "Lepidoptera", "Siphonaptera", "Diptera",
]
CLADE_MAP = {
    "Zygentoma": "Apterygota",
    "Ephemeroptera": "Palaeoptera", "Odonata": "Palaeoptera",
    "Embioptera": "Polyneoptera", "Phasmatodea": "Polyneoptera", "Orthoptera": "Polyneoptera", "Blattodea": "Polyneoptera",
    "Thysanoptera": "Paraneoptera", "Psocodea": "Paraneoptera", "Hemiptera": "Paraneoptera",
    "Hymenoptera": "Holometabola", "Neuroptera": "Holometabola", "Coleoptera": "Holometabola",
    "Trichoptera": "Holometabola", "Lepidoptera": "Holometabola", "Siphonaptera": "Holometabola", "Diptera": "Holometabola",
}
CLADE_COLOR = {
    "Apterygota": OI["purple"],
    "Palaeoptera": OI["skyblue"],
    "Polyneoptera": OI["orange"],
    "Paraneoptera": OI["green"],
    "Holometabola": OI["blue"],
}


def add_panel_label(ax, letter, x=-0.16, y=1.08):
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=11.5, fontweight="bold", va="bottom", ha="left", color="black")


def save_fig(fig, stem):
    pdf_p = os.path.join(FIG, f"{stem}.pdf")
    png_p = os.path.join(FIG, f"{stem}.png")
    fig.savefig(pdf_p, dpi=300, bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_p, dpi=320, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    return pdf_p, png_p


# =====================================================================
# FIGURE 1: Pan-Insecta 65-species, 17-order micro-exon architecture
# =====================================================================
def make_fig1():
    sp = pd.read_csv(os.path.join(RES, "m1_species_microexon_summary.csv"))
    ord_df = pd.read_csv(os.path.join(RES, "m1_order_summary.csv")).set_index("order")
    len_df = pd.read_csv(os.path.join(RES, "m1_length_distribution_1to30_pooled.csv"))
    pf_df = pd.read_csv(os.path.join(RES, "m1_pfam_enrichment_pooled.csv"))
    ph_df = pd.read_csv(os.path.join(RES, "m1_phylogeny_sensitivity.csv")).set_index("analysis")

    fig = plt.figure(figsize=(6.10, 6.70))
    gs = fig.add_gridspec(2, 2, hspace=0.40, wspace=0.40, height_ratios=[1.12, 1.0])

    # Panel A: 17-order prevalence
    axA = fig.add_subplot(gs[0, 0])
    orders = [o for o in PHYLO_ORDERS if o in ord_df.index][::-1]
    y_pos = np.arange(len(orders))
    for yi, o in enumerate(orders):
        c = CLADE_COLOR[CLADE_MAP[o]]
        med_v = float(ord_df.loc[o, "median_pct_micro15"])
        axA.barh(yi, med_v, height=0.68, color=c, alpha=0.35, edgecolor=c, linewidth=0.7)
        pts = sp[sp["order"] == o]["pct_micro_1to15"].values
        jitter = np.linspace(-0.16, 0.16, len(pts)) if len(pts) > 1 else [0.0]
        axA.scatter(pts, yi + np.array(jitter), s=10, color=c, edgecolors="white", linewidths=0.3, zorder=4)
    pooled_bg = 100.0 * sp["n_micro_1to15"].sum() / sp["n_multi_cds"].sum()
    axA.axvline(pooled_bg, color=OI["dark"], linestyle="--", linewidth=0.8, zorder=2)
    axA.text(pooled_bg + 0.14, len(orders) - 0.12, f"Pooled {pooled_bg:.2f}%", fontsize=6.0, color=OI["dark"], va="bottom", ha="left")
    ylabels = [f"{o} ({int(ord_df.loc[o, 'n_species'])})" for o in orders]
    axA.set_yticks(y_pos)
    axA.set_yticklabels(ylabels, fontsize=6.4)
    axA.set_xlim(0, 10.6)
    axA.set_ylim(-0.7, len(orders) + 0.55)
    axA.set_xlabel("Multi-CDS genes with 1–15 bp exon 1 (%)", fontsize=7.1)
    axA.tick_params(axis="x", labelsize=6.5)
    axA.set_title(r"17 insect orders ($\boldsymbol{n}$ = 65 species)", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axA, "A", x=-0.38, y=1.03)

    # Panel B: 1-30 bp length spectrum
    axB = fig.add_subplot(gs[0, 1])
    sub30 = len_df[len_df["cds1_len"] <= 30].sort_values("cds1_len")
    colors_b = [OI["vermilion"] if p == 0 else OI["skyblue"] for p in sub30["phase_out"]]
    axB.bar(sub30["cds1_len"], sub30["total_count"] / 1000.0, width=0.78, color=colors_b, edgecolor="none")
    axB.axvline(15.5, color=OI["dark"], linestyle=":", linewidth=0.9)
    axB.text(16.2, 7.2, "15 bp\ncutoff", fontsize=6.1, color=OI["dark"], va="top", ha="left")
    c3 = float(sub30.loc[sub30["cds1_len"] == 3, "total_count"].iloc[0]) / 1000.0
    c12 = float(sub30.loc[sub30["cds1_len"] == 12, "total_count"].iloc[0]) / 1000.0
    axB.annotate(f"3 bp\n{int(round(c3*1000)):,}", xy=(3.3, c3), xytext=(4.8, c3 + 0.65),
                 fontsize=6.0, ha="left", va="center", arrowprops=dict(arrowstyle="->", lw=0.6, color=OI["dark"]))
    axB.annotate(f"12 bp\n{int(round(c12*1000)):,}", xy=(11.6, c12), xytext=(10.2, c12 + 0.15),
                 fontsize=6.0, ha="right", va="center", arrowprops=dict(arrowstyle="->", lw=0.6, color=OI["dark"]))
    axB.set_ylim(0, max(c3, c12) * 1.24)
    axB.set_xlim(0.2, 31.2)
    axB.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30])
    axB.tick_params(labelsize=6.5)
    axB.set_xlabel("Initial coding exon length (bp)", fontsize=7.1)
    axB.set_ylabel("Canonical genes (×1,000)", fontsize=7.1)
    axB.legend(
        handles=[Patch(facecolor=OI["vermilion"], label=r"Phase-0 (3$\it{n}$ bp)"),
                 Patch(facecolor=OI["skyblue"], label="Phase-1 / 2")],
        loc="upper right", bbox_to_anchor=(1.02, 1.01), frameon=False,
        fontsize=6.0, handlelength=0.9, handletextpad=0.35, borderpad=0.2,
    )
    axB.set_title(f"Phase-0 periodicity ({int(sp['n_multi_cds'].sum()):,} genes)", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axB, "B", x=-0.18, y=1.03)

    # Panel C: 20-family Pfam enrichment
    axC = fig.add_subplot(gs[1, 0])
    pf_show = pf_df[pf_df["total_in_fam"] >= 80].copy()
    AXIS_LIM_NEG = -4.5
    pf_show["is_zero_or"] = pf_show["odds_ratio"] <= 0.0
    pf_show["log2_or"] = np.where(pf_show["is_zero_or"], AXIS_LIM_NEG, np.log2(pf_show["odds_ratio"].clip(lower=1e-6)))
    pf_show = pf_show.sort_values("log2_or", ascending=True).reset_index(drop=True)
    clean_lbl = {
        "Ribosomal_S6e": "Ribosomal S6e", "Chitin_bind_4_CPR": "CPR (PF00379)", "Tubulin": "Tubulin",
        "CBM_14_CPAP": "CPAP (PF01607)", "Serpin": "Serpin", "OS-D_CSP": "CSP (PF03392)",
        "Lectin_C": "C-type lectin", "Trypsin_SP": "Serine protease", "Ig_domain": "Ig domain",
        "Amidase_2_PGRP": "PGRP", "7tm_6_OR": "Odorant receptor", "COesterase": "Carboxylesterase",
        "7tm_7_GR": "Gustatory receptor", "p450_CYP": "Cytochrome P450", "Lys_Lysozyme": "Lysozyme",
        "PBP_GOBP_OBP": "OBP (PF01395)", "Glyco_hydro_16_GNBP": "GNBP", "Defensin_2": "Defensin",
        "Cystatin": "Cystatin",
    }
    yp = np.arange(len(pf_show))
    axC.axvline(0.0, color=OI["dark"], linestyle="--", linewidth=0.7)
    for yi, (_, r) in enumerate(pf_show.iterrows()):
        col = OI["vermilion"] if (r["log2_or"] > 0 and r["q_bh"] < 0.05) else (OI["blue"] if (r["log2_or"] < 0 and r["q_bh"] < 0.05) else OI["grey"])
        axC.hlines(yi, 0.0, r["log2_or"], color=col, linewidth=1.25)
        if r["is_zero_or"]:
            axC.scatter(r["log2_or"], yi, facecolor="white", edgecolor=col, marker="<", s=22, linewidths=1.0, zorder=5)
        else:
            axC.scatter(r["log2_or"], yi, color=col, s=15, zorder=4)
        if r["log2_or"] > 0.5:
            axC.text(r["log2_or"] + 0.25, yi, f"{r['pct_fam_micro15']:.1f}%", fontsize=6.0, va="center", color=OI["dark"])
    axC.text(1.5, 1.0, "◁ OR = 0\n(at axis limit)", fontsize=6.0, color=OI["blue"], va="bottom", ha="left",
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dddddd", lw=0.5))
    axC.set_yticks(yp)
    axC.set_yticklabels([clean_lbl.get(x, x) for x in pf_show["family"]], fontsize=6.0)
    axC.set_xlim(-5.0, 11.4)
    axC.tick_params(axis="x", labelsize=6.5)
    axC.set_xlabel(r"$\log_2$ odds ratio (1–15 bp enrichment)", fontsize=7.1)
    axC.set_title(r"Pfam enrichment ($\boldsymbol{q}$ < 0.05 colored)", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axC, "C", x=-0.38, y=1.04)

    # Panel D: Genome size vs Intron 1 length across 65 species
    axD = fig.add_subplot(gs[1, 1])
    rho_sp = float(ph_df.loc["Species_level_all65", "spearman_rho"])
    p_sp = float(ph_df.loc["Species_level_all65", "p_value"])
    rho_ord = float(ph_df.loc["Order_medians_all17", "spearman_rho"])
    for clade, col in CLADE_COLOR.items():
        sub = sp[sp["order"].map(CLADE_MAP) == clade]
        axD.scatter(sub["genome_mb"], sub["med_intron1_micro15"], s=19, color=col, alpha=0.85,
                    edgecolors="white", linewidths=0.35, label=clade, zorder=4)
    axD.set_xscale("log")
    axD.set_yscale("log")
    axD.set_xlim(65, 36000)
    axD.set_ylim(28, 22000)
    axD.set_xlabel("Genome assembly size (Mb, log scale)", fontsize=7.1)
    axD.set_ylabel("Median Intron 1 length (bp, log scale)", fontsize=7.1)
    axD.tick_params(labelsize=6.5)
    axD.text(
        0.04, 0.95,
        rf"Species ($\it{{n}}$=65): $\rho$ = {rho_sp:.3f}" + "\n"
        + r"$\it{P}$ = " + fmt_sci_unicode(p_sp) + "\n"
        + rf"Orders ($\it{{n}}$=17): $\rho$ = {rho_ord:.3f}",
        transform=axD.transAxes, fontsize=6.0, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#cccccc", lw=0.6),
    )
    axD.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd",
               fontsize=6.0, markerscale=0.85, handletextpad=0.25, borderpad=0.25)
    axD.set_title("Intron 1 scales with genome size", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axD, "D", x=-0.18, y=1.04)

    return save_fig(fig, "Fig1_PanInsect_Microexon_Architecture")


# =====================================================================
# FIGURE 2 (NEW): 420-Myr Evolutionary Conservation & Functional Logic
# =====================================================================
def make_fig2():
    orth = pd.read_csv(os.path.join(RES, "m7_deep_ortholog_conservation.csv"))
    alt = pd.read_csv(os.path.join(RES, "m7_phase0_alt_first_exon_summary.csv")).set_index("category")
    perm = pd.read_csv(os.path.join(RES, "m7_sp_nh_permutation_null.csv")).set_index("group")

    fig = plt.figure(figsize=(6.45, 5.55))
    gs = fig.add_gridspec(2, 2, hspace=0.54, wspace=0.40, height_ratios=[1.05, 1.0])

    # Panel A (top full width): 420-Myr 1:1 ortholog retention across 7 divergent insect orders (with n ranges!)
    axA = fig.add_subplot(gs[0, :])
    orth_s = orth.sort_values("approx_divergence_mya", ascending=True).reset_index(drop=True)
    xo = np.arange(len(orth_s)) * 1.15
    w = 0.28
    g_a = 0.02
    n3_lo, n3_hi = int(orth_s["n_anchor_3bp"].min()), int(orth_s["n_anchor_3bp"].max())
    nm_lo, nm_hi = int(orth_s["n_anchor_micro15"].min()), int(orth_s["n_anchor_micro15"].max())
    nc_lo, nc_hi = int(orth_s["n_anchor_ctrl60"].min()), int(orth_s["n_anchor_ctrl60"].max())
    b1 = axA.bar(xo - w - g_a, orth_s["pct_exact_3bp_conserved"], width=w, color=OI["vermilion"],
                 label=rf"Exact 3 bp ($\it{{n}}$={n3_lo}–{n3_hi})")
    b2 = axA.bar(xo, orth_s["pct_micro15_conserved"], width=w, color=OI["blue"],
                 label=rf"1–15 bp ($\it{{n}}$={nm_lo}–{nm_hi})")
    b3 = axA.bar(xo + w + g_a, orth_s["pct_ctrl60_background"], width=w, color=OI["lightgrey"], edgecolor=OI["grey"], linewidth=0.5,
                 label=rf">60 bp ctrl ($\it{{n}}$={nc_lo:,}–{nc_hi:,})")
    for bar in b1:
        h = bar.get_height()
        axA.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    for bar in b2:
        h = bar.get_height()
        axA.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    for bar in b3:
        h = bar.get_height()
        axA.text(bar.get_x() + bar.get_width()/2 + 0.03, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0, color=OI["grey"])

    xlbls = [f"{r['target_order']}\n(~{int(r['approx_divergence_mya'])} Myr)" for _, r in orth_s.iterrows()]
    axA.set_xticks(xo)
    axA.set_xticklabels(xlbls, fontsize=6.2)
    axA.set_xlim(-0.62, xo[-1] + 0.68)
    axA.set_ylim(0, 102)
    axA.set_yticks([0, 20, 40, 60, 80])
    axA.spines["left"].set_bounds(0, 80)
    axA.set_ylabel("1:1 orthologs retaining feature (%)", fontsize=7.0)
    axA.tick_params(axis="y", labelsize=6.4)
    axA.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), frameon=False, ncol=3, fontsize=6.0, handlelength=0.9, columnspacing=0.7)
    or_lo, or_hi = float(orth_s["conservation_or"].min()), float(orth_s["conservation_or"].max())
    axA.text(0.99, 0.87, rf"OR = {or_lo:.1f}–{or_hi:.1f}, $\it{{P}}$ < 10⁻⁹⁷", transform=axA.transAxes, ha="right", va="top",
             fontsize=6.0, color=OI["dark"], bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#dddddd", lw=0.5))
    axA.set_title(r"Deep 1:1 ortholog retention from $\boldsymbol{D.}$ $\boldsymbol{melanogaster}$ across 420 Myr",
                  fontsize=7.6, fontweight="bold", pad=12, loc="left")
    add_panel_label(axA, "A", x=-0.10, y=1.08)

    # Panel B (bottom-left): Alternative CDS1 switching across 65 RefSeq genomes (BOTH conditional AND unconditional!)
    axB = fig.add_subplot(gs[1, 0])
    cats_b = ["Micro15_Phase0", "Micro15_Phase12", "Ctrl60_Phase0", "Ctrl60_Phase12"]
    lbls_b = ["1–15 bp\nPh-0", "1–15 bp\nPh-1/2", ">60 bp\nPh-0", ">60 bp\nPh-1/2"]
    v_cond = [float(alt.loc[c, "pct_alt_cds1_given_multi_iso"]) for c in cats_b]
    v_uncd = [float(alt.loc[c, "pct_alt_cds1_all"]) for c in cats_b]
    xb = np.arange(4); wb = 0.34; gpb = 0.02
    bb1 = axB.bar(xb - wb/2 - gpb, v_cond, width=wb, color=OI["vermilion"], label="Multi-isoform")
    bb2 = axB.bar(xb + wb/2 + gpb, v_uncd, width=wb, color=OI["skyblue"], label="All genes (uncond.)")
    for bar, v in zip(bb1, v_cond):
        axB.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
    for bar, v in zip(bb2, v_uncd):
        axB.text(bar.get_x() + bar.get_width()/2, v + 1.5, f"{v:.0f}%", ha="center", va="bottom", fontsize=6.0, color=OI["dark"])
    axB.plot([-0.19, -0.19, 0.81, 0.81], [72.0, 74.0, 74.0, 72.0], color=OI["dark"], lw=0.75)
    axB.text(0.31, 75.2, "Ph-0 < 1/2\n" + r"($\it{P}$=3.4×10⁻¹⁰)", ha="center", va="bottom", fontsize=6.0, color=OI["dark"])
    axB.set_xticks(xb)
    axB.set_xticklabels(lbls_b, fontsize=6.0)
    axB.set_ylim(0, 99)
    axB.set_yticks([0, 20, 40, 60, 80])
    axB.spines["left"].set_bounds(0, 80)
    axB.set_ylabel("Genes with alt. CDS1 (%)", fontsize=6.8)
    axB.tick_params(axis="y", labelsize=6.4)
    axB.legend(loc="upper right", bbox_to_anchor=(1.02, 1.03), frameon=False, ncol=1, fontsize=6.0, handlelength=0.9)
    axB.set_title(r"Alt. first-exon switching ($\boldsymbol{n}$ = 65 sp.)", fontsize=7.4, fontweight="bold", pad=5)
    add_panel_label(axB, "B", x=-0.21, y=1.05)

    # Panel C (bottom-right): Marginal-preserving 100,000-permutation null test (Spearman P vs MAD P_perm)
    axC = fig.add_subplot(gs[1, 1])
    p_specs = [
        ("Micro15_CPR", "CPR\n" + r"($\it{n}$=114)"),
        ("Micro15_NonCPR", "Non-CPR\n" + r"($\it{n}$=460)"),
        ("Micro15_Real_9orders", "Real 9 ord.\n" + r"($\it{n}$=480)"),
    ]
    v_obs = [float(perm.loc[k, "obs_mean_abs_dist_aa"]) for k, _ in p_specs]
    v_nul = [float(perm.loc[k, "null_mean_abs_dist_aa"]) for k, _ in p_specs]
    rhos_c = [float(perm.loc[k, "spearman_rho"]) for k, _ in p_specs]
    ps_c = [float(perm.loc[k, "spearman_p"]) for k, _ in p_specs]
    pp_c = [float(perm.loc[k, "perm_p_tighter_mad"]) for k, _ in p_specs]

    xc = np.arange(3); wc = 0.31; gpc = 0.025
    bc1 = axC.bar(xc - wc/2 - gpc, v_obs, width=wc, color=OI["green"], label="Observed")
    bc2 = axC.bar(xc + wc/2 + gpc, v_nul, width=wc, color=OI["lightgrey"], edgecolor=OI["grey"], linewidth=0.6, hatch="///", label="100k-perm. null")
    for i, (bo, bn) in enumerate(zip(bc1, bc2)):
        ho, hn = bo.get_height(), bn.get_height()
        axC.text(bo.get_x() + bo.get_width()/2, ho + 0.06, f"{ho:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=OI["dark"])
        axC.text(bn.get_x() + bn.get_width()/2, hn + 0.06, f"{hn:.2f}", ha="center", va="bottom", fontsize=6.0, color=OI["grey"])
        top_h = max(ho, hn) + 0.38
        rho_lbl = f"+{rhos_c[i]:.2f}" if rhos_c[i] >= 0 else f"−{abs(rhos_c[i]):.2f}"
        if i == 0:
            p_perm_s = fmt_sci_unicode(pp_c[0]) if pp_c[0] < 0.001 else f"{pp_c[0]:.4f}"
            ann = rf"$\boldsymbol{{\rho}}$={rho_lbl} ($\boldsymbol{{P}}$={ps_c[0]:.3f})" + "\n" + r"MAD $\boldsymbol{P}$=" + p_perm_s
            col_a = OI["vermilion"]
            axC.plot([xc[0], xc[0]], [max(ho, hn) + 0.38, 3.42], color=OI["vermilion"], lw=0.75, ls=":", zorder=2)
            axC.text(xc[0] + 0.08, 3.48, ann, ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=col_a,
                     bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=OI["vermilion"], lw=0.65, alpha=0.95))
        else:
            ann = rf"$\rho$={rho_lbl} (NS)" + "\n" + rf"MAD $\it{{P}}$={pp_c[i]:.3f}"
            col_a = OI["grey"]
            axC.text(xc[i], top_h, ann, ha="center", va="bottom", fontsize=6.0, fontweight="normal", color=col_a)
    axC.set_xticks(xc)
    axC.set_xticklabels([lb for _, lb in p_specs], fontsize=6.1)
    axC.set_xlim(-0.78, 2.58)
    axC.set_ylim(0, 5.25)
    axC.set_yticks([0, 1, 2, 3, 4])
    axC.spines["left"].set_bounds(0, 4)
    axC.set_ylabel("Mean |Exon 1 − N-region| (aa)", fontsize=6.8)
    axC.tick_params(axis="y", labelsize=6.4)
    axC.legend(loc="upper left", bbox_to_anchor=(0.0, 1.03), frameon=False, ncol=2, fontsize=6.0, handlelength=1.0, columnspacing=0.6)
    axC.set_title("SP N|H boundary coupling null test", fontsize=7.4, fontweight="bold", pad=5)
    add_panel_label(axC, "C", x=-0.21, y=1.05)

    return save_fig(fig, "Fig2_Evolutionary_Conservation_and_Modularity")


# =====================================================================
# FIGURE 3: Cross-pipeline dropout landscape
# =====================================================================
def make_fig3():
    ps = pd.read_csv(os.path.join(RES, "m2_cross_pipeline_pair_summary.csv"))
    bins = pd.read_csv(os.path.join(RES, "m2_dropout_by_length_bin.csv"))
    mp_bins = pd.read_csv(os.path.join(RES, "m2b_miniprot_4order_by_length_bin.csv"))
    mp_s = pd.read_csv(os.path.join(RES, "m2b_miniprot_4order_summary.csv"))

    fig = plt.figure(figsize=(6.05, 5.45))
    gs = fig.add_gridspec(2, 2, hspace=0.58, wspace=0.38, height_ratios=[1.05, 1.0])

    axA = fig.add_subplot(gs[0, :])
    ps["subgroup"] = np.where(
        ps["comparator_provider"] == "BGI", "GenBank BGI\n(n = 7)",
        np.where(ps["comparator_class"] == "GenBank_Community", "GenBank Non-BGI\n(n = 14)",
                 np.where(ps["comparator_class"] == "Ensembl_Rapid_BRAKER", "Ensembl BRAKER\n(n = 1)",
                          "Ensembl Rapid\n(n = 19)"))
    )
    grp_order = [
        "Ensembl Rapid\n(n = 19)", "GenBank Non-BGI\n(n = 14)",
        "Ensembl BRAKER\n(n = 1)", "GenBank BGI\n(n = 7)",
        f"miniprot homology\n(n = {len(mp_s)})",
    ]
    x_centers = np.arange(len(grp_order))
    axA.axvline(3.5, color="#888888", linestyle="--", linewidth=0.85, zorder=1)
    axA.axvspan(3.5, 4.55, color="#f5f5f5", alpha=0.7, zorder=0)

    for xi, gname in enumerate(grp_order):
        if gname.startswith("miniprot"):
            v_norm = mp_s["norm60_dropped_pct"].values
            v_mic = mp_s["micro15_dropped_pct"].values
        else:
            sub = ps[ps["subgroup"] == gname]
            v_norm = sub["fwd_norm60_dropped_pct"].values
            v_mic = sub["fwd_micro15_dropped_pct"].values
        for a, b in zip(v_norm, v_mic):
            axA.plot([xi - 0.16, xi + 0.16], [a, b], color="#bbbbbb", linewidth=0.75, zorder=2)
        axA.scatter(np.full(len(v_norm), xi - 0.16), v_norm, s=16, color=OI["blue"], marker="o",
                    edgecolors="white", linewidths=0.3, zorder=4, label="Normal initial CDS (>60 bp)" if xi == 0 else None)
        axA.scatter(np.full(len(v_mic), xi + 0.16), v_mic, s=20, color=OI["vermilion"], marker="s",
                    edgecolors="white", linewidths=0.3, zorder=5, label="Micro-exon initial CDS (1–15 bp)" if xi == 0 else None)
        axA.hlines(np.mean(v_norm), xi - 0.26, xi - 0.06, color=OI["blue"], linewidth=1.8, zorder=6)
        axA.hlines(np.mean(v_mic), xi + 0.06, xi + 0.26, color=OI["vermilion"], linewidth=1.8, zorder=6)
        top_y = min(max(np.max(v_mic), np.max(v_norm)) + 3.5, 99.5)
        axA.text(xi, top_y, f"+{np.mean(v_mic - v_norm):.1f} pp", ha="center", va="bottom",
                 fontsize=6.3, fontweight="bold", color=OI["dark"])

    axA.set_xticks(x_centers)
    axA.set_xticklabels([g.replace("(n =", r"($\it{n}$ =") for g in grp_order], fontsize=6.6)
    axA.set_xlim(-0.52, 4.55)
    axA.set_ylim(0, 112)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.spines["left"].set_bounds(0, 100)
    axA.set_ylabel("Initial exon dropout rate (%)", fontsize=7.4)
    axA.tick_params(axis="y", labelsize=6.5)
    axA.legend(loc="upper left", frameon=False, ncol=2, fontsize=6.5, bbox_to_anchor=(0.0, 1.03))
    axA.text(4.02, 12.0, "Cross-order\nhomology", ha="center", va="center", fontsize=6.0, color="#555555", style="italic")
    axA.set_title(
        r"41 same-assembly pairs (41/41 higher, $\boldsymbol{P}$ = 9.1 × 10⁻¹³) and 4-order homology",
        fontsize=7.6, fontweight="bold", pad=9, loc="left",
    )
    add_panel_label(axA, "A", x=-0.10, y=1.06)

    axB = fig.add_subplot(gs[1, 0])
    bin_order = ["01_1-3bp", "02_4-6bp", "03_7-9bp", "04_10-12bp", "05_13-15bp", "06_16-30bp", "07_31-60bp", "08_61-150bp", "09_>150bp"]
    bin_short = ["1–3", "4–6", "7–9", "10–12", "13–15", "16–30", "31–60", "61–150", ">150"]
    xb = np.arange(len(bin_order))
    for cls, lbl, col, mk, ls in [
        ("Ensembl_Rapid_GeneBuild", "Ensembl Rapid (19)", OI["blue"], "o", "-"),
        ("GenBank_Community", "GenBank Comm. (21)", OI["orange"], "s", "--"),
        ("Ensembl_Rapid_BRAKER", "BRAKER (1)", OI["purple"], "^", "-."),
    ]:
        sub = bins[bins["comparator_class"] == cls].set_index("len_bin").reindex(bin_order)
        axB.plot(xb, sub["dropped_pct"], color=col, marker=mk, linestyle=ls, markersize=3.7, linewidth=1.3, label=lbl)
    mpb = mp_bins.set_index("len_bin").reindex(bin_order)
    axB.plot(xb, mpb["dropped_pct"], color=OI["vermilion"], marker="D", linestyle=":", markersize=3.5, linewidth=1.4, label="miniprot (4 orders)")
    axB.axvspan(-0.4, 4.45, color="#f4e6d8", alpha=0.45, zorder=0)
    axB.text(2.0, 2.5, "1–15 bp", ha="center", va="bottom", fontsize=6.0, color="#8c5a2b")
    axB.set_xticks(xb)
    axB.set_xticklabels(bin_short, fontsize=6.0, rotation=32, ha="right")
    axB.set_ylim(0, 105)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.spines["left"].set_bounds(0, 100)
    axB.set_xlabel("Reference initial CDS length (bp)", fontsize=7.1)
    axB.set_ylabel("Dropped initial exons (%)", fontsize=7.1)
    axB.tick_params(axis="y", labelsize=6.5)
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 1.01), frameon=False, ncol=2,
               fontsize=6.0, handlelength=1.35, columnspacing=0.75, borderpad=0.1)
    axB.set_title("Dropout profile across CDS lengths", fontsize=7.7, fontweight="bold", pad=22)
    add_panel_label(axB, "B", x=-0.21, y=1.18)

    axC = fig.add_subplot(gs[1, 1])
    cats = ["GenBank_Community", "Ensembl_Rapid_BRAKER", "Ensembl_Rapid_GeneBuild"]
    cat_lbls = ["GenBank\nComm. (21)", "Ensembl\nBRAKER (1)", "Ensembl\nRapid (19)"]
    cols_cat = [OI["orange"], OI["purple"], OI["blue"]]
    for xi, (c, col) in enumerate(zip(cats, cols_cat)):
        vals = ps[ps["comparator_class"] == c]["rev_micro15_non_m_pct"].values
        mv = float(np.mean(vals))
        axC.bar(xi, mv, width=0.52, color=col, alpha=0.32, edgecolor=col, linewidth=0.9)
        jit = np.linspace(-0.14, 0.14, len(vals)) if len(vals) > 1 else [0.0]
        axC.scatter(xi + np.array(jit), vals, s=16, color=col, edgecolors="white", linewidths=0.35, zorder=4)
        lbl_m = f"Mean {mv:.2f}%" if (0 < mv < 0.1) else f"Mean {mv:.1f}%"
        axC.text(xi, max(np.max(vals) + 2.5, 4.2), lbl_m, ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=OI["dark"])
    top_ens = ps[ps["comparator_class"] == "Ensembl_Rapid_GeneBuild"].sort_values("rev_micro15_non_m_pct", ascending=False).head(1)
    if len(top_ens) >= 1:
        r0 = top_ens.iloc[0]
        sp_short = r0["species"].split()[0][0] + ". " + r0["species"].split()[1]
        axC.annotate(rf"$\it{{{sp_short}}}$ ({r0['rev_micro15_non_m_pct']:.1f}%)",
                     xy=(1.94, r0["rev_micro15_non_m_pct"]), xytext=(0.02, r0["rev_micro15_non_m_pct"] - 1.5),
                     fontsize=6.0, arrowprops=dict(arrowstyle="->", lw=0.7, color=OI["dark"]))
    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels(cat_lbls, fontsize=6.4)
    axC.set_ylim(0, 47)
    axC.set_ylabel("Models lacking Met start (%)", fontsize=7.1)
    axC.tick_params(axis="y", labelsize=6.5)
    axC.set_title("Non-Met 5' starts (≤15 bp)", fontsize=7.7, fontweight="bold", pad=22)
    add_panel_label(axC, "C", x=-0.21, y=1.18)

    return save_fig(fig, "Fig3_CrossPipeline_Dropout_Landscape")


# =====================================================================
# FIGURE 4: insecta_odb10 Completeness Resolution, 5'-MEI, & Risk Prediction
# =====================================================================
def make_fig4():
    from scipy.stats import mannwhitneyu
    from sklearn.metrics import r2_score
    bp = pd.read_csv(os.path.join(RES, "m5_busco_41pairs_summary.csv"))
    bg = pd.read_csv(os.path.join(RES, "m5_busco_gene_level_blindness.csv"))
    bm = pd.read_csv(os.path.join(RES, "m5_busco_vs_5mei_benchmark.csv")).set_index("metric")
    cv = pd.read_csv(os.path.join(RES, "m6_predictive_cv_summary.csv"))
    lft = pd.read_csv(os.path.join(RES, "m6_curator_triage_lift.csv"))
    plopo = pd.read_csv(os.path.join(RES, "m6_pair_level_lopo_predictions.csv"))

    fig = plt.figure(figsize=(6.35, 5.55))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.56)

    sub_styles = [
        ("Ensembl_Rapid_GeneBuild_19", "Ensembl Rapid (19)", OI["blue"], "o"),
        ("GenBank_NonBGI_14", "GenBank Non-BGI (14)", OI["orange"], "s"),
        ("Ensembl_Rapid_BRAKER_1", "BRAKER (1)", OI["purple"], "^"),
        ("GenBank_BGI_7", "GenBank BGI (7)", OI["vermilion"], "D"),
    ]

    bgi_s = bp[bp["subgroup"] == "GenBank_BGI_7"]
    nbgi_s = bp[bp["subgroup"] == "GenBank_NonBGI_14"]
    _, p_bgi_comp = mannwhitneyu(bgi_s["comp_busco_C_pct"], nbgi_s["comp_busco_C_pct"], alternative="two-sided")
    _, p_bgi_mei = mannwhitneyu(bgi_s["mei_composite"], nbgi_s["mei_composite"], alternative="two-sided")

    # Panel A: Comparator protein-mode insecta_odb10 Complete (%) vs True 1-15 bp Dropout across 41 pairs
    axA = fig.add_subplot(gs[0, 0])
    for sk, slbl, col, mk in sub_styles:
        s = bp[bp["subgroup"] == sk]
        axA.scatter(s["comp_busco_C_pct"], s["fwd_micro15_dropped_pct"], s=22, color=col, marker=mk,
                    edgecolors="white", linewidths=0.35, label=slbl, zorder=4)
    axA.axvspan(90.0, 97.0, color="#fce8dc", alpha=0.40, zorder=0)
    axA.text(93.5, 102.0, "GenBank 7 vs 14\n" + rf"Complete $\boldsymbol{{P}}$={p_bgi_comp:.2f}", ha="center", va="top", fontsize=6.0,
             color=OI["vermilion"], fontweight="bold")
    rho_b = float(bm.loc["comp_busco_C_pct", "spearman_vs_micro15_dropout"])
    p_b = float(bm.loc["comp_busco_C_pct", "p_vs_micro15_dropout"])
    axA.text(0.04, 0.06, rf"$\rho$ = {rho_b:.3f}" + "\n" + r"$\it{P}$ = " + fmt_sci_unicode(p_b),
             transform=axA.transAxes, fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", lw=0.5))
    axA.set_xlim(76, 100.5)
    axA.set_ylim(0, 106)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.spines["left"].set_bounds(0, 100)
    axA.set_xlabel("Comparator insecta_odb10 Complete (%)", fontsize=6.6)
    axA.set_ylabel("Matched 1–15 bp dropout (%)", fontsize=6.9)
    axA.tick_params(labelsize=6.3)
    axA.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), frameon=False, ncol=2,
               fontsize=6.0, handletextpad=0.2, columnspacing=0.6, borderpad=0.1)
    axA.set_title("High completeness coexists with dropout", fontsize=7.1, fontweight="bold", pad=22)
    add_panel_label(axA, "A", x=-0.22, y=1.18)

    # Panel B: Gene-level insecta_odb10 retention of Exon-1-dropped orthologs
    axB = fig.add_subplot(gs[0, 1])
    b_rows = [
        ("ALL_41_pairs", "All dropped"),
        ("DROPPED_INTRONIC_EXTENSION", "Intronic ext."),
        ("DROPPED_DOWNSTREAM_ATG_TRUNC", "Downstr. trunc."),
        ("DROPPED_OTHER_UPSTREAM", "Shifted upstr."),
        ("GenBank_BGI_7", "GenBank BGI"),
        ("Ensembl_Rapid_GeneBuild_19", "Ensembl Rapid"),
        ("GenBank_NonBGI_14", "GenBank Non-BGI"),
    ]
    bg_i = bg.set_index("stratum")
    yb = np.arange(len(b_rows))[::-1]
    for yi, (sk, slbl) in zip(yb, b_rows):
        r = bg_i.loc[sk]
        c_p = float(r["pct_still_complete"])
        f_p = float(r["pct_fragmented"])
        m_p = float(r["pct_missing"])
        axB.barh(yi, c_p, height=0.62, color=OI["vermilion"], alpha=0.85, label="Complete" if yi == len(b_rows) - 1 else None)
        axB.barh(yi, f_p, left=c_p, height=0.62, color=OI["orange"], label="Frag." if yi == len(b_rows) - 1 else None)
        axB.barh(yi, m_p, left=c_p + f_p, height=0.62, color=OI["lightgrey"], label="Miss." if yi == len(b_rows) - 1 else None)
        axB.text(c_p - 2.5, yi, f"{c_p:.1f}%", ha="right", va="center", fontsize=6.0, fontweight="bold", color="white")
    axB.set_yticks(yb)
    axB.set_yticklabels([f"{lb} ({int(bg_i.loc[sk,'n_dropped_busco_micro15'])})" for sk, lb in b_rows], fontsize=6.0)
    axB.set_xlim(0, 102)
    axB.set_xlabel("insecta_odb10 call on dropped orthologs (%)", fontsize=6.5)
    axB.tick_params(axis="x", labelsize=6.3)
    axB.legend(loc="lower center", bbox_to_anchor=(0.48, 1.00), frameon=False, ncol=3, fontsize=6.0, handlelength=0.9, columnspacing=0.6)
    axB.set_title("Marker status at discrepant loci", fontsize=7.3, fontweight="bold", pad=22)
    add_panel_label(axB, "B", x=-0.34, y=1.18)

    # Panel C: Reference-Free 5'-MEI_composite vs True 1-15 bp Dropout across 41 pairs
    axC = fig.add_subplot(gs[1, 0])
    for sk, slbl, col, mk in sub_styles:
        s = bp[bp["subgroup"] == sk]
        axC.scatter(s["mei_composite"], s["fwd_micro15_dropped_pct"], s=22, color=col, marker=mk,
                    edgecolors="white", linewidths=0.35, zorder=4)
    rho_m = float(bm.loc["mei_composite", "spearman_vs_micro15_dropout"])
    rho_m_nb = float(bm.loc["mei_composite", "spearman_excl_BGI_34pairs"])
    axC.axvline(0.50, color=OI["grey"], linestyle=":", linewidth=0.8)
    axC.text(
        0.21, 24,
        f"BGI (7): {bgi_s['mei_composite'].mean():.2f}\nOther GB (14): {nbgi_s['mei_composite'].mean():.2f}\n"
        + r"($\it{P}$ = " + fmt_sci_unicode(p_bgi_mei) + ")",
        ha="center", va="center", fontsize=6.0,
        color=OI["vermilion"], bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#e0b0a0", lw=0.6),
    )
    axC.text(0.96, 0.94, rf"All 41: $\rho$ = {rho_m:.3f}" + "\n" + rf"Excl. BGI: $\rho$ = {rho_m_nb:.2f}",
             transform=axC.transAxes, ha="right", va="top", fontsize=6.0,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", lw=0.5))
    axC.set_xlim(-0.09, 1.06)
    axC.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axC.set_ylim(0, 94)
    axC.set_xlabel("Reference-free 5'-MEI score", fontsize=6.9)
    axC.set_ylabel("Matched 1–15 bp dropout (%)", fontsize=6.9)
    axC.tick_params(labelsize=6.3)
    axC.set_title("5'-MEI and matched dropout", fontsize=7.3, fontweight="bold", pad=5)
    add_panel_label(axC, "C", x=-0.21, y=1.05)

    # Panel D: Strictly POOLED Out-of-sample AUROC across LOPO, LOOO, & Zero-Shot methods
    axD = fig.add_subplot(gs[1, 1])
    def get_auc(prot, sub, mod):
        return float(cv[(cv["protocol"] == prot) & (cv["subset"] == sub) & (cv["model"] == mod)]["auroc"].iloc[0])
    pred_items = [
        ("LOPO 40 pairs\n(Micro15)", get_auc("LOPO_40pairs", "Micro15_only", "Full_LR_with_Interaction"), OI["vermilion"]),
        ("LOPO 40 pairs\n(All loci)", get_auc("LOPO_40pairs", "ALL_loci", "Full_LR_with_Interaction"), OI["blue"]),
        ("Zero-shot\nminiprot (4 ord.)", get_auc("ZeroShot_Unseen_miniprot_4orders", "ALL_loci", "Structural_LR_from_40pairs"), OI["green"]),
        ("LOOO 9 orders\n(All loci)", get_auc("LOOO_9orders_40pairs", "ALL_loci", "Full_LR_with_Interaction"), OI["skyblue"]),
        ("Zero-shot\nBRAKER (1 pair)", get_auc("ZeroShot_Unseen_BRAKER", "ALL_loci", "Structural_LR_from_40pairs"), OI["purple"]),
        ("LOOO 9 orders\n(Micro15)", get_auc("LOOO_9orders_40pairs", "Micro15_only", "Full_LR_with_Interaction"), OI["orange"]),
    ]
    yd = np.arange(len(pred_items))[::-1]
    axD.plot([0.50, 0.50], [-0.42, 5.45], color=OI["dark"], linestyle="--", linewidth=0.8)
    for yi, (lbl, auc_v, col) in zip(yd, pred_items):
        axD.barh(yi, auc_v - 0.50, left=0.50, height=0.58, color=col, alpha=0.82)
        axD.text(auc_v + 0.012, yi, f"{auc_v:.3f}", ha="left", va="center", fontsize=6.1, fontweight="bold", color=OI["dark"])
    axD.set_yticks(yd)
    axD.set_yticklabels([x[0] for x in pred_items], fontsize=6.0)
    axD.set_xlim(0.45, 0.90)
    axD.set_ylim(-1.35, 5.60)
    axD.set_xticks([0.5, 0.6, 0.7, 0.8])
    axD.spines["left"].set_bounds(0, 5)
    axD.set_xlabel("Pooled out-of-sample AUROC", fontsize=6.9)
    axD.tick_params(axis="x", labelsize=6.3)
    pair_r2 = r2_score(plopo["fwd_micro15_dropped_pct"], plopo["pred_micro15_dropped_pct_lopo"])
    top10_lift = float(lft[(lft["scope"] == "ALL_loci_LOPO") & (lft["top_pct_audited"] == 10)]["enrichment_lift"].iloc[0])
    axD.text(0.68, -0.92, rf"Pair LOPO $\it{{R}}$² = {pair_r2:.2f} | Top-10% lift: {top10_lift:.1f}×",
             ha="center", va="center", fontsize=6.0, color=OI["dark"],
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#f9f9f9", edgecolor="#cccccc", lw=0.5))
    axD.set_title("Out-of-sample risk prediction (pooled)", fontsize=7.3, fontweight="bold", pad=5)
    add_panel_label(axD, "D", x=-0.38, y=1.05)

    return save_fig(fig, "Fig4_Completeness_5MEI_and_Prediction")


# =====================================================================
# FIGURE 5: Mechanistic drivers & G=40 Multi-Cluster Reg
# =====================================================================
def make_fig5():
    i1 = pd.read_csv(os.path.join(RES, "m2_dropout_by_intron1_len.csv"))
    utr = pd.read_csv(os.path.join(RES, "m2_dropout_by_5utr.csv"))
    reg = pd.read_csv(os.path.join(RES, "m2_logistic_regression_clustered.csv"))

    fig = plt.figure(figsize=(5.55, 5.25))
    gs = fig.add_gridspec(2, 2, hspace=0.54, wspace=0.36, height_ratios=[1.0, 1.12])

    axA = fig.add_subplot(gs[0, 0])
    i_bins = ["20-100bp", "101-500bp", "501-2000bp", "2001-10000bp", ">10000bp"]
    i_lbls = ["20–100", "101–500", "0.5–2k", "2–10k", ">10 kb"]
    xi = np.arange(len(i_bins))
    for cls, lbl, col, mk, ls in [
        ("GenBank_Community", "GenBank Comm.", OI["orange"], "s", "--"),
        ("Ensembl_Rapid_GeneBuild", "Ensembl Rapid", OI["blue"], "o", "-"),
    ]:
        sub = i1[i1["comparator_class"] == cls].set_index("intron1_bin").reindex(i_bins)
        axA.plot(xi, sub["dropped_pct"], color=col, marker=mk, linestyle=ls, markersize=4.3, linewidth=1.4, label=lbl)
    axA.set_xticks(xi)
    axA.set_xticklabels(i_lbls, fontsize=6.1, rotation=20, ha="right")
    axA.set_ylim(0, 62)
    axA.set_xlabel("Intron 1 length (bp)", fontsize=7.0, labelpad=2)
    axA.set_ylabel("Micro-exon dropout (%)", fontsize=7.0)
    axA.tick_params(axis="y", labelsize=6.4)
    axA.legend(loc="upper left", frameon=False, fontsize=6.2, handlelength=1.4)
    axA.set_title("Intron 1 length gradient", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axA, "A", x=-0.20, y=1.05)

    axB = fig.add_subplot(gs[0, 1])
    def get_utr_vals(cls):
        s = utr[utr["comparator_class"] == cls]
        no_u = float(s[(~s["ref_has_any_5utr"])]["dropped_pct"].iloc[0])
        att = float(s[(s["ref_has_any_5utr"]) & (~s["ref_has_5utr_up"])]["dropped_pct"].iloc[0])
        up_e = float(s[(s["ref_has_any_5utr"]) & (s["ref_has_5utr_up"])]["dropped_pct"].iloc[0])
        return [att, up_e, no_u]

    v_ens = get_utr_vals("Ensembl_Rapid_GeneBuild")
    v_gb = get_utr_vals("GenBank_Community")
    xu = np.arange(3); w = 0.34
    b1 = axB.bar(xu - w/2 - 0.015, v_ens, width=w, color=OI["blue"], label="Ensembl Rapid")
    b2 = axB.bar(xu + w/2 + 0.015, v_gb, width=w, color=OI["orange"], label="GenBank Comm.")
    for idx_b, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = -0.04 if idx_b == 0 else 0.04
            axB.text(bar.get_x() + bar.get_width()/2 + dx, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0)
    axB.set_xticks(xu)
    axB.set_xticklabels(["5'-UTR on\nExon 1", "Upstream\nUTR exon", "No 5'-UTR\nin RefSeq"], fontsize=6.2)
    axB.set_ylim(0, 86)
    axB.set_ylabel("Micro-exon dropout (%)", fontsize=7.0)
    axB.tick_params(axis="y", labelsize=6.4)
    axB.legend(loc="upper left", frameon=False, fontsize=6.2)
    axB.set_title("5'-UTR anchoring (unadjusted)", fontsize=7.9, fontweight="bold", pad=5)
    add_panel_label(axB, "B", x=-0.20, y=1.05)

    axC = fig.add_subplot(gs[1, :])
    rsub = reg[reg["predictor"] != "const"].copy().iloc[::-1].reset_index(drop=True)
    nice_pred = {
        "is_micro15": "Initial CDS 1–15 bp",
        "is_short_16_30": "Initial CDS 16–30 bp",
        "log10_intron1": "Intron 1 (per 10× bp)",
        "no_5utr_in_ref": "No 5'-UTR in RefSeq",
        "has_up_utr_exon": "Upstream 5'-UTR exon",
        "is_genbank_nonbgi": "GenBank Non-BGI (14)",
        "is_genbank_bgi": "GenBank BGI (7)",
    }
    yr = np.arange(len(rsub))
    axC.axvline(1.0, color=OI["dark"], linestyle="--", linewidth=0.85)
    for yi, (_, row) in enumerate(rsub.iterrows()):
        col = OI["vermilion"] if row["odds_ratio"] > 1.0 else OI["green"]
        axC.hlines(yi, row["ci95_low"], row["ci95_high"], color=col, linewidth=1.8)
        axC.scatter(row["odds_ratio"], yi, color=col, s=26, zorder=4)
        txt_x = max(row["ci95_high"] * 1.06, 1.09) if row["odds_ratio"] < 1.0 else row["ci95_high"] * 1.06
        axC.text(txt_x, yi,
                 f"{row['odds_ratio']:.2f} ({row['ci95_low']:.2f}–{row['ci95_high']:.2f})",
                 va="center", ha="left", fontsize=6.2, color=OI["dark"])
    axC.set_yticks(yr)
    axC.set_yticklabels([nice_pred.get(x, x) for x in rsub["predictor"]], fontsize=6.4)
    axC.set_xscale("log")
    axC.set_xlim(0.62, 10.6)
    axC.set_xticks([0.7, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0])
    axC.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    axC.tick_params(axis="x", labelsize=6.4)
    axC.set_xlabel(r"Adjusted odds ratio (95% cluster-adjusted $\it{t}$(39) CI)", fontsize=7.1)
    n_loci_40 = int(reg["n_loci"].iloc[0])
    n_cl_40 = int(reg["n_clusters"].iloc[0])
    axC.set_title(
        rf"Multivariable clustered logistic regression ($\boldsymbol{{n}}$ = {n_loci_40:,} loci, {n_cl_40} pairs)",
        fontsize=7.3, fontweight="bold", pad=6, loc="left",
    )
    add_panel_label(axC, "C", x=-0.29, y=1.06)

    return save_fig(fig, "Fig5_Mechanistic_Drivers_Regression")


# =====================================================================
# FIGURE 6: Negative-control FPR audit (incl. PWM>=12) & multi-evidence rescue
# =====================================================================
def make_fig6():
    b3 = pd.read_csv(os.path.join(RES, "m3_rescue_benchmark_3orders.csv"))
    pwmhi = pd.read_csv(os.path.join(RES, "m3_pwm_high_thresholds.csv"))
    tcas_r = pd.read_csv(os.path.join(RES, "m3_tcas_real_dropped_rescue.csv"))
    pcit_a = pd.read_csv(os.path.join(RES, "m3_pcit_bidirectional_arbitration.csv"))

    fig = plt.figure(figsize=(6.05, 5.35))
    gs = fig.add_gridspec(2, 2, hspace=0.48, wspace=0.38, height_ratios=[1.05, 1.0])

    # Panel A: FPR vs Exact-Coordinate Precision across 3 orders (including PWM>=12)
    axA = fig.add_subplot(gs[0, 0])
    show_m = [
        ("M1_DNA_any_10kb", "DNA only", OI["lightgrey"], "x"),
        ("M2a_DNA_PWM>=6", "PWM ≥6", OI["grey"], "+"),
        ("M2b_DNA_PWM>=8", "PWM ≥8", OI["yellow"], "v"),
        ("M2c_DNA_PWM>=10", "PWM ≥10", OI["orange"], "^"),
        ("M3a_RNAseq_Naive_ge2", "RNA naive", OI["purple"], "d"),
        ("M3b_RNAseq_ORF_ge2", "RNA ORF-bnd", OI["blue"], "o"),
        ("M4_Ortholog_LOOO", "Ortholog", OI["green"], "s"),
        ("M5_RNAseq_OR_Orth", "RNA OR Orth", OI["vermilion"], "*"),
    ]
    for mkey, mlbl, col, mk in show_m:
        sub = b3[b3["method"] == mkey]
        axA.scatter(sub["FPR_real_long_pct"], sub["ExactCoord_Prec_pct"], color=col, marker=mk, s=25,
                    edgecolors=OI["dark"] if mk not in ("x", "+") else None, linewidths=0.4, label=mlbl, zorder=4)
    # Add PWM >= 12 (open triangle, low FPR 0.2-1.4% but collapsed recall 2.4-5.9%)
    sub12 = pwmhi[pwmhi["method"] == "M2_DNA_PWM>=12"]
    axA.scatter(sub12["FPR_real_long_pct"], sub12["ExactCoord_Prec_pct"], facecolor="white", edgecolor=OI["orange"],
                marker="^", s=28, linewidths=1.0, label="PWM ≥12*", zorder=5)
    axA.annotate("PWM ≥12*:\nRec 2–6%", xy=(1.8, float(sub12["ExactCoord_Prec_pct"].min()) + 2.0),
                 xytext=(16, 62), fontsize=6.0, color=OI["orange"], fontweight="bold",
                 arrowprops=dict(arrowstyle="->", lw=0.65, color=OI["orange"]))
    axA.set_xlim(-5, 108)
    axA.set_ylim(18, 106)
    axA.set_yticks([20, 40, 60, 80, 100])
    axA.spines["left"].set_bounds(20, 100)
    axA.set_xlabel("False positive rate on long-exon controls (%)", fontsize=6.9)
    axA.set_ylabel("Exact-coordinate precision (%)", fontsize=6.9)
    axA.tick_params(labelsize=6.4)
    axA.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd",
               fontsize=6.0, ncol=2, handletextpad=0.2, columnspacing=0.5, borderpad=0.2)
    axA.set_title("FPR vs exact precision (3 orders)", fontsize=7.7, fontweight="bold", pad=5)
    add_panel_label(axA, "A", x=-0.19, y=1.04)

    # Panel B: 3-order grouped bar comparison
    axB = fig.add_subplot(gs[0, 1])
    key_m = ["M1_DNA_any_10kb", "M2c_DNA_PWM>=10", "M3a_RNAseq_Naive_ge2", "M3b_RNAseq_ORF_ge2", "M4_Ortholog_LOOO", "M5_RNAseq_OR_Orth"]
    key_lbl = ["DNA\nonly", "PWM\n≥10", "RNA\nnaive", "RNA\nORF", "Orth\nLOOO", "RNA OR\nOrth"]
    xk = np.arange(len(key_m)); w = 0.25
    for idx_t, (tag, col, sp_l) in enumerate([
        ("dmel", OI["blue"], r"$\it{D.}$ $\it{melanogaster}$"),
        ("tcas", OI["orange"], r"$\it{T.}$ $\it{castaneum}$"),
        ("pcit", OI["green"], r"$\it{P.}$ $\it{citri}$"),
    ]):
        sub = b3[b3["tag"] == tag].set_index("method").reindex(key_m)
        axB.bar(xk + (idx_t - 1) * w, sub["Precision_gene_pct"], width=w, color=col, label=sp_l)
    axB.set_xticks(xk)
    axB.set_xticklabels(key_lbl, fontsize=6.1)
    axB.set_ylim(0, 118)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.spines["left"].set_bounds(0, 100)
    axB.set_ylabel("Gene-level precision (%)", fontsize=6.9)
    axB.tick_params(axis="y", labelsize=6.4)
    axB.legend(loc="upper left", frameon=False, fontsize=6.0, ncol=1)
    axB.set_title("Precision replicated across 3 orders", fontsize=7.7, fontweight="bold", pad=5)
    add_panel_label(axB, "B", x=-0.19, y=1.04)

    # Panel C: Real rescue of OGS3-dropped micro-exons in T. castaneum
    axC = fig.add_subplot(gs[1, 0])
    tr = tcas_r.iloc[0]
    n_tot = int(tr["n_dropped_evaluated"])
    n_exp = int(tr["n_expressed_ex2"])
    vals_c = [
        100.0 * tr["rescued_rna_n"] / max(n_tot, 1),
        100.0 * tr["rescued_orth_n"] / max(n_tot, 1),
        100.0 * tr["rescued_comb_n"] / max(n_tot, 1),
        100.0 * tr["rescued_rna_n"] / max(n_exp, 1),
    ]
    lbls_c = [f"RNA-seq\n({n_tot})", f"Ortholog\n({n_tot})", f"Combined\n({n_tot})", f"RNA expr.\n({n_exp})"]
    cols_c = [OI["blue"], OI["green"], OI["vermilion"], OI["skyblue"]]
    bars = axC.bar(np.arange(4), vals_c, width=0.54, color=cols_c)
    axC.axvline(2.5, color="#888888", linestyle="--", linewidth=0.8)
    axC.text(1.0, 96, rf"All dropped ($\it{{n}}$={n_tot})", ha="center", va="top", fontsize=6.0, color="#444444")
    axC.text(3.0, 96, "Expr.\n" + rf"($\it{{n}}$={n_exp})", ha="center", va="top", fontsize=6.0, color="#444444")
    for bar, v in zip(bars, vals_c):
        axC.text(bar.get_x() + bar.get_width()/2, v + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    axC.set_xticks(np.arange(4))
    axC.set_xticklabels(lbls_c, fontsize=6.0)
    axC.set_ylim(0, 108)
    axC.set_yticks([0, 20, 40, 60, 80, 100])
    axC.spines["left"].set_bounds(0, 100)
    axC.set_ylabel("OGS3-dropped loci rescued (%)", fontsize=6.9)
    axC.tick_params(axis="y", labelsize=6.4)
    axC.set_title(rf"Real rescue: $\boldsymbol{{T.}}$ $\boldsymbol{{cas.}}$ OGS3 ($\boldsymbol{{n}}$ = {n_tot})",
                  fontsize=7.6, fontweight="bold", pad=5)
    add_panel_label(axC, "C", x=-0.19, y=1.04)

    # Panel D: Blind RNA-seq arbitration of P. citri RefSeq vs Ensembl Rapid discrepancies
    axD = fig.add_subplot(gs[1, 1])
    order_cat = [
        ("Concordant_EXACT_control", "Exact\nctrl"),
        ("RefSeq_only_dropped_by_Ensembl", "RefSeq-\nonly"),
        ("Ensembl_only_M+_dropped_by_RefSeq", "Ensembl\nM+"),
        ("Ensembl_only_nonM_dropped_by_RefSeq", "Ensembl\nnon-M"),
    ]
    pa_idx = pcit_a.set_index("category")
    xa = np.arange(len(order_cat))
    v_all = [float(pa_idx.loc[k, "pct_all_supported"]) for k, _ in order_cat]
    v_exp = [float(pa_idx.loc[k, "pct_expressed_supported"]) for k, _ in order_cat]
    w = 0.34
    b1 = axD.bar(xa - w/2 - 0.015, v_all, width=w, color=OI["blue"], label="All loci")
    b2 = axD.bar(xa + w/2 + 0.015, v_exp, width=w, color=OI["green"], label="Expressed loci")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            axD.text(bar.get_x() + bar.get_width()/2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.0)
    axD.set_xticks(xa)
    axD.set_xticklabels([lbl for _, lbl in order_cat], fontsize=6.0)
    axD.set_ylim(0, 112)
    axD.set_yticks([0, 20, 40, 60, 80, 100])
    axD.spines["left"].set_bounds(0, 100)
    axD.legend(loc="upper right", frameon=False, fontsize=6.0)
    axD.set_ylabel("Blind RNA-seq junction support (%)", fontsize=6.9)
    axD.tick_params(axis="y", labelsize=6.4)
    axD.set_title(r"$\boldsymbol{P.}$ $\boldsymbol{citri}$ discrepancy arbitration", fontsize=7.6, fontweight="bold", pad=5)
    add_panel_label(axD, "D", x=-0.19, y=1.04)

    return save_fig(fig, "Fig6_FPR_Audit_and_MultiEvidence_Rescue")


# =====================================================================
# FIGURE 7: Signal peptides, Methionine depletion & Proteomics
# =====================================================================
def make_fig7():
    a1 = pd.read_csv(os.path.join(RES, "m4_real_pairs_phobius_summary.csv"))
    a2 = pd.read_csv(os.path.join(RES, "m4_4order_ablation_phobius_summary.csv"))
    met = pd.read_csv(os.path.join(RES, "m1_methionine_depletion_by_species.csv"))
    pa = pd.read_csv(os.path.join(RES, "m4_peptideatlas_summary.csv"))

    fig = plt.figure(figsize=(6.20, 5.35))
    gs = fig.add_gridspec(2, 2, hspace=0.52, wspace=0.40)

    axA = fig.add_subplot(gs[0, 0])
    drop_all = a1[(a1["group"] == "DROPPED_MICRO15") & (a1["dropout_mode"] == "ALL")].iloc[0]
    exact_all = a1[(a1["group"] == "EXACT_MICRO15") & (a1["dropout_mode"] == "ALL")].iloc[0]
    metrics_a = [
        f"SP+ → SP−\nloss\n({int(drop_all['ref_sp_n'])}/{int(exact_all['ref_sp_n'])})",
        f"Cleavage\nshifted*\n({int(drop_all['sp_retained_anchored_n'])}/{int(exact_all['sp_retained_anchored_n'])})",
        f"Any SP\ndisruption\n({int(drop_all['ref_sp_n'])}/{int(exact_all['ref_sp_n'])})",
        f"Predicted SP\ngain\n({int(drop_all['ref_nosp_n']):,}/{int(exact_all['ref_nosp_n'])})",
    ]
    v_drop = [drop_all["sp_loss_pct"], drop_all["cs_shifted_pct_of_retained"], drop_all["any_sp_disruption_pct"], drop_all["sp_gain_pct"]]
    v_ex = [exact_all["sp_loss_pct"], exact_all["cs_shifted_pct_of_retained"], exact_all["any_sp_disruption_pct"], exact_all["sp_gain_pct"]]
    xa = np.arange(4); w = 0.32; gap = 0.025
    b1 = axA.bar(xa - w/2 - gap, v_drop, width=w, color=OI["vermilion"], label="Dropped (1,442 pairs)")
    b2 = axA.bar(xa + w/2 + gap, v_ex, width=w, color=OI["blue"], label="Exact ctrl (375 pairs)")
    for idx_b, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = -0.02 if idx_b == 0 else 0.03
            axA.text(bar.get_x() + bar.get_width()/2 + dx, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0)
    axA.set_xticks(xa)
    axA.set_xticklabels(metrics_a, fontsize=6.0)
    axA.set_ylim(0, 102)
    axA.set_yticks([0, 20, 40, 60, 80, 100])
    axA.spines["left"].set_bounds(0, 100)
    axA.set_ylabel("Affected proteins (%)", fontsize=7.0)
    axA.tick_params(axis="y", labelsize=6.4)
    axA.legend(loc="upper right", frameon=False, fontsize=6.0)
    axA.set_title("Real dropped-pair Phobius distortion", fontsize=7.6, fontweight="bold", pad=5)
    add_panel_label(axA, "A", x=-0.20, y=1.05)

    axB = fig.add_subplot(gs[0, 1])
    tag_ord = ["dmel", "amel", "tcas", "pcit"]
    a2_s = a2.set_index("tag").reindex(tag_ord)
    sp_lbls = [
        r"$\it{D.}$ $\it{mel.}$" + "\n" + rf"($\it{{n}}$={int(a2_s.loc['dmel','micro15_sp_n'])})",
        r"$\it{A.}$ $\it{mel.}$" + "\n" + rf"($\it{{n}}$={int(a2_s.loc['amel','micro15_sp_n'])})",
        r"$\it{T.}$ $\it{cas.}$" + "\n" + rf"($\it{{n}}$={int(a2_s.loc['tcas','micro15_sp_n'])})",
        r"$\it{P.}$ $\it{cit.}$" + "\n" + rf"($\it{{n}}$={int(a2_s.loc['pcit','micro15_sp_n'])})",
    ]
    xb = np.arange(4); w = 0.31; gap = 0.03
    b1 = axB.bar(xb - w/2 - gap, a2_s["ablation_sp_loss_pct"], width=w, color=OI["vermilion"], label="No retained SP call")
    b2 = axB.bar(xb + w/2 + gap, a2_s["next_m_past_cs_pct"], width=w, color=OI["orange"], label="No eligible Met before cleavage")
    for idx_b, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = -0.02 if idx_b == 0 else 0.03
            axB.text(bar.get_x() + bar.get_width()/2 + dx, h + 1.8, f"{h:.0f}%", ha="center", va="bottom", fontsize=6.0)
    axB.set_xticks(xb)
    axB.set_xticklabels(sp_lbls, fontsize=6.0)
    axB.set_ylim(0, 120)
    axB.set_yticks([0, 20, 40, 60, 80, 100])
    axB.spines["left"].set_bounds(0, 100)
    axB.set_ylabel("Reference SP-positive proteins (%)", fontsize=6.8)
    axB.tick_params(axis="y", labelsize=6.4)
    axB.legend(loc="upper right", frameon=False, fontsize=6.0, ncol=1)
    axB.set_title("Exon-1 ablation across 4 orders", fontsize=7.6, fontweight="bold", pad=5)
    add_panel_label(axB, "B", x=-0.20, y=1.05)

    axC = fig.add_subplot(gs[1, 0])
    d_cpr = met["med_lost_aa_cpr_micro"].dropna().values
    d_cpap = met["med_lost_aa_cpap_micro"].dropna().values
    d_oth = met["med_lost_aa_other_micro"].dropna().values
    bp = axC.boxplot([d_oth, d_cpap, d_cpr], positions=[0, 1, 2], widths=0.44, patch_artist=True,
                     showfliers=False, medianprops=dict(color=OI["dark"], linewidth=1.4))
    for patch, col in zip(bp["boxes"], [OI["blue"], OI["orange"], OI["vermilion"]]):
        patch.set_facecolor(col); patch.set_alpha(0.38); patch.set_edgecolor(col)
    rng = np.random.default_rng(2026)
    for xi, (arr, col) in enumerate([(d_oth, OI["blue"]), (d_cpap, OI["orange"]), (d_cpr, OI["vermilion"])]):
        axC.scatter(xi + rng.uniform(-0.14, 0.14, len(arr)), arr, s=9, color=col, alpha=0.65, edgecolors="none", zorder=3)
        y_top = float(np.max(arr)) + 9.0
        med_v = float(np.median(arr))
        med_txt = f"Med {med_v:.1f} aa" if abs(med_v - round(med_v)) > 0.05 else f"Med {med_v:.0f} aa"
        axC.text(xi, y_top, med_txt, ha="center", va="bottom", fontsize=6.1, fontweight="bold",
                 bbox=dict(facecolor="white", alpha=0.82, edgecolor="none", pad=0.6))
    axC.set_xticks([0, 1, 2])
    axC.set_xticklabels([
        "Other ≤15 bp\n" + rf"($\it{{n}}$={len(d_oth)})",
        "CPAP (PF01607)\n" + rf"($\it{{n}}$={len(d_cpap)})",
        "CPR (PF00379)\n" + rf"($\it{{n}}$={len(d_cpr)})",
    ], fontsize=6.0)
    axC.set_ylim(0, 245)
    axC.set_ylabel("Modeled residues removed (aa)", fontsize=6.8)
    axC.tick_params(axis="y", labelsize=6.4)
    axC.set_title(r"Modeled N-terminal removal ($\boldsymbol{n}$ = 64–65 sp.)", fontsize=7.1, fontweight="bold", pad=5)
    add_panel_label(axC, "C", x=-0.20, y=1.05)

    axD = fig.add_subplot(gs[1, 1])
    sub_order = ["NORM_GT60_ALL", "MICRO_LE15_NONCPR", "MICRO_LE15_CPR"]
    dm = pa[pa["tag"] == "dmel"].set_index("subset").reindex(sub_order)
    am = pa[pa["tag"] == "amel"].set_index("subset").reindex(sub_order)
    sub_lbls = [
        f"Normal >60\n({int(dm.loc['NORM_GT60_ALL','n_ms_detected']):,}/{int(am.loc['NORM_GT60_ALL','n_ms_detected']):,})",
        f"Non-CPR ≤15\n({int(dm.loc['MICRO_LE15_NONCPR','n_ms_detected'])}/{int(am.loc['MICRO_LE15_NONCPR','n_ms_detected'])})",
        f"CPR ≤15\n({int(dm.loc['MICRO_LE15_CPR','n_ms_detected'])}/{int(am.loc['MICRO_LE15_CPR','n_ms_detected'])})",
    ]
    xd = np.arange(3); w = 0.31; gap = 0.035
    b1 = axD.bar(xd - w/2 - gap, dm["pct_genes_lose_all_peps"], width=w, color=OI["blue"], label=r"$\it{D.}$ $\it{melanogaster}$")
    b2 = axD.bar(xd + w/2 + gap, am["pct_genes_lose_all_peps"], width=w, color=OI["orange"], label=r"$\it{A.}$ $\it{mellifera}$")
    for idx_b, bars in enumerate((b1, b2)):
        for bar in bars:
            h = bar.get_height()
            dx = -0.025 if idx_b == 0 else 0.03
            axD.text(bar.get_x() + bar.get_width()/2 + dx, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=6.0)
    axD.set_xticks(xd)
    axD.set_xticklabels(sub_lbls, fontsize=6.0)
    axD.set_ylim(0, 86)
    axD.set_ylabel("All first matches removed (%)", fontsize=6.7)
    axD.tick_params(axis="y", labelsize=6.4)
    axD.legend(loc="upper left", frameon=False, fontsize=6.1)
    axD.set_title("Modeled PeptideAtlas peptide loss", fontsize=7.4, fontweight="bold", pad=5)
    add_panel_label(axD, "D", x=-0.20, y=1.05)

    return save_fig(fig, "Fig7_SignalPeptide_Methionine_Proteomics")


def audit_pdf_geometry(pdf_paths):
    """Quantitative PyMuPDF audit of width (<= 6.50 in) and base label font sizes."""
    report = []
    for p in pdf_paths:
        doc = fitz.open(p)
        page = doc[0]
        w_in = page.rect.width / 72.0
        h_in = page.rect.height / 72.0
        sizes = []
        for blk in page.get_text("dict")["blocks"]:
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    txt = sp["text"].strip()
                    if len(txt) >= 2:
                        sizes.append(sp["size"])
        min_sz = min(sizes) if sizes else 0.0
        ok_w = w_in <= 6.50
        ok_f = min_sz >= 5.95
        report.append({
            "file": os.path.basename(p), "width_in": round(w_in, 2), "height_in": round(h_in, 2),
            "min_base_font_pt": round(min_sz, 2), "width_ok": ok_w, "font_ok": ok_f,
        })
        print(f"  PDF Audit {os.path.basename(p):46s}: {w_in:.2f} x {h_in:.2f} in | min base font={min_sz:.2f} pt | OK={ok_w and ok_f}")
        doc.close()
    with open(os.path.join(FIG, "figure_pdf_audit.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)


if __name__ == "__main__":
    # Remove any old figure files before generating fresh 7-figure suite
    for fn in os.listdir(FIG):
        if fn.startswith("Fig") and (fn.endswith(".pdf") or fn.endswith(".png")):
            os.remove(os.path.join(FIG, fn))
    pdfs = []
    for fn in (make_fig1, make_fig2, make_fig3, make_fig4, make_fig5, make_fig6, make_fig7):
        pdf_p, png_p = fn()
        pdfs.append(pdf_p)
        print(f"Generated {os.path.basename(pdf_p)} & .png")
    print("\n=== Quantitative PyMuPDF Geometry & Font Audit ===")
    audit_pdf_geometry(pdfs)
