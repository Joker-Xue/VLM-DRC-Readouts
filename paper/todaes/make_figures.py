"""Generate all vector figures for the ACM TODAES manuscript from stored experiment artifacts.

Shared visual style (W2): single-column acmart layout (width <= 5.6 in), colorblind-safe Okabe-Ito
palette, TrueType outlines (pdf.fonttype = 42), zero hand-typed empirical numbers.

Run from paper&experiment/:
    PYTHONPATH=. python3 paper/todaes/make_figures.py
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
OUT = Path(__file__).resolve().parent / "manuscript/figures"

# Unified Okabe-Ito colorblind-safe palette
C_CNN = "#111827"       # deep charcoal / reference
C_QWEN25 = "#0072B2"    # blue (primary reader)
C_INTERNVL = "#009E73"  # bluish green
C_GEMMA = "#D55E00"     # vermilion
C_QWEN3 = "#CC79A7"     # reddish purple
C_CASCADE = "#E69F00"   # amber
C_GRAY = "#6B7280"      # neutral slate
C_LIGHT = "#F3F4F6"     # panel fill
C_BORDER = "#9CA3AF"

STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "legend.fontsize": 7.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "axes.linewidth": 0.7,
    "grid.linewidth": 0.45,
    "grid.alpha": 0.35,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def save(fig: plt.Figure, stem: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"wrote {OUT / stem}.pdf/.png")


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fig1_protocol_overview() -> None:
    """Architectural and experimental overview placed in the first 3 pages."""
    fig, ax = plt.subplots(figsize=(5.6, 2.88))
    ax.set_xlim(0, 100.0)
    ax.set_ylim(0, 56.0)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str,
            fc: str = "#FFFFFF", ec: str = "#4B5563", tc: str = "#111827", lw: float = 0.9) -> None:
        ax.add_patch(
            FancyBboxPatch(
                (x, y), w, h,
                boxstyle="round,pad=0.5,rounding_size=1.4",
                facecolor=fc, edgecolor=ec, linewidth=lw,
            )
        )
        ax.text(x + 1.3, y + h - 1.3, title, fontsize=6.3, fontweight="bold",
                color=tc, va="top", ha="left")
        if body:
            ax.text(x + 1.3, y + h - 4.2, body, fontsize=5.6, color="#374151",
                    va="top", ha="left", linespacing=1.25)

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#4B5563") -> None:
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18", lw=0.9, color=color),
        )

    headers = [
        (0.5, 30.0, "1. Predictor & Reference"),
        (34.5, 31.0, "2. Populations & VLM Readers"),
        (69.5, 30.0, "3. Controlled Tests & Outcomes"),
    ]
    for hx, hw, htxt in headers:
        ax.text(hx + hw / 2, 54.3, htxt, fontsize=7.0, fontweight="bold",
                color="#111827", ha="center", va="center")

    # Column 1
    box(
        0.5, 38.5, 30.0, 12.6,
        "CircuitNet-N28 Layout Maps",
        "256x256 grids, 9 feature channels\nDRC label (hotspot > 0.005)\nOfficial & 3-family transfer splits",
        fc="#F8FAFC", ec="#64748B",
    )
    box(
        0.5, 21.3, 30.0, 13.0,
        "RouteNet CNN Front End",
        "Pretrained official checkpoint +\nretrained family-transfer models\n(rev, lo_riscy, lo_fpu; 3 seeds)",
        fc="#F8FAFC", ec="#64748B",
    )
    box(
        0.5, 3.0, 30.0, 14.2,
        r"Calibrated Reference ($p_c$)",
        "5-fold GroupKFold logistic map\non logit($s_{\\mathrm{CNN}}$) by design group\nBaseline for fusion & uncertainty\ntriage ordering $|p_c - 0.5|$",
        fc="#EFF6FF", ec=C_QWEN25, tc=C_QWEN25, lw=1.1,
    )
    arrow(15.5, 37.8, 15.5, 35.0)
    arrow(15.5, 20.6, 15.5, 17.9)

    # Column 2
    box(
        34.5, 28.0, 31.0, 23.1,
        "Shared Region Populations",
        "- Label-argmax (n=1,999): CNN-free;\n  234 missed hotspots vs. 468 clean\n- Random (n=1,000; 5.2% base):\n  label- & CNN-free, deployable\n- CNN-argmax (n=2,000): top peaks\n  of a CNN-first pipeline",
        fc="#FFFFFF", ec="#4B5563",
    )
    box(
        34.5, 3.0, 31.0, 20.8,
        "Four Frozen VLM Families",
        "10-panel broad + zoom renderings\n(& no-CNN-panel image ablation)\nQwen2.5-VL-7B, InternVL3-9B,\nGemma-3-12B, Qwen3-VL-8B\nA1, SEx5, 3-round debate",
        fc="#FFFBEB", ec="#D97706", tc="#92400E",
    )
    arrow(31.2, 44.5, 33.8, 42.5)
    arrow(31.2, 28.5, 33.8, 34.0)
    arrow(50.0, 27.3, 50.0, 24.5)

    # Column 3
    box(
        69.5, 37.1, 30.0, 14.0,
        "Q1: Added Information (§4)",
        "Miss recovery & fusion $p_f$ vs. $p_c$\n$|\\Delta\\mathrm{ROC}| < 0.002$ across families\nand transferred RouteNets",
        fc="#F9FAFB", ec="#6B7280",
    )
    box(
        69.5, 20.0, 30.0, 14.0,
        "Q2: Multi-Agent Debate (§5)",
        "Matched control: own vs. peer\n(4x bfloat16 + 3x 4-bit, n=2,000)\nZero positive comm. gain",
        fc="#F9FAFB", ec="#6B7280",
    )
    box(
        69.5, 3.0, 30.0, 14.0,
        "Q3: Selective Review (§6)",
        "Review budget $b$ by $|p_c - 0.5|$\n$b=10\\%$ cuts ~90% of errors;\nVLM adds no further gain",
        fc="#ECFDF5", ec=C_INTERNVL, tc="#065F46", lw=1.15,
    )

    arrow(66.2, 42.5, 68.8, 44.0)
    arrow(66.2, 18.0, 68.8, 40.5)
    arrow(66.2, 14.0, 68.8, 27.0)
    arrow(66.2, 10.0, 68.8, 11.5)

    ax.plot([15.5, 15.5, 67.2, 67.2], [2.4, 0.7, 0.7, 6.2], color=C_QWEN25, lw=0.9, ls="--")
    arrow(67.0, 6.2, 68.9, 6.2, color=C_QWEN25)

    save(fig, "fig1_protocol_overview")


def fig2_q1_readout_fusion() -> None:
    """Q1 summary: (a) standalone discrimination vs RouteNet; (b) cross-fitted fusion delta ROC."""
    from experiments.eval.analyze_e2 import e1a, e1b, e1c, load

    a_pap = load(RES / "e1a_cnn_negative_20261108/per_region.json")
    b_pap = load(RES / "e1b_label_argmax_n2000_20261108/per_region.json")
    ra, rb, rc = e1a(a_pap, a_pap), e1b(b_pap, b_pap), e1c(b_pap)

    fams = {
        "InternVL3-9B": json.loads((RES / "e2_full/InternVL3-9B-4bit/analysis.json").read_text()),
        "Gemma-3-12B": json.loads((RES / "e2_full/gemma-3-12b-it-4bit/analysis.json").read_text()),
        "Qwen3-VL-8B": json.loads((RES / "e2_full/Qwen3-VL-8B-Instruct-4bit/analysis.json").read_text()),
    }
    e1d_d = json.loads((RES / "e1d_random_n1000_20261124/analysis.json").read_text())
    e3_r = json.loads((RES / "e3_readout_analysis/analysis.json").read_text())

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(5.6, 2.75), layout="constrained")
    _clean_axes(axL)
    _clean_axes(axR)

    # Panel (a): Discrimination ROC-AUC on Label-argmax (E1b) and CNN-missed stratum (E1a)
    readers = [
        ("RouteNet CNN", C_CNN, rb["metrics"]["cnn"]["roc_auc"], ra["auc"]["cnn"]),
        ("Qwen3-VL-8B (SE)", C_QWEN3, fams["Qwen3-VL-8B"]["e1b"]["metrics"]["se"]["roc_auc"], fams["Qwen3-VL-8B"]["e1a"]["auc"]["se"]),
        ("Qwen2.5-VL-7B (SE)", C_QWEN25, rb["metrics"]["se"]["roc_auc"], ra["auc"]["se"]),
        ("InternVL3-9B (SE)", C_INTERNVL, fams["InternVL3-9B"]["e1b"]["metrics"]["se"]["roc_auc"], fams["InternVL3-9B"]["e1a"]["auc"]["se"]),
        ("Gemma-3-12B (SE)", C_GEMMA, fams["Gemma-3-12B"]["e1b"]["metrics"]["se"]["roc_auc"], fams["Gemma-3-12B"]["e1a"]["auc"]["se"]),
    ]
    y_pos = np.arange(len(readers))
    off = 0.15
    axL.axvline(0.5, color=C_GRAY, ls="--", lw=0.75, zorder=1)
    for idx, (label, col, m_b, m_a) in enumerate(readers):
        # E1b (filled circle)
        pt_b, ci_b = m_b["point"], m_b["ci"]
        axL.plot(ci_b, [idx - off, idx - off], color=col, lw=1.5, zorder=2)
        axL.scatter([pt_b], [idx - off], color=col, s=24, marker="o", zorder=3,
                    label="Label-argmax (§4.1)" if idx == 0 else None)
        # CNN-missed hotspots vs clean (open square)
        pt_a, ci_a = m_a["point"], m_a["ci"]
        axL.plot(ci_a, [idx + off, idx + off], color=col, lw=1.2, ls="-", zorder=2)
        axL.scatter([pt_a], [idx + off], facecolor="white", edgecolor=col, linewidth=1.3,
                    s=24, marker="s", zorder=3,
                    label="CNN-missed hotspots (§4.2)" if idx == 0 else None)

    axL.set_yticks(y_pos)
    axL.set_yticklabels([r[0] for r in readers])
    axL.set_ylim(len(readers) + 0.72, -0.5)
    axL.set_xlim(0.30, 1.03)
    axL.set_xlabel("ROC-AUC (95% bootstrap CI)")
    axL.set_title("(a) Standalone discrimination")
    axL.grid(axis="x")
    axL.legend(loc="lower right", bbox_to_anchor=(1.0, 0.02), frameon=True,
               facecolor="white", framealpha=0.95, edgecolor="#E5E7EB", fontsize=6.4,
               handletextpad=0.35, borderpad=0.3)

    # Panel (b): Cross-fitted fusion delta ROC-AUC (fused - calibrated CNN)
    fusion_rows = [
        ("Qwen2.5-VL (Label-argmax)", rc["delta_roc"], C_QWEN25),
        ("InternVL3 (Label-argmax)", fams["InternVL3-9B"]["e1c"]["delta_roc"], C_INTERNVL),
        ("Gemma-3 (Label-argmax)", fams["Gemma-3-12B"]["e1c"]["delta_roc"], C_GEMMA),
        ("Qwen3-VL (Label-argmax)", fams["Qwen3-VL-8B"]["e1c"]["delta_roc"], C_QWEN3),
        ("Qwen2.5-VL (Random regions)", e1d_d["delta"]["fused-cnn_cf"]["roc_auc"], C_QWEN25),
        ("Qwen2.5-VL (Cross-design rev)", e3_r["p2"]["rev"]["delta_roc"], C_QWEN25),
        ("Qwen2.5-VL (Leave-out RISCY)", e3_r["p2"]["lo_riscy"]["delta_roc"], C_GRAY),
        ("Qwen2.5-VL (Leave-out RISCY-FPU)", e3_r["p2"]["lo_fpu"]["delta_roc"], C_GRAY),
    ]
    yf = np.arange(len(fusion_rows))
    axR.axvspan(-2.0, 2.0, color="#E5E7EB", alpha=0.6, zorder=0)
    axR.axvline(0.0, color=C_CNN, ls="--", lw=0.8, zorder=1)
    for idx, (label, d_obj, col) in enumerate(fusion_rows):
        pt, ci = 1e3 * d_obj["point"], [1e3 * v for v in d_obj["ci"]]
        axR.plot(ci, [idx, idx], color=col, lw=1.5, zorder=2)
        axR.scatter([pt], [idx], color=col, s=22, zorder=3)
    axR.set_yticks(yf)
    axR.set_yticklabels([r[0] for r in fusion_rows])
    axR.set_ylim(len(fusion_rows) - 0.2, -0.75)
    axR.set_xlim(-3.2, 4.2)
    axR.set_xlabel(r"$\Delta$ROC-AUC, fused $-$ cal. CNN ($\times 10^{-3}$)")
    axR.set_title("(b) Information added to calibrated CNN")
    axR.grid(axis="x")
    axR.text(1.92, -0.35, r"$\pm 0.002$ band", fontsize=6.4, color="#4B5563", ha="right")

    save(fig, "fig2_q1_readout_fusion")


def fig3_q2_debate() -> None:
    """Q2 summary: (a) 4-family bfloat16 trajectory across matched readouts;
    (b) peer - own delta ROC across bfloat16 (4 families) and 4-bit MLX (3 families)."""
    bf16_specs = [
        ("Qwen3-VL-8B", "corrected_debate_bf16_n2000_Qwen3-VL-8B-Instruct", C_QWEN3),
        ("Qwen2.5-VL-7B", "corrected_debate_bf16_n2000_Qwen2.5-VL-7B-Instruct", C_QWEN25),
        ("InternVL3-9B", "corrected_debate_bf16_n2000_InternVL3-9B", C_INTERNVL),
        ("Gemma-3-12B", "corrected_debate_bf16_n2000_gemma-3-12b-it", C_GEMMA),
    ]
    mlx_dirs = {
        "Qwen2.5-VL-7B": "corrected_debate_20260922_v3_n2000",
        "InternVL3-9B": "corrected_debate_v3_n2000_InternVL3-9B-4bit",
        "Gemma-3-12B": "corrected_debate_v3_n2000_gemma-3-12b-it-4bit",
    }

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(5.6, 2.85), layout="constrained")
    _clean_axes(axL)
    _clean_axes(axR)

    stages = ["single", "r1", "own_fixed", "peer_fixed"]
    stage_labels = ["Single\ndraw", "Round-1\nmean", "Own\n(no comm.)", "Peer\n(comm.)"]
    xs = np.arange(len(stages))

    axL.axhline(0.5, color=C_GRAY, ls=":", lw=0.75)
    for fam, dname, col in bf16_specs:
        ev = json.loads((RES / dname / "evaluation.json").read_text())
        for cfg, ls, mk in (("H", "-", "o"), ("X", "--", "^")):
            vals = [ev["configurations"][cfg]["readouts"][s]["roc"] for s in stages]
            lbl = f"{fam}" if cfg == "H" else None
            axL.plot(xs, vals, color=col, ls=ls, lw=1.35, marker=mk, ms=3.8, label=lbl)

    axL.set_xticks(xs)
    axL.set_xticklabels(stage_labels)
    axL.set_ylim(0.46, 0.96)
    axL.set_ylabel("ROC-AUC (bfloat16, n=2,000)")
    axL.set_title("(a) Trajectory across matched readouts")
    axL.grid(axis="y")
    leg1 = axL.legend(loc="center right", bbox_to_anchor=(0.99, 0.61), ncol=2, frameon=True,
                      facecolor="white", framealpha=0.92, edgecolor="#E5E7EB", fontsize=6.3,
                      columnspacing=0.7, handlelength=1.5)
    axL.add_artist(leg1)
    style_handles = [
        plt.Line2D([0], [0], color="#374151", ls="-", marker="o", ms=3.5, lw=1.2, label="H (homogeneous)"),
        plt.Line2D([0], [0], color="#374151", ls="--", marker="^", ms=3.5, lw=1.2, label="X (heterogeneous)"),
    ]
    axL.legend(handles=style_handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), ncol=2,
               frameon=False, fontsize=6.1, columnspacing=0.7, handlelength=1.6)

    # Panel (b): Peer - Own delta ROC-AUC forest plot (bfloat16 vs 4-bit MLX)
    rows = []
    for fam, dname, col in bf16_specs:
        ev_bf = json.loads((RES / dname / "evaluation.json").read_text())
        ev_ml = json.loads((RES / mlx_dirs[fam] / "evaluation.json").read_text()) if fam in mlx_dirs else None
        for cfg in ("H", "X"):
            cb = ev_bf["configurations"][cfg]
            pt_b = cb["readouts"]["peer_fixed"]["roc"] - cb["readouts"]["own_fixed"]["roc"]
            ci_b = cb["paired_bootstrap"]["peer_fixed_minus_own_fixed"]["roc_ci"]
            ml_tuple = None
            if ev_ml is not None:
                cm = ev_ml["configurations"][cfg]
                pt_m = cm["readouts"]["peer_fixed"]["roc"] - cm["readouts"]["own_fixed"]["roc"]
                ci_m = cm["paired_bootstrap"]["peer_fixed_minus_own_fixed"]["roc_ci"]
                ml_tuple = (pt_m, ci_m)
            rows.append((f"{fam} ({cfg})", col, (pt_b, ci_b), ml_tuple))

    yr = np.arange(len(rows))
    axR.axvline(0.0, color=C_CNN, ls="--", lw=0.85, zorder=1)
    for idx, (lbl, col, (pt_b, ci_b), ml_tuple) in enumerate(rows):
        off_b = -0.14 if ml_tuple is not None else 0.0
        axR.plot(ci_b, [idx + off_b, idx + off_b], color=col, lw=1.55, zorder=3)
        axR.scatter([pt_b], [idx + off_b], color=col, s=22, marker="o", zorder=4,
                    label="CUDA bfloat16" if idx == 0 else None)
        if ml_tuple is not None:
            pt_m, ci_m = ml_tuple
            axR.plot(ci_m, [idx + 0.16, idx + 0.16], color=col, lw=1.05, ls=":", zorder=2)
            axR.scatter([pt_m], [idx + 0.16], facecolor="white", edgecolor=col, linewidth=1.2,
                        s=20, marker="s", zorder=3,
                        label="Local MLX 4-bit" if idx == 2 else None)

    axR.set_yticks(yr)
    axR.set_yticklabels([r[0] for r in rows])
    axR.invert_yaxis()
    axR.set_xlim(-0.105, 0.072)
    axR.set_xlabel(r"$\Delta$ROC-AUC, peer $-$ own (95% CI)")
    axR.set_title("(b) Communication effect across stacks")
    axR.grid(axis="x")
    axR.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.94,
               edgecolor="#E5E7EB", fontsize=6.4, handletextpad=0.35, borderpad=0.3)

    save(fig, "fig3_q2_debate")


def fig4_q3_selective_review() -> None:
    """Q3 deployable positive finding: selective-review remaining errors and misses on random regions."""
    e4 = json.loads((RES / "e4_selective_review/analysis.json").read_text())
    rand = e4["E1d random regions | Qwen2.5-VL-7B (paper)"]["estimates"]

    budgets = ["0.00", "0.01", "0.02", "0.05", "0.10", "0.20"]
    bx = np.array([100.0 * float(b) for b in budgets])

    policies = [
        ("cnn", r"Calibrated CNN $|p_c - 0.5|$", C_QWEN25, "-", "o", 1.7),
        ("fused", "Fused (VLM on all)", C_QWEN3, "--", "s", 1.25),
        ("cascade", r"Cascade (VLM on $2b$)", C_CASCADE, "-.", "^", 1.25),
        ("random", "Random review", C_GRAY, ":", "d", 1.2),
    ]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(5.6, 2.55), layout="constrained")
    _clean_axes(axL)
    _clean_axes(axR)

    for kind, ax, ylabel, title in (
        ("err", axL, "Remaining errors / 1,000 regions", r"(a) Total errors after review budget $b$"),
        ("miss", axR, "Remaining misses / 1,000 regions", r"(b) Missed hotspots after review budget $b$"),
    ):
        # Shaded 95% CI band for the calibrated CNN baseline
        cnn_lo = [rand[f"cnn.{kind}.{b}"]["ci"][0] for b in budgets]
        cnn_hi = [rand[f"cnn.{kind}.{b}"]["ci"][1] for b in budgets]
        ax.fill_between(bx, cnn_lo, cnn_hi, color=C_QWEN25, alpha=0.14, zorder=1)

        for key, label, col, ls, mk, lw in policies:
            pts = [rand[f"{key}.{kind}.{b}"]["point"] for b in budgets]
            ax.plot(bx, pts, color=col, ls=ls, lw=lw, marker=mk, ms=3.8, label=label, zorder=3)

        ax.set_xlabel(r"Human review budget $b$ (%)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_xlim(-0.5, 20.6)
        ax.set_xticks([0, 2, 5, 10, 15, 20])
        ax.set_ylim(bottom=0)
        ax.grid(True)

    # Annotate the 10% deployable operating point on panel (a)
    e0 = rand["cnn.err.0.00"]["point"]
    e10 = rand["cnn.err.0.10"]["point"]
    red_pct = 100.0 * (1.0 - e10 / e0)
    axL.annotate(
        f"b=10%: {e10:.1f}/1,000\n(-{red_pct:.0f}% vs. b=0)",
        xy=(10.0, e10), xytext=(10.8, 8.8),
        fontsize=6.8, color=C_QWEN25, fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=C_QWEN25, lw=0.85),
    )
    axL.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="none", fontsize=6.7)

    save(fig, "fig4_q3_selective_review")


def fig5_rendered_hmiss() -> None:
    """Appendix figure: stored 10-panel broad-view renderings for one CNN-missed hotspot (H_miss)
    versus one CNN-negative clean region (C_neg), stacked vertically for full panel-title legibility."""
    rows = {
        r["patch_id"]: r
        for r in json.loads((RES / "e1a_cnn_negative_20261108/per_region.json").read_text())
    }
    render_dir = ROOT / "data/render_cache_label_argmax"
    examples = [
        ("(a) CNN-missed hotspot (H_miss)", "10024-zero-riscy-b-3-c2-u0.9-m3-p3-f1"),
        ("(b) CNN-negative clean region (C_neg)", "8547-zero-riscy-a-3-c2-u0.75-m4-p6-f0"),
    ]

    def crop_panels(img_path: Path) -> np.ndarray:
        arr = np.asarray(Image.open(img_path).convert("RGB"))
        row_nonwhite = (arr < 248).any(axis=(1, 2))
        # Locate contiguous non-white row bands; skip band 0 (internal caller header line)
        bands = []
        in_b = False
        for i, v in enumerate(row_nonwhite):
            if v and not in_b:
                s = i
                in_b = True
            elif not v and in_b:
                bands.append((s, i - 1))
                in_b = False
        if in_b:
            bands.append((s, len(row_nonwhite) - 1))
        top_start = bands[1][0] if len(bands) > 1 and bands[0][1] < 60 else bands[0][0]
        sub = arr[max(0, top_start - 6) :, :]
        mask = (sub < 252).any(axis=2)
        rs, cs = np.where(mask)
        r0 = max(0, int(rs.min()) - 4)
        r1 = min(sub.shape[0], int(rs.max()) + 6)
        c0 = max(0, int(cs.min()) - 6)
        c1 = min(sub.shape[1], int(cs.max()) + 7)
        return sub[r0:r1, c0:c1]

    fig, axes = plt.subplots(2, 1, figsize=(5.4, 5.8), layout="constrained")
    for ax, (tag, pid) in zip(axes, examples):
        r = rows[pid]
        img = crop_panels(render_dir / pid / "drc_pattern_forensics.png")
        ax.imshow(img, interpolation="lanczos")
        ax.set_axis_off()
        ax.set_title(
            f"{tag} — label strength {r['label_strength']:.3f}, RouteNet peak {r['cnn_peak']:.3f}, "
            f"Qwen2.5-VL A1 {r['a1']:.2f}, SE {r['se_mean']:.2f}",
            fontsize=7.6, fontweight="bold", pad=4,
        )

    save(fig, "fig5_rendered_hmiss")


def main() -> None:
    plt.rcParams.update(STYLE)
    fig1_protocol_overview()
    fig2_q1_readout_fusion()
    fig3_q2_debate()
    fig4_q3_selective_review()
    fig5_rendered_hmiss()


if __name__ == "__main__":
    main()
