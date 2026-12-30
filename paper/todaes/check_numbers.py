"""Mechanical number verifier for the ACM TODAES manuscript (Stage 3 of pre-submission QA).

Two independent layers:
  1. Exact table-row & key-claim verification: recomputes/loads every metric directly from the
     stored experiment artifacts and asserts exact character-level match against the macro-expanded
     LaTeX manuscript (catching macro swaps, sign flips, and row/column transpositions).
  2. Exhaustive float traceability: extracts every decimal number appearing anywhere in the
     macro-expanded abstract, body sections, tables, figure captions, and appendix, and verifies
     that each float either rounds from an archived experiment value or belongs to an explicitly
     documented protocol-constant whitelist.

Usage (from paper&experiment/):
    PYTHONPATH=. python3 paper/todaes/check_numbers.py --self-test
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
MAN = Path(__file__).resolve().parent / "manuscript"

# Protocol constants & software versions explicitly stated in the protocol text (non-empirical).
PROTOCOL_WHITELIST: dict[str, str] = {
    "0.005": "Section 3.1: region hotspot label-strength threshold (> 0.005)",
    "0.1": "Section 3.2 & 4.2: RouteNet operating threshold (CNN peak < 0.1 defines CNN-negative stratum)",
    "0.3": "Section 3.3 & 6.1: A1 single-draw decoding temperature (0.3) and review-curve upper limit b in [0, 0.3]",
    "0.5": "Section 3.3, 5.3 & 6.1: SE decoding temperature (0.5) and probability decision threshold (0.5)",
    "0.7": "Section 5.1: matched-control debate decoding temperature (0.7)",
    "0.002": "Abstract, Section 1, 4.3 & Fig. 2: practical equivalence bound (|delta ROC-AUC| < 0.002)",
}


def fmt(x: float, sign: bool = False, d: int = 3) -> str:
    if round(x, d) == 0:
        return f"{0:.{d}f}"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if sign or x < 0 else s


def fmt_ci(pt: float, ci, sign: bool = False, d: int = 3) -> str:
    return f"{fmt(pt, sign, d)}~[{fmt(ci[0], sign, d)}, {fmt(ci[1], sign, d)}]"


def load_macros(numbers_tex: Path) -> dict[str, str]:
    macros: dict[str, str] = {}
    for line in numbers_tex.read_text().splitlines():
        m = re.match(r"\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}$", line.strip())
        if m:
            macros[m.group(1)] = m.group(2)
    return macros


def expand_tex(tex: str, macros: dict[str, str]) -> str:
    # Strip comments first
    lines = []
    for line in tex.splitlines():
        line = re.sub(r"(?<!\\)%.*$", "", line)
        lines.append(line)
    out = "\n".join(lines)
    # Replace longest macro names first so prefixes never collide
    for k in sorted(macros, key=len, reverse=True):
        v = macros[k]
        out = re.sub(rf"\\{k}\{{\}}", lambda _, rep=v: rep, out)
        out = re.sub(rf"\\{k}(?![A-Za-z])", lambda _, rep=v: rep, out)
    return out


def collect_artifact_pool() -> tuple[list[float], dict]:
    """Load every raw value from stored artifacts and return (float_pool, structured_data)."""
    from experiments.eval.analyze_e2 import e1a, e1b, e1c, load

    pool: list[float] = []

    def add_num(val) -> None:
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            pool.append(float(val))

    SKIP_KEYS = {"bootstrap_draws", "samples", "per_region", "draws"}

    def walk(obj, scale: float = 1.0) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k in SKIP_KEYS:
                    continue
                walk(v, scale)
        elif isinstance(obj, list):
            # Only walk CI pairs (len == 2), not raw bootstrap draw vectors
            if len(obj) <= 4:
                for v in obj:
                    walk(v, scale)
        elif isinstance(obj, (int, float)) and not isinstance(obj, bool):
            pool.append(float(obj) * scale)

    # 1. E1 paper model + no-CNN-panel + appendix examples
    a_pap = load(RES / "e1a_cnn_negative_20261108/per_region.json")
    b_pap = load(RES / "e1b_label_argmax_n2000_20261108/per_region.json")
    nc_pap = load(RES / "e1a_no_cnn_panel_20261109/per_region.json")
    ra, rb, rc = e1a(a_pap, a_pap), e1b(b_pap, b_pap), e1c(b_pap)
    rf = e1c(a_pap, label="H_miss")
    rn = e1a(nc_pap, a_pap)
    for obj in (ra, rb, rc, rf, rn):
        walk(obj)
    for pid in ("10024-zero-riscy-b-3-c2-u0.9-m3-p3-f1", "8547-zero-riscy-a-3-c2-u0.75-m4-p6-f0"):
        for k in ("label_strength", "cnn_peak", "a1", "se_mean"):
            add_num(a_pap[pid][k])

    # 2. E2 families
    e2_fams = {}
    for tag, fam in (
        ("InternVL3-9B", "InternVL3-9B-4bit"),
        ("Gemma-3-12B", "gemma-3-12b-it-4bit"),
        ("Qwen3-VL-8B", "Qwen3-VL-8B-Instruct-4bit"),
    ):
        d = json.loads((RES / "e2_full" / fam / "analysis.json").read_text())
        e2_fams[tag] = d
        walk(d)

    # 3. E1d random regions
    e1d_d = json.loads((RES / "e1d_random_n1000_20261124/analysis.json").read_text())
    walk(e1d_d)

    # 4. E4 selective review (note AURC is reported x1000 in manuscript)
    e4_d = json.loads((RES / "e4_selective_review/analysis.json").read_text())
    walk(e4_d)
    for sub in e4_d.values():
        for k, v in sub.get("estimates", {}).items():
            if k.startswith("aurc."):
                walk(v, scale=1e3)
        for k, v in sub.get("deltas", {}).items():
            if k.startswith("aurc."):
                walk(v, scale=1e3)

    # 5. E3 LODO CNN transfer + held-out VLM readout
    e3_s = json.loads((ROOT / "experiments/e3_lodo/lodo-v3-evaluation-summary.json").read_text())
    e3_r = json.loads((RES / "e3_readout_analysis/analysis.json").read_text())
    walk(e3_s)
    walk(e3_r)

    # 6. Q2 debate: RouteNet R0 reference + 4 CUDA BF16 + 3 MLX 4-bit + 3 vs_mlx4bit
    r0_arms = json.loads((RES / "phase7_arms_v3gm_n2000_v2/summary.json").read_text())["overall"]["R0"]
    walk(r0_arms)
    bf16 = {}
    for tag, dname in (
        ("Qwen2.5-VL-7B", "corrected_debate_bf16_n2000_Qwen2.5-VL-7B-Instruct"),
        ("InternVL3-9B", "corrected_debate_bf16_n2000_InternVL3-9B"),
        ("Gemma-3-12B", "corrected_debate_bf16_n2000_gemma-3-12b-it"),
        ("Qwen3-VL-8B", "corrected_debate_bf16_n2000_Qwen3-VL-8B-Instruct"),
    ):
        ev = json.loads((RES / dname / "evaluation.json").read_text())
        bf16[tag] = ev
        walk(ev)
        add_num(ev["positives"] / ev["n"])  # 704 / 2000 = 0.352 candidate base rate
        for cfg in ("H", "X"):
            c = ev["configurations"][cfg]
            for m in ("roc", "ece", "aurc", "flag"):
                add_num(c["readouts"]["peer_fixed"][m] - c["readouts"]["own_fixed"][m])
        vs_p = RES / dname / "vs_mlx4bit.json"
        if vs_p.exists():
            walk(json.loads(vs_p.read_text()))

    mlx = {}
    for tag, dname in (
        ("Qwen2.5-VL-7B", "corrected_debate_20260922_v3_n2000"),
        ("InternVL3-9B", "corrected_debate_v3_n2000_InternVL3-9B-4bit"),
        ("Gemma-3-12B", "corrected_debate_v3_n2000_gemma-3-12b-it-4bit"),
    ):
        ev = json.loads((RES / dname / "evaluation.json").read_text())
        mlx[tag] = ev
        walk(ev)
        for cfg in ("H", "X"):
            c = ev["configurations"][cfg]
            for m in ("roc", "ece", "aurc", "flag"):
                add_num(c["readouts"]["peer_fixed"][m] - c["readouts"]["own_fixed"][m])

    data = {
        "ra": ra, "rb": rb, "rc": rc, "rf": rf, "rn": rn, "a_pap": a_pap,
        "e2": e2_fams, "e1d": e1d_d, "e4": e4_d, "e3_s": e3_s, "e3_r": e3_r,
        "bf16": bf16, "mlx": mlx, "r0_arms": r0_arms,
    }
    return pool, data


def build_expected_snippets(data: dict) -> list[tuple[str, str]]:
    """Build exact expected LaTeX snippets for the abstract, all 7 tables, and key prose lines."""
    checks: list[tuple[str, str]] = []
    ra, rb, rc = data["ra"], data["rb"], data["rc"]
    e2 = data["e2"]
    e1d = data["e1d"]
    e4 = data["e4"]
    e3_r = data["e3_r"]
    bf16 = data["bf16"]

    # Abstract core numbers
    q3_se_roc = fmt(e2["Qwen3-VL-8B"]["e1b"]["metrics"]["se"]["roc_auc"]["point"])
    cnn_roc = fmt(rb["metrics"]["cnn"]["roc_auc"]["point"])
    e1a_cnn = fmt(ra["auc"]["cnn"]["point"])
    checks.append(("Abstract ranking comparison", f"on CNN-independent regions (best ROC-AUC {q3_se_roc} versus {cnn_roc})"))
    checks.append(("Abstract H_miss CNN AUC", f"separates with AUC {e1a_cnn}"))

    # Table 1 (tab:e1b)
    def row_e1b(m_dict, rkey, label_prefix):
        r = m_dict[rkey]
        return f"{label_prefix} & {fmt_ci(r['roc_auc']['point'], r['roc_auc']['ci'])} & {fmt_ci(r['pr_auc']['point'], r['pr_auc']['ci'])} & {fmt_ci(r['ece']['point'], r['ece']['ci'])} \\\\"

    checks.append(("Table 1 CNN row", row_e1b(rb["metrics"], "cnn", "CNN (RouteNet) & peak")))
    checks.append(("Table 1 Qwen2.5 A1", row_e1b(rb["metrics"], "a1", "\\multirow{2}{*}{Qwen2.5-VL-7B} & A1")))
    checks.append(("Table 1 Qwen2.5 SE", row_e1b(rb["metrics"], "se", "& SE$\\times$5")))
    for fam in ("InternVL3-9B", "Gemma-3-12B", "Qwen3-VL-8B"):
        checks.append((f"Table 1 {fam} A1", row_e1b(e2[fam]["e1b"]["metrics"], "a1", f"\\multirow{{2}}{{*}}{{{fam}}} & A1")))
        checks.append((f"Table 1 {fam} SE", row_e1b(e2[fam]["e1b"]["metrics"], "se", "& SE$\\times$5")))

    # Table 2 (tab:e1a)
    checks.append(("Table 2 CNN row", f"CNN sub-threshold score & \\multicolumn{{2}}{{c}}{{{fmt_ci(ra['auc']['cnn']['point'], ra['auc']['cnn']['ci'])}}} \\\\"))
    checks.append(("Table 2 Qwen2.5", f"Qwen2.5-VL-7B & {fmt_ci(ra['auc']['a1']['point'], ra['auc']['a1']['ci'])} & {fmt_ci(ra['auc']['se']['point'], ra['auc']['se']['ci'])} \\\\"))
    for fam in ("InternVL3-9B", "Gemma-3-12B", "Qwen3-VL-8B"):
        au = e2[fam]["e1a"]["auc"]
        checks.append((f"Table 2 {fam}", f"{fam} & {fmt_ci(au['a1']['point'], au['a1']['ci'])} & {fmt_ci(au['se']['point'], au['se']['ci'])} \\\\"))

    # Table 3 (tab:e3readout)
    folds = ("rev", "lo_riscy", "lo_fpu")
    checks.append((
        "Table 3 Fusion delta ROC",
        "Fusion $\\Delta$ROC (fused $-$ CNN) & " + " & ".join(
            fmt_ci(e3_r["p2"][fl]["delta_roc"]["point"], e3_r["p2"][fl]["delta_roc"]["ci"], True, 4)
            for fl in folds
        ) + " \\\\",
    ))
    checks.append((
        "Table 3 Sub-threshold SE AUC",
        "Sub-threshold SE AUC & " + " & ".join(
            fmt_ci(e3_r["p3"][fl]["auc"]["se"]["point"], e3_r["p3"][fl]["auc"]["se"]["ci"])
            for fl in folds
        ) + " \\\\",
    ))

    # Table 4 (tab:debate - RouteNet R0 + Qwen2.5-VL-7B bfloat16)
    r0 = data["r0_arms"]
    checks.append((
        "Table 4 CNN reference row",
        f"CNN & RouteNet raw peak & {fmt(r0['roc_auc'])} & {fmt(r0['ece'])} & {fmt(r0['aurc'])} & {fmt(r0['flag_rate'])} \\\\",
    ))
    q25 = bf16["Qwen2.5-VL-7B"]
    for cfg in ("H", "X"):
        for rkey, rlabel in (
            ("single", f"\\multirow{{4}}{{*}}{{{cfg}}} & single draw"),
            ("r1", "& round-1 mean"),
            ("own_fixed", "& own (no communication)"),
            ("peer_fixed", "& peer (communication)"),
        ):
            x = q25["configurations"][cfg]["readouts"][rkey]
            checks.append((
                f"Table 4 {cfg} {rkey}",
                f"{rlabel} & {fmt(x['roc'])} & {fmt(x['ece'])} & {fmt(x['aurc'])} & {fmt(x['flag'])} \\\\",
            ))

    # Table 5 (tab:debatefam - all 4 families bfloat16)
    for fam in ("Qwen2.5-VL-7B", "InternVL3-9B", "Gemma-3-12B", "Qwen3-VL-8B"):
        ev = bf16[fam]
        for cfg in ("H", "X"):
            c = ev["configurations"][cfg]
            own = c["readouts"]["own_fixed"]
            peer = c["readouts"]["peer_fixed"]
            pb = c["paired_bootstrap"]["peer_fixed_minus_own_fixed"]
            prefix = f"\\multirow{{2}}{{*}}{{{fam}}} & H" if cfg == "H" else "& X"
            d_roc = fmt_ci(peer["roc"] - own["roc"], pb["roc_ci"], True)
            d_ece = fmt_ci(peer["ece"] - own["ece"], pb["ece_ci"], True)
            d_aurc = fmt_ci(peer["aurc"] - own["aurc"], pb["aurc_ci"], True)
            checks.append((
                f"Table 5 {fam} {cfg}",
                f"{prefix} & {fmt(own['roc'])} & {fmt(peer['roc'])} & {d_roc} & {d_ece} & {d_aurc} \\\\",
            ))

    # Table 6 (tab:e4)
    rand = e4["E1d random regions | Qwen2.5-VL-7B (paper)"]["estimates"]
    for pol, plabel in (("cnn", "Calibrated CNN"), ("fused", "Fused (VLM on all)"), ("random", "Random review")):
        cells = " & ".join(fmt_ci(rand[f"{pol}.err.{b}"]["point"], rand[f"{pol}.err.{b}"]["ci"], d=1) for b in ("0.00", "0.05", "0.10"))
        checks.append((f"Table 6 {pol}", f"{plabel} & {cells} \\\\"))

    # Table 7 (tab:e4fam)
    for fam, ekey in (
        ("Qwen2.5-VL-7B", "E1b label-argmax | Qwen2.5-VL-7B (paper)"),
        ("InternVL3-9B", "E1b label-argmax | InternVL3-9B"),
        ("Gemma-3-12B", "E1b label-argmax | Gemma-3-12B"),
        ("Qwen3-VL-8B", "E1b label-argmax | Qwen3-VL-8B"),
    ):
        dl = e4[ekey]["deltas"]
        c1 = fmt_ci(dl["fused-cnn.err.0.05"]["point"], dl["fused-cnn.err.0.05"]["ci"], True, 1)
        c2 = fmt_ci(dl["cascade-cnn.err.0.05"]["point"], dl["cascade-cnn.err.0.05"]["ci"], True, 1)
        c3 = fmt_ci(1e3 * dl["aurc.fused-cnn"]["point"], [1e3 * v for v in dl["aurc.fused-cnn"]["ci"]], True, 2)
        checks.append((f"Table 7 {fam}", f"{fam} & {c1} & {c2} & {c3} \\\\"))

    # Prose exact-snippet checks across Sections 1, 4, 5, 6, 7, 8, and Appendix A
    checks.append(("Intro ranking", f"ROC-AUC, {q3_se_roc} against {cnn_roc}"))
    checks.append(("Section 4.2 no-panel A1/SE", f"A1 {fmt_ci(data['rn']['auc']['a1']['point'], data['rn']['auc']['a1']['ci'])}, SE {fmt_ci(data['rn']['auc']['se']['point'], data['rn']['auc']['se']['ci'])}"))
    checks.append(("Section 4.3 E1c primary", f"changes ROC-AUC by {fmt_ci(rc['delta_roc']['point'], rc['delta_roc']['ci'], True, 4)} and PR-AUC by {fmt_ci(rc['delta_pr']['point'], rc['delta_pr']['ci'], True, 4)}"))
    checks.append(("Section 4.4 E1d fusion", f"Fusion changes ROC-AUC by {fmt_ci(e1d['delta']['fused-cnn_cf']['roc_auc']['point'], e1d['delta']['fused-cnn_cf']['roc_auc']['ci'], True, 4)}"))
    checks.append(("Section 4.5 E3 rev fusion", f"on rev the change is {fmt_ci(e3_r['p2']['rev']['delta_roc']['point'], e3_r['p2']['rev']['delta_roc']['ci'], True, 4)}"))

    # Section 5 prose contrasts (catches any sign flip or H/X swap in text)
    for fam, label in (
        ("Qwen2.5-VL-7B", "Section 5.2 Qwen2.5"),
        ("Qwen3-VL-8B", "Section 5.3 Qwen3-VL"),
        ("Gemma-3-12B", "Section 5.3 Gemma-3"),
        ("InternVL3-9B", "Section 5.3 InternVL3"),
    ):
        ev = bf16[fam]
        for cfg in ("H", "X"):
            c = ev["configurations"][cfg]
            pb = c["paired_bootstrap"]["peer_fixed_minus_own_fixed"]
            d_roc = fmt_ci(c["readouts"]["peer_fixed"]["roc"] - c["readouts"]["own_fixed"]["roc"], pb["roc_ci"], True)
            d_aurc = fmt_ci(c["readouts"]["peer_fixed"]["aurc"] - c["readouts"]["own_fixed"]["aurc"], pb["aurc_ci"], True)
            checks.append((f"{label} {cfg} prose dROC", d_roc))
            checks.append((f"{label} {cfg} prose dAURC", d_aurc))
    # Contextual prose anchors for Qwen3-VL H/X so even a prose-only sign flip fails immediately
    q3_ev = bf16["Qwen3-VL-8B"]
    q3_h_roc = fmt_ci(
        q3_ev["configurations"]["H"]["readouts"]["peer_fixed"]["roc"] - q3_ev["configurations"]["H"]["readouts"]["own_fixed"]["roc"],
        q3_ev["configurations"]["H"]["paired_bootstrap"]["peer_fixed_minus_own_fixed"]["roc_ci"], True,
    )
    q3_x_roc = fmt_ci(
        q3_ev["configurations"]["X"]["readouts"]["peer_fixed"]["roc"] - q3_ev["configurations"]["X"]["readouts"]["own_fixed"]["roc"],
        q3_ev["configurations"]["X"]["paired_bootstrap"]["peer_fixed_minus_own_fixed"]["roc_ci"], True,
    )
    checks.append(("Section 5.3 Qwen3-VL prose H/X ROC", f"significantly lowers ROC-AUC (H {q3_h_roc}; X {q3_x_roc})"))

    # Section 6, 7, 8 & Appendix A prose anchors
    checks.append(("Section 6.2 CNN 5% -> 10%", f"cuts this to {fmt_ci(rand['cnn.err.0.05']['point'], rand['cnn.err.0.05']['ci'], d=1)}, and 10\\% to {fmt_ci(rand['cnn.err.0.10']['point'], rand['cnn.err.0.10']['ci'], d=1)}"))
    checks.append(("Section 7 Qwen3-VL round-1", f"allows Qwen3-VL-8B to reach {fmt(q3_ev['configurations']['H']['readouts']['r1']['roc'])} round-1 ROC-AUC"))
    checks.append(("Section 8 E3 rev fusion", f"fusion changes ROC-AUC by {fmt(e3_r['p2']['rev']['delta_roc']['point'], True, 4)}"))
    hmiss_row = data["a_pap"]["10024-zero-riscy-b-3-c2-u0.9-m3-p3-f1"]
    cneg_row = data["a_pap"]["8547-zero-riscy-a-3-c2-u0.75-m4-p6-f0"]
    checks.append(("Appendix A H_miss vs C_neg", f"separates the missed hotspot ({fmt(hmiss_row['cnn_peak'], d=3)}) from the clean region ({fmt(cneg_row['cnn_peak'], d=3)})"))

    return checks


def extract_floats_from_tex(expanded_tex: str) -> list[tuple[str, float, int]]:
    """Extract every decimal float (value and decimal-place count) from expanded LaTeX prose/tables."""
    # Remove verbatim blocks, URLs, labels/refs/cites, and pure TeX layout dimensions
    cleaned = re.sub(r"\\begin\{verbatim\}.*?\\end\{verbatim\}", " ", expanded_tex, flags=re.S)
    cleaned = re.sub(r"\\url\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"\\(?:label|ref|cite|includegraphics)(?:\[[^\]]*\])?\{[^}]*\}", " ", cleaned)
    cleaned = re.sub(r"\\setlength\{[^}]*\}\{[^}]*\}", " ", cleaned)
    # Remove multi-dot software version numbers like 0.31.2 or 0.6.3 and model name Qwen2.5-VL
    cleaned = re.sub(r"\b\d+\.\d+\.\d+\b", " ", cleaned)
    cleaned = re.sub(r"Qwen2\.5", "QwenTwoFive", cleaned)

    # Normalize TeX en-dash/em-dash before normalizing TeX math minus $-$ to ASCII -
    cleaned = cleaned.replace("---", " — ").replace("--", " – ")
    cleaned = cleaned.replace("$-$", "-")

    results: list[tuple[str, float, int]] = []
    for m in re.finditer(r"(?<![A-Za-z0-9.])([+-]?\d+\.\d+)(?!\.\d|\d)", cleaned):
        token = m.group(1)
        decimals = len(token.split(".")[1])
        results.append((token, float(token), decimals))
    return results


def verify_manuscript(expanded_sections: str, pool: list[float], snippets: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Return (failed_snippets, untraceable_floats)."""
    norm_doc = " ".join(expanded_sections.split())
    failed_snippets: list[str] = []
    for name, snip in snippets:
        norm_snip = " ".join(snip.split())
        if norm_snip not in norm_doc:
            failed_snippets.append(f"{name}: expected `{norm_snip}`")

    # Pre-index rounded strings by decimal places d=1..6 for fast exact lookup
    rounded_pool: dict[int, set[float]] = {}
    for d in range(1, 7):
        s = set()
        for v in pool:
            rv = round(v, d)
            s.add(0.0 if rv == 0.0 else rv)
            # Also allow unsigned magnitude match ONLY when token is unsigned? No: keep sign strict!
        rounded_pool[d] = s

    untraceable: list[str] = []
    for token, val, d in extract_floats_from_tex(expanded_sections):
        unsigned_tok = token.lstrip("+-")
        if unsigned_tok in PROTOCOL_WHITELIST:
            continue
        rval = 0.0 if round(val, d) == 0.0 else round(val, d)
        if rval not in rounded_pool.get(d, set()):
            untraceable.append(f"{token} (d={d})")

    return failed_snippets, untraceable


def run_mutation_tests(expanded_sections: str, pool: list[float], snippets: list[tuple[str, str]]) -> None:
    """Inject 5 distinct mutations and assert check_numbers catches 100% of them."""
    mutations: list[tuple[str, str]] = []

    # 1. Single-digit float typo in abstract/table (0.964 -> 0.967)
    assert "0.964" in expanded_sections
    mutations.append(("1-digit decimal perturbation", expanded_sections.replace("0.964", "0.967", 1)))

    # 2. Sign flip on Qwen3-VL H delta ROC ($-$0.030 -> +0.030)
    assert "$-$0.030" in expanded_sections
    mutations.append(("sign flip", expanded_sections.replace("$-$0.030", "+0.030", 1)))

    # 3. Swap two valid table values (swap Qwen3-VL H Own ROC 0.883 and Peer ROC 0.853 in Table 5)
    target_pair = "0.883 & 0.853"
    assert target_pair in expanded_sections
    mutations.append(("column swap of two valid values", expanded_sections.replace(target_pair, "0.853 & 0.883", 1)))

    # 4. Perturb a confidence-interval endpoint ([$-$0.037, $-$0.023] -> [$-$0.037, $-$0.021])
    target_ci = "[$-$0.037, $-$0.023]"
    assert target_ci in expanded_sections
    mutations.append(("CI endpoint perturbation", expanded_sections.replace(target_ci, "[$-$0.037, $-$0.021]", 1)))

    # 5. Inject an untraceable decimal in prose
    mutations.append(("untraceable prose float", expanded_sections + "\nExtra claim: 0.7391.\n"))

    for label, mutated_doc in mutations:
        fails, untraced = verify_manuscript(mutated_doc, pool, snippets)
        if not fails and not untraced:
            raise AssertionError(f"MUTATION TEST FAILED to catch: {label}")
        print(f"  [mutation caught] {label}: snippet_failures={len(fails)}, untraceable_floats={len(untraced)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run mutation tests after verification")
    args = ap.parse_args()

    macros = load_macros(MAN / "numbers.tex")
    sec_files = sorted((MAN / "sections").glob("*.tex"))
    raw_tex = "\n\n".join(p.read_text() for p in sec_files)
    cover_path = Path(__file__).resolve().parent / "cover-letter.md"
    if cover_path.exists():
        # Strip ORCID/DOI/date strings from cover letter before float extraction
        cl = re.sub(r"10\.5281/zenodo\.\d+", " ", cover_path.read_text())
        raw_tex = raw_tex + "\n\n" + cl
    expanded = expand_tex(raw_tex, macros)

    # Check no unexpanded \Deb*, \EI*, \ETwo*, \EIII*, \EIV*, \App* macros remain
    leftover = re.findall(r"\\(?:Deb|EI|ETwo|EIII|EIV|App)[A-Za-z]+", expanded)
    if leftover:
        print(f"ERROR: unexpanded number macros: {leftover}")
        return 1

    pool, data = collect_artifact_pool()
    snippets = build_expected_snippets(data)
    fails, untraced = verify_manuscript(expanded, pool, snippets)
    floats_checked = len(extract_floats_from_tex(expanded))

    print(f"Checked {len(snippets)} exact snippets/table rows and {floats_checked} decimal occurrences across {len(sec_files)} section files.")
    if fails:
        print("SNIPPET FAILURES:")
        for f_msg in fails:
            print("  -", f_msg)
    if untraced:
        print("UNTRACEABLE FLOATS:")
        for u_msg in untraced:
            print("  -", u_msg)

    print(f"失败 {len(fails)} 项；不可追溯的小数 {len(untraced)} 个")
    if fails or untraced:
        return 1

    if args.self_test:
        print("Running 5 mutation tests...")
        run_mutation_tests(expanded, pool, snippets)
        print("All 5 mutation tests caught (100%).")

    return 0


if __name__ == "__main__":
    sys.exit(main())
