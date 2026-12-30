"""Generate manuscript/numbers.tex: every number the TODAES manuscript reports, read from the
stored result files (never typed by hand). Re-run after any analysis changes:

    cd paper&experiment && PYTHONPATH=. python3 paper/todaes/make_numbers.py

Macro naming: \\<Exp><Readout><Metric>[CI|Lo|Hi]; digits are spelled out because TeX control
words are letters only (E1b -> EIb, E3 -> EIII). Point estimates use 3 decimals; deltas are signed.
Sources (all relative to experiments/):
  E1a/E1b/E1c paper model  results/e1a_cnn_negative_20261108, results/e1b_label_argmax_n2000_20261108
                           (recomputed here with analyze_e2's estimators, seed 42, B=2000)
  E2 families              results/e2_full/<family>/analysis.json
  E1a no-CNN-panel ablation results/e1a_no_cnn_panel_20261109
  E1d random regions       results/e1d_random_n1000_20261124/analysis.json
  E4 selective review      results/e4_selective_review/analysis.json
  Corrected debate (Q2)    results/corrected_debate_bf16_n2000_Qwen2.5-VL-7B-Instruct/evaluation.json
                           and results/phase7_arms_v3gm_n2000_v2/summary.json (RouteNet R0 reference)
  Debate replications      results/corrected_debate_bf16_n2000_<family>/evaluation.json (complete runs only)
  Debate 4-bit sensitivity results/corrected_debate_{20260922_v3_n2000,v3_n2000_<family>}/evaluation.json
                           and results/corrected_debate_bf16_n2000_<family>/vs_mlx4bit.json
  E3 transfer              e3_lodo/lodo-v3-evaluation-summary.json
  E3 held-out readout      results/e3_readout_analysis/analysis.json
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
OUT = Path(__file__).resolve().parent / "manuscript/numbers.tex"

LINES: list[str] = []


def name(s: str) -> str:
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
              "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    s = "".join(digits.get(c, c) for c in s)
    assert re.fullmatch(r"[A-Za-z]+", s), s
    return s


def f(x: float, sign: bool = False, d: int = 3) -> str:
    if round(x, d) == 0:
        return f"{0:.{d}f}"  # no "-0.000" / "+0.000"
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return s.replace("-", "$-$") if sign or x < 0 else s


def put(key: str, value: str) -> None:
    LINES.append(f"\\newcommand{{\\{name(key)}}}{{{value}}}")


def put_ci(key: str, point: float, ci, sign: bool = False, d: int = 3) -> None:
    put(key, f(point, sign, d))
    put(key + "CI", f"{f(point, sign, d)}~[{f(ci[0], sign, d)}, {f(ci[1], sign, d)}]")


def section(title: str) -> None:
    LINES.append(f"% ---- {title}")


def e1_paper() -> None:
    from experiments.eval.analyze_e2 import e1a, e1b, e1c, load
    section("E1 paper model (Qwen2.5-VL-7B), recomputed with analyze_e2 estimators")
    a = load(RES / "e1a_cnn_negative_20261108/per_region.json")
    b = load(RES / "e1b_label_argmax_n2000_20261108/per_region.json")
    ra, rb = e1a(a, a), e1b(b, b)
    put("EIaN", str(ra["n"])); put("EIaNpos", str(ra["n_pos"]))
    for k, lab in (("cnn", "Cnn"), ("a1", "Aone"), ("se", "Se")):
        put_ci(f"EIa{lab}Auc", ra["auc"][k]["point"], ra["auc"][k]["ci"])
        for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr"), ("ece", "Ece")):
            put_ci(f"EIb{lab}{ml}", rb["metrics"][k][m]["point"], rb["metrics"][k][m]["ci"])
    put("EIbN", f"{rb['n']:,}"); put("EIbNpos", str(rb["n_pos"])); put("EIbBase", f(rb["base_rate"]))
    rc = e1c(b)
    put("EIcGroups", str(rc["n_groups"]))
    put("EIcCnnRoc", f(rc["cnn"]["roc_auc"], d=4)); put("EIcFusedRoc", f(rc["fused"]["roc_auc"], d=4))
    put_ci("EIcDRoc", rc["delta_roc"]["point"], rc["delta_roc"]["ci"], True, 4)
    put_ci("EIcDPr", rc["delta_pr"]["point"], rc["delta_pr"]["ci"], True, 4)
    rf = e1c(a, label="H_miss")
    put_ci("EIaFusionDRoc", rf["delta_roc"]["point"], rf["delta_roc"]["ci"], True, 4)
    # No-CNN-panel ablation: same 702 E1a regions, CNN panel removed from the image; paired
    # class-stratified bootstrap of (no panel - with panel).
    nc = load(RES / "e1a_no_cnn_panel_20261109/per_region.json")
    rn = e1a(nc, a)
    for k, lab in (("a1", "Aone"), ("se", "Se")):
        put_ci(f"EIaNoPanel{lab}Auc", rn["auc"][k]["point"], rn["auc"][k]["ci"])
        d = rn["delta"][f"{k}-paper_{k}"]
        put_ci(f"EIaNoPanel{lab}D", d["point"], d["ci"], True)
    # Appendix rendered examples (one H_miss hotspot and one C_neg clean region from E1a).
    for tag, pid in (
        ("AppHmiss", "10024-zero-riscy-b-3-c2-u0.9-m3-p3-f1"),
        ("AppCneg", "8547-zero-riscy-a-3-c2-u0.75-m4-p6-f0"),
    ):
        row = a[pid]
        put(f"{tag}Label", f(row["label_strength"], d=3))
        put(f"{tag}Cnn", f(row["cnn_peak"], d=3))
        put(f"{tag}Aone", f(row["a1"], d=2))
        put(f"{tag}Se", f(row["se_mean"], d=2))


def e2() -> None:
    section("E2 model families")
    fams = {"InternVL": "InternVL3-9B-4bit", "Gemma": "gemma-3-12b-it-4bit", "QwenThree": "Qwen3-VL-8B-Instruct-4bit"}
    for tag, fam in fams.items():
        a = json.loads((RES / "e2_full" / fam / "analysis.json").read_text())
        for k, lab in (("a1", "Aone"), ("se", "Se")):
            put_ci(f"ETwo{tag}EIa{lab}Auc", a["e1a"]["auc"][k]["point"], a["e1a"]["auc"][k]["ci"])
            for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr"), ("ece", "Ece")):
                put_ci(f"ETwo{tag}EIb{lab}{ml}", a["e1b"]["metrics"][k][m]["point"], a["e1b"]["metrics"][k][m]["ci"])
        put_ci(f"ETwo{tag}EIcDRoc", a["e1c"]["delta_roc"]["point"], a["e1c"]["delta_roc"]["ci"], True, 4)
        put_ci(f"ETwo{tag}EIcDPr", a["e1c"]["delta_pr"]["point"], a["e1c"]["delta_pr"]["ci"], True, 4)
        put_ci(f"ETwo{tag}EIaFusionDRoc", a["e1a_fusion"]["delta_roc"]["point"], a["e1a_fusion"]["delta_roc"]["ci"], True, 4)


def e1d() -> None:
    section("E1d random regions")
    d = json.loads((RES / "e1d_random_n1000_20261124/analysis.json").read_text())
    put("EIdN", f"{d['n']:,}"); put("EIdNpos", str(d["n_pos"])); put("EIdBase", f(d["population_base_rate"]))
    put("EIdGroups", str(d["n_groups"])); put("EIdNmiss", str(d["n_miss"])); put("EIdNneg", str(d["n_cnn_negative"]))
    for k, lab in (("cnn", "Cnn"), ("a1", "Aone"), ("se", "Se"), ("fused", "Fused"), ("cnn_cf", "CnnCf")):
        for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr"), ("ece", "Ece"), ("miss_auc", "Miss")):
            x = d["metrics"][k][m]
            put_ci(f"EId{lab}{ml}", x["point"], x["ci"])
    for k, lab in (("a1-cnn", "AoneMinusCnn"), ("se-cnn", "SeMinusCnn"), ("fused-cnn_cf", "FusedMinusCnn")):
        for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr"), ("ece", "Ece"), ("miss_auc", "Miss")):
            x = d["delta"][k][m]
            put_ci(f"EId{lab}{ml}", x["point"], x["ci"], True, 4 if k == "fused-cnn_cf" else 3)


def e4() -> None:
    section("E4 selective review (per 1000 regions)")
    e = json.loads((RES / "e4_selective_review/analysis.json").read_text())
    sets = {"Rand": "E1d random regions | Qwen2.5-VL-7B (paper)", "Lab": "E1b label-argmax | Qwen2.5-VL-7B (paper)",
            "LabInternVL": "E1b label-argmax | InternVL3-9B", "LabGemma": "E1b label-argmax | Gemma-3-12B",
            "LabQwenThree": "E1b label-argmax | Qwen3-VL-8B"}
    for tag, key in sets.items():
        x = e[key]
        for pol, pl in (("cnn", "Cnn"), ("fused", "Fused"), ("cascade", "Cascade"), ("random", "Random")):
            for kind, kl in (("err", "Err"), ("miss", "Miss")):
                for b, bl in (("0.00", "Zero"), ("0.05", "Five"), ("0.10", "Ten")):
                    v = x["estimates"][f"{pol}.{kind}.{b}"]
                    put_ci(f"EIV{tag}{pl}{kl}{bl}", v["point"], v["ci"], d=1)
        for k, v in x["deltas"].items():
            m = re.fullmatch(r"(fused|cascade|vlm_replace)-cnn\.(err|miss)\.(0\.05|0\.10)", k)
            if m:
                pol = {"fused": "Fused", "cascade": "Cascade", "vlm_replace": "Replace"}[m[1]]
                put_ci(f"EIV{tag}D{pol}{m[2].title()}{'Five' if m[3] == '0.05' else 'Ten'}", v["point"], v["ci"], True, 1)
            elif k in ("fused-cnn.area", "cascade-cnn.area"):
                put_ci(f"EIV{tag}D{'Fused' if k.startswith('fused') else 'Cascade'}Area", v["point"], v["ci"], True)
            elif k == "aurc.fused-cnn":  # AURC reported x1000
                put_ci(f"EIV{tag}DAurc", 1e3 * v["point"], [1e3 * c for c in v["ci"]], True, 2)
        for k in ("aurc.cnn", "aurc.fused"):
            if k in x["estimates"]:
                v = x["estimates"][k]
                put_ci(f"EIV{tag}Aurc{'Cnn' if k.endswith('cnn') else 'Fused'}", 1e3 * v["point"],
                       [1e3 * c for c in v["ci"]], d=2)


def debate() -> None:
    section("Q2 matched-control debate, Qwen2.5-VL-7B (CUDA bfloat16), n=2000")
    v = json.loads((RES / "corrected_debate_bf16_n2000_Qwen2.5-VL-7B-Instruct/evaluation.json").read_text())
    r0 = json.loads((RES / "phase7_arms_v3gm_n2000_v2/summary.json").read_text())["overall"]["R0"]
    assert r0["n"] == v["n"]
    put("DebCnnRoc", f(r0["roc_auc"]))
    put("DebCnnEce", f(r0["ece"]))
    put("DebCnnAurc", f(r0["aurc"]))
    put("DebCnnFlag", f(r0["flag_rate"]))
    put("DebN", str(v["n"])); put("DebNpos", str(v["positives"]))
    for cfg in ("H", "X"):
        c = v["configurations"][cfg]
        for r, rl in (("single", "Single"), ("r1", "RoundOne"), ("own_fixed", "Own"), ("peer_fixed", "Peer")):
            x = c["readouts"][r]
            for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc"), ("flag", "Flag")):
                put(f"Deb{cfg}{rl}{ml}", f(x[m]))
        pb = c["paired_bootstrap"]["peer_fixed_minus_own_fixed"]
        for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc")):
            pt = c["readouts"]["peer_fixed"][m] - c["readouts"]["own_fixed"][m]
            put_ci(f"Deb{cfg}PeerMinusOwn{ml}", pt, pb[f"{m}_ci"], True)
        pv = c["provenance"]
        put(f"Deb{cfg}Fallback", str(pv["fallback_messages"]))


def debate_families() -> None:
    """Pre-registered n=2000 CUDA bfloat16 replications of the corrected debate across model
    families; a family is emitted only once its run is complete (watch.log RUN COMPLETE)."""
    fams = {"InternVL": "InternVL3-9B", "Gemma": "gemma-3-12b-it",
            "QwenThree": "Qwen3-VL-8B-Instruct"}
    for tag, fam in fams.items():
        run = RES / f"corrected_debate_bf16_n2000_{fam}"
        ev = run / "evaluation.json"
        if not ev.exists() or "RUN COMPLETE" not in (run / "watch.log").read_text():
            continue
        section(f"Q2 corrected debate replication (CUDA bfloat16), {fam}")
        v = json.loads(ev.read_text())
        put(f"Deb{tag}N", str(v["n"]))
        for cfg in ("H", "X"):
            c = v["configurations"][cfg]
            for r, rl in (("single", "Single"), ("r1", "RoundOne"), ("own_fixed", "Own"), ("peer_fixed", "Peer")):
                x = c["readouts"][r]
                for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc"), ("flag", "Flag")):
                    put(f"Deb{tag}{cfg}{rl}{ml}", f(x[m]))
            pb = c["paired_bootstrap"]["peer_fixed_minus_own_fixed"]
            for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc")):
                pt = c["readouts"]["peer_fixed"][m] - c["readouts"]["own_fixed"][m]
                put_ci(f"Deb{tag}{cfg}PeerMinusOwn{ml}", pt, pb[f"{m}_ci"], True)
            pv = c["provenance"]
            put(f"Deb{tag}{cfg}Fallback", str(pv["fallback_messages"]))


def debate_precision_sensitivity() -> None:
    """Paired cross-backend/precision comparison (CUDA bfloat16 vs. local MLX 4-bit) on the
    three families with complete n=2000 runs under both stacks."""
    pairs = (
        ("QwenTwoFive", "corrected_debate_20260922_v3_n2000", "corrected_debate_bf16_n2000_Qwen2.5-VL-7B-Instruct"),
        ("InternVL", "corrected_debate_v3_n2000_InternVL3-9B-4bit", "corrected_debate_bf16_n2000_InternVL3-9B"),
        ("Gemma", "corrected_debate_v3_n2000_gemma-3-12b-it-4bit", "corrected_debate_bf16_n2000_gemma-3-12b-it"),
    )
    for tag, mlx_dir, cuda_dir in pairs:
        ev = RES / mlx_dir / "evaluation.json"
        vs_path = RES / cuda_dir / "vs_mlx4bit.json"
        if not ev.exists() or not vs_path.exists():
            continue
        section(f"Q2 debate MLX 4-bit vs CUDA bfloat16 sensitivity, {tag}")
        vm = json.loads(ev.read_text())
        vs = json.loads(vs_path.read_text())
        for cfg in ("H", "X"):
            cm = vm["configurations"][cfg]
            for r, rl in (("own_fixed", "Own"), ("peer_fixed", "Peer")):
                x = cm["readouts"][r]
                for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc"), ("flag", "Flag")):
                    put(f"DebMlx{tag}{cfg}{rl}{ml}", f(x[m]))
            pb_m = cm["paired_bootstrap"]["peer_fixed_minus_own_fixed"]
            for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc")):
                pt = cm["readouts"]["peer_fixed"][m] - cm["readouts"]["own_fixed"][m]
                put_ci(f"DebMlx{tag}{cfg}PeerMinusOwn{ml}", pt, pb_m[f"{m}_ci"], True)

            cv = vs["configurations"][cfg]
            pd = cv["point_diffs_bf16_minus_4bit"]
            pbm = cv["paired_bootstrap"]
            for src_key, boot_key, label in (
                ("own_fixed", "bf16_minus_4bit_own", "OwnD"),
                ("peer_fixed", "bf16_minus_4bit_peer", "PeerD"),
                ("peer_minus_own_effect", "effect_diff_bf16_minus_4bit", "EffD"),
            ):
                for m, ml in (("roc", "Roc"), ("ece", "Ece"), ("aurc", "Aurc")):
                    put_ci(f"DebPrec{tag}{cfg}{label}{ml}", pd[src_key][m], pbm[boot_key][f"{m}_ci"], True)


def e3() -> None:
    section("E3 design-family transfer, 3 training seeds (lodo_v3)")
    s = json.loads((ROOT / "experiments/e3_lodo/lodo-v3-evaluation-summary.json").read_text())
    for fam, fl in (("RISCY", "Riscy"), ("RISCY-FPU", "Fpu")):
        agg = s["families"][fam]["seed_aggregate"]
        for m, d in agg["models"].items():
            ml = {"lo_riscy": "Full", "lo_fpu": "Full", "lo_riscy_n3164": "Matched", "lo_fpu_n3164": "Matched", "rev": "Rev"}[m]
            for k in ("roc", "ap"):
                put_ci(f"EIII{fl}{ml}{k.title()}", d[k]["mean"], d[k]["seed_mean_ci"]["ci95"])
                put(f"EIII{fl}{ml}{k.title()}Sd", f(d[k]["sd"]))
        for p, d in agg["paired"].items():
            pl = {"rev": "FullMinusRev", "n3164 - rev": "MatchedMinusRev", "full": "FullMinusMatched"}
            a, b = p.split(" - ")
            tag = ("MatchedMinusRev" if "n3164" in a else "FullMinusMatched" if "n3164" in b else "FullMinusRev")
            for k in ("roc", "ap"):
                put_ci(f"EIII{fl}{tag}{k.title()}", d[k]["mean"], d[k]["seed_mean_ci"]["ci95"], True)
                put(f"EIII{fl}{tag}{k.title()}Sd", f(d[k]["sd"]))
                put(f"EIII{fl}{tag}{k.title()}Signs", str(d[k]["same_sign_seeds"]))


def e3_readout() -> None:
    section("E3 held-out VLM readout (pre-registered 2026-12-02)")
    a = json.loads((RES / "e3_readout_analysis/analysis.json").read_text())
    tags = {"rev": "Rev", "lo_riscy": "LoRiscy", "lo_fpu": "LoFpu"}
    for fold, t in tags.items():
        r = a["p1"][fold]
        put(f"EIIIr{t}N", f"{r['n']:,}"); put(f"EIIIr{t}Pos", f"{r['n_pos']:,}")
        put(f"EIIIr{t}Base", f(r["base_rate"]))
        for k, kl in (("cnn", "Cnn"), ("a1", "Aone"), ("se", "Se")):
            for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr"), ("ece", "Ece")):
                put_ci(f"EIIIr{t}{kl}{ml}", r["metrics"][k][m]["point"], r["metrics"][k][m]["ci"])
        for d, dl in (("a1-cnn", "AoneMinusCnn"), ("se-cnn", "SeMinusCnn")):
            for m, ml in (("roc_auc", "Roc"), ("pr_auc", "Pr")):
                put_ci(f"EIIIr{t}{dl}{ml}", r["delta"][d][m]["point"], r["delta"][d][m]["ci"], True)
        q = a["p2"][fold]
        put(f"EIIIr{t}Groups", str(q["n_groups"]))
        put(f"EIIIr{t}CfCnnRoc", f(q["cnn"]["roc_auc"])); put(f"EIIIr{t}FusedRoc", f(q["fused"]["roc_auc"]))
        put(f"EIIIr{t}CfCnnEce", f(q["cnn"]["ece"])); put(f"EIIIr{t}FusedEce", f(q["fused"]["ece"]))
        put_ci(f"EIIIr{t}FusionDRoc", q["delta_roc"]["point"], q["delta_roc"]["ci"], True, 4)
        put_ci(f"EIIIr{t}FusionDPr", q["delta_pr"]["point"], q["delta_pr"]["ci"], True, 4)
        c = a["p3"][fold]
        put(f"EIIIr{t}MissN", f"{c['n']:,}"); put(f"EIIIr{t}MissH", str(c["n_hmiss"]))
        for k, kl in (("cnn", "Cnn"), ("a1", "Aone"), ("se", "Se")):
            put_ci(f"EIIIr{t}Miss{kl}Auc", c["auc"][k]["point"], c["auc"][k]["ci"])
        for s_, m in a["p6"][fold].items():
            put_ci(f"EIIIr{t}Seed{s_}Roc", m["roc_auc"]["point"], m["roc_auc"]["ci"])
    rocs = [m["roc_auc"]["point"] for fl in a["p6"].values() for m in fl.values()]
    put("EIIIrSeedRocMin", f(min(rocs))); put("EIIIrSeedRocMax", f(max(rocs)))
    for fold in ("lo_riscy", "lo_fpu"):
        t = tags[fold]; r = a["p5"][fold]
        for k, kl in (("a1", "Aone"), ("se", "Se")):
            put_ci(f"EIIIr{t}Rho{kl}", r["spearman"][k]["point"], r["spearman"][k]["ci"], True)
            put_ci(f"EIIIr{t}PanelD{kl}", r["auc_lo_minus_rev"][k]["point"], r["auc_lo_minus_rev"][k]["ci"], True)
        put(f"EIIIr{t}AoneSame", f"{100 * r['identical_frac']['a1']:.0f}\\%")


def main() -> None:
    LINES.append("% AUTO-GENERATED by paper/todaes/make_numbers.py -- do not edit by hand.")
    for fn in (e1_paper, e2, e1d, e4, debate, debate_families, debate_precision_sensitivity, e3, e3_readout):
        fn()
    OUT.write_text("\n".join(LINES) + "\n")
    print(f"wrote {OUT} ({sum(l.startswith(chr(92)) for l in LINES)} macros)")


if __name__ == "__main__":
    main()
