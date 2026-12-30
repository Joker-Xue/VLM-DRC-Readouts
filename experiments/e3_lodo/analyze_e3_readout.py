"""E3 held-out VLM readout analysis, exactly as pre-registered in decisions-log.md (2026-12-02).

Folds (seed-42 fold CNN drives the CNN_prior panel and cnn_peak): rev (primary, cross-design OOD),
lo_riscy / lo_fpu (secondary, near in-distribution). Regions = label-argmax, same patch -> same
region in every fold, so rev and lo_* are paired on shared patches.

P1  ROC-AUC / PR-AUC / 10-bin ECE of cnn_peak, a1, se_mean; class-stratified bootstrap (B=2000,
    seed 42, as E1b); paired VLM - CNN deltas on the same resamples.
P2  (primary) cross-fitted logistic fusion [logit cnn_peak, logit se_mean, a1] vs the same procedure
    on [logit cnn_peak] alone; GroupKFold(5) over design-condition groups
    (evaluate_lodo.group_of = family-variant-macros-clock); whole-group bootstrap B=2000.
    Gain claimed only if the 95% CI lower bound of delta ROC > 0. delta PR reported alongside.
P3  On the fold-CNN-negative subset (cnn_peak < 0.1): AUC H_miss vs C_neg for cnn, a1, se; n.
P4  Descriptive comparison with in-distribution E1b (different patches, no paired test).
P5  (secondary) rev vs lo_* on shared patches: Spearman between the fold difference in VLM score
    and the fold difference in CNN peak; paired AUC difference of the VLM between folds.
P6  (secondary) seed-43/44 fold-CNN peaks on the same regions: ROC / PR (CNN side only).

Run (from paper&experiment/):
    PYTHONPATH=. python3 experiments/e3_lodo/analyze_e3_readout.py
Writes experiments/results/e3_readout_analysis/{analysis.json, analysis.md}.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from experiments.e3_lodo.evaluate_lodo import group_of
from experiments.eval.analyze_e2 import PAPER_E1B, ap, auc, ci, ece, logit

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
EVID = ROOT / "data/evidence_cache"
OUT = RES / "e3_readout_analysis"
FOLDS = ("rev", "lo_riscy", "lo_fpu")
B = 2000
SEED = 42
THR = 0.1
METRICS = {"roc_auc": auc, "pr_auc": ap, "ece": ece}


def load_fold(fold: str) -> dict[str, dict]:
    rows = {r["patch_id"]: r for r in json.loads((RES / f"e3_readout_{fold}/per_region.json").read_text())}
    seeds = {}
    with open(EVID / f"e3_{fold}_evidence.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            if r["patch_id"] in rows:
                seeds[r["patch_id"]] = r["cnn_peak_seeds"]
    assert set(seeds) == set(rows), f"{fold}: evidence cache misses sampled patches"
    for pid, r in rows.items():
        assert abs(seeds[pid]["42"] - r["cnn_peak"]) < 1e-6, f"{fold}/{pid}: seed-42 peak mismatch"
        r["cnn_peak_s43"] = seeds[pid]["43"]
        r["cnn_peak_s44"] = seeds[pid]["44"]
    return rows


def arrays(rows: dict, ids: list[str]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    y = np.array([bool(rows[i]["is_hotspot"]) for i in ids])
    S = {"cnn": np.array([rows[i]["cnn_peak"] for i in ids]),
         "a1": np.array([rows[i]["a1"] for i in ids]),
         "se": np.array([rows[i]["se_mean"] for i in ids])}
    return y, S


def stratified_boot(S: dict, y: np.ndarray, metrics: dict, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    H, C = np.where(y)[0], np.where(~y)[0]
    bs = {(k, m): [] for k in S for m in metrics}
    for _ in range(B):
        ix = np.concatenate([rng.choice(H, len(H)), rng.choice(C, len(C))])
        for k, v in S.items():
            for m, f in metrics.items():
                bs[(k, m)].append(f(v[ix], y[ix]))
    return {k: np.array(v) for k, v in bs.items()}


def p1(rows: dict) -> dict:
    ids = sorted(rows)
    y, S = arrays(rows, ids)
    bs = stratified_boot(S, y, METRICS)
    out = {"n": len(ids), "n_pos": int(y.sum()), "base_rate": float(y.mean()), "metrics": {}, "delta": {}}
    for k, v in S.items():
        out["metrics"][k] = {m: {"point": f(v, y), "ci": ci(bs[(k, m)])} for m, f in METRICS.items()}
    for a in ("a1", "se"):
        out["delta"][f"{a}-cnn"] = {m: {"point": out["metrics"][a][m]["point"] - out["metrics"]["cnn"][m]["point"],
                                        "ci": ci(bs[(a, m)] - bs[("cnn", m)])} for m in METRICS}
    return out


def p2(rows: dict) -> dict:
    ids = sorted(rows)
    y = np.array([int(rows[i]["is_hotspot"]) for i in ids])
    g = np.array([group_of(i) for i in ids])
    X = np.column_stack([logit(np.array([rows[i]["cnn_peak"] for i in ids])),
                         logit(np.array([rows[i]["se_mean"] for i in ids])),
                         np.array([rows[i]["a1"] for i in ids])])
    fused = np.zeros(len(ids)); cnn = np.zeros(len(ids))
    for tr, te in GroupKFold(n_splits=5).split(X, y, g):
        fused[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        cnn[te] = LogisticRegression(max_iter=1000).fit(X[tr, :1], y[tr]).predict_proba(X[te, :1])[:, 1]
    yb = y.astype(bool)
    groups = np.unique(g)
    idx = {k: np.where(g == k)[0] for k in groups}
    rng = np.random.default_rng(SEED)
    d_roc, d_pr, skipped = [], [], 0
    for _ in range(B):
        ix = np.concatenate([idx[k] for k in rng.choice(groups, len(groups))])
        if y[ix].min() == y[ix].max():
            skipped += 1
            continue
        d_roc.append(auc(fused[ix], yb[ix]) - auc(cnn[ix], yb[ix]))
        d_pr.append(ap(fused[ix], y[ix]) - ap(cnn[ix], y[ix]))
    dr = {"point": auc(fused, yb) - auc(cnn, yb), "ci": ci(d_roc)}
    return {"n": len(ids), "n_groups": int(len(groups)), "skipped_resamples": skipped,
            "cnn": {"roc_auc": auc(cnn, yb), "pr_auc": ap(cnn, y), "ece": ece(cnn, y)},
            "fused": {"roc_auc": auc(fused, yb), "pr_auc": ap(fused, y), "ece": ece(fused, y)},
            "delta_roc": dr, "delta_pr": {"point": ap(fused, y) - ap(cnn, y), "ci": ci(d_pr)},
            "gain": bool(dr["ci"][0] > 0)}


def p3(rows: dict) -> dict:
    ids = sorted(i for i in rows if rows[i]["cnn_peak"] < THR)
    assert all(rows[i]["stratum"] in ("H_miss", "C_neg") for i in ids), "stratum/threshold mismatch"
    y = np.array([rows[i]["stratum"] == "H_miss" for i in ids])
    _, S = arrays(rows, ids)
    bs = stratified_boot(S, y, {"roc_auc": auc})
    out = {"n": len(ids), "n_hmiss": int(y.sum()), "n_cneg": int((~y).sum()), "auc": {}, "delta": {}}
    for k, v in S.items():
        out["auc"][k] = {"point": auc(v, y), "ci": ci(bs[(k, "roc_auc")])}
    for a in ("a1", "se"):
        out["delta"][f"{a}-cnn"] = {"point": out["auc"][a]["point"] - out["auc"]["cnn"]["point"],
                                    "ci": ci(bs[(a, "roc_auc")] - bs[("cnn", "roc_auc")])}
    return out


def p4() -> dict:
    rows = {r["patch_id"]: r for r in json.loads(PAPER_E1B.read_text())}
    return p1(rows)


def p5(rev: dict, lo: dict) -> dict:
    ids = sorted(lo)
    assert set(ids) <= set(rev), "lo fold patches must be a subset of rev"
    y = np.array([bool(lo[i]["is_hotspot"]) for i in ids])
    assert all(bool(rev[i]["is_hotspot"]) == bool(lo[i]["is_hotspot"]) for i in ids)
    d_cnn = np.array([lo[i]["cnn_peak"] - rev[i]["cnn_peak"] for i in ids])
    out = {"n": len(ids), "spearman": {}, "auc_lo_minus_rev": {}, "identical_frac": {}}
    rng = np.random.default_rng(SEED)
    H, C = np.where(y)[0], np.where(~y)[0]
    boots = [np.concatenate([rng.choice(H, len(H)), rng.choice(C, len(C))]) for _ in range(B)]
    for key, fld in (("a1", "a1"), ("se", "se_mean")):
        a_lo = np.array([lo[i][fld] for i in ids]); a_rev = np.array([rev[i][fld] for i in ids])
        d_v = a_lo - a_rev
        rho = spearmanr(d_v, d_cnn).statistic
        rb = [spearmanr(d_v[ix], d_cnn[ix]).statistic for ix in boots]
        out["spearman"][key] = {"point": float(rho), "ci": ci(np.nan_to_num(rb))}
        db = [auc(a_lo[ix], y[ix]) - auc(a_rev[ix], y[ix]) for ix in boots]
        out["auc_lo_minus_rev"][key] = {"point": auc(a_lo, y) - auc(a_rev, y), "ci": ci(db),
                                        "lo": auc(a_lo, y), "rev": auc(a_rev, y)}
        out["identical_frac"][key] = float(np.mean(np.isclose(a_lo, a_rev)))
    c_lo = np.array([lo[i]["cnn_peak"] for i in ids]); c_rev = np.array([rev[i]["cnn_peak"] for i in ids])
    out["cnn_auc"] = {"lo": auc(c_lo, y), "rev": auc(c_rev, y)}
    return out


def p6(rows: dict) -> dict:
    ids = sorted(rows)
    y = np.array([bool(rows[i]["is_hotspot"]) for i in ids])
    S = {s: np.array([rows[i][k] for i in ids])
         for s, k in (("42", "cnn_peak"), ("43", "cnn_peak_s43"), ("44", "cnn_peak_s44"))}
    bs = stratified_boot(S, y, {"roc_auc": auc, "pr_auc": ap})
    return {s: {m: {"point": f(v, y), "ci": ci(bs[(s, m)])} for m, f in (("roc_auc", auc), ("pr_auc", ap))}
            for s, v in S.items()}


def fmt(x: dict, sign: bool = False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(x['point'])} [{f.format(x['ci'][0])}, {f.format(x['ci'][1])}]"


def report(res: dict) -> str:
    L = ["# E3 held-out VLM readout — pre-registered analysis (decisions-log 2026-12-02)", ""]
    names = {"cnn": "fold CNN peak", "a1": "VLM A1", "se": "VLM SE mean"}
    for fold in (*FOLDS, "e1b_in_distribution"):
        r = res["p1"][fold] if fold != "e1b_in_distribution" else res["p4_e1b"]
        tag = " (P4 reference, official DRC.pth, zero-riscy)" if fold == "e1b_in_distribution" else ""
        L += [f"## P1 {fold}{tag}: n={r['n']}, positives={r['n_pos']} ({r['base_rate']:.3f})", "",
              "| readout | ROC-AUC | PR-AUC | ECE |", "|---|--:|--:|--:|"]
        for k in ("cnn", "a1", "se"):
            m = r["metrics"][k]
            L.append(f"| {names[k]} | {fmt(m['roc_auc'])} | {fmt(m['pr_auc'])} | {fmt(m['ece'])} |")
        for d, v in r["delta"].items():
            L.append(f"| Δ {d} | {fmt(v['roc_auc'], True)} | {fmt(v['pr_auc'], True)} | {fmt(v['ece'], True)} |")
        L.append("")
    L += ["## P2 (primary) cross-fitted fusion vs CNN", "",
          "| fold | groups | CNN ROC | fused ROC | ΔROC | ΔPR | gain (CI lo > 0) |", "|---|--:|--:|--:|--:|--:|---|"]
    for fold in FOLDS:
        r = res["p2"][fold]
        L.append(f"| {fold} | {r['n_groups']} | {r['cnn']['roc_auc']:.3f} | {r['fused']['roc_auc']:.3f} | "
                 f"{fmt(r['delta_roc'], True)} | {fmt(r['delta_pr'], True)} | {'YES' if r['gain'] else 'no'} |")
    L += ["", "## P3 fold-CNN-negative subset (cnn_peak < 0.1): H_miss vs C_neg", "",
          "| fold | n (H_miss/C_neg) | CNN | A1 | SE | ΔA1−CNN | ΔSE−CNN |", "|---|--:|--:|--:|--:|--:|--:|"]
    for fold in FOLDS:
        r = res["p3"][fold]
        L.append(f"| {fold} | {r['n']} ({r['n_hmiss']}/{r['n_cneg']}) | {fmt(r['auc']['cnn'])} | "
                 f"{fmt(r['auc']['a1'])} | {fmt(r['auc']['se'])} | {fmt(r['delta']['a1-cnn'], True)} | "
                 f"{fmt(r['delta']['se-cnn'], True)} |")
    L += ["", "## P5 panel dependence (lo_* vs rev on shared patches)", "",
          "| fold | n | CNN ROC lo / rev | ρ(ΔA1, ΔCNN) | ρ(ΔSE, ΔCNN) | AUC A1 lo−rev | AUC SE lo−rev | A1 identical |",
          "|---|--:|--:|--:|--:|--:|--:|--:|"]
    for fold in FOLDS[1:]:
        r = res["p5"][fold]
        L.append(f"| {fold} | {r['n']} | {r['cnn_auc']['lo']:.3f} / {r['cnn_auc']['rev']:.3f} | "
                 f"{fmt(r['spearman']['a1'], True)} | {fmt(r['spearman']['se'], True)} | "
                 f"{fmt(r['auc_lo_minus_rev']['a1'], True)} | {fmt(r['auc_lo_minus_rev']['se'], True)} | "
                 f"{r['identical_frac']['a1']:.2f} |")
    L += ["", "## P6 fold-CNN seed robustness (same regions)", "", "| fold | seed | ROC-AUC | PR-AUC |", "|---|--:|--:|--:|"]
    for fold in FOLDS:
        for s, m in res["p6"][fold].items():
            L.append(f"| {fold} | {s} | {fmt(m['roc_auc'])} | {fmt(m['pr_auc'])} |")
    return "\n".join(L) + "\n"


def main() -> None:
    data = {f: load_fold(f) for f in FOLDS}
    res = {"protocol": "decisions-log.md 2026-12-02", "B": B, "seed": SEED, "thr": THR,
           "p1": {f: p1(data[f]) for f in FOLDS},
           "p2": {f: p2(data[f]) for f in FOLDS},
           "p3": {f: p3(data[f]) for f in FOLDS},
           "p4_e1b": p4(),
           "p5": {f: p5(data["rev"], data[f]) for f in FOLDS[1:]},
           "p6": {f: p6(data[f]) for f in FOLDS}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    md = report(res)
    (OUT / "analysis.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
