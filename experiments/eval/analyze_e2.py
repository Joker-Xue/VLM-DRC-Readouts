"""E2 analysis: one VLM family vs the paper model (Qwen2.5-VL-7B) on the identical E1a / E1b sets.

E1a  (234 H_miss vs 468 C_neg): ROC-AUC with stratified bootstrap CIs; paired AUC deltas vs the paper
     model and vs the CNN peak (same regions, same resamples).
E1b  (stratified n≈2000, all strata): ROC-AUC / PR-AUC (average precision) / 10-bin ECE with
     bootstrap CIs; paired deltas vs the paper model.
E1c  cross-fitted logistic fusion [logit(cnn_peak), logit(se_mean), a1] vs CNN alone, GroupKFold(5)
     over design-condition groups (patch_id tokens [1:6]), cluster bootstrap over groups.

Usage:
  python experiments/eval/analyze_e2.py --model-dir experiments/results/e2_full/gemma-3-12b-it-4bit
Writes <model-dir>/analysis.md and analysis.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
PAPER_E1A = ROOT / "experiments/results/e1a_cnn_negative_20261108/per_region.json"
PAPER_E1B = ROOT / "experiments/results/e1b_label_argmax_n2000_20261108/per_region.json"
B = 2000
SEED = 42
EPS = 1e-4


def load(p: Path) -> dict[str, dict]:
    return {r["patch_id"]: r for r in json.loads(Path(p).read_text())}


def auc(s: np.ndarray, y: np.ndarray) -> float:
    """Mann-Whitney ROC-AUC, ties = 1/2."""
    r = rankdata(s)
    n1 = int(y.sum()); n0 = len(y) - n1
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def ap(s: np.ndarray, y: np.ndarray) -> float:
    """Average precision with tie groups handled as a block (sklearn semantics)."""
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def ece(s: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    idx = np.minimum((s * bins).astype(int), bins - 1)
    tot = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            tot += m.sum() / len(s) * abs(s[m].mean() - y[m].mean())
    return float(tot)


def ci(v) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def group_of(pid: str) -> str:
    return "-".join(pid.split("-")[1:6])


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def e1a(model: dict, paper: dict) -> dict:
    ids = sorted(set(model) & set(paper))
    assert set(model) == set(paper), "E1a sets differ from the paper model's"
    y = np.array([model[i]["stratum"] == "H_miss" for i in ids])
    S = {"cnn": np.array([model[i]["cnn_peak"] for i in ids]),
         "a1": np.array([model[i]["a1"] for i in ids]),
         "se": np.array([model[i]["se_mean"] for i in ids]),
         "paper_a1": np.array([paper[i]["a1"] for i in ids]),
         "paper_se": np.array([paper[i]["se_mean"] for i in ids])}
    pairs = {"a1-paper_a1": ("a1", "paper_a1"), "se-paper_se": ("se", "paper_se"),
             "a1-cnn": ("a1", "cnn"), "se-cnn": ("se", "cnn")}
    rng = np.random.default_rng(SEED)
    H, C = np.where(y)[0], np.where(~y)[0]
    bs = {k: [] for k in S}
    for _ in range(B):
        ix = np.concatenate([rng.choice(H, len(H)), rng.choice(C, len(C))])
        for k, v in S.items():
            bs[k].append(auc(v[ix], y[ix]))
    out = {"n": len(ids), "n_pos": int(y.sum()),
           "auc": {k: {"point": auc(v, y), "ci": ci(bs[k])} for k, v in S.items()},
           "delta": {}}
    for name, (a, b) in pairs.items():
        d = np.array(bs[a]) - np.array(bs[b])
        out["delta"][name] = {"point": auc(S[a], y) - auc(S[b], y), "ci": ci(d)}
    return out


def e1b(model: dict, paper: dict) -> dict:
    assert set(model) == set(paper), "E1b sets differ from the paper model's"
    ids = sorted(model)
    y = np.array([bool(model[i]["is_hotspot"]) for i in ids])
    S = {"cnn": np.array([model[i]["cnn_peak"] for i in ids]),
         "a1": np.array([model[i]["a1"] for i in ids]),
         "se": np.array([model[i]["se_mean"] for i in ids]),
         "paper_a1": np.array([paper[i]["a1"] for i in ids]),
         "paper_se": np.array([paper[i]["se_mean"] for i in ids])}
    metrics = {"roc_auc": auc, "pr_auc": ap, "ece": ece}
    rng = np.random.default_rng(SEED)
    H, C = np.where(y)[0], np.where(~y)[0]
    bs = {(k, m): [] for k in S for m in metrics}
    for _ in range(B):
        ix = np.concatenate([rng.choice(H, len(H)), rng.choice(C, len(C))])
        for k, v in S.items():
            for m, f in metrics.items():
                bs[(k, m)].append(f(v[ix], y[ix]))
    out = {"n": len(ids), "n_pos": int(y.sum()), "base_rate": float(y.mean()), "metrics": {}, "delta": {}}
    for k, v in S.items():
        out["metrics"][k] = {m: {"point": f(v, y), "ci": ci(bs[(k, m)])} for m, f in metrics.items()}
    for a, b in (("a1", "paper_a1"), ("se", "paper_se")):
        out["delta"][f"{a}-{b}"] = {m: {"point": out["metrics"][a][m]["point"] - out["metrics"][b][m]["point"],
                                        "ci": ci(np.array(bs[(a, m)]) - np.array(bs[(b, m)]))}
                                    for m in metrics}
    return out


def e1c(model: dict, label: str = "is_hotspot") -> dict:
    """label='is_hotspot' on E1b (E1c proper); label='H_miss' on E1a = does the VLM add information
    beyond the CNN score on the CNN-missed set (rules out 'the VLM just re-reads the CNN_prior panel')."""
    ids = sorted(model)
    y = np.array([int(model[i]["stratum"] == "H_miss") if label == "H_miss" else int(model[i]["is_hotspot"])
                  for i in ids])
    g = np.array([group_of(i) for i in ids])
    cnn = np.array([model[i]["cnn_peak"] for i in ids])
    X = np.column_stack([logit(cnn), logit(np.array([model[i]["se_mean"] for i in ids])),
                         np.array([model[i]["a1"] for i in ids])])
    # Baseline is the SAME cross-fitted procedure on logit(cnn_peak) alone (as in E1c), so the delta
    # isolates the VLM features rather than per-fold recalibration of the CNN score.
    fused = np.zeros(len(ids)); cnn_cf = np.zeros(len(ids))
    gkf = GroupKFold(n_splits=5)
    for tr, te in gkf.split(X, y, g):
        fused[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        cnn_cf[te] = LogisticRegression(max_iter=1000).fit(X[tr, :1], y[tr]).predict_proba(X[te, :1])[:, 1]
    raw_cnn = cnn
    cnn = cnn_cf
    groups = np.unique(g)
    rng = np.random.default_rng(SEED)
    d_roc, d_pr = [], []
    for _ in range(B):
        pick = rng.choice(groups, len(groups))
        ix = np.concatenate([np.where(g == k)[0] for k in pick])
        if y[ix].min() == y[ix].max():
            continue
        d_roc.append(auc(fused[ix], y[ix].astype(bool)) - auc(cnn[ix], y[ix].astype(bool)))
        d_pr.append(ap(fused[ix], y[ix]) - ap(cnn[ix], y[ix]))
    yb = y.astype(bool)
    return {"n_groups": int(len(groups)),
            "cnn_raw": {"roc_auc": auc(raw_cnn, yb), "pr_auc": ap(raw_cnn, y)},
            "cnn": {"roc_auc": auc(cnn, yb), "pr_auc": ap(cnn, y)},
            "fused": {"roc_auc": auc(fused, yb), "pr_auc": ap(fused, y)},
            "delta_roc": {"point": auc(fused, yb) - auc(cnn, yb), "ci": ci(d_roc)},
            "delta_pr": {"point": ap(fused, y) - ap(cnn, y), "ci": ci(d_pr)}}


def fmt(x: dict, sign: bool = False) -> str:
    f = "{:+.3f}" if sign else "{:.3f}"
    return f"{f.format(x['point'])} [{f.format(x['ci'][0])}, {f.format(x['ci'][1])}]"


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--model-dir", required=True)
    a = ap_.parse_args()
    md = Path(a.model_dir)
    name = md.name
    res = {"model": name, "B": B, "seed": SEED}
    lines = [f"# E2 analysis — {name} vs paper model (Qwen2.5-VL-7B-4bit)", ""]
    if (md / "e1a/per_region.json").exists():
        r = res["e1a"] = e1a(load(md / "e1a/per_region.json"), load(PAPER_E1A))
        lines += [f"## E1a — H_miss vs C_neg (n={r['n']}, {r['n_pos']} H_miss)", "",
                  "| readout | ROC-AUC [95% CI] |", "|---|---|"]
        lines += [f"| {k} | {fmt(v)} |" for k, v in r["auc"].items()]
        lines += ["", "| paired delta | ΔAUC [95% CI] |", "|---|---|"]
        lines += [f"| {k} | {fmt(v, True)} |" for k, v in r["delta"].items()]
        c = res["e1a_fusion"] = e1c(load(md / "e1a/per_region.json"), label="H_miss")
        lines += ["", f"### E1a fusion — does the VLM add information beyond the CNN on CNN misses? "
                  f"(GroupKFold 5, {c['n_groups']} groups)", "",
                  f"- CNN alone, cross-fitted: ROC {c['cnn']['roc_auc']:.4f}; fused: ROC {c['fused']['roc_auc']:.4f}",
                  f"- ΔROC {c['delta_roc']['point']:+.4f} [{c['delta_roc']['ci'][0]:+.4f}, {c['delta_roc']['ci'][1]:+.4f}]; "
                  f"ΔPR {c['delta_pr']['point']:+.4f} [{c['delta_pr']['ci'][0]:+.4f}, {c['delta_pr']['ci'][1]:+.4f}]"]
        lines.append("")
    if (md / "e1b/per_region.json").exists():
        r = res["e1b"] = e1b(load(md / "e1b/per_region.json"), load(PAPER_E1B))
        lines += [f"## E1b — all strata, is_hotspot (n={r['n']}, base rate {r['base_rate']:.3f})", "",
                  "| readout | ROC-AUC | PR-AUC | ECE |", "|---|---|---|---|"]
        lines += [f"| {k} | {fmt(v['roc_auc'])} | {fmt(v['pr_auc'])} | {fmt(v['ece'])} |"
                  for k, v in r["metrics"].items()]
        lines += ["", "| paired delta | ΔROC-AUC | ΔPR-AUC | ΔECE |", "|---|---|---|---|"]
        lines += [f"| {k} | {fmt(v['roc_auc'], True)} | {fmt(v['pr_auc'], True)} | {fmt(v['ece'], True)} |"
                  for k, v in r["delta"].items()]
        c = res["e1c"] = e1c(load(md / "e1b/per_region.json"))
        lines += ["", f"## E1c — cross-fitted fusion vs CNN alone (GroupKFold 5, {c['n_groups']} groups)", "",
                  f"- CNN alone, cross-fitted: ROC {c['cnn']['roc_auc']:.4f} / PR {c['cnn']['pr_auc']:.4f} "
                  f"(raw score: ROC {c['cnn_raw']['roc_auc']:.4f} / PR {c['cnn_raw']['pr_auc']:.4f})",
                  f"- fused: ROC {c['fused']['roc_auc']:.4f} / PR {c['fused']['pr_auc']:.4f}",
                  f"- ΔROC {c['delta_roc']['point']:+.4f} [{c['delta_roc']['ci'][0]:+.4f}, {c['delta_roc']['ci'][1]:+.4f}]",
                  f"- ΔPR {c['delta_pr']['point']:+.4f} [{c['delta_pr']['ci'][0]:+.4f}, {c['delta_pr']['ci'][1]:+.4f}]"]
    lines += ["", f"Bootstrap B={B}, seed {SEED}; E1a/E1b resample within class, E1c resamples design groups."]
    (md / "analysis.md").write_text("\n".join(lines) + "\n")
    (md / "analysis.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
