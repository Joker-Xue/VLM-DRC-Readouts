"""E4 selective review: the CNN decides, the VLM is consulted only where the CNN is unsure.

Pre-registered in decisions-log.md (2026-11-26) before any result was seen. Uses stored
per-region scores only (no new inference).

Data
  primary    E1d random regions (paper model; label-free region choice; sampling weights restore
             the population, base rate ~0.05)
  secondary  E1b label-argmax set (paper model + the three E2 families; stratum weights restore
             the 3,164-patch test population; region placement used the label -- disclosed)
Probabilities (cross-fitted, GroupKFold(5) over design-condition groups, weighted logistic)
  p_c  calibrated CNN   [logit(cnn_peak)]
  p_f  fused            [logit(cnn_peak), logit(se_mean), a1]
  decisions threshold at 0.5
Workflow A -- human review budget b (weighted share of regions; reviewed = correct)
  cnn      review the b most CNN-uncertain (|p_c - 0.5|), auto-decide the rest with p_c
  fused    VLM on every region; review the b most uncertain under p_f, auto-decide with p_f
  cascade  VLM only on the 2b most CNN-uncertain; among them review the b most p_f-uncertain;
           p_f decides the other VLM-read regions, p_c everything else
  random   expected value (1 - b) * error(p_c)
Workflow B -- no human: inside the b most CNN-uncertain regions, the p_f decision replaces p_c
Metrics (weighted, per 1000 regions): remaining errors and misses at b in {0,1,2,5,10,20}%,
area under the error curve on b in [0, 0.3] (31 points, trapezoid, reported per 1000 regions x
budget), selective-prediction AURC for confidence max(p, 1-p).
Uncertainty: cluster bootstrap over the 16 design-condition groups, B=2000, seed 42, with the
cross-fitted probabilities held fixed (as in E1c); paired deltas reuse the same resamples.

Usage: PYTHONPATH=. python experiments/eval/analyze_e4.py [--b 2000]
Writes experiments/results/e4_selective_review/{analysis.json, analysis.md}.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from experiments.eval.analyze_e2 import ci, group_of, logit

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments/results"
OUT = RES / "e4_selective_review"
E1D = RES / "e1d_random_n1000_20261124"
E1B = {"Qwen2.5-VL-7B (paper)": RES / "e1b_label_argmax_n2000_20261108",
       "Gemma-3-12B": RES / "e2_full/gemma-3-12b-it-4bit/e1b",
       "InternVL3-9B": RES / "e2_full/InternVL3-9B-4bit/e1b",
       "Qwen3-VL-8B": RES / "e2_full/Qwen3-VL-8B-Instruct-4bit/e1b"}
BUDGETS = (0.0, 0.01, 0.02, 0.05, 0.10, 0.20)
GRID = np.linspace(0, 0.3, 31)
SEED = 42


# ----------------------------------------------------------------------------- probabilities
def crossfit(X, y, w, g, k=5):
    p = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=k).split(X, y, g):
        p[te] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr], sample_weight=w[tr]).predict_proba(X[te])[:, 1]
    return p


def probabilities(rows, y, w, g):
    cnn = logit(np.array([r["cnn_peak"] for r in rows]))
    se = logit(np.array([r["se_mean"] for r in rows]))
    a1 = np.array([r["a1"] for r in rows], dtype=float)
    return crossfit(cnn[:, None], y, w, g), crossfit(np.column_stack([cnn, se, a1]), y, w, g)


# ----------------------------------------------------------------------------- workflows
def top_share(u, w, b):
    """Boolean mask of the highest-u regions whose cumulative weight stays within b of the total.
    Stable order (index) breaks ties, so the selection is deterministic."""
    m = np.zeros(len(u), bool)
    if b <= 0:
        return m
    order = np.argsort(-u, kind="stable")
    take = np.cumsum(w[order]) <= b * w.sum() + 1e-9
    m[order[take]] = True
    return m


def uncertainty(p):
    return -np.abs(p - 0.5)


def errors(dec, y, w, reviewed):
    """Weighted error and miss rate per 1000 regions; reviewed regions count as correct."""
    wrong = (dec != y) & ~reviewed
    miss = (~dec & y) & ~reviewed
    W = w.sum()
    return 1000 * float(w[wrong].sum() / W), 1000 * float(w[miss].sum() / W)


def workflow(policy, pc, pf, y, w, b):
    dc, df = pc >= 0.5, pf >= 0.5
    if policy == "cnn":
        return errors(dc, y, w, top_share(uncertainty(pc), w, b))
    if policy == "fused":
        return errors(df, y, w, top_share(uncertainty(pf), w, b))
    if policy == "cascade":
        read = top_share(uncertainty(pc), w, min(2 * b, 1.0))
        u = np.where(read, uncertainty(pf), -np.inf)
        rev = top_share(u, w, b) & read
        return errors(np.where(read, df, dc), y, w, rev)
    if policy == "random":
        e, m = errors(dc, y, w, np.zeros(len(y), bool))
        return (1 - b) * e, (1 - b) * m
    if policy == "vlm_replace":
        band = top_share(uncertainty(pc), w, b)
        return errors(np.where(band, df, dc), y, w, np.zeros(len(y), bool))
    raise ValueError(policy)


POLICIES = ("cnn", "fused", "cascade", "random", "vlm_replace")


def aurc(p, y, w):
    conf = np.maximum(p, 1 - p)
    order = np.argsort(-conf, kind="stable")
    wrong = ((p >= 0.5) != y)[order].astype(float)
    ww = w[order]
    risk = np.cumsum(ww * wrong) / np.cumsum(ww)
    return float(np.sum(ww * risk) / ww.sum())


def evaluate(pc, pf, y, w):
    out = {}
    for pol in POLICIES:
        pts = {f"{b:.2f}": workflow(pol, pc, pf, y, w, b) for b in BUDGETS}
        curve = np.array([workflow(pol, pc, pf, y, w, b)[0] for b in GRID])
        out[pol] = {"err": {k: v[0] for k, v in pts.items()}, "miss": {k: v[1] for k, v in pts.items()},
                    "area": float(np.sum((curve[1:] + curve[:-1]) / 2 * np.diff(GRID)))}
    out["aurc"] = {"cnn": aurc(pc, y, w), "fused": aurc(pf, y, w)}
    return out


# ----------------------------------------------------------------------------- bootstrap
def flatten(d, prefix=""):
    o = {}
    for k, v in d.items():
        if isinstance(v, dict):
            o.update(flatten(v, f"{prefix}{k}."))
        else:
            o[f"{prefix}{k}"] = v
    return o


def analyse(rows, w, B):
    rows = sorted(rows, key=lambda r: r.get("region_id", r["patch_id"]))
    y = np.array([bool(r["is_hotspot"]) for r in rows])
    w = np.asarray(w if not callable(w) else [w(r) for r in rows], float)
    g = np.array([group_of(r["patch_id"]) for r in rows])
    pc, pf = probabilities(rows, y.astype(int), w, g)
    point = flatten(evaluate(pc, pf, y, w))
    groups = np.unique(g)
    members = [np.where(g == k)[0] for k in groups]
    rng = np.random.default_rng(SEED)
    draws = []
    for _ in range(B):
        ix = np.concatenate([members[i] for i in rng.integers(0, len(groups), len(groups))])
        draws.append(flatten(evaluate(pc[ix], pf[ix], y[ix], w[ix])))
    est = {k: {"point": v, "ci": ci([d[k] for d in draws])} for k, v in point.items()}
    deltas = {}

    def add(name, k, base):
        deltas[name] = {"base": base, "point": point[k] - point[base], "ci": ci([d[k] - d[base] for d in draws])}

    for pol in ("fused", "cascade"):          # same human budget, CNN-ranked review as baseline
        for k in [k for k in point if k.startswith(pol + ".")]:
            rest = k.split(".", 1)[1]
            add(f"{pol}-cnn.{rest}", k, f"cnn.{rest}")
    for kind in ("err", "miss"):              # no human: compare with the CNN alone, no review
        for b in BUDGETS[1:]:
            add(f"vlm_replace-cnn.{kind}.{b:.2f}", f"vlm_replace.{kind}.{b:.2f}", f"cnn.{kind}.0.00")
    add("aurc.fused-cnn", "aurc.fused", "aurc.cnn")
    return {"n": len(rows), "n_pos": int(y.sum()), "n_groups": len(groups),
            "population_base_rate": float(np.sum(w * y) / w.sum()), "bootstrap_draws": B,
            "estimates": est, "deltas": deltas}


def stratum_weights(run):
    meta = json.loads((run / "metadata.json").read_text())
    rows = json.loads((run / "per_region.json").read_text())
    cnt = Counter(r["stratum"] for r in rows)
    return rows, {s: meta["population"][s] / cnt[s] for s in cnt}


def table(res, title):
    f = lambda d: f"{d['point']:.1f} [{d['ci'][0]:.1f}, {d['ci'][1]:.1f}]"
    fd = lambda d: f"{d['point']:+.1f} [{d['ci'][0]:+.1f}, {d['ci'][1]:+.1f}]"
    e, dl = res["estimates"], res["deltas"]
    md = [f"### {title}", "", f"n={res['n']} ({res['n_pos']} hotspot), population base rate "
          f"{res['population_base_rate']:.3f}, {res['n_groups']} groups, B={res['bootstrap_draws']}.", "",
          "Remaining errors / misses per 1000 regions at human-review budget b:", "",
          "| policy | " + " | ".join(f"b={float(b):.0%}" for b in map(str, BUDGETS)) + " |",
          "|---|" + "---|" * len(BUDGETS)]
    for pol in POLICIES:
        md.append(f"| {pol} err | " + " | ".join(f(e[f'{pol}.err.{b:.2f}']) for b in BUDGETS) + " |")
        md.append(f"| {pol} miss | " + " | ".join(f(e[f'{pol}.miss.{b:.2f}']) for b in BUDGETS) + " |")
    md += ["", "Paired deltas (policy minus CNN at the same budget; vlm_replace minus CNN with no review):", "",
           "| delta | " + " | ".join(f"b={b:.0%}" for b in BUDGETS[1:]) + " | area |", "|---|" + "---|" * len(BUDGETS)]
    for pol in ("fused", "cascade", "vlm_replace"):
        for kind in ("err", "miss"):
            cells = [fd(dl[f"{pol}-cnn.{kind}.{b:.2f}"]) for b in BUDGETS[1:]]
            fa = lambda d: f"{d['point']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
            area = fa(dl[f"{pol}-cnn.area"]) if kind == "err" and f"{pol}-cnn.area" in dl else "-"
            md.append(f"| {pol} {kind} | " + " | ".join(cells) + f" | {area} |")
    a = dl["aurc.fused-cnn"]
    md += ["", f"AURC (x1000): CNN {1000 * e['aurc.cnn']['point']:.2f} "
           f"[{1000 * e['aurc.cnn']['ci'][0]:.2f}, {1000 * e['aurc.cnn']['ci'][1]:.2f}], fused "
           f"{1000 * e['aurc.fused']['point']:.2f}; delta {1000 * a['point']:+.2f} "
           f"[{1000 * a['ci'][0]:+.2f}, {1000 * a['ci'][1]:+.2f}]", ""]
    return md


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, default=2000)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    rows = [r for r in json.loads((E1D / "per_region.json").read_text()) if r["se_mean"] is not None]
    res["E1d random regions | Qwen2.5-VL-7B (paper)"] = analyse(rows, lambda r: r["sampling_weight"], a.b)
    for name, run in E1B.items():
        rows, sw = stratum_weights(run)
        rows = [r for r in rows if r["se_mean"] is not None]
        res[f"E1b label-argmax | {name}"] = analyse(rows, lambda r, sw=sw: sw[r["stratum"]], a.b)
    (out / "analysis.json").write_text(json.dumps(res, indent=1))
    md = ["# E4 selective review (pre-registered 2026-11-26)", ""]
    for k, v in res.items():
        md += table(v, k)
    (out / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
