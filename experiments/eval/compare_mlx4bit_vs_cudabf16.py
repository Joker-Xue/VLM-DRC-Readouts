"""Paired cross-backend/precision comparison: MLX 4-bit vs CUDA BF16 corrected debate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.agents.audited_debate import atomic_json, file_hash
from experiments.eval.audited_paper_metrics import canonical, ece, metrics


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x), dtype=float)
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[order[j + 1]] == x[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    return ranks


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    return _pearson(_rankdata(a), _rankdata(b))


def _aurc(scores: np.ndarray, y: np.ndarray) -> float:
    order = np.lexsort((np.arange(len(y)), -np.round(np.abs(scores - 0.5), 12)))
    return float(np.mean(np.cumsum((scores[order] >= 0.5) != y[order]) / np.arange(1, len(y) + 1)))


def _paired_bootstrap(
    own_m: np.ndarray,
    peer_m: np.ndarray,
    own_c: np.ndarray,
    peer_c: np.ndarray,
    y: np.ndarray,
    reps: int,
) -> dict:
    rng = np.random.default_rng(42)
    own_deltas = []
    peer_deltas = []
    eff_deltas = []
    for _ in range(reps):
        ix = rng.integers(0, len(y), len(y))
        yy = y[ix]
        if len(np.unique(yy)) < 2:
            continue
        om, pm, oc, pc = own_m[ix], peer_m[ix], own_c[ix], peer_c[ix]
        rm_o, rc_o = roc_auc_score(yy, om), roc_auc_score(yy, oc)
        rm_p, rc_p = roc_auc_score(yy, pm), roc_auc_score(yy, pc)
        em_o, ec_o = ece(om, yy), ece(oc, yy)
        em_p, ec_p = ece(pm, yy), ece(pc, yy)
        am_o, ac_o = _aurc(om, yy), _aurc(oc, yy)
        am_p, ac_p = _aurc(pm, yy), _aurc(pc, yy)

        own_deltas.append([rc_o - rm_o, ec_o - em_o, ac_o - am_o])
        peer_deltas.append([rc_p - rm_p, ec_p - em_p, ac_p - am_p])
        eff_deltas.append(
            [
                (rc_p - rc_o) - (rm_p - rm_o),
                (ec_p - ec_o) - (em_p - em_o),
                (ac_p - ac_o) - (am_p - am_o),
            ]
        )

    def _summarize(arr: list[list[float]]) -> dict:
        v = np.asarray(arr)
        return {
            "roc_ci": np.quantile(v[:, 0], [0.025, 0.975]).tolist(),
            "ece_ci": np.quantile(v[:, 1], [0.025, 0.975]).tolist(),
            "aurc_ci": np.quantile(v[:, 2], [0.025, 0.975]).tolist(),
        }

    return {
        "replicates": len(own_deltas),
        "seed": 42,
        "bf16_minus_4bit_own": _summarize(own_deltas),
        "bf16_minus_4bit_peer": _summarize(peer_deltas),
        "effect_diff_bf16_minus_4bit": _summarize(eff_deltas),
    }


def _extract_scores_decisions(rows: list[dict], config: str, branch: str) -> tuple[np.ndarray, list[str]]:
    scores = [row["configurations"][config]["branches"][branch]["fixed"]["score"] for row in rows]
    decs = [row["configurations"][config]["branches"][branch]["fixed"]["decision"] for row in rows]
    return canonical(scores), decs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mlx-run", type=Path, required=True)
    ap.add_argument("--cuda-run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=3000)
    args = ap.parse_args()

    mlx_pr = args.mlx_run / "per_region.json"
    cuda_pr = args.cuda_run / "per_region.json"
    mlx_rows = json.loads(mlx_pr.read_text())
    cuda_rows = json.loads(cuda_pr.read_text())

    mlx_keys = [(r["patch_id"], int(r["is_hotspot"])) for r in mlx_rows]
    cuda_keys = [(r["patch_id"], int(r["is_hotspot"])) for r in cuda_rows]
    if mlx_keys != cuda_keys:
        raise RuntimeError(
            f"Patch ID or label mismatch: mlx={len(mlx_keys)} vs cuda={len(cuda_keys)}"
        )

    y = np.asarray([int(r["is_hotspot"]) for r in mlx_rows], dtype=int)
    if len(np.unique(y)) < 2:
        raise ValueError("ROC-AUC requires both positive and negative examples")

    configs = sorted(set(mlx_rows[0]["configurations"]) & set(cuda_rows[0]["configurations"]))
    report: dict = {
        "mlx_run": str(args.mlx_run),
        "cuda_run": str(args.cuda_run),
        "mlx_per_region_sha256": file_hash(mlx_pr),
        "cuda_per_region_sha256": file_hash(cuda_pr),
        "n": len(y),
        "positives": int(y.sum()),
        "configurations": {},
    }

    for cfg in configs:
        own_m, own_m_d = _extract_scores_decisions(mlx_rows, cfg, "own")
        peer_m, peer_m_d = _extract_scores_decisions(mlx_rows, cfg, "peer")
        own_c, own_c_d = _extract_scores_decisions(cuda_rows, cfg, "own")
        peer_c, peer_c_d = _extract_scores_decisions(cuda_rows, cfg, "peer")

        mm_own = metrics(own_m, y, own_m_d)
        mm_peer = metrics(peer_m, y, peer_m_d)
        mc_own = metrics(own_c, y, own_c_d)
        mc_peer = metrics(peer_c, y, peer_c_d)

        entry: dict = {
            "mlx_4bit": {
                "own_fixed": mm_own,
                "peer_fixed": mm_peer,
                "peer_minus_own": {
                    k: mm_peer[k] - mm_own[k] for k in ("roc", "ece", "aurc", "flag")
                },
            },
            "cuda_bf16": {
                "own_fixed": mc_own,
                "peer_fixed": mc_peer,
                "peer_minus_own": {
                    k: mc_peer[k] - mc_own[k] for k in ("roc", "ece", "aurc", "flag")
                },
            },
            "point_diffs_bf16_minus_4bit": {
                "own_fixed": {k: mc_own[k] - mm_own[k] for k in ("roc", "ece", "aurc", "flag")},
                "peer_fixed": {k: mc_peer[k] - mm_peer[k] for k in ("roc", "ece", "aurc", "flag")},
                "peer_minus_own_effect": {
                    k: (mc_peer[k] - mc_own[k]) - (mm_peer[k] - mm_own[k])
                    for k in ("roc", "ece", "aurc", "flag")
                },
            },
            "correlations": {
                "own_fixed": {
                    "pearson_r": _pearson(own_m, own_c),
                    "spearman_rho": _spearman(own_m, own_c),
                },
                "peer_fixed": {
                    "pearson_r": _pearson(peer_m, peer_c),
                    "spearman_rho": _spearman(peer_m, peer_c),
                },
            },
        }
        if args.bootstrap:
            entry["paired_bootstrap"] = _paired_bootstrap(
                own_m, peer_m, own_c, peer_c, y, args.bootstrap
            )
        report["configurations"][cfg] = entry

    atomic_json(args.out, report)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
