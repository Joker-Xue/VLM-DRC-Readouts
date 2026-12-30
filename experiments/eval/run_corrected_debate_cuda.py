"""Concurrent CUDA/vLLM runner for the frozen corrected-debate protocol.

Runs independent regions concurrently against a local OpenAI-compatible vLLM server while
preserving the exact protocol logic, deterministic per-call seeds, manifest structure,
and output schema consumed by ``experiments/eval/eval_corrected_debate.py``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
import sys
import tarfile
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.agents.audited_debate import (
    AGENTS,
    VERSION,
    atomic_json,
    file_hash,
    readout,
    system_prompt,
    visible_history,
)
from experiments.agents.audited_debate_cuda import AuditedVllmCaller

FIELDS = ("agent", "round", "vote", "p_hotspot", "rationale", "depends_on_agents")
_META_FILES = ("manifest.json", "progress.json", "per_region.json", "watch.log", "hardware_runs.jsonl")


def clean_message(m: dict) -> dict:
    return {k: m[k] for k in FIELDS}


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _probe_gpu() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode("utf-8", errors="replace").strip().replace("\n", " | ")
    except Exception:
        return "unknown"


def _append_log(path: Path, line: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(line.rstrip("\n") + "\n")


def restore_from_backup(backup_root: Path, out_dir: Path) -> None:
    """Restore metadata, region files, and incremental call tar chunks if present."""
    src_dir = backup_root / out_dir.name
    if not src_dir.is_dir():
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    for fname in _META_FILES:
        src = src_dir / fname
        dst = out_dir / fname
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)

    src_regions = src_dir / "regions"
    if src_regions.is_dir():
        dst_regions = out_dir / "regions"
        dst_regions.mkdir(parents=True, exist_ok=True)
        for rf in src_regions.glob("*.json"):
            target = dst_regions / rf.name
            if not target.exists():
                shutil.copy2(rf, target)

    chunks_dir = src_dir / "calls_chunks"
    if chunks_dir.is_dir():
        calls_dir = out_dir / "calls"
        calls_dir.mkdir(parents=True, exist_ok=True)
        state_path = out_dir / ".restored_chunks.json"
        restored = set(json.loads(state_path.read_text())) if state_path.exists() else set()
        for chunk in sorted(chunks_dir.glob("chunk_*.tar")):
            if chunk.name in restored:
                continue
            with tarfile.open(chunk, "r") as tf:
                for member in tf.getmembers():
                    if not member.isfile():
                        continue
                    rel = Path(member.name)
                    if rel.is_absolute() or ".." in rel.parts:
                        raise RuntimeError(f"Unsafe tar member in {chunk}: {member.name}")
                    target = out_dir / rel
                    if target.exists():
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tf.extractfile(member)
                    if extracted is not None:
                        tmp = target.with_suffix(target.suffix + ".tmp")
                        tmp.write_bytes(extracted.read())
                        tmp.replace(target)
            restored.add(chunk.name)
        atomic_json(state_path, sorted(restored))


def _atomic_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def backup_checkpoint(backup_root: Path, out_dir: Path, state: dict) -> None:
    """Incrementally back up metadata, new region JSONs, and new call records as tar chunks."""
    dst_dir = backup_root / out_dir.name
    dst_dir.mkdir(parents=True, exist_ok=True)

    for fname in _META_FILES:
        src = out_dir / fname
        if src.is_file():
            _atomic_copy(src, dst_dir / fname)

    regions_dir = out_dir / "regions"
    dst_regions = dst_dir / "regions"
    backed_regions: set[str] = state.setdefault("regions", set())
    if regions_dir.is_dir():
        dst_regions.mkdir(parents=True, exist_ok=True)
        for rf in sorted(regions_dir.glob("*.json")):
            if rf.name in backed_regions:
                continue
            target = dst_regions / rf.name
            if not target.exists():
                _atomic_copy(rf, target)
            backed_regions.add(rf.name)

    calls_dir = out_dir / "calls"
    backed_calls: set[str] = state.setdefault("calls", set())
    if calls_dir.is_dir():
        new_calls = [cf for cf in sorted(calls_dir.glob("*.json")) if cf.name not in backed_calls]
        if new_calls:
            chunks_dir = dst_dir / "calls_chunks"
            chunks_dir.mkdir(parents=True, exist_ok=True)
            chunk_idx = int(state.get("next_chunk", 1))
            chunk_name = f"chunk_{chunk_idx:04d}.tar"
            while (chunks_dir / chunk_name).exists():
                chunk_idx += 1
                chunk_name = f"chunk_{chunk_idx:04d}.tar"
            tmp_tar = chunks_dir / f"{chunk_name}.tmp"
            with tarfile.open(tmp_tar, "w") as tf:
                for cf in new_calls:
                    tf.add(cf, arcname=f"calls/{cf.name}")
            tmp_tar.replace(chunks_dir / chunk_name)
            for cf in new_calls:
                backed_calls.add(cf.name)
            state["next_chunk"] = chunk_idx + 1


def _load_backup_state(out_dir: Path, backup_root: Path | None) -> dict:
    state_file = out_dir / ".backup_state.json"
    if state_file.exists():
        raw = json.loads(state_file.read_text())
        return {
            "regions": set(raw.get("regions", [])),
            "calls": set(raw.get("calls", [])),
            "next_chunk": int(raw.get("next_chunk", 1)),
        }
    state: dict = {"regions": set(), "calls": set(), "next_chunk": 1}
    if backup_root is not None:
        dst_dir = backup_root / out_dir.name
        if (dst_dir / "regions").is_dir():
            state["regions"] = {p.name for p in (dst_dir / "regions").glob("*.json")}
        chunks_dir = dst_dir / "calls_chunks"
        if chunks_dir.is_dir():
            for chunk in sorted(chunks_dir.glob("chunk_*.tar")):
                with tarfile.open(chunk, "r") as tf:
                    for member in tf.getmembers():
                        if member.isfile():
                            state["calls"].add(Path(member.name).name)
                try:
                    idx = int(chunk.stem.split("_", 1)[1])
                    state["next_chunk"] = max(state["next_chunk"], idx + 1)
                except Exception:
                    pass
    return state


def _save_backup_state(out_dir: Path, state: dict) -> None:
    atomic_json(
        out_dir / ".backup_state.json",
        {
            "regions": sorted(state["regions"]),
            "calls": sorted(state["calls"]),
            "next_chunk": int(state["next_chunk"]),
        },
    )


def _run_region(
    row: dict,
    configs: list[str],
    render_dir: Path,
    caller: AuditedVllmCaller,
    out_dir: Path,
) -> dict:
    pid = row["patch_id"]
    result_path = out_dir / "regions" / f"{pid}.json"
    result = {k: row[k] for k in ("patch_id", "is_hotspot", "label_strength", "bucket") if k in row}
    result["configurations"] = {}
    for config in configs:
        def get(agent: str, rnd: int, history: list[dict], _cfg: str = config) -> dict:
            view = "drc_pattern_forensics" if _cfg == "H" else agent
            return caller.call(
                pid=pid,
                config=_cfg,
                agent=agent,
                view=view,
                rnd=rnd,
                history=history,
                image=render_dir / pid / f"{view}.png",
            )

        r1 = [get(agent, 1, []) for agent in AGENTS]
        branches = {}
        for name, peers in (("own", False), ("peer", True)):
            rounds = [r1]
            history = [clean_message(m) for m in r1]
            for rnd in (2, 3):
                current = [get(agent, rnd, visible_history(history, agent, rnd, peers)) for agent in AGENTS]
                rounds.append(current)
                history.extend(clean_message(m) for m in current)
            branches[name] = {
                "rounds": rounds,
                "fixed": readout(rounds),
                "early": readout(rounds, early=True),
            }
        first_broad = next(m for m in r1 if m["agent"] == "drc_pattern_forensics")
        result["configurations"][config] = {
            "r1": readout([r1]),
            "single": {"score": first_broad["p_hotspot"], "decision": first_broad["vote"]},
            "branches": branches,
        }
    atomic_json(result_path, result)
    return result


def _collect_ordered(rows: list[dict], out_dir: Path) -> list[dict]:
    results = []
    regions_dir = out_dir / "regions"
    for row in rows:
        rp = regions_dir / f"{row['patch_id']}.json"
        if rp.exists():
            results.append(json.loads(rp.read_text()))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sample", type=int, default=2000)
    ap.add_argument("--configs", nargs="+", choices=["H", "X"], default=["H", "X"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", required=True, help="Local model directory containing .safetensors")
    ap.add_argument("--served-model", default=None, help="Model name passed to OpenAI chat API")
    ap.add_argument("--api-base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--max-attempts", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20260921)
    ap.add_argument(
        "--source",
        type=Path,
        default=ROOT / "experiments/results/phase7_arms_v3gm_n2000_v2/per_region.json",
    )
    ap.add_argument("--render-dir", type=Path, default=ROOT / "data/render_cache")
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--checkpoint-every", type=int, default=50)
    ap.add_argument("--backup-dir", type=Path, default=None)
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args()

    if a.concurrency < 1:
        raise ValueError("--concurrency must be positive")
    if a.checkpoint_every < 1:
        raise ValueError("--checkpoint-every must be positive")

    rows = json.loads(a.source.read_text())[: a.sample]
    if len(rows) != a.sample or a.sample <= 0:
        raise ValueError("Invalid requested sample size")

    missing = []
    views = AGENTS if "X" in a.configs else ("drc_pattern_forensics",)
    for row in rows:
        for view in views:
            img = a.render_dir / row["patch_id"] / f"{view}.png"
            if not img.is_file():
                missing.append(str(img))
    if missing:
        raise FileNotFoundError(str(missing[:10]))

    print(f"Preflight passed: {len(rows)} candidates, configurations {a.configs}", flush=True)
    if a.preflight_only:
        return

    a.out.mkdir(parents=True, exist_ok=True)
    if a.backup_dir is not None:
        restore_from_backup(a.backup_dir, a.out)

    caller = AuditedVllmCaller(
        a.model,
        a.out,
        api_base=a.api_base,
        served_model=a.served_model,
        dtype=a.dtype,
        temperature=a.temperature,
        max_tokens=a.max_tokens,
        seed=a.seed,
        max_attempts=a.max_attempts,
    )
    image_manifest = {
        f"{r['patch_id']}/{v}.png": file_hash(a.render_dir / r["patch_id"] / f"{v}.png")
        for r in rows
        for v in views
    }
    manifest = {
        "runner_sha256": file_hash(Path(__file__)),
        "images": image_manifest,
        "version": VERSION,
        "source_sha256": file_hash(a.source),
        "candidate_ids": [r["patch_id"] for r in rows],
        "configurations": a.configs,
        "caller": caller.identity,
        "fixed_rounds": 3,
        "max_attempts": a.max_attempts,
        "prompts": {
            c: {
                agent: system_prompt(agent, "drc_pattern_forensics" if c == "H" else agent)
                for agent in AGENTS
            }
            for c in a.configs
        },
    }
    mp = a.out / "manifest.json"
    if mp.exists() and json.loads(mp.read_text()) != manifest:
        raise RuntimeError("Run manifest mismatch; use a new output directory")
    atomic_json(mp, manifest)

    hw_record = {
        "started_at": _now_str(),
        "gpu": _probe_gpu(),
        "concurrency": a.concurrency,
        "api_base": a.api_base,
        "dtype": a.dtype,
        "sample": a.sample,
        "served_model": caller.served_model,
    }
    _append_log(a.out / "hardware_runs.jsonl", json.dumps(hw_record, ensure_ascii=False))

    backup_state = _load_backup_state(a.out, a.backup_dir)
    ckpt_lock = threading.Lock()
    regions_dir = a.out / "regions"
    regions_dir.mkdir(parents=True, exist_ok=True)
    pending_rows = [r for r in rows if not (regions_dir / f"{r['patch_id']}.json").exists()]
    already_done = len(rows) - len(pending_rows)
    start = time.monotonic()

    print(
        f"Starting run: total={len(rows)}, resumed={already_done}, pending={len(pending_rows)}, "
        f"concurrency={a.concurrency}",
        flush=True,
    )

    completed_this_proc = 0
    last_ckpt_count = 0

    def flush_checkpoint(force: bool = False) -> None:
        nonlocal last_ckpt_count
        with ckpt_lock:
            total_done = already_done + completed_this_proc
            if not force and (completed_this_proc - last_ckpt_count) < a.checkpoint_every:
                return
            ordered = _collect_ordered(rows, a.out)
            atomic_json(a.out / "per_region.json", ordered)
            progress = {
                "completed": len(ordered),
                "total": len(rows),
                "completed_this_process": completed_this_proc,
                "generated_calls_this_process": caller.generated,
                "cache_hits_this_process": caller.cache_hits,
                "generation_elapsed_s_this_process": caller.elapsed,
                "wall_elapsed_s_this_process": time.monotonic() - start,
            }
            atomic_json(a.out / "progress.json", progress)
            print(json.dumps(progress), flush=True)
            if a.backup_dir is not None:
                backup_checkpoint(a.backup_dir, a.out, backup_state)
                _save_backup_state(a.out, backup_state)
            last_ckpt_count = completed_this_proc

    if pending_rows:
        with concurrent.futures.ThreadPoolExecutor(max_workers=a.concurrency) as pool:
            futures = {
                pool.submit(_run_region, row, a.configs, a.render_dir, caller, a.out): row["patch_id"]
                for row in pending_rows
            }
            for fut in concurrent.futures.as_completed(futures):
                fut.result()
                with ckpt_lock:
                    completed_this_proc += 1
                flush_checkpoint(force=False)

    ordered = _collect_ordered(rows, a.out)
    expected_ids = [r["patch_id"] for r in rows]
    actual_ids = [r["patch_id"] for r in ordered]
    if actual_ids != expected_ids:
        raise RuntimeError(
            f"Final region order/count mismatch: expected {len(expected_ids)}, found {len(actual_ids)}"
        )

    _append_log(a.out / "watch.log", f"{_now_str()} RUN COMPLETE completed={len(ordered)}")
    flush_checkpoint(force=True)
    print(f"Completed {len(ordered)} regions.", flush=True)


if __name__ == "__main__":
    main()
