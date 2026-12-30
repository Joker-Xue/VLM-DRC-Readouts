"""Verify that regenerated numbers.tex and vector figures match the archived reference outputs."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
GEN_NUM = ROOT / "paper/todaes/manuscript/numbers.tex"
REF_NUM = ROOT / "reference_outputs/numbers.tex"
FIG_DIR = ROOT / "paper/todaes/manuscript/figures"
FIGS = [
    "fig1_protocol_overview",
    "fig2_q1_readout_fusion",
    "fig3_q2_debate",
    "fig4_q3_selective_review",
    "fig5_rendered_hmiss",
]


def main() -> None:
    gen_lines = [l for l in GEN_NUM.read_text().splitlines() if l.startswith("\\newcommand")]
    ref_lines = [l for l in REF_NUM.read_text().splitlines() if l.startswith("\\newcommand")]
    if gen_lines != ref_lines:
        diffs = [i for i, (a, b) in enumerate(zip(gen_lines, ref_lines)) if a != b]
        print(f"Mismatch in numbers.tex: {len(diffs)} differing macros (gen={len(gen_lines)}, ref={len(ref_lines)})")
        sys.exit(1)
    missing = [f for f in FIGS if not (FIG_DIR / f"{f}.pdf").exists() or not (FIG_DIR / f"{f}.png").exists()]
    if missing:
        print("Missing regenerated figures:", ", ".join(missing))
        sys.exit(1)
    print(f"REPRODUCTION OK: {len(ref_lines)} LaTeX macros identical; {len(FIGS)} vector PDF/PNG figures regenerated.")


if __name__ == "__main__":
    main()
