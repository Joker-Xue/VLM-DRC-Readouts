# When Do Vision-Language Readers Help DRC Hotspot Screening? — Protocol, Code, Prompts, and Results

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23206402.svg)](https://doi.org/10.5281/zenodo.23206402)

This repository (v2.0.0, Zenodo version DOI: [10.5281/zenodo.25802134](https://doi.org/10.5281/zenodo.25802134)) accompanies the article:

> Xushen Lin, *"When Do Vision-Language Readers Help DRC Hotspot Screening? A Controlled Evaluation Against a Calibrated CNN,"* submitted to *ACM Transactions on Design Automation of Electronic Systems (TODAES)*.

It provides the evaluation protocol, verbatim system/user prompts, SHA-256 execution manifests, and archived per-region predictions needed to **recompute every reported metric, confidence interval (1,245 LaTeX macros in `numbers.tex`), all 7 tables, and all 5 vector figures (`fig1`–`fig5`) without running model inference**.

## Quick Start (One-Command Reproduction)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make reproduce
```

`make reproduce` runs the protocol unit tests (`pytest`), regenerates `paper/todaes/manuscript/numbers.tex` and all 5 vector figures (`paper/todaes/manuscript/figures/*.pdf`), runs mechanical number and mutation verification (`check_numbers.py --self-test`), and checks exact macro identity against `reference_outputs/numbers.tex` (`REPRODUCTION OK`).

To also unpack the 7 full per-region debate archives (`4` CUDA `bfloat16` families + `3` local `4-bit` MLX families, $n=2{,}000$ regions each) and re-run `eval_corrected_debate.py` or `compare_mlx4bit_vs_cudabf16.py` from raw transcripts:

```bash
make data
PYTHONPATH=. python3 experiments/eval/eval_corrected_debate.py \
  --run experiments/results/corrected_debate_bf16_n2000_Qwen3-VL-8B-Instruct \
  --out /tmp/qwen3vl_eval.json --bootstrap 3000
```

## Contents Mapped to the Article

| Article Section / Item | Stored Artifacts | Script |
|---|---|---|
| **§4.1–4.3, Tables 1–2, Fig. 2** (Label-argmax, CNN-missed `H_miss`, no-CNN-panel ablation, cross-fitted fusion across 4 VLM families) | `experiments/results/e1a_*`, `e1b_*`, `e2_full/<family>/` | `experiments/eval/analyze_e2.py`, `paper/todaes/make_numbers.py` |
| **§4.4** (Deployable random regions, $n=1{,}000$ from $12{,}656$) | `experiments/results/e1d_random_n1000_20261124/` | `paper/todaes/make_numbers.py` |
| **§4.5, Table 3** (3-seed RouteNet design-family transfer & held-out VLM readout) | `experiments/e3_lodo/lodo-v3-evaluation-summary.json`, `experiments/results/e3_readout*/` | `experiments/e3_lodo/analyze_e3_readout.py` |
| **§5, Tables 4–5, Fig. 3** (Matched-control multi-agent debate: 4 families in CUDA `bfloat16` + 3 paired 4-bit MLX runs, $n=2{,}000$ each) | `experiments/results/corrected_debate_bf16_n2000_*/`, `corrected_debate_*4bit*/` | `experiments/eval/eval_corrected_debate.py`, `compare_mlx4bit_vs_cudabf16.py` |
| **§6, Tables 6–7, Fig. 4** (Fixed-budget selective review & calibrated CNN uncertainty triage) | `experiments/results/e4_selective_review/` | `experiments/eval/analyze_e4.py` |
| **Appendix A, Fig. 5** (Verbatim prompts & stored `H_miss` / `C_neg` 10-panel renderings) | `experiments/agents/prompts/`, `data/render_cache_label_argmax/` | `paper/todaes/make_figures.py` |

## License

Code is released under the MIT License (`LICENSE`); archived evaluation data and summaries under CC-BY-4.0 (`LICENSE-DATA`). CircuitNet-N28 is available from its original authors.
