# Is the Diversity of AI Models an Illusion?

[![DOI](https://zenodo.org/badge/github/1501363102.svg)](https://doi.org/10.5281/zenodo.25399042)

Code, model outputs and pre-registration for a study of whether small reasoning models distilled from the same teacher share errors on MATH-500. The paper draft is in `paper/draft.md`; the pre-registration and its dated amendments are in `PREREGISTRATION.md`.

## Pre-registration history

| Stage | Commit |
|---|---|
| v1.0, frozen before the main runs | `e4feaa1` |
| Amendment v1.1, before any pair statistic on real data | `3528944` |
| Addendum A1, post-hoc exploratory analyses | `ef4931d` |

Study 2 (v2) has its own plan in `PREREGISTRATION_V2.md`, committed before any of its outputs were graded. Its code is in `v2/`.

## Layout

- `run_eval.py`: runs one Ollama model on MATH-500 and appends one JSON row per problem to `outputs/<tag>.jsonl`.
- `grade.py`: answer extraction and grading (math-verify plus string normalization).
- `analyze.py`: pre-registered analysis (H1 to H3, secondary estimates, robustness checks). Writes `results/summary.json`.
- `posthoc.py`: exploratory analyses X2 and X3 from Addendum A1.
- `seed_ceiling.py`: within-model agreement across two seeds.
- `figures.py`: H4 matrix, shared truncation and the two figures in `paper/`.
- `sim_null.py`, `sim_null_SB.py`: simulations behind amendment v1.1.
- `outputs/`: every model output (answer, correctness, token count, truncation flag and raw text). Files ending in `_s1` are the second-seed reruns.
- `results/`: analysis outputs. `primary500_summary.json` holds the primary results.

## Reproduce

1. Install [Ollama](https://ollama.com) and the Python packages in `requirements.txt`.
2. Download MATH-500 to `data/test.jsonl`:
   `python -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('HuggingFaceH4/MATH-500','test.jsonl',repo_type='dataset'),'data/test.jsonl')"`
3. Generate outputs with `run_all.ps1` (Windows), or call `run_eval.py --model <ollama model> --tag <tag>` per model. The model tags are listed in `run_all.ps1`.
4. Run `python analyze.py`, `python posthoc.py`, `python seed_ceiling.py` and `python figures.py`.

The included `outputs/` let you skip step 3. Decoding is batched on the server, so regenerated outputs will not match bit for bit.
