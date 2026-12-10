# Explainable Semantic Textual Similarity

NLP final project (CentraleSupélec) — Option 6, *Semantic Textual Similarity with Explainability*.

## 1. Overview

Given two sentences, the system predicts a similarity score between 0 (unrelated) and 5 (equivalent), as in the
STS Benchmark (Cer et al., 2017). It also explains the score: it shows which concepts of the two sentences match,
which ones are paired but differ, and which ones have no counterpart.

We compare five models of increasing complexity on STS-B, all trained and selected on the official train/dev
splits. The test split was used once, at the end. The models are: lemma Jaccard, TF-IDF cosine and TF-IDF + Ridge
regression over five features, zero-shot `all-MiniLM-L6-v2`, the same bi-encoder fine-tuned with our own PyTorch
loop, and a `deberta-v3-small` cross-encoder. Robustness is checked out of domain on SICK-R and on adversarial
PAWS pairs (word-order swaps).

Explanations are produced at three levels. At word level we align contextual embeddings (greedy or Hungarian).
At phrase level we align spaCy noun chunks. At sentence level we use the pooled cosine. For the cross-encoder we
compute attributions with Integrated Gradients, occlusion and raw attention. We measure how **faithful** the
explanations are (ERASER comprehensiveness and sufficiency, deletion/insertion curves) and how **plausible** they
are (agreement with e-SNLI human highlights).

All numbers below come from files in `results/`. `make eval` recomputes them on CPU from the saved per-example
predictions, without any model weights.

<!-- KEY-RESULTS:START -->
| System | Dev ρ | Test r | Test ρ | Test MSE | SICK-R ρ | PAWS AUC |
|---|---|---|---|---|---|---|
| Jaccard (lemmas) | 67.6 | 59.2 | 58.4 | 1.72 | 61.3 | 50.7 |
| TF-IDF cosine | 68.9 | 57.4 | 56.1 | 1.90 | 58.7 | 52.4 |
| TF-IDF + Ridge | 74.6 | 66.5 | 66.2 | 1.36 | 59.6 | 53.0 |
| MiniLM zero-shot | 86.7 | 82.9 | 82.0 | 0.92 | 77.6 | 62.4 |
| MiniLM fine-tuned (bi) | 89.6 ± 0.2 | 86.1 ± 0.1 | 85.8 ± 0.2 | 0.67 ± 0.01 | 78.1 ± 0.2 | 60.9 ± 0.2 |
| DeBERTa-v3-small (cross) | 90.6 ± 0.2 | 89.3 ± 0.3 | 88.8 ± 0.3 | 0.47 ± 0.01 | 80.8 ± 0.4 | 56.7 ± 0.4 |
<!-- KEY-RESULTS:END -->

## 2. Installation

Python 3.11+ (tested with 3.13). On Windows, put the virtual environment at a short path: spaCy DLLs fail to load
when the path is too long (see `NOTES.md`).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
# GPU (optional): pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
make setup                                            # pip install -r requirements.txt + spaCy model
```

Without `make`, run the commands written in the `Makefile` directly. Every target is a single Python command.

## 3. Dataset

`make data` runs `data/scripts/download.py` followed by `python -m src.preprocessing`.

<!-- DATA-STATS:START -->
| Split | Pairs | Mean tokens / sentence | Details |
|---|---|---|---|
| STS-B train | 5,749 | 11.4 | mean score 2.70; news 3299, captions 2000, forums 450 |
| STS-B dev | 1,500 | 13.1 | mean score 2.36; captions 625, news 500, forums 375 |
| STS-B test | 1,379 | 11.2 | mean score 2.61; captions 625, news 500, forums 254 |
| SICK-R (OOD) | 9,927 | 9.7 | mean score 3.16 (rescaled 0–5) |
| PAWS (OOD) | 2,000 | 22.0 | paraphrase 1000, non-paraphrase 1000 |
| e-SNLI test sample | 500 | 12.1 | entailment 180, contradiction 165, neutral 155 |
<!-- DATA-STATS:END -->

* **STS-B**: the Hugging Face mirror `mteb/stsbenchmark-sts`. It keeps the official splits and the *genre*
  column. The original ixa2 tarball returns HTTP 403.
* **SICK-R**: 9,927 pairs from `mteb/sickr-sts`. The 1–5 scale is mapped linearly to 0–5. Only MSE depends on this.
* **PAWS-Wiki** (`labeled_final` test): a balanced sample of 2,000 pairs. Labels are binary, so we report ROC-AUC.
* **e-SNLI** (test CSV of the official repository): 500 pairs with token-level human highlights. We use the union
  of the 3 annotators.
* **Preprocessing**: NFKC Unicode normalisation, quote normalisation and whitespace collapsing. Case is kept
  because the Transformers handle it. Lemmas, POS tags, chunks and entities come from spaCy `en_core_web_sm`.
  Inputs are truncated at 128 sub-words. The longest STS-B sentence has 70 MiniLM sub-words, and only 1 of the 8,628 cross-encoder pairs (129 sub-words) is truncated (`results/length_stats.json`).

## 4. Model Architecture

| # | Model | Code | Parameters (`results/model_info.json`) |
|---|-------|------|------------------|
| 1 | Jaccard over spaCy lemmas, × 5 | `models/baseline.py::JaccardBaseline` | 0 |
| 2a | TF-IDF (1–2-grams) cosine, × 5 | `TfidfCosineBaseline` | 0 |
| 2b | Ridge regression on [TF-IDF cos, lemma Jaccard, length difference, noun overlap, number overlap] | `TfidfRidgeBaseline` | 6 |
| 3 | `all-MiniLM-L6-v2`, mean pooling, cos × 5, zero-shot | `ZeroShotBiEncoder` → `models/advanced.py::BiEncoder` | 22.7 M (frozen) |
| 4 | Same bi-encoder, fine-tuned with `MSE(cos(u,v), y/5)` | `BiEncoder` + `src/training.py` | 22.7 M |
| 5 | `deberta-v3-small` cross-encoder, `[CLS] s1 [SEP] s2` → linear → `5·σ(·)`, BCE on `y/5` | `CrossEncoder` | 141.3 M (98.4 M of them in the 128k-token embedding matrix) |

The training loop is written by hand (`src/training.py::train_model`). It uses AdamW without decay on biases and
LayerNorm, linear warm-up over 10 % of the steps followed by linear decay, gradient clipping at 1.0 and bf16
autocast on GPU. We do not use `sentence_transformers.fit`. Explanations live in `src/explain.py`.

## 5. Hyperparameter tuning

We run a grid search on STS-B **dev** with seed 42 (`python -m src.training hp`). For each model, the configuration
with the best dev Spearman is then retrained with 3 seeds (13, 42, 1234).

<!-- HP:START -->
| Model | Configs | Best (lr, epochs, batch) | Best dev ρ | Worst dev ρ |
|---|---|---|---|---|
| bi | 12 | 5e-05, 2, 16 | 89.8 | 89.0 |
| cross | 6 | 5e-05, 2, 16 | 90.4 | 89.3 |

Full table: `results/tables/hp_search.csv` (and appendix table in `report.pdf`).
<!-- HP:END -->

## 6. Training

```bash
make train          # = python -m src.training all  (baselines, hp, final, ablations)
make explain        # explanation experiments (needs the checkpoints written by `final`)
```

On a laptop RTX 4070 the whole `make train` took 49 minutes of fine-tuning in total (sum of `train_time_s` in `results/runs.jsonl`; explanations and data download add a few minutes). On CPU, use `notebooks/train_colab.ipynb` (free T4
GPU) and download `results/` afterwards. Every run appends a line to `results/runs.jsonl` and writes
`results/predictions/<run>__<split>.csv`. Each stage resumes from where it stopped if interrupted.

## 7. Evaluation

```bash
make eval           # python -m src.analysis  -> results/tables/*.csv + report/tables/*.tex
make analysis       # + python -m src.errors  -> results/error_annotations.csv
python report/make_figures.py
```

| Table / figure in the report | File | Command |
|---|---|---|
| Main results, OOD (Tab. main/ood) | `results/tables/main_results.csv` | `python -m src.analysis` |
| HP search (Tab. hp) | `results/tables/hp_search.csv` | `python -m src.analysis` |
| Ablations: pooling, fine-tuning, data size | `results/tables/ablation_*.csv` | `python -m src.analysis` |
| Significance (bootstrap + Williams) | `results/tables/significance_*.csv` | `python -m src.analysis` |
| Genre / gold-bin breakdowns | `results/tables/breakdown_*.csv` | `python -m src.analysis` |
| Faithfulness, plausibility, levels | `results/tables/explain_*.csv` | `python -m src.analysis` (from `results/explain_*.csv` written by `make explain`) |
| Error categories | `results/tables/error_stats.csv`, `results/error_annotations.csv` | `python -m src.errors` |
| Figures | `report/figures/*.pdf` | `python report/make_figures.py` |
| Numbers quoted in the text | `report/tables/numbers.tex` | `python -m src.analysis` |
| README key results, data stats, HP, evaluation blocks | `README.md` | `python report/fill_readme.py` |

Metrics: Pearson *r* and Spearman ρ (× 100, primary), MSE. For PAWS: ROC-AUC. For explanations:
comprehensiveness, sufficiency, deletion/insertion AUC, token-F1 and AUPRC.

<!-- EVAL:START -->
**Significance (test, paired bootstrap on Spearman, 95% CI; Williams test).**

| A vs B | Δρ | 95% CI | p (bootstrap) | p (Williams) |
|---|---|---|---|---|
| TF-IDF cosine vs Jaccard (lemmas) | -2.3 | [-5.5, +1.0] | 0.167 | 0.126 |
| TF-IDF + Ridge vs TF-IDF cosine | +10.1 | [+7.3, +12.7] | < 0.001 | < 0.001 |
| MiniLM zero-shot vs TF-IDF + Ridge | +15.9 | [+12.3, +19.3] | < 0.001 | < 0.001 |
| MiniLM fine-tuned (bi) vs MiniLM zero-shot | +3.8 | [+2.6, +5.0] | < 0.001 | < 0.001 |
| DeBERTa-v3-small (cross) vs MiniLM fine-tuned (bi) | +3.0 | [+1.8, +4.3] | < 0.001 | < 0.001 |
| DeBERTa-v3-small (cross) vs MiniLM zero-shot | +6.8 | [+5.0, +8.6] | < 0.001 | < 0.001 |
| MiniLM fine-tuned (bi) vs TF-IDF + Ridge | +19.6 | [+16.4, +22.9] | < 0.001 | < 0.001 |

**Explanations** (300 dev pairs for faithfulness, 500 e-SNLI pairs for plausibility; differences to a random ranking, 95% bootstrap CI).

| Method | Δ comprehensiveness vs random | Δ sufficiency vs random | AUPRC e-SNLI |
|---|---|---|---|
| bi_align_agreement | +0.27 [+0.19, +0.35] | -0.17 [-0.36, +0.02] | 0.46 |
| bi_align_divergence | +0.05 [-0.04, +0.15] | +0.11 [+0.03, +0.18] | 0.48 |
| bi_occlusion | +0.44 [+0.36, +0.51] | -0.97 [-1.08, -0.85] | 0.58 |
| ce_attention_last | +0.05 [-0.01, +0.11] | -0.32 [-0.40, -0.25] | 0.61 |
| ce_attention_mean | +0.01 [-0.06, +0.08] | -0.05 [-0.12, +0.03] | 0.57 |
| ce_ig | -0.11 [-0.18, -0.03] | +0.01 [-0.07, +0.08] | 0.51 |
| ce_occlusion | +0.23 [+0.16, +0.30] | -0.97 [-1.09, -0.86] | 0.57 |
| random | 0 | 0 | 0.44 |

Higher comprehensiveness and *lower* sufficiency mean a more faithful ranking.

**Errors** (best model, cross-encoder seed 42, |pred − gold| > 1): 181 STS-B test pairs (13.1%; 103 over-, 78 under-estimations) + 40 PAWS pairs. Error rate per genre: forums 31%, news 9%, captions 9%. Per-category counts: `results/tables/error_stats.csv`.
<!-- EVAL:END -->

## 8. Demo

```bash
make app            # streamlit run app.py  -> http://localhost:8501
```

The demo runs on CPU. It has two text boxes and a CSV upload for batch scoring (up to 500 rows). The model is
chosen in the sidebar, and the score is shown on a 0–5 gauge together with inference time and model size. The
word-alignment heatmap uses Hungarian or greedy matching, and the sentences are highlighted: green means the words
agree, red means they are matched but differ, grey means unaligned. The demo also shows a chunk-alignment table,
Integrated Gradients for the cross-encoder, and ready-made examples (paraphrase, negation, numbers, PAWS role
swap). Empty or over-long (> 400 characters) inputs are rejected with a message.

## 9. Docker

```bash
make docker         # docker build -t sts-explain .
make docker-run     # docker run --rm -p 8501:8501 sts-explain
```

The image is CPU-only (`python:3.13-slim` and the CPU build of PyTorch). It runs as a non-root user (`appuser`),
has a `HEALTHCHECK` on `/_stcore/health` and exposes port 8501. It contains the seed-42 checkpoints and the
zero-shot model, so it runs offline.

## 10. Project Structure

```
├── app.py                  Streamlit demo
├── configs/config.yaml     seeds, paths, hyper-parameters, HP grid
├── data/{raw,processed,scripts/download.py}
├── models/baseline.py      models 1-3
├── models/advanced.py      BiEncoder, CrossEncoder (pooling, heads, save/load)
├── models/utils.py         seeding, device detection, I/O
├── src/preprocessing.py    normalisation, loaders, stratified subsampling
├── src/training.py         hand-written training loop + experiment stages
├── src/evaluation.py       metrics, paired bootstrap, Williams test, breakdowns
├── src/explain.py          alignment, IG / occlusion / attention, ERASER + plausibility
├── src/inference.py        model registry for the app, input validation
├── src/analysis.py         builds every table from results/
├── src/errors.py           error extraction + rule-based pre-annotation
├── notebooks/              exploration, analysis, Colab training
├── tests/                  pytest, offline (tiny random BERT)
├── results/                predictions, runs.jsonl, tables, explanation CSVs, error sheet
├── report/                 LaTeX source, refs.bib, make_figures.py
├── NOTES.md                decisions and bugs log
└── report.pdf
```

## 11. Future Work

<!-- FUTURE:START -->
* **Word order / role inversion.** All models fail on PAWS (best PAWS AUC is only 62.4); fine-tuning on STS-B makes it worse. Adding PAWS-style adversarial pairs (or a word-order auxiliary loss) is the first thing to try.
* **Forums.** The forum genre has the highest error rate; more in-genre training data or domain-adaptive pre-training would help.
* **Faithful explanations for the cross-encoder.** Integrated Gradients was less faithful than random on comprehensiveness; try other baselines (e.g. [MASK], blurred embeddings) or more steps.
* **Pooling.** Max pooling degrades after fine-tuning (82.6 → 77.1 dev ρ); understanding why is open.
* **Human validation** of `results/error_annotations.csv` and of the alignment labels (only automatic pre-annotation so far).
* Larger encoders (DeBERTa-v3-base/large) and distillation of the cross-encoder into the bi-encoder.
<!-- FUTURE:END -->

## 12. References

* Cer et al. 2017 — SemEval-2017 Task 1: STS (STS Benchmark).
* Marelli et al. 2014 — SICK. Zhang, Baldridge & He 2019 — PAWS. Camburu et al. 2018 — e-SNLI.
* Reimers & Gurevych 2019 — Sentence-BERT. Wang et al. 2020 — MiniLM. He et al. 2021, 2023 — DeBERTa / DeBERTaV3.
* Sundararajan et al. 2017 — Integrated Gradients. Kokhlikyan et al. 2020 — Captum.
* DeYoung et al. 2020 — ERASER. Jain & Wallace 2019 / Wiegreffe & Pinter 2019 — attention as explanation.
* Agirre et al. 2016, Lopez-Gazpio et al. 2017 — interpretable STS. Zhang et al. 2020 — BERTScore.
* Graham & Baldwin 2014, Steiger 1980 — tests on dependent correlations. Kuhn 1955 — Hungarian algorithm.

Full BibTeX: `report/refs.bib`. External code used: Hugging Face `transformers`, `captum`, `spaCy`, `scikit-learn`,
`scipy`, `streamlit`. No code was copied from other students' repositories.

## AI assistance

This project was built with **Claude Code** (Anthropic), an AI coding agent. Working from the assignment brief, it
wrote the code, tests, experiments, figures, this README and the report draft, ran every experiment, and kept a
log of its decisions and bugs in `NOTES.md`. The author is responsible for checking the work. In particular, the
error pre-annotations (`results/error_annotations.csv`, column `validated_by_human`) were generated automatically
and must be reviewed by a human.
