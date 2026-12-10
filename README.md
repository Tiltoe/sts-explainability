# Explainable Semantic Textual Similarity

NLP final project (CentraleSupélec), Option 6: *Semantic Textual Similarity with Explainability*.

## 1. Overview

The system takes two sentences and predicts how close they are in meaning, from 0 (unrelated) to 5 (equivalent),
as in the STS Benchmark (Cer et al., 2017). A number alone tells you little, so it also shows *why*: which words of
the two sentences match, which ones are paired but mean something different, and which ones have no counterpart.

I compared five models, from the simplest to the most expensive: lemma Jaccard, TF-IDF cosine (then a Ridge
regression on five lexical features), zero-shot `all-MiniLM-L6-v2`, the same bi-encoder fine-tuned with my own
PyTorch loop, and a `deberta-v3-small` cross-encoder. Every choice was made on the STS-B dev split; the test split
was scored once, at the end. I also ran the models on SICK-R and on PAWS, whose pairs share all their words but
swap who does what. I expected PAWS to be hard. I did not expect fine-tuning to make it worse, which it does.

For the explanations, the word level aligns contextual embeddings (greedy or Hungarian matching), the phrase level
aligns spaCy noun chunks, and the sentence level is the pooled cosine itself. For the cross-encoder I computed
Integrated Gradients, occlusion and raw attention. I then asked two separate questions: are the explanations
**faithful** (does deleting the highlighted words change the score: ERASER comprehensiveness and sufficiency,
deletion/insertion curves), and are they **plausible** (do they match what humans highlight in e-SNLI)? The two
answers turned out to be quite different.

Every number below is read from a file in `results/`. `make eval` rebuilds all of them on CPU from the saved
per-example predictions; no model weights are needed for that.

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

Python 3.11 or later (I used 3.13). On Windows, keep the virtual environment at a short path: spaCy failed to load
its DLLs when my venv sat inside a deeply nested project folder (details in `NOTES.md`).

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
# GPU (optional): pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
make setup                                            # pip install -r requirements.txt + spaCy model
```

Each `make` target is a single Python command, so without `make` you can copy the command from the `Makefile`.

## 3. Dataset

`make data` runs `data/scripts/download.py`, then `python -m src.preprocessing`.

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

* **STS-B** comes from the Hugging Face mirror `mteb/stsbenchmark-sts`. The original ixa2 tarball returned HTTP
  403, and the other mirrors I found drop the *genre* column, which I needed for the per-genre breakdown.
* **SICK-R**: 9,927 pairs from `mteb/sickr-sts`. I mapped its 1–5 scale linearly to 0–5; correlations do not
  change, only MSE does.
* **PAWS-Wiki** (`labeled_final` test): a balanced sample of 2,000 pairs. The labels are binary, so I report
  ROC-AUC of the predicted score.
* **e-SNLI** (test CSV from the official repository): 500 pairs with word-level human highlights. I take the union
  of the three annotators.
* **Preprocessing** is light: NFKC normalisation, straight quotes, collapsed whitespace. I kept the case because
  the Transformer tokenizers use it. Lemmas, POS tags, chunks and entities come from spaCy `en_core_web_sm`. Inputs
  are cut at 128 sub-words; the longest STS-B sentence has 70 MiniLM sub-words, and a single cross-encoder pair out
  of 8,628 (129 sub-words) is truncated (`results/length_stats.json`).

## 4. Model Architecture

| # | Model | Code | Parameters (`results/model_info.json`) |
|---|-------|------|------------------|
| 1 | Jaccard over spaCy lemmas, × 5 | `models/baseline.py::JaccardBaseline` | 0 |
| 2a | TF-IDF (1–2-grams) cosine, × 5 | `TfidfCosineBaseline` | 0 |
| 2b | Ridge regression on [TF-IDF cos, lemma Jaccard, length difference, noun overlap, number overlap] | `TfidfRidgeBaseline` | 6 |
| 3 | `all-MiniLM-L6-v2`, mean pooling, cos × 5, zero-shot | `ZeroShotBiEncoder` → `models/advanced.py::BiEncoder` | 22.7 M (frozen) |
| 4 | Same bi-encoder, fine-tuned with `MSE(cos(u,v), y/5)` | `BiEncoder` + `src/training.py` | 22.7 M |
| 5 | `deberta-v3-small` cross-encoder, `[CLS] s1 [SEP] s2` → linear → `5·σ(·)`, BCE on `y/5` | `CrossEncoder` | 141.3 M (98.4 M of them in the 128k-token embedding matrix) |

The training loop is hand-written (`src/training.py::train_model`) rather than `sentence_transformers.fit`, so that
every step is visible: AdamW with no weight decay on biases and LayerNorm, linear warm-up over the first 10 % of
steps then linear decay, gradient clipping at 1.0, bf16 autocast on GPU. One trap nearly slipped through: transformers 5
loads `deberta-v3-small` in float16 by default, so I force float32 weights and let autocast handle the bf16 maths.
The explanation code is in `src/explain.py`.

## 5. Hyperparameter tuning

I ran a grid search on STS-B **dev** with seed 42 (`python -m src.training hp`), then retrained the best
configuration of each model with three seeds (13, 42, 1234). The grid turned out to be flat: about one Spearman
point separates the best and the worst configuration, so the exact values matter less than I had assumed.

<!-- HP:START -->
| Model | Configs | Best (lr, epochs, batch) | Best dev ρ | Worst dev ρ |
|---|---|---|---|---|
| bi | 12 | 5e-05, 2, 16 | 89.8 | 89.0 |
| cross | 6 | 5e-05, 2, 16 | 90.4 | 89.3 |

The full grid is in `results/tables/hp_search.csv` and in the appendix of `report.pdf`.
<!-- HP:END -->

## 6. Training

```bash
make train          # = python -m src.training all  (baselines, hp, final, ablations)
make explain        # explanation experiments (needs the checkpoints written by `final`)
```

On my laptop RTX 4070, all fine-tuning runs together took 49 minutes (sum of `train_time_s` in
`results/runs.jsonl`); explanations and the data download add a few minutes. Without a GPU, use
`notebooks/train_colab.ipynb` on a free T4 and download `results/` afterwards. Each run appends a line to
`results/runs.jsonl` and writes `results/predictions/<run>__<split>.csv`. A stage that is interrupted picks up where
it stopped: I added this after a crash halfway through the grid (HTTP 429 from the Hugging Face Hub, see
`NOTES.md`).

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
| IG completeness check | `results/ig_completeness.json` | `python -m src.ig_check` |
| Error categories | `results/tables/error_stats.csv`, `results/error_annotations.csv` | `python -m src.errors` |
| Figures | `report/figures/*.pdf` | `python report/make_figures.py` |
| Numbers quoted in the text | `report/tables/numbers.tex` | `python -m src.analysis` |
| README key results, data stats, HP, evaluation blocks | `README.md` | `python report/fill_readme.py` |

Score metrics are Pearson *r* and Spearman ρ (× 100; Spearman is the one I rank by) and MSE, plus ROC-AUC on PAWS.
Explanations are scored with comprehensiveness, sufficiency, deletion/insertion AUC, token-F1 and AUPRC.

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
| ce_ig | -0.11 [-0.18, -0.03] | +0.01 [-0.06, +0.08] | 0.52 |
| ce_occlusion | +0.23 [+0.16, +0.30] | -0.97 [-1.09, -0.86] | 0.57 |
| random | 0 | 0 | 0.44 |

A faithful ranking has higher comprehensiveness and *lower* sufficiency than random.

**Errors** (best model, cross-encoder seed 42, |pred − gold| > 1): 181 STS-B test pairs (13.1%; 103 over-, 78 under-estimations) + 40 PAWS pairs. Error rate per genre: forums 31%, news 9%, captions 9%. Per-category counts: `results/tables/error_stats.csv`.
<!-- EVAL:END -->

## 8. Demo

```bash
make app            # streamlit run app.py  -> http://localhost:8501
```

The demo runs on CPU. You type two sentences (or upload a CSV of up to 500 pairs), pick a model in the sidebar,
and get the score on a 0–5 gauge with the inference time and the model size next to it. Below that, the
word-alignment heatmap (Hungarian or greedy) and the highlighted sentences: green where the words agree, red where
they are matched but differ, grey where a word has no counterpart. There is also a chunk-alignment table, an
optional Integrated Gradients view for the cross-encoder, and four ready-made examples (paraphrase, negation,
numbers, PAWS role swap). Empty inputs and inputs over 400 characters get a message instead of a score.

## 9. Docker

```bash
make docker         # docker build -t sts-explain .
make docker-run     # docker run --rm -p 8501:8501 sts-explain
```

The image is CPU-only (`python:3.13-slim` with the CPU build of PyTorch), runs as the non-root user `appuser`, has
a `HEALTHCHECK` on `/_stcore/health` and exposes port 8501. The seed-42 checkpoints and the zero-shot model are
baked in, so it works offline.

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
├── report/                 LaTeX source, refs.bib, make_figures.py, fill_readme.py
├── NOTES.md                decisions and bugs log
└── report.pdf
```

## 11. Future Work

<!-- FUTURE:START -->
The most obvious gap is word order. Every model fails on PAWS (the best AUC is 62.4), and fine-tuning on STS-B makes it worse. I would first add PAWS-style swapped pairs with low target scores to the training data and check that STS-B does not drop.

Forum sentences cause a disproportionate share of the errors. More in-genre data, or domain-adaptive pre-training on forum text, would be the next thing to try there.

On the explanation side: Integrated Gradients is less comprehensive than a random ranking (-0.11, CI [-0.18, -0.03]). The baseline is my main suspect; I only tried [PAD], and [MASK] or a blurred embedding would be cheap to test. I also cannot explain why max pooling gets worse with fine-tuning (82.6 → 77.1 dev ρ).

The error categories and the alignment labels have not been checked by a person yet; `results/error_annotations.csv` is ready for that review. Larger encoders (DeBERTa-v3-base) and distilling the cross-encoder into the bi-encoder are the last items on my list.
<!-- FUTURE:END -->

## 12. References

* Cer et al. 2017 — SemEval-2017 Task 1: STS (STS Benchmark).
* Marelli et al. 2014 — SICK. Zhang, Baldridge & He 2019 — PAWS. Camburu et al. 2018 — e-SNLI.
* Reimers & Gurevych 2019 — Sentence-BERT. Wang et al. 2020 — MiniLM. He et al. 2021, 2023 — DeBERTa / DeBERTaV3.
* Sundararajan et al. 2017 — Integrated Gradients. Kokhlikyan et al. 2020 — Captum.
* DeYoung et al. 2020 — ERASER. Jain & Wallace 2019 / Wiegreffe & Pinter 2019 — attention as explanation.
* Agirre et al. 2016, Lopez-Gazpio et al. 2017 — interpretable STS. Zhang et al. 2020 — BERTScore.
* Graham & Baldwin 2014, Steiger 1980 — tests on dependent correlations. Kuhn 1955 — Hungarian algorithm.

The full BibTeX is in `report/refs.bib`. Libraries used: Hugging Face `transformers`, `captum`, `spaCy`,
`scikit-learn`, `scipy`, `streamlit`. No code was copied from other students.

## AI assistance

I built this project with **Claude Code** (Anthropic's coding agent), starting from the assignment brief. It wrote
most of the code and the tests, ran the experiments, produced the figures and drafted the report and this README;
the text was later rewritten in a more personal style. Its log of decisions and bugs is `NOTES.md`. I am
responsible for checking the result. The error categories in `results/error_annotations.csv` are automatic
pre-annotations: the `validated_by_human` column stays empty until I have reviewed each row.
