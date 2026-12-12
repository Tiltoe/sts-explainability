# Explainable Semantic Textual Similarity

NLP final project — CentraleSupélec, option 6.

Given two English sentences, the goal is to predict their semantic similarity on a scale from 0 to 5 and show which words or phrases the model considers related. A high score is not proof that the sentences mean the same thing: changing a number, a negation or the order of two names can matter.

## Original results

The experiment compares lexical baselines, a pretrained MiniLM, a fine-tuned MiniLM and a DeBERTa cross-encoder. Model selection uses STS-B development data. The reported correlations are multiplied by 100.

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

MiniLM improves on STS-B after fine-tuning, but its PAWS AUC drops from 62.4 to 60.9. DeBERTa has the highest STS-B correlation and a lower PAWS AUC. Since the two architectures and training objectives differ, that comparison does not isolate the effect of architecture or fine-tuning.

Occlusion is more faithful than random word selection on both reported faithfulness measures. Attention agrees better with e-SNLI highlights but is less faithful. These results do not establish that either method recovers a human explanation of similarity; e-SNLI annotates entailment.

See the [compiled report](report.pdf) and [report sources](report/main.tex) for the methods, ablations, error examples and clean-split experiment. The original PDF remains available in the earlier Git commit.

## Run locally

Python 3.13 is the reported environment. From the repository root:

```bash
python -m venv .venv
# Activate it: source .venv/bin/activate (Linux/macOS) or .venv\Scripts\activate (Windows)
python -m pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m streamlit run app.py
```

The demo works with Jaccard and pretrained MiniLM without custom checkpoints (MiniLM is downloaded on first use). Fine-tuned models and Ridge appear only when their checkpoints exist. To recreate them from the committed processed data and saved hyperparameter search:

```bash
python -m src.training baselines
python -m src.training final
```

For a full rerun, use a fresh checkout and run `make train`, followed by `make explain`. The training commands update result files; preserve the original snapshot first. `make eval` recomputes tables from existing predictions without model weights.

Docker (requires internet during build, not at runtime):

```bash
docker build -t sts-explain .
docker run --rm -p 8501:8501 sts-explain
```

If seed-42 checkpoints exist under `checkpoints/` at build time, they are included; otherwise the demo uses the available baselines.

## Follow-up experiment: disjoint splits

An audit found 15 distinct test pairs that also occurred in train or dev. Removing those pairs from the original evaluation barely changed the scores. A separate retraining then removed the overlap from train and dev before fitting the models again, keeping the full test set fixed. The clean splits contain 5,725 training, 1,497 development and 1,379 test pairs. This controls exact pair overlap, not possible exposure during pretraining.

The cross-encoder also now averages both sentence orders, so reversing the input cannot change its score. The demo's alignment highlights come from a bi-encoder; they do not necessarily explain the selected model's prediction.

See [clean-split results](results/clean_retrain/summary.csv) for the comparison.

| System | Original test Spearman | Clean-split test Spearman | Filtered test Spearman |
|---|---:|---:|---:|
| TF-IDF cosine | 56.08 | 56.14 | 56.13 |
| TF-IDF + Ridge | 66.17 | 66.22 | 66.22 |
| MiniLM fine-tuned | 85.80 | 85.87 | 85.74 |
| DeBERTa directional | 88.81 | 88.73 | 88.62 |
| DeBERTa symmetric | 88.81 (directional reference) | 88.68 | 88.57 |

The ranking is unchanged after retraining. Before symmetrization, the new seed-42 cross-encoder's mean directional gap on dev is 0.118/5 (maximum 0.735). The paired bootstrap did not establish an accuracy gain from averaging directions. Symmetry is useful for consistency, not higher accuracy. Historical explanation results use the original directional models.

## Reproduce and review

- `python -m src.audit --filtered-scores`: split-overlap check and sensitivity analysis.
- `python -m src.audit --symmetry --device cuda`: directional score comparison (requires a trained checkpoint).
- `python -m src.clean_retrain`: retrain the neural models separately from the original runs; add `--lexical-only` for TF-IDF and Ridge.
- `python report/clean_results.py`: rebuild the clean-split comparison from saved predictions in `results/clean_retrain/`.
- `python -m pytest -q tests`: run unit tests.
- `python -m streamlit run review_errors.py`: review the automatic error suggestions; see [20 priority examples](results/clean_retrain/priority_errors.md). Export your actual decisions separately.

See [validation notes](REVIEW_VALIDATION.md) for the execution record and remaining limits, and the [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) and [DeBERTa](https://huggingface.co/microsoft/deberta-v3-small) model cards for pretraining information.

## Files

- `models/`, `src/`: models, training, explanations and evaluation
- `results/`: original predictions, experiment logs, tables and unvalidated error suggestions
- `report/`: LaTeX source and generated tables
- `NOTES.md`: development decisions and known problems

<details>
<summary>Detailed experiment tables</summary>

### Data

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

### Hyperparameter search

<!-- HP:START -->
| Model | Configs | Best (lr, epochs, batch) | Best dev ρ | Worst dev ρ |
|---|---|---|---|---|
| bi | 12 | 5e-05, 2, 16 | 89.8 | 89.0 |
| cross | 6 | 5e-05, 2, 16 | 90.4 | 89.3 |

The full grid is in `results/tables/hp_search.csv` and in the appendix of `report.pdf`.
<!-- HP:END -->

### Evaluation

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

### Next experiments

<!-- FUTURE:START -->
The most obvious gap is word order. Every model fails on PAWS (the best AUC is 62.4), and MiniLM fine-tuning lowers PAWS AUC. A next experiment would add PAWS-style swapped pairs with low target scores to the training data and check that STS-B does not drop.

Forum sentences cause a disproportionate share of the errors. More in-genre data, or domain-adaptive pre-training on forum text, would be the next thing to try there.

In the original explanation experiment, Integrated Gradients is less comprehensive than a random ranking (-0.11, CI [-0.18, -0.03]). The [PAD] baseline is one possible explanation; [MASK] or a blurred embedding could be tested next. The drop in max-pooling performance after fine-tuning (82.6 → 77.1 dev ρ) also remains unexplained.

The error categories and the alignment labels have not been checked by a person yet; `results/error_annotations.csv` is ready for that review. Larger encoders and distillation are possible later experiments.
<!-- FUTURE:END -->

</details>

## AI assistance and authorship

Claude Code generated most of the original code, tests, experiment workflow, figures and report draft. ChatGPT and Codex also assisted with review and revisions. I directed the project revisions, requested technical and scientific checks, and reviewed the reported progress. The results come from actual model training and evaluation; the error annotations are still automatic and have not been validated by me.
