# Review validation (11 December 2026)

This AI-assisted revision starts from commit `58981fb162e24587d6fc73574acb33a00f551bb8`. The original experiment outputs and report PDF remain historical artifacts. A separate working copy was reconstructed from the GitHub tree because the terminal could not resolve github.com; the original checkpoint directory was not located. No original files, checkpoints or human annotations were overwritten.

## New experiments

- Train/dev/test: 5,725/1,497/1,379 rows, exact NFKC/casefold/whitespace-normalized unordered pairs disjoint across splits.
- Fixed original selected hyperparameters (5e-5, two epochs, batch 16), seeds 13, 42, 1234: six complete GPU runs. TF-IDF cosine and Ridge were refitted; fixed Ridge alpha 0.01.
- Windows, Python 3.13, PyTorch 2.14.1+cu126, RTX 4070 Laptop GPU, Transformers 5.27.0.
- The archive `results/clean_retrain/predictions.zip` contains IDs, gold scores/labels, predictions and reverse/symmetric scores where applicable for all 32 run/split combinations. The full CSVs and weights are stored locally, not committed.
- `python report/clean_results.py` recalculates the new comparison. The original main tables can still be rebuilt with `python -m src.analysis`.
- The original pretrained corpus and original checkpoints could not be audited directly. Disjoint splits do not rule out prior exposure during pretraining.

## Executed validation

- Original tests: 78 passed. Updated tests: 82 passed (including disjoint split/reversal and Streamlit review queue tests).
- Original results analysis and all five figure-generation functions completed successfully.
- Streamlit AppTest: baseline mode without checkpoints (Jaccard and MiniLM), trained mode (DeBERTa with MiniLM alignment), and manual review queues passed. No real annotation was marked as human-validated.
- `python -m src.audit --symmetry --device cuda` completed on the newly trained cross seed 42 for the original 1,500 dev rows: mean gap 0.117984, maximum gap 0.735497, fraction above 0.5 = 0.012667. Reversal-invariant scores and IG word-position remapping were separately checked using the real checkpoint.
- Seed-42 test paired bootstrap symmetric minus directional: -0.037 points, 95% interval [-0.261, 0.182]. The original faithfulness experiments remain directional and logit-based.

## Unresolved infrastructure checks

- Git CLI clone failed with DNS resolution error; the restored source and data were accessed through GitHub instead. A true fresh clone and Docker build were not validated locally.
- Docker Desktop installed but daemon unavailable; desktop start and status failed; WSL access denied in the managed session.
- Tectonic 0.17.0 exists, but the required TeX resource bundle is not cached and cannot be downloaded in the session. Both compilation attempts failed. The local attempts did not produce a PDF; GitHub Actions subsequently compiled and published it as recorded below.
- GitHub Actions run 48852278147 completed both jobs successfully: Ubuntu checkout, Docker build without checkpoints, offline baseline inference, HTTP health check, LaTeX compilation and PDF artifact. Run 48852864852 also successfully published the compiled PDF to the review branch. The original PDF remains in Git history. Docker with the actual local checkpoints remains untested because the managed Windows session cannot access the Docker daemon.

The student directed the revisions and requested the checks documented here. Claude Code generated most of the original implementation and experimental workflow; ChatGPT and Codex assisted with the review. No human error annotation has been validated.
