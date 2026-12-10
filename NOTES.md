# NOTES — décisions et bugs

Journal de bord du projet (ordre chronologique).

## Phase 1 — environnement et données

- **Matériel** : NVIDIA RTX 4070 Laptop (8 Go VRAM, CUDA 12.6 via les roues PyTorch cu126), 22 cœurs logiques, Windows 11.
  Python 3.13 dans `.venv`. → tout l'entraînement se fait sur GPU local ; la démo et le recalcul des tableaux tournent sur CPU.
  Le notebook Colab `notebooks/train_colab.ipynb` est fourni quand même (sur CPU l'entraînement du cross-encodeur dépasse 30 min).
- **STS-B** : l'archive officielle (ixa2.si.ehu.eus) renvoie HTTP 403. On utilise le miroir `mteb/stsbenchmark-sts`
  qui conserve les splits officiels (5 749 / 1 500 / 1 379) **et la colonne genre** (contrairement à `glue/stsb`
  ou `sentence-transformers/stsb`).
- **SICK-R** : `mteb/sickr-sts` (9 927 paires, échelle 1–5 ramenée à 0–5 par `(x-1)*5/4` ; transformation monotone →
  Pearson/Spearman inchangés, seule la MSE en dépend).
- **PAWS** : PAWS-Wiki `labeled_final` test, sous-échantillon équilibré de 2 000 paires. Étiquettes binaires →
  métrique principale = ROC-AUC du score prédit, plus accuracy au seuil 2,5 et score moyen par classe.
- **e-SNLI** : CSV officiel (GitHub de Camburu). Rationale humaine = mots marqués `*...*`. On prend l'**union**
  des 3 annotateurs (≥1 vote), et on écarte les paires où les annotateurs n'ont pas tokenisé de façon identique.
  500 paires tirées avec la seed 42.
- Bug corrigé : précédence `or`/`and` dans `parse_esnli_marked`.
- Le dépôt git englobant est le dossier utilisateur entier → on initialise un dépôt dédié au projet.
