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
- **Chemin trop long (Windows)** : l'import de spaCy échouait (`DLL load failed ... Nom de fichier trop long`) car le
  venv était dans le dossier du projet, au chemin très long. → venv déplacé vers un chemin court (`~/.venvs/sts`).
- Pandas 3 : `groupby(...).apply` ne renvoie plus la colonne de groupe → échantillonnage stratifié réécrit avec des masques.
- STS-B train utilise le libellé de genre `main-forum` (dev/test : `main-forums`) → les deux sont mappés sur `forums`.
- Transformers 5 : `BertTokenizerFast(vocab_file=...)` ignore le fichier de vocabulaire (taille 5) → fixture de test
  construite avec `vocab=dict`.

## Phase 2 — baselines

- Ridge : l'alpha n'a quasiment aucun effet (5 variables standardisées, 5 749 exemples) ; on garde le meilleur sur le dev
  (0,01). Coefficients standardisés dans `results/ridge_coefficients.csv`.
- Zero-shot MiniLM : pooling mean (celui de l'entraînement du modèle) >> max > CLS sur le dev.

## Phase 3 — modèles fine-tunés

- **Bug sérieux évité** : transformers 5 charge `microsoft/deberta-v3-small` en **float16** (dtype du checkpoint) par
  défaut. Entraîner ainsi = poids maîtres en fp16 + tête en fp32 (erreur de dtype dans IG). → chargement forcé en
  `dtype=torch.float32`, l'autocast bf16 ne s'applique qu'aux calculs.
- **Crash HTTP 429** : transformers 5 appelle le Hub (`kernels`) à chaque `model.train()/eval()` pour « kernelizer »
  les couches ; au bout de quelques runs, rate-limit → crash. → `USE_HUB_KERNELS=NO` dans `models/__init__.py` et
  `src/__init__.py`. Les 4 premiers runs HP (avec kernels) ont été jetés (`results/_discarded/`) et tout relancé
  pour que toutes les configurations soient calculées de la même façon.
- `run_config` saute les runs déjà présents dans `results/runs.jsonl` → les étapes sont reprenables.
- Sélection : dernière époque (pas d'early stopping sur le dev, l'époque est un hyperparamètre de la grille).
- Résultat : meilleure config lr 5e-5, 2 époques, bs 16 pour les deux modèles ; écart max-min de la grille faible
  (~1 point de ρ dev). Temps total de fine-tuning : 49 min (RTX 4070 laptop).

## Phase 4 — expériences, significativité, explicabilité

- Significativité : bootstrap apparié (2 000 tirages) + test de Williams, appariés par seed, on rapporte la p-valeur
  **max** sur les 3 seeds (conservateur). TF-IDF cosinus vs Jaccard : **non significatif** (rapporté tel quel).
- Bug : la comparaison fidélité-vs-aléatoire donnait NaN (index aligné avant `set_index`) → corrigé.
- Résultats négatifs rapportés : IG moins fidèle que l'aléatoire en compréhensivité ; le fine-tuning **dégrade**
  PAWS (AUC zero-shot > bi > cross) ; max pooling se dégrade après fine-tuning.
- Greedy vs Hongrois : affectations différentes dans 50 % des paires mais score quasi identique (Δ moyen 0,002).
- `label_units` garde l'appariement même sous le seuil (étiqueté « non aligné ») pour l'affichage.

## Phase 5 — analyse d'erreurs

- Erreurs du meilleur modèle (cross, seed 42) : 181 STS-B (|err| > 1) + 40 PAWS. Pré-annotation par règles
  (négation, nombres, entités, antonymes WordNet, longueur, PAWS = inversion de rôles, bruit d'annotation).
  Colonnes `validated_by_human`, `human_categories`, `human_comment` **vides : à remplir par l'auteur**.
- Plusieurs affirmations du rapport ont été vérifiées sur les fichiers et corrigées (coefficients Ridge, exemples
  E1/E3, origine des paraphrases distantes et des entités nommées).

## Phase 6 — rapport, README, livraison

- Tous les nombres du rapport sont des macros générées (`report/tables/numbers.tex`) ; ceux du README sont
  générés par `report/fill_readme.py`. Aucun nombre tapé à la main.
- LaTeX : une ligne de tableau commençant par `[4,5]` après `\` est lue comme argument optionnel (« Illegal unit of
  measure ») ; `{}` ne suffisait pas → étiquettes en mode math `$[4,5]$`. Débordements corrigés (`\path`, `tabcolsep`).
- Compilation via l'image Docker `texlive/texlive` (pas de LaTeX local). 9 pages de corps, résumé ≈ 200 mots.
- `make` n'est pas installé sous Windows : les cibles ont été exécutées avec leurs commandes Python équivalentes.
