# NOTES — décisions et bugs

Journal technique du projet, dans l'ordre chronologique. Claude Code a généré la majorité du développement et du compte rendu initial ; ChatGPT et Codex ont aussi participé aux révisions. Les passages à la première personne dans ce journal historique décrivent le déroulement du travail assisté, et non une preuve de réalisation individuelle. L'étudiant a orienté les révisions et demandé les vérifications techniques et scientifiques ; aucune annotation humaine des erreurs n'est revendiquée.

## Phase 1 — environnement et données

**Matériel.** Je travaille sur un portable Windows 11 avec une RTX 4070 Laptop (8 Go de VRAM, CUDA 12.6 via les roues
PyTorch cu126) et 22 cœurs logiques. Tout l'entraînement se fait donc sur le GPU local ; la démo et le recalcul des
tableaux tournent sur CPU. J'ai quand même fourni `notebooks/train_colab.ipynb`, parce que sur CPU l'entraînement du
cross-encodeur dépasse les 30 minutes.

**Données.** L'archive officielle de STS-B (ixa2.si.ehu.eus) renvoie HTTP 403. J'ai pris le miroir
`mteb/stsbenchmark-sts`, le seul que j'ai trouvé qui garde à la fois les splits officiels (5 749 / 1 500 / 1 379) et
la colonne genre ; `glue/stsb` et `sentence-transformers/stsb` la perdent. Pour SICK-R, `mteb/sickr-sts` (9 927
paires) : je ramène l'échelle 1–5 à 0–5 par `(x-1)*5/4`, une transformation monotone qui ne touche que la MSE. Pour
PAWS, j'ai tiré un sous-échantillon équilibré de 2 000 paires du test PAWS-Wiki `labeled_final` ; comme les
étiquettes sont binaires, la métrique principale est l'AUC du score prédit, complétée par l'accuracy au seuil 2,5 et
le score moyen par classe. Pour e-SNLI, j'utilise le CSV officiel (GitHub de Camburu) : la rationale humaine est
l'ensemble des mots marqués `*...*`, j'en prends l'**union** sur les trois annotateurs et j'écarte les paires où ils
n'ont pas tokenisé de la même façon. 500 paires, seed 42.

**Bugs de cette phase.**
- Une précédence `or`/`and` fausse dans `parse_esnli_marked`, corrigée.
- Le dépôt git englobant était tout le dossier utilisateur ; j'ai initialisé un dépôt dédié au projet.
- spaCy refusait de s'importer (`DLL load failed ... Nom de fichier trop long`) : le venv était dans le dossier du
  projet, à un chemin trop long pour Windows. Je l'ai déplacé vers `~/.venvs/sts`.
- Avec pandas 3, `groupby(...).apply` ne renvoie plus la colonne de groupe ; j'ai réécrit l'échantillonnage
  stratifié avec des masques.
- Le train de STS-B écrit le genre `main-forum` alors que dev et test écrivent `main-forums` ; les deux sont
  ramenés à `forums`.
- Dans transformers 5, `BertTokenizerFast(vocab_file=...)` ignore le fichier et produit un vocabulaire de taille 5.
  La fixture de test construit donc le tokenizer avec `vocab=dict`.

## Phase 2 — baselines

L'alpha de la Ridge n'a presque aucun effet (cinq variables standardisées pour 5 749 exemples) ; je garde le
meilleur sur le dev (0,01). Les coefficients standardisés sont dans `results/ridge_coefficients.csv`. Pour MiniLM en
zero-shot, le pooling mean, celui avec lequel le modèle a été entraîné, est nettement devant max, lui-même devant CLS.

## Phase 3 — modèles fine-tunés

Le piège le plus sérieux de cette phase : transformers 5 charge `microsoft/deberta-v3-small` en **float16** par
défaut (le dtype du checkpoint). Entraîner ainsi aurait donné des poids maîtres en fp16 avec une tête en fp32, et je
ne m'en suis rendu compte que par une erreur de dtype dans IG. Je force maintenant `dtype=torch.float32` au
chargement ; l'autocast bf16 ne concerne que les calculs.

Deuxième surprise : transformers 5 contacte le Hub (`kernels`) à chaque `model.train()` / `model.eval()` pour
remplacer certaines couches. Après quelques runs, le Hub répond HTTP 429 et le script plante. J'ai désactivé ce
mécanisme (`USE_HUB_KERNELS=NO` dans `models/__init__.py` et `src/__init__.py`). Les quatre premiers runs de la
grille, faits avec les kernels, sont dans `results/_discarded/` ; j'ai tout relancé pour que toutes les
configurations soient calculées de la même façon. Depuis, `run_config` saute les runs déjà présents dans
`results/runs.jsonl`, ce qui rend chaque étape reprenable.

Je garde la dernière époque, sans early stopping sur le dev : le nombre d'époques fait partie de la grille. La
meilleure configuration est la même pour les deux modèles (lr 5e-5, 2 époques, batch 16), et l'écart entre la
meilleure et la pire configuration est d'environ un point de ρ dev. Au total, le fine-tuning a pris 49 minutes.

## Phase 4 — expériences, significativité, explicabilité

Pour la significativité, je combine un bootstrap apparié (2 000 tirages) et le test de Williams, en appariant les
runs seed par seed et en gardant la p-valeur **maximale** sur les trois seeds. TF-IDF cosinus contre Jaccard n'est
**pas significatif**, et je le rapporte tel quel. La comparaison fidélité-contre-aléatoire donnait d'abord des NaN :
j'alignais les index avant le `set_index`. Corrigé.

Plusieurs résultats négatifs sont rapportés : le fine-tuning **dégrade** PAWS (AUC zero-shot > bi > cross) et le max
pooling se dégrade après fine-tuning. Greedy et hongrois donnent des affectations différentes dans 50 % des paires,
mais un score quasi identique (écart moyen 0,002). Pour l'affichage, `label_units` garde l'appariement même sous le
seuil, étiqueté « non aligné ».

## Phase 5 — analyse d'erreurs

J'ai pris les erreurs du meilleur modèle (cross-encodeur, seed 42) : 181 paires STS-B avec |erreur| > 1, plus 40
paires PAWS. La pré-annotation se fait par règles (négation, nombres, entités, antonymes WordNet, longueur,
inversion de rôles pour PAWS, bruit d'annotation). Les colonnes `validated_by_human`, `human_categories` et
`human_comment` sont **vides : c'est à moi de les remplir** après relecture. En relisant le rapport, plusieurs
affirmations ne tenaient pas face aux fichiers et ont été corrigées : les coefficients de la Ridge, les exemples E1
et E3, l'origine des paraphrases distantes et des entités nommées.

## Phase 6 — rapport, README, livraison

Aucun nombre n'est tapé à la main : ceux du rapport sont des macros générées (`report/tables/numbers.tex`), ceux du
README sont écrits par `report/fill_readme.py`. Côté LaTeX, une ligne de tableau qui commence par `[4,5]` juste
après `\\` est lue comme un argument optionnel (« Illegal unit of measure »). Préfixer `{}` ne suffisait pas ; les
étiquettes sont maintenant en mode math, `$[4,5]$`. J'ai aussi corrigé les débordements (`\path`, `tabcolsep`). Le
rapport est compilé avec l'image Docker `texlive/texlive`, faute de LaTeX installé localement. `make` n'est pas
installé non plus sous Windows : j'ai lancé directement les commandes Python des cibles.

## Phase 7 — vérification d'Integrated Gradients et réécriture

IG sortait moins compréhensif que l'aléatoire, ce qui m'a fait soupçonner un bug. J'ai vérifié trois points sur le
vrai cross-encodeur. La baseline est correcte : chaque token non spécial est remplacé par `[PAD]`. Les tokens
spéciaux (`[CLS]`, `[SEP]`) sont identiques dans l'entrée et la baseline, donc leur attribution est exactement nulle
et ils ne sont jamais comptés dans les mots. En revanche, la complétude ne tenait pas : avec 32 pas fixes, l'erreur
`|somme des attributions - (f(x) - f(x'))|` dépassait 5 % de `|f(x) - f(x')|` pour près de la moitié des paires de
dev testées (`results/ig_completeness.json`). C'était bien un bug d'approximation numérique. Le nombre de pas est
maintenant adaptatif : on part de 32 et on double, jusqu'à 256, tant que l'erreur dépasse 5 %. Un test unitaire
vérifie ce comportement.

J'ai relancé `python -m src.explain` puis `src.analysis`. Seules les lignes IG ont bougé, et seulement à la
deuxième décimale. IG reste moins compréhensif que l'aléatoire, donc le résultat négatif ne venait pas de l'erreur
d'intégration. La baseline `[PAD]` reste mon principal suspect. Le script de vérification est `src/ig_check.py`.

J'ai ensuite réécrit la prose du README, du rapport et de ce journal, sans toucher aux résultats ni aux tableaux.

## Revision — reproducibility and review

AI-assisted revision: the original experiment outputs and history are retained. Docker now permits a checkout without checkpoints; a separate split-overlap and symmetry audit and a manual review form are provided. No human annotation was performed by this revision. The original PDF remains available in Git history; the revised sources were compiled and published by GitHub Actions.

The saved-prediction sensitivity check excludes 15 overlapping test rows. See `results/split_overlap_audit.json`; scores and original experiment tables are unchanged.
