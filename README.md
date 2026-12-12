# 🎓 StudentPulse

**Data Mining sur la réussite des étudiants : prétraitement, régression, clustering (dont flou) et règles d'association.**
Mini-projet Data Mining, 3 DNI, 2026.

## Problème
Peut-on comprendre et anticiper l'échec en mathématiques à partir du comportement et du contexte d'un élève (études, sorties, alcool, absences, famille...) ? Un étudiant n'entre pas dans une seule case : nous comparons donc les clusterings **durs** (K-Means, K-Medoids, hiérarchique, DBSCAN) au clustering **flou** (Fuzzy C-Means), puis nous cherchons des **règles** (Apriori, FP-Growth) et des **modèles prédictifs** (régressions).

## Algorithmes : tout ce qui est vu en TP
| TP | Algorithmes / techniques | Où dans le projet |
|---|---|---|
| TP1 Prétraitement | valeurs manquantes, corrélation de Pearson + heatmap, chi², bruit gaussien, lissage par binning, écart-type, MinMax/Standard, discrétisation, PCA | `src/preprocessing.py`, page **Prétraitement** |
| TP2 Régression | régression linéaire simple et multiple, bruit + outliers + binning, régression logistique (accuracy, F1, confusion, frontière) | `src/regression.py`, `src/risk.py`, page **Régression** |
| TP3 Hiérarchique | liens average / complete (+ ward), dendrogramme, silhouette k=2..8 | `src/clustering.py`, page **Clustering comparé** |
| TP4 Partitionnement | K-Means (coude), K-Medoids (médoïdes), DBSCAN (ε variable), Fuzzy C-Means (étapes, coefficient de partition) | `src/clustering.py`, `src/fcm.py`, pages **Clustering comparé**, **Profils flous**, **Algorithme pas à pas** |
| TP5/6 Règles | Apriori, FP-Growth, minsup/minconf, support, confiance, lift, leverage, temps de calcul | `src/association.py`, page **Règles d'association** |

Fuzzy C-Means et K-Medoids sont **codés à la main** (numpy). Le notebook `StudentPulse_TP.ipynb` suit les TP dans l'ordre.

## Données
**UCI Student Performance (cours de mathématiques)** : P. Cortez et A. Silva, 2008. 395 élèves, 33 variables, aucune valeur manquante (`data/student-mat.csv`). Échec = note finale `G3 < 10/20` (32,9 %).
Le clustering utilise 19 variables de comportement et de contexte, **sans aucune note**. Pour les règles, chaque élève devient une transaction de 32 items (modalités).

## Résultats principaux (réels : `outputs/metrics.json` et notebook exécuté)

**Prétraitement** : le chi² montre une dépendance significative entre l'échec et `failures>0` (p ≈ 2·10⁻¹⁰) et `higher` (p ≈ 0,004). Les 3 premières composantes PCA expliquent 32,4 % de la variance.

**Régression de G3** (test 25 %) : G1 seule R² = 0,66 (MSE 9,6) ; G1 + G2 R² = 0,78 (MSE 6,3, coefficient de G2 ≈ 1,0) ; comportement seul R² = 0,19. Bruit gaussien (σ=2) + 10 % d'outliers symétriques et binning (k=10) changent peu le MSE contre la vraie G3 (6,28 → 6,19 → 6,26).

**Clustering (3 groupes, espace PCA)** :
| Méthode | Silhouette | Tailles |
|---|---|---|
| K-Means | 0,293 | 208 / 99 / 88 |
| K-Medoids | 0,276 | 175 / 130 / 90 |
| Fuzzy C-Means (affectation dure) | 0,275 | 175 / 118 / 102 |
| Hiérarchique complete | 0,234 | 220 / 116 / 59 |
| Hiérarchique average | 0,354 | 370 / 24 / 1 (isole des points atypiques : score trompeur) |

DBSCAN (MinPts=4) : ε=0,3 → 93 % de bruit ; ε=0,7 → 3 clusters, 20 % de bruit ; ε=1,0 → 1 cluster. Fuzzy C-Means montre que **87 étudiants (22 %)** ont moins de 50 % d'appartenance à leur profil dominant.
PCA avant le clustering : en 19 dimensions, Fuzzy C-Means donnait des appartenances toutes uniformes (coefficient de partition = 1/c).

**Prédiction du risque d'échec** (régression logistique, validation croisée 5 plis, sans fuite de données) :
| Scénario | Accuracy | F1 | AUC |
|---|---|---|---|
| Comportement seul | 0.661 | 0.541 | 0.701 ± 0.047 |
| + profils flous | 0.663 | 0.529 | 0.697 ± 0.047 |
| + note G1 | 0.820 | 0.748 | 0.928 ± 0.016 |
| + G1 + profils flous | 0.823 | 0.752 | 0.931 ± 0.013 |

**Règles d'association** (itemsets ≤ 3 items, une seule conséquence, règle intéressante si lift > 1,1) : nombre de règles intéressantes de 487 (minsup 0,1) à 55 (minsup 0,3) à minconf 0,6 ; de 255 (minconf 0,4) à 54 (minconf 0,8) à minsup 0,2. Apriori et FP-Growth trouvent **exactement les mêmes règles**. Sur ce petit jeu de données, Apriori est plus rapide (≈ 0,004 s contre ≈ 0,03 s, implémentation mlxtend) : l'avantage théorique de FP-Growth apparaît sur de grandes bases. Les règles menant à l'échec reposent surtout sur les échecs passés (ex. `failures=oui ⇒ Résultat=Échec`, lift ≈ 1,9).

**Lecture honnête** : les profils flous n'améliorent pas la prédiction ; ils servent à comprendre. Sans notes la prédiction est modeste, et son accuracy (0,661) est sous celle d'un modèle qui prédit toujours « réussite » (0,671) : F1 et AUC sont les métriques pertinentes.

---

## Comment exécuter

Prérequis : Python 3.10 ou plus. Décompressez `studentpulse.zip` et ouvrez le dossier `studentpulse`.

### Option A : VS Code
1. Installez Python et l'extension **Python** + **Jupyter** (Extensions, ou `Ctrl+Shift+X`).
2. `Fichier > Ouvrir le dossier…` : `studentpulse`.
3. Terminal (`Ctrl+ù`) :
   ```bash
   python -m venv .venv
   .venv\Scripts\activate          # Windows   (Mac/Linux : source .venv/bin/activate)
   pip install -r requirements.txt
   ```
4. **Application** : `streamlit run app.py` (ouvre http://localhost:8501).
5. **Notebook** : ouvrez `StudentPulse_TP.ipynb`, cliquez sur *Select Kernel* (en haut à droite) et choisissez `.venv`, puis *Run All*.
6. Tests : `python -m pytest -q`.

### Option B : Anaconda (Jupyter)
1. Ouvrez **Anaconda Prompt**, placez-vous dans le dossier : `cd chemin\vers\studentpulse`.
2. ```bash
   conda create -n studentpulse python=3.11 -y
   conda activate studentpulse
   pip install -r requirements.txt
   ```
3. Notebook : `jupyter notebook` (ou `jupyter lab`), ouvrez `StudentPulse_TP.ipynb`, puis *Cell > Run All*.
4. Application : `streamlit run app.py`.

### Option C : Google Colab (notebook seulement)
1. Allez sur https://colab.research.google.com, `Fichier > Importer le notebook`, envoyez `StudentPulse_TP.ipynb`.
2. Exécutez la 1re cellule : une fenêtre demande un fichier, **envoyez `studentpulse.zip`**. Il est décompressé automatiquement.
3. `Exécution > Tout exécuter`.
4. L'application Streamlit n'est pas prévue pour Colab : utilisez l'option A ou B pour l'interface.

## Commandes utiles
```bash
python scripts/run_pipeline.py   # recalcule outputs/metrics.json (clustering flou + risque)
streamlit run app.py             # application
python -m pytest -q              # 20 tests
```

## Application (9 pages)
Tableau de bord · Prétraitement · Régression · Clustering comparé · Profils flous · Algorithme pas à pas · Règles d'association · Évaluation · Tester un étudiant (formulaire ou import CSV avec `data/sample_students.csv`).

![Prétraitement](docs/screenshots/6_pretraitement.png)
![Régression](docs/screenshots/7_regression.png)
![Clustering](docs/screenshots/8_clustering.png)
![Profils flous](docs/screenshots/2_profils.png)
![Règles](docs/screenshots/9_regles.png)
![Évaluation](docs/screenshots/4_evaluation.png)

## Structure
```
app.py, ui_extra.py       application Streamlit
StudentPulse_TP.ipynb     notebook suivant les TP (exécuté, sorties incluses)
src/                      data, preprocessing, regression, clustering, fcm, profiles, risk, association
scripts/run_pipeline.py   pipeline -> outputs/metrics.json
tests/                    20 tests (algorithmes, données, pipeline, interface)
data/                     dataset et exemple CSV
```

## Limites
- 395 élèves, 2 écoles portugaises, un seul cours : résultats non généralisables.
- Corrélations, pas causalité. Variables sensibles (alcool, relations, éducation des parents) : outil d'aide, pas un verdict sur un élève.
- G2 est presque égale à G3 : la régression avec G2 est surtout illustrative.
- Les règles d'association dépendent de la discrétisation choisie (32 items).
- Le fichier d'exemple CSV provient du jeu d'entraînement : ses probabilités sont optimistes.

## Améliorations possibles
Arbre de décision, données du cours de portugais, calibration des probabilités, règles avec contraintes plus fines.
