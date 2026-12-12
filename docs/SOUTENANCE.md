# Scénario de démonstration (8 à 10 min)

1. **Problème (1 min)** : un étudiant n'appartient pas à une seule catégorie ; un clustering dur le masque.
2. **Données (1 min)** : UCI Student Performance, 395 élèves, 33 % d'échecs. Page *Tableau de bord* : montrer « Échecs passés » dans le taux d'échec.
3. **Algorithme (2 min)** : page *Algorithme pas à pas*. Expliquer : centres pondérés par u^m, puis appartenances selon les distances, jusqu'à convergence.
4. **Résultats (2 min)** : page *Profils flous*, expliquer les 3 profils et les étudiants ambigus ; page *Évaluation*, expliquer le choix de c=3.
5. **Résultat honnête (1 min)** : les profils n'améliorent pas la prédiction (AUC 0.70 → 0.70) ; la note G1 oui (0.93).
6. **Démo live (1 min)** : page *Tester un étudiant*, saisir un profil, montrer appartenances et risque.
7. **Limites (30 s)**.

## Questions probables
- *Pourquoi PCA avant FCM ?* En 19 dimensions, toutes les distances se ressemblent : on a mesuré un coefficient de partition égal à 1/c (appartenances uniformes). Avec 3 composantes, les profils se différencient.
- *Pourquoi m=2 ?* Valeur standard de Bezdek ; réglable dans l'application.
- *Pourquoi pas de notes dans le clustering ?* Pour comprendre le contexte et éviter qu'un profil ne reflète que les notes.
- *Fuite de données ?* Scaler, PCA et FCM sont ajustés sur le train uniquement.

# Plan PowerPoint (8 diapositives)
1. Titre et problème 2. Données 3. Fuzzy C-Means (formules) 4. Pipeline (prétraitement, PCA, FCM, logistique) 5. Profils obtenus 6. Résultats et lecture honnête 7. Démo 8. Limites et perspectives
