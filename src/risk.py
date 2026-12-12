"""Évaluation de la prédiction du risque d'échec (régression logistique), sans fuite de données."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .profiles import ProfileModel


def make_classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced"))


def _design(X, extra, profile_model, use_profiles):
    parts = [X.reset_index(drop=True)]
    if extra is not None:
        parts.append(extra.reset_index(drop=True))
    if use_profiles:
        U = profile_model.memberships(X)
        parts.append(pd.DataFrame(U, columns=[f"profil_{i+1}" for i in range(U.shape[1])]))
    return pd.concat(parts, axis=1)


def evaluate_scenario(X, y, extra=None, use_profiles=False, n_clusters=3, seed=0):
    """Hold-out 75/25 + validation croisée 5 plis. Le clustering est ajusté sur le train seulement."""
    y = y.reset_index(drop=True)
    X = X.reset_index(drop=True)
    extra = None if extra is None else extra.reset_index(drop=True)

    def fit_eval(tr, te):
        pm = ProfileModel(n_clusters, seed=seed).fit(X.iloc[tr]) if use_profiles else None
        A = _design(X.iloc[tr], None if extra is None else extra.iloc[tr], pm, use_profiles)
        B = _design(X.iloc[te], None if extra is None else extra.iloc[te], pm, use_profiles)
        clf = make_classifier().fit(A, y.iloc[tr])
        pred, proba = clf.predict(B), clf.predict_proba(B)[:, 1]
        return y.iloc[te].values, pred, proba

    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.25, stratify=y, random_state=seed)
    yt, pred, proba = fit_eval(tr, te)
    holdout = {
        "accuracy": accuracy_score(yt, pred), "f1": f1_score(yt, pred),
        "roc_auc": roc_auc_score(yt, proba), "confusion_matrix": confusion_matrix(yt, pred).tolist(),
    }
    cv = {"accuracy": [], "f1": [], "roc_auc": []}
    for a, b in StratifiedKFold(5, shuffle=True, random_state=seed).split(idx, y):
        t, p, pr = fit_eval(a, b)
        cv["accuracy"].append(accuracy_score(t, p)); cv["f1"].append(f1_score(t, p))
        cv["roc_auc"].append(roc_auc_score(t, pr))
    return {"holdout": holdout,
            "cv_mean": {k: float(np.mean(v)) for k, v in cv.items()},
            "cv_std": {k: float(np.std(v)) for k, v in cv.items()}}


def majority_baseline(y):
    """Précision d'un modèle qui prédit toujours « pas en échec »."""
    return float(1 - y.mean())
