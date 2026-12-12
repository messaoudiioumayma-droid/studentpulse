"""TP2 : régression linéaire simple/multiple, effet du bruit et du binning, régression logistique."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from .preprocessing import add_gaussian_noise, bin_smooth


def fit_linear(X: pd.DataFrame, y: pd.Series, seed=0):
    """Régression linéaire (simple si 1 colonne, multiple sinon), évaluée sur un test 25 %."""
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=seed)
    m = LinearRegression().fit(Xtr, ytr)
    pred = m.predict(Xte)
    return {"model": m, "coef": dict(zip(X.columns, m.coef_)), "intercept": float(m.intercept_),
            "mse": float(mean_squared_error(yte, pred)), "r2": float(r2_score(yte, pred)),
            "y_test": yte, "pred": pred, "X_test": Xte}


def noise_binning_experiment(X: pd.DataFrame, y: pd.Series, sigma=2.0, outlier_frac=0.10, k=10, seed=0):
    """Reproduit le TP2 sur G3 : bruit gaussien + 10 % d'outliers, puis lissage par binning (k=10).
    On entraîne sur la cible bruitée / lissée et on évalue sur la vraie cible du jeu de test."""
    rng = np.random.default_rng(seed)
    noisy = add_gaussian_noise(y.astype(float), sigma, seed)
    idx = rng.choice(len(y), int(outlier_frac * len(y)), replace=False)
    noisy.iloc[idx] += rng.choice([-1, 1], len(idx)) * rng.uniform(8, 15, len(idx))
    smooth = bin_smooth(noisy, k)
    tr, te = train_test_split(np.arange(len(y)), test_size=0.25, random_state=seed)
    out = {}
    for name, target in [("Cible originale", y), ("Cible bruitée + outliers", noisy), ("Cible lissée (binning)", smooth)]:
        m = LinearRegression().fit(X.iloc[tr], target.iloc[tr])
        pred = m.predict(X.iloc[te])
        out[name] = {"mse_vs_vraie_cible": float(mean_squared_error(y.iloc[te], pred)),
                     "coef": dict(zip(X.columns, map(float, m.coef_)))}
    return out, noisy, smooth


def fit_logistic(X: pd.DataFrame, y: pd.Series, seed=0):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, stratify=y, random_state=seed)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")).fit(Xtr, ytr)
    pred = m.predict(Xte)
    return {"accuracy": float(accuracy_score(yte, pred)), "f1": float(f1_score(yte, pred)),
            "confusion_matrix": confusion_matrix(yte, pred).tolist()}
