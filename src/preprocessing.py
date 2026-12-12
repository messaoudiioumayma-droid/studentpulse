"""TP1 : prétraitement (valeurs manquantes, corrélation, chi², bruit, binning, normalisation, discrétisation, PCA)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def pearson_matrix(df: pd.DataFrame, cols) -> pd.DataFrame:
    return df[list(cols)].corr(method="pearson")


def chi2_test(a: pd.Series, b: pd.Series) -> dict:
    """Test du chi² d'indépendance entre deux attributs nominaux."""
    table = pd.crosstab(a, b)
    chi2, p, dof, _ = chi2_contingency(table)
    return {"chi2": float(chi2), "p_value": float(p), "dof": int(dof), "table": table}


def impute(df: pd.DataFrame) -> pd.DataFrame:
    """Remplissage des valeurs manquantes : médiane (numérique) ou mode (nominal)."""
    out = df.copy()
    for col in out.columns[out.isna().any()]:
        out[col] = out[col].fillna(out[col].median() if pd.api.types.is_numeric_dtype(out[col]) else out[col].mode()[0])
    return out


def imputation_experiment(df: pd.DataFrame, cols, frac=0.05, seed=0) -> pd.DataFrame:
    """Le dataset est complet : on masque `frac` des valeurs, on impute, on mesure l'erreur réelle."""
    rng = np.random.default_rng(seed)
    rows = []
    for col in cols:
        mask = rng.random(len(df)) < frac
        damaged = df[[col]].astype(float).copy()
        damaged.loc[mask, col] = np.nan
        filled = impute(damaged)
        mae = float(np.abs(filled.loc[mask, col] - df.loc[mask, col]).mean())
        rows.append({"colonne": col, "valeurs masquées": int(mask.sum()), "MAE imputation (médiane)": mae})
    return pd.DataFrame(rows)


def add_gaussian_noise(s: pd.Series, sigma=2.0, seed=0) -> pd.Series:
    return s + np.random.default_rng(seed).normal(0, sigma, len(s))


def bin_smooth(s: pd.Series, k=10) -> pd.Series:
    """Lissage par binning : k intervalles de même largeur, chaque valeur -> moyenne de son intervalle."""
    bins = pd.cut(s, bins=k, labels=False, duplicates="drop")
    return s.groupby(bins).transform("mean")


def normalize(s: pd.Series) -> pd.DataFrame:
    v = s.values.reshape(-1, 1).astype(float)
    return pd.DataFrame({s.name: s.values, f"{s.name}_minmax": MinMaxScaler().fit_transform(v).ravel(),
                         f"{s.name}_standard": StandardScaler().fit_transform(v).ravel()})


def discretize(s: pd.Series, q=4) -> pd.Series:
    """Discrétisation en q catégories de même effectif (quantiles), avec repli si valeurs répétées."""
    try:
        return pd.qcut(s, q, labels=[f"Q{i+1}" for i in range(q)])
    except ValueError:
        return pd.qcut(s.rank(method="first"), q, labels=[f"Q{i+1}" for i in range(q)])


def pca_variance(X: pd.DataFrame, n=None):
    Z = StandardScaler().fit_transform(X)
    p = PCA(n).fit(Z)
    return p.explained_variance_ratio_, p.transform(Z)
