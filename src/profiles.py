"""Modèle de profils flous : standardisation -> PCA -> Fuzzy C-Means."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from .fcm import FuzzyCMeans

N_COMPONENTS = 3
N_INIT = 10  # initialisations aléatoires, on garde la meilleure fonction objectif


class ProfileModel:
    def __init__(self, n_clusters=3, m=2.0, n_components=N_COMPONENTS, seed=0):
        self.n_clusters, self.m, self.n_components, self.seed = n_clusters, m, n_components, seed

    def fit(self, X: pd.DataFrame):
        self.columns_ = list(X.columns)
        self.scaler_ = StandardScaler().fit(X)
        self.pca_ = PCA(self.n_components, random_state=self.seed).fit(self.scaler_.transform(X))
        Z = self.transform(X)
        best = None
        for k in range(N_INIT):
            f = FuzzyCMeans(self.n_clusters, m=self.m, random_state=self.seed + k).fit(Z)
            if best is None or f.objective_ < best.objective_:
                best = f
        self.fcm_ = best
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.pca_.transform(self.scaler_.transform(X[self.columns_]))

    def memberships(self, X: pd.DataFrame) -> np.ndarray:
        return self.fcm_.predict_memberships(self.transform(X))

    def describe(self, X: pd.DataFrame, top=3):
        """Pour chaque profil : variables qui s'écartent le plus de la moyenne
        (moyenne pondérée par les appartenances, en écarts-types)."""
        U = self.memberships(X)
        Z = pd.DataFrame(self.scaler_.transform(X[self.columns_]), columns=self.columns_)
        out = []
        for i in range(self.n_clusters):
            w = U[:, i] / U[:, i].sum()
            dev = pd.Series(w @ Z.values, index=self.columns_)
            top_feats = dev.reindex(dev.abs().sort_values(ascending=False).index)[:top]
            out.append(top_feats)
        return out
