"""Fuzzy C-Means implémenté from scratch (numpy), avec historique des itérations."""
from __future__ import annotations
import numpy as np


class FuzzyCMeans:
    """Fuzzy C-Means (Bezdek). Chaque point a un degré d'appartenance à chaque cluster.

    u_ik = 1 / sum_j (d_ik / d_ij)^(2/(m-1))      (mise à jour des appartenances)
    v_i  = sum_k u_ik^m x_k / sum_k u_ik^m         (mise à jour des centres)
    """

    def __init__(self, n_clusters=3, m=2.0, max_iter=150, tol=1e-5, random_state=0):
        if m <= 1:
            raise ValueError("Le coefficient de flou m doit être > 1.")
        if n_clusters < 2:
            raise ValueError("n_clusters doit être >= 2.")
        self.c, self.m, self.max_iter, self.tol = n_clusters, m, max_iter, tol
        self.random_state = random_state

    # --- briques de l'algorithme -------------------------------------------------
    @staticmethod
    def _distances(X, centers):
        d = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        return np.fmax(d, 1e-10)  # évite la division par zéro

    def _update_memberships(self, X, centers):
        d = self._distances(X, centers)
        power = 2.0 / (self.m - 1.0)
        ratio = (d[:, :, None] / d[:, None, :]) ** power  # (n, c, c)
        return 1.0 / ratio.sum(axis=2)

    def _update_centers(self, X, U):
        w = U ** self.m
        return (w.T @ X) / w.sum(axis=0)[:, None]

    # --- API ---------------------------------------------------------------------
    def fit(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or len(X) < self.c:
            raise ValueError("X doit être 2D avec au moins n_clusters lignes.")
        rng = np.random.default_rng(self.random_state)
        U = rng.dirichlet(np.ones(self.c), size=len(X))  # initialisation aléatoire
        centers = self._update_centers(X, U)
        self.history_ = [{"iter": 0, "U": U.copy(), "centers": centers.copy(), "delta": np.nan}]
        for it in range(1, self.max_iter + 1):
            U_new = self._update_memberships(X, centers)
            centers = self._update_centers(X, U_new)
            delta = np.abs(U_new - U).max()
            U = U_new
            self.history_.append({"iter": it, "U": U.copy(), "centers": centers.copy(), "delta": delta})
            if delta < self.tol:
                break
        self.U_, self.centers_, self.n_iter_ = U, centers, it
        self.objective_ = float(((U ** self.m) * self._distances(X, centers) ** 2).sum())
        return self

    def predict_memberships(self, X):
        """Degrés d'appartenance de nouveaux points (centres fixés)."""
        return self._update_memberships(np.asarray(X, dtype=float), self.centers_)

    def predict(self, X):
        return self.predict_memberships(X).argmax(axis=1)

    # --- indices de validité -----------------------------------------------------
    @property
    def partition_coefficient(self):
        """PC = (1/n) sum u^2 ; 1 = partition nette, 1/c = totalement floue."""
        return float((self.U_ ** 2).sum() / len(self.U_))

    @property
    def partition_entropy(self):
        return float(-(self.U_ * np.log(self.U_ + 1e-12)).sum() / len(self.U_))

    def xie_beni(self, X):
        """Xie-Beni : compacité / séparation, plus petit = meilleur."""
        X = np.asarray(X, dtype=float)
        d2 = self._distances(X, self.centers_) ** 2
        compact = ((self.U_ ** self.m) * d2).sum()
        cd = np.linalg.norm(self.centers_[:, None] - self.centers_[None], axis=2)
        sep = np.min(cd[np.triu_indices(self.c, 1)]) ** 2
        return float(compact / (len(X) * sep))
