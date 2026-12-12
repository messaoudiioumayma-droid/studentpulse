"""TP3/TP4 : K-Means, K-Medoids, DBSCAN, clustering hiérarchique (+ comparaison avec Fuzzy C-Means)."""
from __future__ import annotations
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score


def kmeans_curve(Z, ks=range(1, 11), seed=0):
    """Inertie pour chaque K (méthode du coude)."""
    return [{"k": k, "inertia": float(KMeans(k, n_init=10, random_state=seed).fit(Z).inertia_)} for k in ks]


def run_kmeans(Z, k, seed=0):
    km = KMeans(k, n_init=10, random_state=seed).fit(Z)
    return km.labels_, km.cluster_centers_


class KMedoids:
    """K-Medoids (alternance affectation / mise à jour du médoïde), centres = vrais points du jeu de données."""

    def __init__(self, n_clusters=3, max_iter=100, n_init=10, seed=0):
        self.k, self.max_iter, self.n_init, self.seed = n_clusters, max_iter, n_init, seed

    def fit(self, Z):
        D = squareform(pdist(Z))  # distances euclidiennes
        rng = np.random.default_rng(self.seed)
        best = None
        for _ in range(self.n_init):
            med = rng.choice(len(Z), self.k, replace=False)
            for _ in range(self.max_iter):
                labels = D[:, med].argmin(axis=1)
                new = med.copy()
                for j in range(self.k):
                    members = np.where(labels == j)[0]
                    if len(members):
                        new[j] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
                if np.array_equal(new, med):
                    break
                med = new
            labels = D[:, med].argmin(axis=1)
            cost = float(D[np.arange(len(Z)), med[labels]].sum())
            if best is None or cost < best[0]:
                best = (cost, med.copy(), labels)
        self.cost_, self.medoid_indices_, self.labels_ = best
        return self


def run_dbscan(Z, eps, min_samples=4):
    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(Z)
    return labels, int(len(set(labels)) - (1 if -1 in labels else 0)), int((labels == -1).sum())


def hierarchical(Z, method="average", k=3):
    L = linkage(Z, method=method)
    return L, fcluster(L, k, criterion="maxclust") - 1


def safe_silhouette(Z, labels):
    """Silhouette sur les points non bruités ; NaN si moins de 2 clusters."""
    m = labels != -1
    return float(silhouette_score(Z[m], labels[m])) if len(set(labels[m])) >= 2 else float("nan")


def failure_by_cluster(labels, y):
    return {int(c): {"n": int((labels == c).sum()), "taux_echec": float(y[labels == c].mean())}
            for c in sorted(set(labels))}
