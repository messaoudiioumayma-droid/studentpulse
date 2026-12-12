import numpy as np, pandas as pd
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from src.data import load_raw, build_features, build_target
from src import preprocessing as pp, regression as rg, clustering as cl, association as asso

df = load_raw(); X = build_features(df); y = build_target(df)


def test_kmedoids_recovers_blobs_and_medoids_are_real_points():
    Z, true = make_blobs(120, centers=[[0, 0], [9, 9], [0, 9]], cluster_std=0.5, random_state=2)
    km = cl.KMedoids(3).fit(Z)
    assert adjusted_rand_score(true, km.labels_) > 0.99
    assert all(0 <= i < len(Z) for i in km.medoid_indices_)


def test_kmeans_inertia_decreases_and_dbscan_noise():
    Z, _ = make_blobs(150, centers=3, random_state=0)
    inertias = [d["inertia"] for d in cl.kmeans_curve(Z, range(1, 7))]
    assert all(a > b for a, b in zip(inertias, inertias[1:]))
    labels, n, noise = cl.run_dbscan(Z, 0.05, 4)
    assert noise > 0


def test_hierarchical_returns_k_clusters():
    Z, _ = make_blobs(80, centers=3, random_state=0)
    for m in ("average", "complete", "ward"):
        _, lab = cl.hierarchical(Z, m, 3)
        assert len(set(lab)) == 3


def test_preprocessing():
    s = pp.bin_smooth(df["G3"].astype(float), 10)
    assert s.nunique() <= 10 and abs(s.mean() - df["G3"].mean()) < 1e-9
    n = pp.normalize(df["age"])
    assert n["age_minmax"].between(0, 1).all() and abs(n["age_standard"].mean()) < 1e-9
    assert pp.discretize(df["G3"]).nunique() == 4
    assert pp.chi2_test(df["failures"] > 0, y)["p_value"] < 0.05
    assert not pp.impute(pd.DataFrame({"a": [1, np.nan, 3]})).isna().any().any()


def test_regression_g1_predicts_g3():
    r = rg.fit_linear(df[["G1"]], df["G3"])
    assert r["r2"] > 0.5 and r["coef"]["G1"] > 0
    out, noisy, smooth = rg.noise_binning_experiment(df[["G1", "G2"]], df["G3"].astype(float))
    assert set(out) == {"Cible originale", "Cible bruitée + outliers", "Cible lissée (binning)"}


def test_apriori_and_fpgrowth_find_same_rules():
    T = asso.build_transactions(df)
    ra, _, _ = asso.mine(T, "apriori", 0.2, 0.6)
    rf, _, _ = asso.mine(T, "fpgrowth", 0.2, 0.6)
    assert len(ra) == len(rf) > 0
    key = lambda r: {(frozenset(a), frozenset(c)) for a, c in zip(r.antecedents, r.consequents)}
    assert key(ra) == key(rf)
    assert (ra["support"] >= 0.2).all() and (ra["confidence"] >= 0.6).all()


def test_rules_decrease_with_minsup():
    T = asso.build_transactions(df)
    counts = [len(asso.mine(T, "apriori", s, 0.6)[0]) for s in (0.1, 0.2, 0.3)]
    assert counts[0] > counts[1] > counts[2]
