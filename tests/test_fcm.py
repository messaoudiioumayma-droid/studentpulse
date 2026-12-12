import numpy as np, pytest
from sklearn.datasets import make_blobs
from sklearn.metrics import adjusted_rand_score
from src.fcm import FuzzyCMeans


def _blobs():
    return make_blobs(n_samples=150, centers=[[0, 0], [8, 8], [0, 8]], cluster_std=0.6, random_state=1)


def test_memberships_sum_to_one_and_in_range():
    X, _ = _blobs(); f = FuzzyCMeans(3, random_state=0).fit(X)
    assert np.allclose(f.U_.sum(axis=1), 1.0)
    assert (f.U_ >= 0).all() and (f.U_ <= 1).all()


def test_recovers_well_separated_clusters():
    X, y = _blobs(); f = FuzzyCMeans(3, random_state=0).fit(X)
    assert adjusted_rand_score(y, f.predict(X)) > 0.99


def test_converges_and_objective_is_finite():
    X, _ = _blobs(); f = FuzzyCMeans(3, random_state=0).fit(X)
    assert f.n_iter_ < f.max_iter and np.isfinite(f.objective_)
    assert f.history_[0]["iter"] == 0 and len(f.history_) == f.n_iter_ + 1


def test_partition_coefficient_bounds():
    X, _ = _blobs(); f = FuzzyCMeans(3, random_state=0).fit(X)
    assert 1 / 3 <= f.partition_coefficient <= 1.0
    assert f.partition_coefficient > 0.9  # clusters nets


def test_predict_memberships_on_new_points():
    X, _ = _blobs(); f = FuzzyCMeans(3, random_state=0).fit(X)
    U = f.predict_memberships(np.array([[0.1, 0.1], [7.9, 8.1]]))
    assert U.shape == (2, 3) and np.allclose(U.sum(axis=1), 1.0)


def test_invalid_parameters():
    with pytest.raises(ValueError): FuzzyCMeans(3, m=1.0)
    with pytest.raises(ValueError): FuzzyCMeans(1)
    with pytest.raises(ValueError): FuzzyCMeans(5).fit(np.zeros((3, 2)))
