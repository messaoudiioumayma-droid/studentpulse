import json
from pathlib import Path
import numpy as np
from src.data import load_raw, build_features, build_target, FEATURES
from src.profiles import ProfileModel
from src.risk import evaluate_scenario, majority_baseline

df = load_raw(); X = build_features(df); y = build_target(df)


def test_dataset_integrity():
    assert df.shape[0] == 395 and not df[FEATURES + ["G1", "G3"]].isna().any().any()
    assert set(X.columns) == set(FEATURES) and set(np.unique(y)) == {0, 1}
    assert X.isin([0, 1]).any().any()  # binaires encodés


def test_target_definition():
    assert (y == (df["G3"] < 10)).all()


def test_profile_model_memberships_valid_on_unseen_data():
    pm = ProfileModel(3).fit(X.iloc[:300])
    U = pm.memberships(X.iloc[300:])
    assert U.shape == (95, 3) and np.allclose(U.sum(axis=1), 1.0)
    assert pm.fcm_.partition_coefficient > 1 / 3 + 0.05  # pas de profils uniformes (dégénérés)


def test_risk_model_beats_trivial_baseline_with_g1():
    r = evaluate_scenario(X, y, extra=df[["G1"]])
    assert r["holdout"]["roc_auc"] > 0.85 and r["holdout"]["accuracy"] > majority_baseline(y)


def test_metrics_file_matches_expected_structure():
    p = Path(__file__).resolve().parent.parent / "outputs" / "metrics.json"
    m = json.loads(p.read_text())
    assert len(m["c_selection"]) == 5 and set(m["risk"]) >= {"A_comportement_seul", "C_comportement+G1"}
    for s in m["risk"].values():
        assert 0 <= s["cv_mean"]["roc_auc"] <= 1
