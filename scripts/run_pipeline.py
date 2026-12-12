"""Exécute tout le pipeline Data Mining et écrit outputs/metrics.json (résultats réels)."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
from sklearn.metrics import silhouette_score
from src.data import load_raw, build_features, build_target
from src.profiles import ProfileModel
from src.risk import evaluate_scenario, majority_baseline

OUT = Path(__file__).resolve().parent.parent / "outputs"
OUT.mkdir(exist_ok=True)
t0 = time.time()
df = load_raw(); X = build_features(df); y = build_target(df)
res = {"n_students": len(df), "fail_rate": float(y.mean()), "majority_baseline_accuracy": majority_baseline(y)}

# 1) Choix du nombre de profils c
sel = []
for c in range(2, 7):
    pm = ProfileModel(c).fit(X); Z = pm.transform(X)
    sel.append({"c": c, "iterations": pm.fcm_.n_iter_, "partition_coefficient": pm.fcm_.partition_coefficient,
                "partition_entropy": pm.fcm_.partition_entropy, "xie_beni": pm.fcm_.xie_beni(Z),
                "silhouette": float(silhouette_score(Z, pm.fcm_.predict(Z)))})
    print(sel[-1])
res["c_selection"] = sel

# 2) Risque d'échec : 4 scénarios comparés
G1 = df[["G1"]]
scenarios = {
    "A_comportement_seul": dict(),
    "B_comportement+profils_flous": dict(use_profiles=True),
    "C_comportement+G1": dict(extra=G1),
    "D_comportement+G1+profils_flous": dict(extra=G1, use_profiles=True),
}
res["risk"] = {}
for name, kw in scenarios.items():
    res["risk"][name] = evaluate_scenario(X, y, n_clusters=3, **kw)
    print(name, {k: round(v, 3) for k, v in res["risk"][name]["cv_mean"].items()})

res["runtime_seconds"] = time.time() - t0
(OUT / "metrics.json").write_text(json.dumps(res, indent=2))
print("OK ->", OUT / "metrics.json")
