"""TP5/6 : règles d'association (Apriori vs FP-Growth) sur des profils d'étudiants transformés en transactions."""
from __future__ import annotations
import time
import pandas as pd
from mlxtend.frequent_patterns import apriori, fpgrowth, association_rules

MAX_LEN = 3   # itemsets de 3 items maximum (règles lisibles)
LIFT_MIN = 1.1  # une règle est « intéressante » si lift > 1.1 (corrélation positive nette)


def build_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Chaque étudiant = une transaction ; chaque item = une modalité (« studytime=élevé », « Résultat=Échec »...)."""
    T = pd.DataFrame(index=df.index)

    def lvl(col, cuts, names):
        T_ = pd.cut(df[col], cuts, labels=names)
        for n in names:
            T[f"{col}={n}"] = (T_ == n)

    lvl("studytime", [0, 1, 2, 4], ["faible", "moyen", "élevé"])
    lvl("absences", [-1, 0, 5, 100], ["aucune", "peu", "beaucoup"])
    lvl("goout", [0, 2, 3, 5], ["rare", "moyen", "fréquent"])
    lvl("Walc", [0, 2, 3, 5], ["faible", "moyen", "élevé"])
    lvl("Medu", [-1, 2, 4], ["bas", "haut"])
    lvl("age", [0, 16, 30], ["≤16", "≥17"])
    T["failures=oui"] = df["failures"] > 0
    T["failures=non"] = df["failures"] == 0
    for col in ["higher", "schoolsup", "famsup", "romantic", "internet", "paid"]:
        T[f"{col}=oui"] = df[col] == "yes"
        T[f"{col}=non"] = df[col] == "no"
    T["Résultat=Échec"] = df["G3"] < 10
    T["Résultat=Réussite"] = df["G3"] >= 10
    return T.astype(bool)


def mine(T: pd.DataFrame, algo="apriori", minsup=0.2, minconf=0.6):
    """Retourne (règles, nb d'itemsets fréquents, temps en secondes)."""
    fn = apriori if algo == "apriori" else fpgrowth
    t0 = time.perf_counter()
    freq = fn(T, min_support=minsup, use_colnames=True, max_len=MAX_LEN)
    elapsed = time.perf_counter() - t0
    if freq.empty or len(freq) < 2:
        return pd.DataFrame(), len(freq), elapsed
    rules = association_rules(freq, metric="confidence", min_threshold=minconf)
    rules = rules[rules["consequents"].apply(len) == 1].reset_index(drop=True)  # une seule conséquence
    return rules, len(freq), elapsed


def interesting(rules: pd.DataFrame) -> pd.DataFrame:
    return rules[rules["lift"] > LIFT_MIN] if len(rules) else rules


def fmt(itemset) -> str:
    return " ET ".join(sorted(itemset))


def top_rules(rules: pd.DataFrame, n=5, outcome=None) -> pd.DataFrame:
    r = interesting(rules)
    if outcome and len(r):  # outcome = "Échec" ou "Réussite" : on ne garde que les règles qui prédisent ce résultat
        r = r[r["consequents"].apply(lambda s: s == frozenset({f"Résultat={outcome}"}))]
    r = r.sort_values(["lift", "confidence"], ascending=False).head(n)
    out = pd.DataFrame({"Règle": [f"{fmt(a)}  ⇒  {fmt(c)}" for a, c in zip(r.antecedents, r.consequents)],
                        "Support": r.support.values, "Confiance": r.confidence.values,
                        "Lift": r.lift.values, "Leverage": r.leverage.values})
    return out.reset_index(drop=True)
