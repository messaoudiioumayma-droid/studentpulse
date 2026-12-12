"""Chargement et préparation du dataset UCI Student Performance (maths)."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "student-mat.csv"
PASS_MARK = 10  # note finale G3 < 10 sur 20 => échec

# Variables comportementales / contextuelles (SANS aucune note) pour le clustering
NUMERIC_FEATURES = ["age", "Medu", "Fedu", "traveltime", "studytime", "failures",
                    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences"]
BINARY_FEATURES = ["higher", "internet", "romantic", "paid", "schoolsup", "famsup"]
FEATURES = NUMERIC_FEATURES + BINARY_FEATURES

LABELS_FR = {
    "age": "Âge", "Medu": "Études de la mère", "Fedu": "Études du père",
    "traveltime": "Temps de trajet", "studytime": "Temps d'étude", "failures": "Échecs passés",
    "famrel": "Relations familiales", "freetime": "Temps libre", "goout": "Sorties",
    "Dalc": "Alcool (semaine)", "Walc": "Alcool (week-end)", "health": "Santé",
    "absences": "Absences", "higher": "Veut des études sup.", "internet": "Internet à la maison",
    "romantic": "En couple", "paid": "Cours payants", "schoolsup": "Soutien scolaire",
    "famsup": "Soutien familial",
}


def load_raw(path: Path | str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, sep=";")
    missing = set(FEATURES + ["G1", "G2", "G3"]) - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans le CSV : {sorted(missing)}")
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Encode les yes/no en 0/1 et atténue l'asymétrie des absences (log1p)."""
    X = df[FEATURES].copy()
    for col in BINARY_FEATURES:
        X[col] = (X[col].astype(str).str.lower() == "yes").astype(int)
    X["absences"] = np.log1p(X["absences"])
    return X.astype(float)


def build_target(df: pd.DataFrame) -> pd.Series:
    return (df["G3"] < PASS_MARK).astype(int).rename("at_risk")  # 1 = en échec
