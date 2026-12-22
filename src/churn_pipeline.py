"""Pipeline reproductible de prédiction du churn télécom.

Complète le notebook avec une méthode plus rigoureuse :
  * séparation train / validation / test, stratifiée sur CHURN ;
  * imputation et normalisation apprises sur le train uniquement (pas de fuite) ;
  * hyperparamètres (C, pénalité) et seuil de décision choisis sur la validation ;
  * le jeu de test n'est utilisé qu'une seule fois, pour la mesure finale.

Usage :
    python -m src.churn_pipeline --data data/dataset_churn.csv
    python -m src.churn_pipeline --demo          # données fictives, sans fichier
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "MONTANT", "FREQUENCE_RECH", "ARPU_SEGMENT", "REVENUE", "FREQUENCE",
    "DATA_VOLUME", "ON_NET", "ORANGE", "TIGO", "ZONE1", "ZONE2",
    "REGULARITY", "FREQ_TOP_PACK",
]
TARGET = "CHURN"


def make_demo_data(n=5000, seed=0):
    """Données entièrement fictives, avec les mêmes colonnes que le vrai jeu."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "MONTANT": rng.lognormal(8, 1, n),
        "FREQUENCE_RECH": rng.poisson(8, n).astype(float),
        "ARPU_SEGMENT": rng.lognormal(7, 1, n),
        "REVENUE": rng.lognormal(7.5, 1, n),
        "FREQUENCE": rng.poisson(10, n).astype(float),
        "DATA_VOLUME": rng.lognormal(5, 2, n),
        "ON_NET": rng.poisson(30, n).astype(float),
        "ORANGE": rng.poisson(10, n).astype(float),
        "TIGO": rng.poisson(3, n).astype(float),
        "ZONE1": rng.poisson(1, n).astype(float),
        "ZONE2": rng.poisson(1, n).astype(float),
        "REGULARITY": rng.integers(1, 63, n).astype(float),
        "FREQ_TOP_PACK": rng.poisson(5, n).astype(float),
    })
    # Plus l'abonné est régulier, moins il part (relation volontairement simple).
    score = -0.09 * df["REGULARITY"] + 0.1 * rng.standard_normal(n) + 1.2
    proba = 1 / (1 + np.exp(-score))
    df[TARGET] = (rng.random(n) < proba).astype(int)
    # Quelques valeurs manquantes, comme dans les vraies données.
    mask = rng.random(df[FEATURES].shape) < 0.02
    df[FEATURES] = df[FEATURES].mask(mask)
    return df


def load_data(path):
    return pd.read_csv(path)


def split_data(df, seed=42):
    """60 % train, 20 % validation, 20 % test, stratifiés sur CHURN."""
    X, y = df[FEATURES], df[TARGET].astype(int)
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed)
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.25, stratify=y_tmp, random_state=seed)
    return X_train, X_val, X_test, y_train, y_val, y_test


def build_model(C=1.0, penalty="l2", class_weight=None, seed=42):
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    return Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=C, penalty=penalty, solver=solver,
                                   class_weight=class_weight, max_iter=1000,
                                   random_state=seed)),
    ])


def best_threshold(y_true, proba):
    """Seuil de décision qui maximise le F1-score (à calculer sur la validation)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y_true, (proba >= t).astype(int), zero_division=0) for t in grid]
    return float(grid[int(np.argmax(scores))])


def tune(X_train, y_train, X_val, y_val, class_weight=None):
    """Choisit (C, pénalité) sur la validation, jamais sur le test."""
    best = None
    for penalty in ("l1", "l2"):
        for C in (0.001, 0.01, 0.1, 1, 10, 100):
            model = build_model(C, penalty, class_weight).fit(X_train, y_train)
            score = f1_score(y_val, model.predict(X_val), zero_division=0)
            if best is None or score > best[0]:
                best = (score, C, penalty)
    return {"C": best[1], "penalty": best[2], "val_f1": round(best[0], 4)}


def evaluate(model, X, y, threshold=0.5):
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision": round(precision_score(y, pred, zero_division=0), 4),
        "recall": round(recall_score(y, pred, zero_division=0), 4),
        "f1": round(f1_score(y, pred, zero_division=0), 4),
        "auc": round(roc_auc_score(y, proba), 4),
        "threshold": round(threshold, 2),
    }


def run(df, class_weight="balanced", seed=42):
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df, seed)
    params = tune(X_train, y_train, X_val, y_val, class_weight)
    model = build_model(params["C"], params["penalty"], class_weight, seed).fit(X_train, y_train)
    threshold = best_threshold(y_val, model.predict_proba(X_val)[:, 1])
    return {
        "params": params,
        "validation": evaluate(model, X_val, y_val, threshold),
        "test": evaluate(model, X_test, y_test, threshold),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="chemin du fichier dataset_churn.csv")
    source.add_argument("--demo", action="store_true", help="utiliser des données fictives")
    parser.add_argument("--no-balance", action="store_true",
                        help="désactiver la pondération des classes")
    args = parser.parse_args()
    df = make_demo_data() if args.demo else load_data(args.data)
    result = run(df, None if args.no_balance else "balanced")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
