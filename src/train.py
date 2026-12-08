"""Model training pipeline for Individual-Drug Logistic Regression and Combination Random Forest."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multioutput import MultiOutputClassifier

from src.metrics import make_drug_held_out_split, make_pair_disjoint_split

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("train")

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

RANDOM_SEED = 42
TEST_SIZE = 0.2

INDIVIDUAL_LR_PARAMS = {
    "estimator": "LogisticRegression",
    "wrapper": "MultiOutputClassifier",
    "C": 0.1,
    "solver": "liblinear",
    "max_iter": 1000,
    "class_weight": "balanced",
    "random_state": RANDOM_SEED,
}

COMBINATION_RF_PARAMS = {
    "estimator": "RandomForestClassifier",
    "wrapper": "MultiOutputClassifier",
    "n_estimators": 100,
    "max_depth": 16,
    "min_samples_leaf": 2,
    "class_weight": "balanced_subsample",
    "random_state": RANDOM_SEED,
    "n_jobs": -1,
}


def extract_proba_matrix(model: Any, X: np.ndarray) -> np.ndarray:
    """Convert MultiOutputClassifier / multi-label predict_proba output to (n_samples, n_labels)."""
    proba = model.predict_proba(X)
    if isinstance(proba, list):
        cols = []
        for idx, p in enumerate(proba):
            p_arr = np.asarray(p)
            if p_arr.ndim == 2 and p_arr.shape[1] == 2:
                cols.append(p_arr[:, 1])
            elif p_arr.ndim == 2 and p_arr.shape[1] == 1:
                est = model.estimators_[idx] if hasattr(model, "estimators_") else None
                cls = list(getattr(est, "classes_", [1]))
                cols.append(p_arr[:, 0] if cls == [1] else np.zeros(len(X), dtype=np.float64))
            else:
                cols.append(p_arr.ravel())
        return np.column_stack(cols).astype(np.float64)
    return np.asarray(proba, dtype=np.float64)


def train_individual_model() -> dict[str, Any]:
    """Train Individual-Drug Multi-label Logistic Regression on OFFSIDES fingerprints."""
    X = np.load(DATA_PROC / "individual_X.npy").astype(np.float32)
    Y = np.load(DATA_PROC / "individual_Y.npy").astype(np.int32)
    with open(DATA_PROC / "individual_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    train_idx, test_idx = make_drug_held_out_split(
        meta["drug_ids"], test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    LOGGER.info(
        "Training Individual Logistic Regression: %d train drugs, %d held-out test drugs, %d ADRs",
        len(train_idx),
        len(test_idx),
        Y.shape[1],
    )
    model = MultiOutputClassifier(
        LogisticRegression(
            C=INDIVIDUAL_LR_PARAMS["C"],
            solver=INDIVIDUAL_LR_PARAMS["solver"],
            max_iter=INDIVIDUAL_LR_PARAMS["max_iter"],
            class_weight=INDIVIDUAL_LR_PARAMS["class_weight"],
            random_state=RANDOM_SEED,
        ),
        n_jobs=-1,
    )
    model.fit(X[train_idx], Y[train_idx])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "individual_logreg.joblib", compress=3)

    split_info = {
        "split_type": "drug_held_out",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_SEED,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_drugs": len(train_idx),
        "test_drugs": len(test_idx),
        "labels": meta["labels"],
        "hyperparameters": INDIVIDUAL_LR_PARAMS,
    }
    with open(MODELS_DIR / "individual_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    LOGGER.info("Saved models/individual_logreg.joblib and models/individual_split.json")
    return split_info


def train_combination_model() -> dict[str, Any]:
    """Train Drug-Combination Multi-output Random Forest on TWOSIDES 2,048-bit fingerprints."""
    X = np.load(DATA_PROC / "pair_X.npy").astype(np.float32)
    Y = np.load(DATA_PROC / "pair_Y.npy").astype(np.int32)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)

    drug_a_ids = [p["drug_a_id"] for p in meta["pairs"]]
    drug_b_ids = [p["drug_b_id"] for p in meta["pairs"]]
    train_idx, test_idx = make_pair_disjoint_split(
        drug_a_ids, drug_b_ids, test_size=TEST_SIZE, random_state=RANDOM_SEED
    )

    LOGGER.info(
        "Training Combination Random Forest: %d train pairs, %d pair-disjoint test pairs, %d ADRs",
        len(train_idx),
        len(test_idx),
        Y.shape[1],
    )
    model = MultiOutputClassifier(
        RandomForestClassifier(
            n_estimators=COMBINATION_RF_PARAMS["n_estimators"],
            max_depth=COMBINATION_RF_PARAMS["max_depth"],
            min_samples_leaf=COMBINATION_RF_PARAMS["min_samples_leaf"],
            class_weight=COMBINATION_RF_PARAMS["class_weight"],
            random_state=RANDOM_SEED,
            n_jobs=-1,
        ),
        n_jobs=1,
    )
    model.fit(X[train_idx], Y[train_idx])

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS_DIR / "combination_rf.joblib", compress=3)

    split_info = {
        "split_type": "pair_disjoint",
        "test_size": TEST_SIZE,
        "random_state": RANDOM_SEED,
        "train_indices": train_idx.tolist(),
        "test_indices": test_idx.tolist(),
        "train_pairs": len(train_idx),
        "test_pairs": len(test_idx),
        "labels": meta["labels"],
        "hyperparameters": COMBINATION_RF_PARAMS,
    }
    with open(MODELS_DIR / "combination_split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    LOGGER.info("Saved models/combination_rf.joblib and models/combination_split.json")
    return split_info


def train_all() -> None:
    train_individual_model()
    train_combination_model()


if __name__ == "__main__":
    train_all()
