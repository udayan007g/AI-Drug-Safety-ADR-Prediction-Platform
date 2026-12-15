"""Leakage-free model evaluation script exporting results/evaluation_metrics.json."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier

from src.gnn_model import CombinationGNN, IndividualGNN
from src.graph_features import MolGraph, smiles_to_graph
from src.metrics import compute_multilabel_metrics
from src.train import COMBINATION_RF_PARAMS, INDIVIDUAL_LR_PARAMS, RANDOM_SEED, TEST_SIZE, extract_proba_matrix
from src.train_gnn import (
    COMBINATION_GNN_PARAMS,
    INDIVIDUAL_GNN_PARAMS,
    predict_combination_gnn_probs,
    predict_individual_gnn_probs,
)

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("evaluate")

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"


def _evaluate_individual_held_out() -> dict[str, Any]:
    X = np.load(DATA_PROC / "individual_X.npy").astype(np.float32)
    Y = np.load(DATA_PROC / "individual_Y.npy").astype(np.int32)
    with open(MODELS_DIR / "individual_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    model = joblib.load(MODELS_DIR / "individual_logreg.joblib")
    train_idx = np.asarray(split["train_indices"], dtype=int)
    test_idx = np.asarray(split["test_indices"], dtype=int)

    with open(DATA_PROC / "individual_meta.json", "r", encoding="utf-8") as f:
        ind_meta = json.load(f)

    train_drugs = {ind_meta["drug_ids"][i] for i in train_idx}
    test_drugs = {ind_meta["drug_ids"][i] for i in test_idx}
    assert train_drugs.isdisjoint(test_drugs), "Data leakage detected in individual drug split!"

    y_prob = extract_proba_matrix(model, X[test_idx])
    metrics = compute_multilabel_metrics(Y[test_idx], y_prob, threshold=0.5)
    metrics.update(
        {
            "title": "Individual-Drug & Cold-Start Logistic Regression (Drug-Held-Out OFFSIDES Split)",
            "split_strategy": "drug_held_out (unseen drugs in test set; directly benchmarks cold-start SMILES generalization)",
            "split_ratio": f"{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}",
            "train_samples": int(len(train_idx)),
            "leakage_verified_disjoint_drugs": True,
        }
    )
    return metrics


def _evaluate_combination_pair_disjoint() -> dict[str, Any]:
    X = np.load(DATA_PROC / "pair_X.npy").astype(np.float32)
    Y = np.load(DATA_PROC / "pair_Y.npy").astype(np.int32)
    with open(MODELS_DIR / "combination_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        pair_meta = json.load(f)

    model = joblib.load(MODELS_DIR / "combination_rf.joblib")
    train_idx = np.asarray(split["train_indices"], dtype=int)
    test_idx = np.asarray(split["test_indices"], dtype=int)

    pairs = pair_meta["pairs"]
    train_unordered = {tuple(sorted((pairs[i]["drug_a_id"], pairs[i]["drug_b_id"]))) for i in train_idx}
    test_unordered = {tuple(sorted((pairs[i]["drug_a_id"], pairs[i]["drug_b_id"]))) for i in test_idx}
    assert train_unordered.isdisjoint(test_unordered), "Pair leakage detected between train and test!"

    y_prob = extract_proba_matrix(model, X[test_idx])
    metrics = compute_multilabel_metrics(Y[test_idx], y_prob, threshold=0.5)
    metrics.update(
        {
            "title": "Drug-Combination Random Forest (Pair-Disjoint TWOSIDES Split)",
            "split_strategy": "pair_disjoint ((A, B) and (B, A) never split across train and test)",
            "split_ratio": f"{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}",
            "train_samples": int(len(train_idx)),
            "leakage_verified_disjoint_pairs": True,
        }
    )
    return metrics


def _evaluate_combination_drug_held_out() -> dict[str, Any]:
    """Benchmark combination Random Forest when test pairs involve unseen held-out drugs."""
    X = np.load(DATA_PROC / "pair_X.npy").astype(np.float32)
    Y = np.load(DATA_PROC / "pair_Y.npy").astype(np.int32)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        pair_meta = json.load(f)

    pairs = pair_meta["pairs"]
    all_drugs = sorted({p["drug_a_id"] for p in pairs} | {p["drug_b_id"] for p in pairs})
    rng = np.random.RandomState(RANDOM_SEED)
    held_out_count = max(1, int(round(0.15 * len(all_drugs))))
    held_out_drugs = set(rng.choice(all_drugs, size=held_out_count, replace=False).tolist())

    test_idx = np.array(
        [i for i, p in enumerate(pairs) if p["drug_a_id"] in held_out_drugs or p["drug_b_id"] in held_out_drugs],
        dtype=int,
    )
    train_idx = np.array(
        [i for i, p in enumerate(pairs) if p["drug_a_id"] not in held_out_drugs and p["drug_b_id"] not in held_out_drugs],
        dtype=int,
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
    y_prob = extract_proba_matrix(model, X[test_idx])
    metrics = compute_multilabel_metrics(Y[test_idx], y_prob, threshold=0.5)
    metrics.update(
        {
            "title": "Drug-Combination Random Forest (Drug-Held-Out Cold-Start TWOSIDES Benchmark)",
            "split_strategy": "drug_held_out (15% of drugs held out; all test pairs include at least one unseen drug)",
            "held_out_drug_count": int(len(held_out_drugs)),
            "total_unique_drugs_in_pairs": int(len(all_drugs)),
            "train_samples": int(len(train_idx)),
        }
    )
    return metrics


def _evaluate_individual_gnn_held_out() -> dict[str, Any] | None:
    ckpt_path = MODELS_DIR / "individual_gnn.pt"
    if not ckpt_path.exists():
        return None
    Y = np.load(DATA_PROC / "individual_Y.npy").astype(np.int32)
    with open(DATA_PROC / "individual_meta.json", "r", encoding="utf-8") as f:
        ind_meta = json.load(f)
    with open(MODELS_DIR / "individual_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    train_idx = np.asarray(split["train_indices"], dtype=int)
    test_idx = np.asarray(split["test_indices"], dtype=int)

    ckpt = torch.load(ckpt_path, map_location="cpu")
    hp = ckpt["hyperparameters"]
    model = IndividualGNN(
        num_labels=len(ckpt["labels"]),
        node_dim=ckpt["node_dim"],
        edge_dim=ckpt["edge_dim"],
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])

    test_graphs = [smiles_to_graph(ind_meta["smiles"][i]) for i in test_idx]
    y_prob = predict_individual_gnn_probs(model, test_graphs)
    metrics = compute_multilabel_metrics(Y[test_idx], y_prob, threshold=0.5)
    metrics.update(
        {
            "title": "Individual-Drug & Cold-Start Edge-MPNN GNN (Drug-Held-Out OFFSIDES Split)",
            "split_strategy": "drug_held_out (identical split to Individual Logistic Regression)",
            "split_ratio": f"{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}",
            "train_samples": int(len(train_idx)),
            "leakage_verified_disjoint_drugs": True,
        }
    )
    return metrics


def _evaluate_combination_gnn_pair_disjoint() -> dict[str, Any] | None:
    ckpt_path = MODELS_DIR / "combination_gnn.pt"
    if not ckpt_path.exists():
        return None
    Y = np.load(DATA_PROC / "pair_Y.npy").astype(np.int32)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        pair_meta = json.load(f)
    with open(MODELS_DIR / "combination_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    train_idx = np.asarray(split["train_indices"], dtype=int)
    test_idx = np.asarray(split["test_indices"], dtype=int)
    pairs = pair_meta["pairs"]

    ckpt = torch.load(ckpt_path, map_location="cpu")
    hp = ckpt["hyperparameters"]
    model = CombinationGNN(
        num_labels=len(ckpt["labels"]),
        node_dim=ckpt["node_dim"],
        edge_dim=ckpt["edge_dim"],
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
        dropout=hp["dropout"],
    )
    model.load_state_dict(ckpt["state_dict"])

    cache: dict[str, MolGraph] = {}
    ga, gb = [], []
    for i in test_idx:
        for sm in (pairs[i]["smiles_a"], pairs[i]["smiles_b"]):
            if sm not in cache:
                cache[sm] = smiles_to_graph(sm)
        ga.append(cache[pairs[i]["smiles_a"]])
        gb.append(cache[pairs[i]["smiles_b"]])

    y_prob = predict_combination_gnn_probs(model, ga, gb)
    metrics = compute_multilabel_metrics(Y[test_idx], y_prob, threshold=0.5)
    metrics.update(
        {
            "title": "Drug-Combination Edge-MPNN GNN (Pair-Disjoint TWOSIDES Split)",
            "split_strategy": "pair_disjoint (identical split to Combination Random Forest)",
            "split_ratio": f"{int((1 - TEST_SIZE) * 100)}/{int(TEST_SIZE * 100)}",
            "train_samples": int(len(train_idx)),
            "leakage_verified_disjoint_pairs": True,
        }
    )
    return metrics


def run_evaluation() -> dict[str, Any]:
    """Evaluate all models on leakage-free splits and save results/evaluation_metrics.json."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(DATA_PROC / "preprocessing_summary.json", "r", encoding="utf-8") as f:
        prep_summary = json.load(f)
    with open(DATA_PROC / "individual_meta.json", "r", encoding="utf-8") as f:
        ind_meta = json.load(f)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        pair_meta = json.load(f)

    LOGGER.info("Evaluating Individual-Drug Logistic Regression (drug-held-out split)...")
    ind_metrics = _evaluate_individual_held_out()

    LOGGER.info("Evaluating Drug-Combination Random Forest (pair-disjoint split)...")
    combo_pair_metrics = _evaluate_combination_pair_disjoint()

    LOGGER.info("Evaluating Drug-Combination Random Forest (drug-held-out cold-start benchmark)...")
    combo_drug_metrics = _evaluate_combination_drug_held_out()

    evaluations: dict[str, Any] = {
        "individual_drug_held_out": ind_metrics,
        "combination_pair_disjoint": combo_pair_metrics,
        "combination_drug_held_out": combo_drug_metrics,
    }
    models_section: dict[str, Any] = {
        "individual_drug_logreg": {
            "features": "1,024-bit RDKit Morgan fingerprint (radius=2, nBits=1024)",
            "hyperparameters": INDIVIDUAL_LR_PARAMS,
        },
        "drug_combination_random_forest": {
            "features": "2,048-bit preserved-order Morgan concatenation [x_A || x_B] (0-1023=Drug A, 1024-2047=Drug B)",
            "hyperparameters": COMBINATION_RF_PARAMS,
        },
    }

    ind_gnn_metrics = _evaluate_individual_gnn_held_out()
    if ind_gnn_metrics is not None:
        LOGGER.info("Evaluated Individual-Drug Edge-MPNN GNN (drug-held-out split).")
        evaluations["individual_gnn_held_out"] = ind_gnn_metrics
        models_section["individual_drug_gnn"] = {
            "features": "Molecular atom-bond graph (22 node features, 6 bond features)",
            "hyperparameters": INDIVIDUAL_GNN_PARAMS,
        }

    combo_gnn_metrics = _evaluate_combination_gnn_pair_disjoint()
    if combo_gnn_metrics is not None:
        LOGGER.info("Evaluated Drug-Combination Edge-MPNN GNN (pair-disjoint split).")
        evaluations["combination_gnn_pair_disjoint"] = combo_gnn_metrics
        models_section["drug_combination_gnn"] = {
            "features": "Dual molecular atom-bond graphs [h_A || h_B] via shared Edge-MPNN encoder",
            "hyperparameters": COMBINATION_GNN_PARAMS,
        }

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {
            "offsides": prep_summary["offsides"],
            "twosides": prep_summary["twosides"],
            "catalog_drug_count": prep_summary["catalog_drug_count"],
            "individual_adr_labels": ind_meta["labels"],
            "combination_adr_labels": pair_meta["labels"],
        },
        "models": models_section,
        "evaluations": evaluations,
    }

    out_path = RESULTS_DIR / "evaluation_metrics.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    LOGGER.info("Saved evaluation metrics to %s", out_path)
    return report


if __name__ == "__main__":
    run_evaluation()
