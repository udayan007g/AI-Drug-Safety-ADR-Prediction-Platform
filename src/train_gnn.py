"""Training pipeline for Individual and Drug-Combination PyTorch GNN models."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from src.gnn_model import CombinationGNN, IndividualGNN
from src.graph_features import EDGE_FEATURE_DIM, NODE_FEATURE_DIM, MolGraph, collate_graphs, smiles_to_graph

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
LOGGER = logging.getLogger("train_gnn")

ROOT = Path(__file__).resolve().parents[1]
DATA_PROC = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"

RANDOM_SEED = 42

INDIVIDUAL_GNN_PARAMS = {
    "architecture": "IndividualGNN (EdgeMPNN, degree-normalized + LayerNorm)",
    "hidden_dim": 64,
    "num_layers": 3,
    "dropout": 0.1,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "epochs": 40,
    "batch_size": 32,
    "random_state": RANDOM_SEED,
}

COMBINATION_GNN_PARAMS = {
    "architecture": "CombinationGNN (EdgeMPNN [h_A || h_B || h_A*h_B || |h_A-h_B|])",
    "hidden_dim": 64,
    "num_layers": 3,
    "dropout": 0.1,
    "lr": 2e-3,
    "weight_decay": 1e-4,
    "epochs": 35,
    "batch_size": 256,
    "random_state": RANDOM_SEED,
}


def _compute_pos_weight(y_train: np.ndarray) -> torch.Tensor:
    pos = y_train.sum(axis=0).astype(np.float32)
    neg = (y_train.shape[0] - pos).astype(np.float32)
    weights = np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0)
    weights = np.clip(weights, 1.0, 4.0)
    return torch.tensor(weights, dtype=torch.float32)


def predict_individual_gnn_probs(
    model: IndividualGNN,
    graphs: list[MolGraph],
    batch_size: int = 128,
) -> np.ndarray:
    """Run batched inference for IndividualGNN and return sigmoid probabilities."""
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(graphs), batch_size):
            batch_graphs = graphs[start : start + batch_size]
            x, ei, ea, b = collate_graphs(batch_graphs)
            logits = model(x, ei, ea, b)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(probs).astype(np.float64)


def predict_combination_gnn_probs(
    model: CombinationGNN,
    graphs_a: list[MolGraph],
    graphs_b: list[MolGraph],
    batch_size: int = 256,
) -> np.ndarray:
    """Run batched inference for CombinationGNN and return sigmoid probabilities."""
    model.eval()
    probs = []
    with torch.no_grad():
        for start in range(0, len(graphs_a), batch_size):
            ba = collate_graphs(graphs_a[start : start + batch_size])
            bb = collate_graphs(graphs_b[start : start + batch_size])
            logits = model(ba, bb)
            probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.vstack(probs).astype(np.float64)


def train_individual_gnn() -> dict[str, Any]:
    """Train IndividualGNN on the exact drug-held-out OFFSIDES split."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    Y = np.load(DATA_PROC / "individual_Y.npy").astype(np.float32)
    with open(DATA_PROC / "individual_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(MODELS_DIR / "individual_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    train_idx = split["train_indices"]
    graphs_all = [smiles_to_graph(sm) for sm in meta["smiles"]]
    train_graphs = [graphs_all[i] for i in train_idx]
    y_train = Y[train_idx]

    model = IndividualGNN(
        num_labels=Y.shape[1],
        node_dim=NODE_FEATURE_DIM,
        edge_dim=EDGE_FEATURE_DIM,
        hidden_dim=INDIVIDUAL_GNN_PARAMS["hidden_dim"],
        num_layers=INDIVIDUAL_GNN_PARAMS["num_layers"],
        dropout=INDIVIDUAL_GNN_PARAMS["dropout"],
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_train))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=INDIVIDUAL_GNN_PARAMS["lr"],
        weight_decay=INDIVIDUAL_GNN_PARAMS["weight_decay"],
    )

    rng = np.random.RandomState(RANDOM_SEED)
    bs = INDIVIDUAL_GNN_PARAMS["batch_size"]
    n_train = len(train_graphs)

    LOGGER.info("Training IndividualGNN on %d drugs (%d epochs)...", n_train, INDIVIDUAL_GNN_PARAMS["epochs"])
    for epoch in range(1, INDIVIDUAL_GNN_PARAMS["epochs"] + 1):
        model.train()
        perm = rng.permutation(n_train)
        total_loss = 0.0
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            x, ei, ea, b = collate_graphs([train_graphs[i] for i in idx])
            yb = torch.tensor(y_train[idx], dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x, ei, ea, b)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        if epoch % 15 == 0 or epoch == INDIVIDUAL_GNN_PARAMS["epochs"]:
            LOGGER.info("  IndividualGNN epoch %d/%d loss=%.4f", epoch, INDIVIDUAL_GNN_PARAMS["epochs"], total_loss / n_train)

    ckpt_path = MODELS_DIR / "individual_gnn.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": meta["labels"],
            "hyperparameters": INDIVIDUAL_GNN_PARAMS,
            "node_dim": NODE_FEATURE_DIM,
            "edge_dim": EDGE_FEATURE_DIM,
        },
        ckpt_path,
    )
    LOGGER.info("Saved %s", ckpt_path)
    return INDIVIDUAL_GNN_PARAMS


def train_combination_gnn() -> dict[str, Any]:
    """Train CombinationGNN on the exact pair-disjoint TWOSIDES split."""
    torch.manual_seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    Y = np.load(DATA_PROC / "pair_Y.npy").astype(np.float32)
    with open(DATA_PROC / "pair_meta.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    with open(MODELS_DIR / "combination_split.json", "r", encoding="utf-8") as f:
        split = json.load(f)

    train_idx = split["train_indices"]
    pairs = meta["pairs"]

    graph_cache: dict[str, MolGraph] = {}
    for p in pairs:
        for sm in (p["smiles_a"], p["smiles_b"]):
            if sm not in graph_cache:
                graph_cache[sm] = smiles_to_graph(sm)

    train_ga = [graph_cache[pairs[i]["smiles_a"]] for i in train_idx]
    train_gb = [graph_cache[pairs[i]["smiles_b"]] for i in train_idx]
    y_train = Y[train_idx]

    model = CombinationGNN(
        num_labels=Y.shape[1],
        node_dim=NODE_FEATURE_DIM,
        edge_dim=EDGE_FEATURE_DIM,
        hidden_dim=COMBINATION_GNN_PARAMS["hidden_dim"],
        num_layers=COMBINATION_GNN_PARAMS["num_layers"],
        dropout=COMBINATION_GNN_PARAMS["dropout"],
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=_compute_pos_weight(y_train))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=COMBINATION_GNN_PARAMS["lr"],
        weight_decay=COMBINATION_GNN_PARAMS["weight_decay"],
    )

    rng = np.random.RandomState(RANDOM_SEED)
    bs = COMBINATION_GNN_PARAMS["batch_size"]
    n_train = len(train_idx)

    LOGGER.info("Training CombinationGNN on %d pairs (%d epochs)...", n_train, COMBINATION_GNN_PARAMS["epochs"])
    for epoch in range(1, COMBINATION_GNN_PARAMS["epochs"] + 1):
        model.train()
        perm = rng.permutation(n_train)
        total_loss = 0.0
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            ba = collate_graphs([train_ga[i] for i in idx])
            bb = collate_graphs([train_gb[i] for i in idx])
            yb = torch.tensor(y_train[idx], dtype=torch.float32)
            optimizer.zero_grad(set_to_none=True)
            logits = model(ba, bb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(idx)
        if epoch % 5 == 0 or epoch == COMBINATION_GNN_PARAMS["epochs"]:
            LOGGER.info("  CombinationGNN epoch %d/%d loss=%.4f", epoch, COMBINATION_GNN_PARAMS["epochs"], total_loss / n_train)

    ckpt_path = MODELS_DIR / "combination_gnn.pt"
    torch.save(
        {
            "state_dict": model.state_dict(),
            "labels": meta["labels"],
            "hyperparameters": COMBINATION_GNN_PARAMS,
            "node_dim": NODE_FEATURE_DIM,
            "edge_dim": EDGE_FEATURE_DIM,
        },
        ckpt_path,
    )
    LOGGER.info("Saved %s", ckpt_path)
    return COMBINATION_GNN_PARAMS


def train_all_gnn() -> None:
    train_individual_gnn()
    train_combination_gnn()


if __name__ == "__main__":
    train_all_gnn()
