"""Molecular graph featurization from SMILES for PyTorch Graph Neural Networks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from rdkit import Chem

from src.features import validate_and_parse_smiles

ATOM_SYMBOLS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Other"]
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]

NODE_FEATURE_DIM = len(ATOM_SYMBOLS) + 5 + len(HYBRIDIZATIONS) + 1  # +1 for unknown hybridization
EDGE_FEATURE_DIM = 6


@dataclass
class MolGraph:
    """Graph representation of a single molecule parsed from SMILES."""

    x: torch.Tensor
    edge_index: torch.Tensor
    edge_attr: torch.Tensor
    atom_labels: list[dict]


def _one_hot(value: object, choices: list[object], include_unknown: bool = False) -> list[float]:
    if include_unknown:
        vec = [0.0] * (len(choices) + 1)
        idx = choices.index(value) if value in choices else len(choices)
        vec[idx] = 1.0
        return vec
    vec = [0.0] * len(choices)
    idx = choices.index(value) if value in choices else len(choices) - 1
    vec[idx] = 1.0
    return vec


def smiles_to_graph(smiles: str) -> MolGraph:
    """Convert a validated SMILES string into an undirected atom-bond MolGraph."""
    mol = validate_and_parse_smiles(smiles)

    node_feats: list[list[float]] = []
    atom_labels: list[dict] = []

    for atom in mol.GetAtoms():
        sym = atom.GetSymbol()
        degree = atom.GetTotalDegree()
        charge = atom.GetFormalCharge()
        num_h = atom.GetTotalNumHs()
        aromatic = atom.GetIsAromatic()
        in_ring = atom.IsInRing()
        hyb = atom.GetHybridization()

        feats = (
            _one_hot(sym, ATOM_SYMBOLS, include_unknown=False)
            + [
                degree / 6.0,
                charge / 2.0,
                num_h / 4.0,
                float(aromatic),
                float(in_ring),
            ]
            + _one_hot(hyb, HYBRIDIZATIONS, include_unknown=True)
        )
        node_feats.append(feats)
        neighbors = [nbr.GetSymbol() for nbr in atom.GetNeighbors()]
        atom_labels.append(
            {
                "atom_idx": int(atom.GetIdx()),
                "symbol": sym,
                "degree": int(degree),
                "aromatic": bool(aromatic),
                "in_ring": bool(in_ring),
                "neighbors": neighbors,
            }
        )

    edges: list[list[int]] = []
    edge_feats: list[list[float]] = []
    for bond in mol.GetBonds():
        u = bond.GetBeginAtomIdx()
        v = bond.GetEndAtomIdx()
        bt = bond.GetBondType()
        bvec = [
            float(bt == Chem.rdchem.BondType.SINGLE),
            float(bt == Chem.rdchem.BondType.DOUBLE),
            float(bt == Chem.rdchem.BondType.TRIPLE),
            float(bt == Chem.rdchem.BondType.AROMATIC),
            float(bond.GetIsConjugated()),
            float(bond.IsInRing()),
        ]
        edges.append([u, v])
        edges.append([v, u])
        edge_feats.append(bvec)
        edge_feats.append(bvec)

    x = torch.tensor(node_feats, dtype=torch.float32)
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_feats, dtype=torch.float32)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    return MolGraph(x=x, edge_index=edge_index, edge_attr=edge_attr, atom_labels=atom_labels)


def collate_graphs(graphs: list[MolGraph]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batch a list of MolGraph instances into disjoint-union tensors."""
    xs = []
    edge_indices = []
    edge_attrs = []
    batch_ids = []
    offset = 0

    for graph_idx, g in enumerate(graphs):
        n_nodes = g.x.size(0)
        xs.append(g.x)
        if g.edge_index.numel() > 0:
            edge_indices.append(g.edge_index + offset)
            edge_attrs.append(g.edge_attr)
        batch_ids.append(torch.full((n_nodes,), graph_idx, dtype=torch.long))
        offset += n_nodes

    x_batch = torch.cat(xs, dim=0)
    batch_vec = torch.cat(batch_ids, dim=0)
    if edge_indices:
        edge_index_batch = torch.cat(edge_indices, dim=1)
        edge_attr_batch = torch.cat(edge_attrs, dim=0)
    else:
        edge_index_batch = torch.empty((2, 0), dtype=torch.long)
        edge_attr_batch = torch.empty((0, EDGE_FEATURE_DIM), dtype=torch.float32)

    return x_batch, edge_index_batch, edge_attr_batch, batch_vec
