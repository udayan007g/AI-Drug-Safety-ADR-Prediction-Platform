"""Gradient x Input atom-level attribution for the Drug-Combination GNN."""

from __future__ import annotations

from typing import Any

import torch

from src.graph_features import collate_graphs, smiles_to_graph


def explain_combination_gnn_pair(
    model: Any,
    label_names: list[str],
    target_adr: str,
    smiles_a: str,
    smiles_b: str,
    top_k: int = 10,
) -> dict[str, Any]:
    """Compute signed Gradient x Input atom attributions separated by Drug A and Drug B."""
    if target_adr not in label_names:
        raise ValueError(f"Unknown target ADR '{target_adr}'. Available labels: {len(label_names)}")

    label_idx = label_names.index(target_adr)
    g_a = smiles_to_graph(smiles_a)
    g_b = smiles_to_graph(smiles_b)

    x_a, ei_a, ea_a, b_a = collate_graphs([g_a])
    x_b, ei_b, ea_b, b_b = collate_graphs([g_b])

    x_a = x_a.clone().detach().requires_grad_(True)
    x_b = x_b.clone().detach().requires_grad_(True)

    model.eval()
    model.zero_grad(set_to_none=True)
    logits = model((x_a, ei_a, ea_a, b_a), (x_b, ei_b, ea_b, b_b))
    target_logit = logits[0, label_idx]
    pred_score = float(torch.sigmoid(target_logit).item())
    target_logit.backward()

    attr_a = (x_a.grad * x_a).sum(dim=-1).detach().cpu().numpy()
    attr_b = (x_b.grad * x_b).sum(dim=-1).detach().cpu().numpy()

    def _format_atoms(attrs, atom_labels):
        order = sorted(range(len(attrs)), key=lambda idx: abs(float(attrs[idx])), reverse=True)[:top_k]
        items = []
        for idx in order:
            val = float(attrs[idx])
            meta = atom_labels[idx]
            nbr_str = "-".join(meta["neighbors"][:4]) if meta["neighbors"] else "isolated"
            items.append(
                {
                    "atom_index": int(meta["atom_idx"]),
                    "symbol": meta["symbol"],
                    "degree": meta["degree"],
                    "aromatic": meta["aromatic"],
                    "in_ring": meta["in_ring"],
                    "neighbors_summary": f"{meta['symbol']}({nbr_str})",
                    "attribution": round(val, 6),
                    "abs_attribution": round(abs(val), 6),
                    "direction": "increases_score" if val >= 0 else "decreases_score",
                }
            )
        return items

    return {
        "method": "gnn_gradient_x_input",
        "target_adr": target_adr,
        "predicted_score": round(pred_score, 6),
        "drug_a_total_attribution": round(float(attr_a.sum()), 6),
        "drug_b_total_attribution": round(float(attr_b.sum()), 6),
        "drug_a_top_atoms": _format_atoms(attr_a, g_a.atom_labels),
        "drug_b_top_atoms": _format_atoms(attr_b, g_b.atom_labels),
        "methodology_note": (
            "Attributions are computed via Gradient x Input over atom node features in the "
            "Edge-MPNN Combination GNN [h_A || h_B]. Values indicate model sensitivity per atom, "
            "not biological or clinical causality."
        ),
    }
