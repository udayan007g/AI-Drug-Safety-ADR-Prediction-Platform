"""Molecular validation, RDKit Morgan fingerprinting, and bit-environment utilities."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Iterable

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Draw import rdMolDraw2D

# Silence noisy RDKit stderr logs while preserving explicit ValueError diagnostics.
RDLogger.DisableLog("rdApp.*")

MORGAN_RADIUS = 2
MORGAN_NBITS = 1024
PAIR_NBITS = MORGAN_NBITS * 2


@lru_cache(maxsize=4)
def _get_morgan_generator(radius: int = MORGAN_RADIUS, n_bits: int = MORGAN_NBITS):
    """Return a cached RDKit Morgan fingerprint generator."""
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def validate_and_parse_smiles(smiles: str) -> Chem.Mol:
    """Validate a SMILES string and return an RDKit Mol object.

    Raises:
        ValueError: If SMILES is missing, non-string, blank, or unparseable by RDKit.
    """
    if not isinstance(smiles, str) or not smiles.strip():
        raise ValueError("SMILES string must be a non-empty string.")
    cleaned = smiles.strip()
    mol = Chem.MolFromSmiles(cleaned)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: '{cleaned}' could not be parsed by RDKit.")
    return mol


def is_valid_smiles(smiles: Any) -> bool:
    """Return True if the input is a valid non-empty SMILES parseable by RDKit."""
    if not isinstance(smiles, str) or not smiles.strip():
        return False
    return Chem.MolFromSmiles(smiles.strip()) is not None


def canonicalize_smiles(smiles: str) -> str:
    """Parse and return the canonical SMILES representation."""
    mol = validate_and_parse_smiles(smiles)
    return Chem.MolToSmiles(mol, canonical=True)


def smiles_to_morgan_fp(
    smiles: str,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    dtype: np.dtype | type = np.uint8,
) -> np.ndarray:
    """Convert a SMILES string to a 1,024-bit Morgan fingerprint array."""
    mol = validate_and_parse_smiles(smiles)
    gen = _get_morgan_generator(radius=radius, n_bits=n_bits)
    fp = gen.GetFingerprintAsNumPy(mol)
    if fp.dtype != dtype:
        fp = fp.astype(dtype, copy=False)
    return fp


def pair_smiles_to_morgan_fp(
    smiles_a: str,
    smiles_b: str,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    dtype: np.dtype | type = np.uint8,
) -> np.ndarray:
    """Concatenate Drug A and Drug B Morgan fingerprints in preserved order [x_A || x_B]."""
    fp_a = smiles_to_morgan_fp(smiles_a, radius=radius, n_bits=n_bits, dtype=dtype)
    fp_b = smiles_to_morgan_fp(smiles_b, radius=radius, n_bits=n_bits, dtype=dtype)
    return np.concatenate([fp_a, fp_b], axis=0)


def _extract_substructure_fragment(mol: Chem.Mol, atom_idx: int, radius: int) -> dict[str, Any]:
    """Extract a human-readable candidate fragment SMILES for an atom-centered radius."""
    center_atom = mol.GetAtomWithIdx(int(atom_idx))
    center_symbol = center_atom.GetSymbol()

    if radius == 0:
        return {
            "atom_idx": int(atom_idx),
            "radius": 0,
            "center_atom": center_symbol,
            "substructure_smiles": center_symbol,
            "num_atoms": 1,
        }

    env_bond_ids = Chem.FindAtomEnvironmentOfRadiusN(mol, int(radius), int(atom_idx))
    if not env_bond_ids:
        return {
            "atom_idx": int(atom_idx),
            "radius": int(radius),
            "center_atom": center_symbol,
            "substructure_smiles": center_symbol,
            "num_atoms": 1,
        }

    atom_map: dict[int, int] = {}
    submol = Chem.PathToSubmol(mol, env_bond_ids, atomMap=atom_map)
    try:
        frag_smiles = Chem.MolToSmiles(submol, rootedAtAtom=atom_map.get(int(atom_idx), 0), canonical=True)
    except Exception:
        frag_smiles = Chem.MolToSmiles(submol, canonical=True)

    return {
        "atom_idx": int(atom_idx),
        "radius": int(radius),
        "center_atom": center_symbol,
        "substructure_smiles": frag_smiles,
        "num_atoms": int(submol.GetNumAtoms()),
    }


def get_morgan_bit_environments(
    smiles: str,
    bit_indices: Iterable[int] | None = None,
    radius: int = MORGAN_RADIUS,
    n_bits: int = MORGAN_NBITS,
    max_envs_per_bit: int = 3,
) -> dict[int, dict[str, Any]]:
    """Return RDKit bit-environment / candidate substructure info for requested Morgan bits.

    Notes on folding and bit collisions are attached explicitly because 1,024-bit
    hashed Morgan fingerprints fold multiple chemical environments onto shared bit indices.
    """
    mol = validate_and_parse_smiles(smiles)
    gen = _get_morgan_generator(radius=radius, n_bits=n_bits)
    ao = rdFingerprintGenerator.AdditionalOutput()
    ao.AllocateBitInfoMap()
    fp = gen.GetFingerprintAsNumPy(mol, additionalOutput=ao)
    bit_info = ao.GetBitInfoMap()

    targets = list(bit_indices) if bit_indices is not None else sorted(bit_info.keys())
    results: dict[int, dict[str, Any]] = {}

    for bit_idx in targets:
        bit_idx_int = int(bit_idx)
        bit_present = bool(0 <= bit_idx_int < n_bits and fp[bit_idx_int] == 1)
        raw_envs = bit_info.get(bit_idx_int, ())
        unique_fragments: list[dict[str, Any]] = []
        seen_frags: set[tuple[str, int]] = set()

        for atom_idx, rad in raw_envs:
            frag = _extract_substructure_fragment(mol, int(atom_idx), int(rad))
            key = (frag["substructure_smiles"], frag["radius"])
            if key not in seen_frags:
                seen_frags.add(key)
                unique_fragments.append(frag)
            if len(unique_fragments) >= max_envs_per_bit:
                break

        has_multiple_envs = len(raw_envs) > 1
        if not bit_present:
            note = (
                "Bit is inactive (0) in this molecule; attribution reflects the absence of "
                "this hashed Morgan bit (note: 1,024-bit folding can cause bit collisions)."
            )
        elif has_multiple_envs:
            note = (
                f"Bit is active with {len(raw_envs)} atom environments in this molecule; "
                "multiple occurrences or hash-folded bit collisions may share this index."
            )
        else:
            note = (
                "Bit is active (1 environment in this molecule); candidate substructure shown "
                "(1,024-bit Morgan hashing can still fold distinct motifs across drugs)."
            )

        results[bit_idx_int] = {
            "bit_index": bit_idx_int,
            "bit_present": bit_present,
            "occurrence_count": len(raw_envs),
            "collision_or_multi_occurrence": has_multiple_envs,
            "candidate_substructures": unique_fragments,
            "note": note,
        }

    return results


def render_molecule_svg(
    smiles: str,
    atom_scores: dict[int, float] | None = None,
    width: int = 280,
    height: int = 190,
) -> str:
    """Render an inline 2D RDKit SVG with optional positive/negative atom highlights."""
    mol = validate_and_parse_smiles(smiles)
    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.clearBackground = False

    highlight_atoms: list[int] = []
    highlight_colors: dict[int, tuple[float, float, float]] = {}
    if atom_scores:
        max_abs = max((abs(v) for v in atom_scores.values()), default=0.0)
        for idx, score in atom_scores.items():
            if 0 <= int(idx) < mol.GetNumAtoms() and abs(score) > 0:
                intensity = min(1.0, abs(score) / max_abs) if max_abs > 0 else 0.7
                alpha_mix = 0.35 + 0.55 * intensity
                if score >= 0:
                    # Green highlight for positive contribution
                    highlight_colors[int(idx)] = (1.0 - 0.85 * alpha_mix, 0.96, 1.0 - 0.55 * alpha_mix)
                else:
                    # Coral-red highlight for negative contribution
                    highlight_colors[int(idx)] = (0.99, 1.0 - 0.72 * alpha_mix, 1.0 - 0.72 * alpha_mix)
                highlight_atoms.append(int(idx))

    if highlight_atoms:
        drawer.DrawMolecule(
            mol,
            highlightAtoms=highlight_atoms,
            highlightAtomColors=highlight_colors,
        )
    else:
        drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    if svg.startswith("<?xml"):
        svg = svg.split("?>", 1)[-1].lstrip()
    return svg
