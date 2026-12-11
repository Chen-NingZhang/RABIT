"""Construct 3D conformer molecular graphs (PyTorch Geometric format) from SMILES strings."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
from typing import Any, Dict, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
import torch
from torch_geometric.data import Data
from tqdm import tqdm


warnings.filterwarnings("ignore")

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "data" / "Herb" / "Raw data" / "smiles.xlsx"
DEFAULT_OUTPUT_DIR = SCRIPT_DIR / "graph_features_output"


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    for encoding in ("utf-8-sig", "gb18030", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode CSV file: {path}")


def generate_conformer_pool(
    smiles: str,
    num_confs: int = 3,
    sampled_confs: int = 5,
    max_iters: int = 100,
) -> Tuple[Optional[Chem.Mol], Optional[np.ndarray], str]:
    """Generate UFF-optimized 3D conformers and retain the lowest-energy pool."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None, "Invalid SMILES"

    mol = Chem.AddHs(mol)
    try:
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=max(sampled_confs, num_confs), randomSeed=42))
        if not conf_ids:
            return None, None, "Failed to generate conformers"

        energies = []
        valid_conf_ids = []
        for conf_id in conf_ids:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
            if ff is None:
                continue
            ff.Initialize()
            ff.Minimize(maxIts=max_iters)
            energies.append(float(ff.CalcEnergy()))
            valid_conf_ids.append(int(conf_id))

        if not valid_conf_ids:
            return None, None, "UFF optimization unavailable"

        energies_arr = np.asarray(energies, dtype=np.float32)
        order = np.argsort(energies_arr)[:num_confs]

        final_mol = Chem.Mol(mol)
        final_mol.RemoveAllConformers()
        for idx in order:
            final_mol.AddConformer(mol.GetConformer(valid_conf_ids[int(idx)]), assignId=True)
        return final_mol, energies_arr[order], "Success"
    except Exception as exc:
        return None, None, str(exc)


def mol_to_3d_graph(mol: Chem.Mol, conf_id: int = 0, distance_cutoff: float = 4.0) -> Optional[Data]:
    """Convert a single RDKit 3D conformer into a spatial distance-thresholded PyG Data graph."""
    try:
        conf = mol.GetConformer(int(conf_id))
        atomic_nums = torch.tensor([atom.GetAtomicNum() for atom in mol.GetAtoms()], dtype=torch.long)
        positions = torch.tensor(conf.GetPositions(), dtype=torch.float32)

        coords = positions.numpy()
        diff = coords[:, None, :] - coords[None, :, :]
        dists = np.linalg.norm(diff, axis=-1)
        src, dst = np.where((dists > 0.0) & (dists < distance_cutoff))

        if len(src) > 0:
            edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long).contiguous()
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)
        return Data(z=atomic_nums, pos=positions, edge_index=edge_index)
    except Exception:
        return None


def sample_conformer_pair(mol_pool: Chem.Mol, distance_cutoff: float = 4.0) -> Tuple[Optional[Data], Optional[Data]]:
    """Sample two conformer views from the conformer pool for contrastive graph representation learning."""
    num_confs = mol_pool.GetNumConformers()
    if num_confs < 2:
        graph = mol_to_3d_graph(mol_pool, 0, distance_cutoff=distance_cutoff)
        return graph, graph
    c1, c2 = np.random.choice(num_confs, size=2, replace=False)
    return (
        mol_to_3d_graph(mol_pool, int(c1), distance_cutoff=distance_cutoff),
        mol_to_3d_graph(mol_pool, int(c2), distance_cutoff=distance_cutoff),
    )


def build_molecular_graphs(
    file_path: Path,
    smiles_col_override: str = "",
    num_confs: int = 3,
    distance_cutoff: float = 4.0,
) -> Dict[str, Any]:
    df = load_table(file_path)
    candidates = ("SMILES_canonical", "SMILES", "smiles")
    smiles_col = smiles_col_override or next((c for c in candidates if c in df.columns), "")
    if not smiles_col:
        raise ValueError(f"SMILES column not found in {list(df.columns)}. Specify --smiles-col.")

    results = []
    failed_count = 0
    for row_idx, row in tqdm(df.iterrows(), total=len(df), desc="Building 3D molecular graphs"):
        smiles = row[smiles_col]
        if pd.isna(smiles):
            failed_count += 1
            continue
        mol_pool, energies, _ = generate_conformer_pool(str(smiles), num_confs=num_confs)
        if mol_pool is None:
            failed_count += 1
            continue
        graph1, graph2 = sample_conformer_pair(mol_pool, distance_cutoff=distance_cutoff)
        if graph1 is None or graph2 is None:
            failed_count += 1
            continue
        results.append(
            {
                "index": row_idx,
                "smiles": str(smiles),
                "graph1": graph1,
                "graph2": graph2,
                "energies": energies if energies is not None else [],
            }
        )

    print(f"Completed 3D graph construction: succeeded={len(results)}, failed={failed_count}")
    return {
        "raw_data": df,
        "molecular_graphs": results,
        "num_molecules": len(results),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 3D conformer molecular graphs from SMILES.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input Excel or CSV file with SMILES.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for output pickle.")
    parser.add_argument("--smiles-col", type=str, default="", help="Optional SMILES column name.")
    parser.add_argument("--num-confs", type=int, default=3, help="Number of lowest-energy conformers retained.")
    parser.add_argument("--distance-cutoff", type=float, default=4.0, help="Spatial edge cutoff in Angstroms.")
    args = parser.parse_args()

    payload = build_molecular_graphs(
        args.input.resolve(),
        smiles_col_override=args.smiles_col,
        num_confs=args.num_confs,
        distance_cutoff=args.distance_cutoff,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_pkl = args.output_dir / "molecular_graph_augmentation.pkl"
    with output_pkl.open("wb") as stream:
        pickle.dump(payload, stream)
    print(f"Saved 3D molecular graph dataset to: {output_pkl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
