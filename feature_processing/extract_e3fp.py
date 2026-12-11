"""Extract 1024-bit E3FP 3D molecular conformation fingerprints from SMILES strings."""

from __future__ import annotations

import argparse
import concurrent.futures
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from e3fp.pipeline import fprints_from_mol
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem
from tqdm import tqdm


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "data" / "Herb" / "Raw data" / "smiles.xlsx"
DEFAULT_OUTPUT = SCRIPT_DIR / "E3FP.csv"


def load_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    for encoding in ("utf-8-sig", "gb18030", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Unable to decode CSV file: {path}")


def find_column(columns, candidates: tuple[str, ...]) -> Optional[str]:
    lookup = {str(col).strip().lower(): str(col) for col in columns}
    for candidate in candidates:
        if candidate.lower() in lookup:
            return lookup[candidate.lower()]
    return None


def compute_single_e3fp(
    entity_id: str,
    smiles: str,
    bits: int,
    num_confs: int,
    seed: int = 42,
) -> Tuple[str, np.ndarray, Optional[str]]:
    """Generate UFF-minimized lowest-energy 3D conformer and extract dense E3FP bit vector."""
    vec = np.zeros(bits, dtype=np.int8)
    if not isinstance(smiles, str) or not smiles.strip():
        return entity_id, vec, "Empty SMILES"

    try:
        mol = Chem.MolFromSmiles(smiles.strip())
        if mol is None:
            return entity_id, vec, "Invalid SMILES"

        mol = Chem.AddHs(mol)
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, randomSeed=seed))
        if not conf_ids:
            return entity_id, vec, "Conformer embedding failed"

        energies: Dict[int, float] = {}
        for conf_id in conf_ids:
            ff = AllChem.UFFGetMoleculeForceField(mol, confId=conf_id)
            if ff is None:
                continue
            ff.Initialize()
            ff.Minimize()
            energies[conf_id] = float(ff.CalcEnergy())

        if not energies:
            return entity_id, vec, "UFF force-field initialization failed"

        best_conf_id = min(energies, key=energies.get)
        best_mol = Chem.Mol(mol)
        best_mol.RemoveAllConformers()
        best_mol.AddConformer(mol.GetConformer(best_conf_id), assignId=True)

        fprint_params: Dict[str, Any] = {
            "bits": bits,
            "radius_multiplier": 1.5,
            "rdkit_invariants": True,
        }
        fprints = fprints_from_mol(best_mol, fprint_params=fprint_params)
        if not fprints:
            return entity_id, vec, "No E3FP fingerprint produced"

        indices = [int(idx) for idx in fprints[0].indices if 0 <= int(idx) < bits]
        vec[indices] = 1
        return entity_id, vec, None
    except Exception as exc:
        return entity_id, vec, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract 1024-bit 3D E3FP fingerprints from SMILES.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input CSV or Excel file containing SMILES.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path for E3FP bit vectors.")
    parser.add_argument("--failed-log", type=Path, default=None, help="Optional CSV path to record failed SMILES.")
    parser.add_argument("--id-col", type=str, default="", help="Optional entity ID column name.")
    parser.add_argument("--smiles-col", type=str, default="", help="Optional SMILES column name.")
    parser.add_argument("--bits", type=int, default=1024, help="E3FP bit vector dimension.")
    parser.add_argument("--num-confs", type=int, default=50, help="Number of 3D conformers sampled per molecule.")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker threads.")
    parser.add_argument("--limit", type=int, default=0, help="Optional molecule count limit (0 processes all rows).")
    args = parser.parse_args()

    df = load_table(args.input.resolve())
    if args.limit > 0:
        df = df.iloc[: args.limit].copy()

    smiles_col = args.smiles_col or find_column(df.columns, ("smiles", "smiles_canonical", "canonical_smiles"))
    if smiles_col is None:
        raise ValueError(f"SMILES column not found in {list(df.columns)}. Specify --smiles-col explicitly.")

    id_col = args.id_col or find_column(df.columns, ("id", "ingredient_id", "herb_id", "成分id"))
    entity_ids = (
        df[id_col].astype(str).tolist()
        if id_col is not None
        else [f"MOL_{idx}" for idx in range(len(df))]
    )
    smiles_list = df[smiles_col].tolist()

    def _task(index: int):
        return compute_single_e3fp(entity_ids[index], smiles_list[index], args.bits, args.num_confs)

    matrix = np.zeros((len(df), args.bits), dtype=np.int8)
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as executor:
        results = list(
            tqdm(
                executor.map(_task, range(len(df))),
                total=len(df),
                desc="Extracting E3FP",
                unit="mol",
            )
        )

    for row_idx, (ent_id, vec, err) in enumerate(results):
        matrix[row_idx] = vec
        if err is not None:
            failures.append({"id": ent_id, "smiles": smiles_list[row_idx], "error": err})

    out_df = pd.DataFrame(matrix, columns=[f"E3FP_{i}" for i in range(args.bits)])
    out_df.insert(0, id_col or "id", entity_ids)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved E3FP features ({len(out_df)} molecules, {len(failures)} fallback zeros) to: {args.output}")

    if args.failed_log is not None and failures:
        args.failed_log.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failures).to_csv(args.failed_log, index=False, encoding="utf-8-sig")
        print(f"Saved failure log to: {args.failed_log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
