"""Extract 1024-bit ECFP4 (Morgan radius=2) molecular fingerprints from SMILES strings."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional

import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR.parent / "data" / "Herb" / "Raw data" / "smiles.xlsx"
DEFAULT_OUTPUT = SCRIPT_DIR / "ECFP4.csv"


def load_table(path: Path) -> pd.DataFrame:
    """Load an input table from Excel (.xlsx/.xls) or CSV with encoding fallback."""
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


def smiles_to_ecfp(smiles: str, generator, n_bits: int) -> List[int]:
    if not isinstance(smiles, str) or not smiles.strip():
        return [0] * n_bits
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return [0] * n_bits
    return list(generator.GetFingerprint(mol))


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate ECFP4 molecular fingerprint CSV from SMILES.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input CSV or Excel file containing SMILES.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Output CSV path for ECFP4 features.")
    parser.add_argument("--id-col", type=str, default="", help="Optional entity ID column name.")
    parser.add_argument("--smiles-col", type=str, default="", help="Optional SMILES column name.")
    parser.add_argument("--radius", type=int, default=2, help="Morgan fingerprint radius (2 corresponds to ECFP4).")
    parser.add_argument("--n-bits", type=int, default=1024, help="Fingerprint bit length.")
    args = parser.parse_args()

    df = load_table(args.input.resolve())
    smiles_col = args.smiles_col or find_column(df.columns, ("smiles", "smiles_canonical", "canonical_smiles"))
    if smiles_col is None:
        raise ValueError(f"SMILES column not found in {list(df.columns)}. Specify --smiles-col explicitly.")

    id_col = args.id_col or find_column(df.columns, ("id", "ingredient_id", "herb_id", "成分id"))
    if id_col is None:
        id_col = str(df.columns[0])

    generator = GetMorganGenerator(radius=args.radius, fpSize=args.n_bits)
    features = [smiles_to_ecfp(val, generator, args.n_bits) for val in df[smiles_col]]
    ecfp_df = pd.DataFrame(features, columns=[f"ECFP_{i}" for i in range(args.n_bits)])

    result_df = pd.concat([df[[id_col]].reset_index(drop=True), ecfp_df], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Saved ECFP fingerprints ({result_df.shape[0]} molecules, {args.n_bits} bits) to: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
