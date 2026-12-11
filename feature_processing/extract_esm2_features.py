"""Extract 1280-dimensional target protein sequence representations using ESM-2 (esm2_t33_650M_UR50D)."""

from __future__ import annotations

import argparse
from pathlib import Path
import pickle
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = (
    SCRIPT_DIR.parent / "data" / "Batman" / "Raw data" / "BAT_unique.xlsx"
    if (SCRIPT_DIR.parent / "data" / "Batman" / "Raw data" / "BAT_unique.xlsx").is_file()
    else SCRIPT_DIR.parent / "data" / "Herb" / "Raw data" / "sequence.xlsx"
)
DEFAULT_OUTPUT_CSV = SCRIPT_DIR / "protein_esm2_features.csv"
DEFAULT_OUTPUT_PKL = SCRIPT_DIR / "protein_esm2_features.pkl"

EMBEDDING_DIM = 1280
REPR_LAYER = 33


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


def encode_sequences(
    model,
    batch_converter,
    items: List[Tuple[int, str]],
    device: torch.device,
) -> List[Tuple[int, np.ndarray]]:
    """Compute mean residue embeddings from layer 33 of ESM-2 on the specified device."""
    outputs: List[Tuple[int, np.ndarray]] = []
    model = model.to(device)
    model.eval()

    for step, (orig_idx, seq) in enumerate(items, start=1):
        try:
            _, _, batch_tokens = batch_converter([(f"seq_{orig_idx}", seq)])
            batch_tokens = batch_tokens.to(device)
            with torch.no_grad():
                results = model(batch_tokens, repr_layers=[REPR_LAYER], return_contacts=False)
                token_repr = results["representations"][REPR_LAYER]
            emb = token_repr[0, 1 : len(seq) + 1].mean(dim=0).detach().cpu().numpy().astype(np.float32)
            outputs.append((orig_idx, emb))
        except Exception as exc:
            print(f"Warning: sequence index {orig_idx} failed on {device} ({exc}); falling back to zeros.")
            outputs.append((orig_idx, np.zeros(EMBEDDING_DIM, dtype=np.float32)))

        if device.type == "cuda" and step % 100 == 0:
            torch.cuda.empty_cache()
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract 1280-d ESM-2 protein representations with GPU/CPU fallback.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Input Excel or CSV containing sequences.")
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV, help="Output CSV path.")
    parser.add_argument("--output-pkl", type=Path, default=DEFAULT_OUTPUT_PKL, help="Optional output pickle path.")
    parser.add_argument("--id-col", type=str, default="", help="Optional protein ID column name.")
    parser.add_argument("--seq-col", type=str, default="", help="Optional amino-acid sequence column name.")
    parser.add_argument("--max-gpu-len", type=int, default=512, help="Max sequence length processed on GPU.")
    parser.add_argument("--max-len", type=int, default=1022, help="Residue truncation limit for ESM-2.")
    args = parser.parse_args()

    import esm

    df = load_table(args.input.resolve())
    seq_col = args.seq_col or find_column(df.columns, ("Sequence", "sequence", "protein_sequence", "seq"))
    if seq_col is None:
        raise ValueError(f"Sequence column not found in {list(df.columns)}. Specify --seq-col.")

    id_col = args.id_col or find_column(df.columns, ("id", "target_id", "Target_ID", "gene_name"))
    valid_mask = df[seq_col].notna()
    valid_df = df.loc[valid_mask].reset_index(drop=True)
    sequences = [str(seq).strip()[: args.max_len] for seq in valid_df[seq_col]]

    short_items = [(idx, seq) for idx, seq in enumerate(sequences) if len(seq) <= args.max_gpu_len]
    long_items = [(idx, seq) for idx, seq in enumerate(sequences) if len(seq) > args.max_gpu_len]
    print(f"Loaded {len(sequences)} valid protein sequences (short<={args.max_gpu_len}: {len(short_items)}, long: {len(long_items)}).")

    model, alphabet = esm.pretrained.load_model_and_alphabet("esm2_t33_650M_UR50D")
    batch_converter = alphabet.get_batch_converter()

    all_embeddings = np.zeros((len(sequences), EMBEDDING_DIM), dtype=np.float32)

    if short_items:
        gpu_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for idx, emb in encode_sequences(model, batch_converter, short_items, gpu_device):
            all_embeddings[idx] = emb
        if gpu_device.type == "cuda":
            torch.cuda.empty_cache()

    if long_items:
        for idx, emb in encode_sequences(model, batch_converter, long_items, torch.device("cpu")):
            all_embeddings[idx] = emb

    emb_df = pd.DataFrame(all_embeddings, columns=[f"feat_{i}" for i in range(EMBEDDING_DIM)])
    if id_col is not None and id_col in valid_df.columns:
        emb_df.insert(0, id_col, valid_df[id_col].astype(str).tolist())

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    emb_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    print(f"Saved ESM-2 feature CSV ({emb_df.shape}) to: {args.output_csv}")

    if args.output_pkl:
        args.output_pkl.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "data": valid_df,
            "embeddings": all_embeddings,
            "embedding_dim": EMBEDDING_DIM,
            "num_proteins": len(sequences),
        }
        with args.output_pkl.open("wb") as stream:
            pickle.dump(payload, stream)
        print(f"Saved ESM-2 feature pickle to: {args.output_pkl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
