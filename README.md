# RABIT

**RABIT: Reliability-Aware Bidirectional Learning for Chinese Medicine Ingredient-Target Interaction Prediction**

Official PyTorch implementation of **RABIT**, a reliability-aware bidirectional behavioral sequence learning framework for predicting potential Ingredient-Target Interactions (ITIs) in Traditional Chinese Medicine (TCM).

---

## Model Overview

RABIT integrates multi-modal molecular and protein representations with reliability-guided bidirectional interaction neighborhoods:

1. **Entity Representation Learning**
   - **Ingredients**: Multi-view molecular descriptors combining 1024-bit Extended Connectivity Fingerprints (`ECFP4`), 1024-bit Extended 3D Conformation Fingerprints (`E3FP`), and 3D conformer molecular graph features, mapped through shared `LayerNorm -> Linear` feature projection and aligned with learnable ingredient identity embeddings.
   - **Targets**: 1280-dimensional protein sequence representations extracted via `ESM-2` (`esm2_t33_650M_UR50D`), projected into the latent space and aligned with learnable target identity embeddings.
2. **Reliability-Aware Bidirectional Behavioral Learning**
   - Constructs leak-free ingredient-neighbor and target-neighbor sets from known training interactions (`u != i`, `v != j`).
   - Ranks and selects up to `Top-L` informative neighbors using a composite **Reliability Score** combining entity cosine similarity, neighborhood centrality, and node degree penalty.
   - Fuses neighbor features with candidate-neighbor cosine similarity, applies dimensionality reduction and identity embedding concatenation, and aggregates bidirectional contexts via **Multi-Head Self-Attention** followed by **Reliability-Guided Attention Pooling**.
3. **Interaction Prediction**
   - Predicts interaction probabilities via an MLP classifier augmented with standardized log-degree priors initialized strictly from the training interaction graph.

---

## Repository Structure

```text
RABIT/
├── config.py                    # CLI arguments, dataset registry, and default hyperparameters
├── dataset.py                   # Leak-free K-fold split builder and reliability-guided sampler
├── model.py                     # RABIT neural network architecture
├── engine.py                    # Training loop, degree-bias initialization, and fold evaluation
├── metrics.py                   # ACC, ROC-AUC, and PR-AUC metric utilities
├── utils.py                     # Random seed and deterministic PyTorch helpers
├── train.py                     # Single-dataset K-fold cross-validation entry point
├── run_main_experiments.py      # 5x5 cross-validation benchmark runner (HERB 2.0, HIT 2.0, BATMAN-TCM 2.0)
├── feature_processing/          # Raw feature extraction scripts (ECFP4, E3FP, 3D graph, ESM-2)
│   ├── extract_ecfp.py
│   ├── extract_e3fp.py
│   ├── extract_molecular_graph.py
│   └── extract_esm2_features.py
├── data/                        # Benchmark datasets (HERB 2.0, HIT 2.0, BATMAN-TCM 2.0)
│   ├── Herb/
│   ├── Hit/
│   ├── Batman/
│   └── README.md
├── requirements.txt             # Python package dependencies
└── LICENSE                      # MIT open-source license
```

---

## Requirements & Installation

- Python >= 3.10
- PyTorch >= 2.1 (CUDA recommended for GPU acceleration)

Install core dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Preparation

RABIT is evaluated on three TCM ingredient-target interaction benchmarks: **HERB 2.0**, **HIT 2.0**, and **BATMAN-TCM 2.0**. All processed feature matrices, interaction matrices, and raw SMILES/sequence tables are provided under `data/`:

```text
data/
├── Herb/
│   ├── Comprehensive component characteristics.csv
│   ├── herbtarget.csv
│   ├── interaction_matrix.csv
│   └── Raw data/ (smiles.xlsx, sequence.xlsx)
├── Hit/
│   ├── Comprehensive component characteristics.csv
│   ├── herbtarget.csv
│   ├── interaction_matrix.csv
│   └── Raw data/ (smiles.xlsx, sequence.xlsx)
└── Batman/
    ├── Comprehensive component characteristics.csv
    ├── herbtarget-1.csv
    ├── interaction_matrix.csv
    └── Raw data/ (smiles.xlsx, sequence.xlsx, BAT_unique.xlsx)
```

Verify dataset integrity, feature dimensions, and leak-free 5-fold splits without running training:

```bash
python run_main_experiments.py --check
```

---

## Running Main Experiments

### 1. Full 5×5 Cross-Validation Benchmark (All Three Datasets)

Run 5 independent repetitions (`seeds = 125..129`) of 5-fold cross-validation across HERB 2.0, HIT 2.0, and BATMAN-TCM 2.0, exporting out-of-fold ROC/PR prediction CSVs and the summary Excel workbook:

```bash
python run_main_experiments.py --datasets HERB HIT BATMAN --output_dir results/main_experiments
```

### 2. Single-Dataset Cross-Validation

Train and evaluate RABIT on an individual dataset with customizable hyperparameters:

```bash
python train.py --dataset HERB --repeats 5 -K 5 --epochs 20 --batch_size 256 --lr 1.5e-4
```

Key default hyperparameters:
- Ingredient-neighbor sequence length (`--seqlen_ingredient_behavior`): `16`
- Target-neighbor sequence length (`--seqlen_target_behavior`): `4`
- Shared latent projection dimension (`--promote_embedding_dim`): `256`
- Multi-head self-attention heads (`--num_heads`): `8`
- Dropout rate (`--dropout`): `0.3`
- Degree bias scale (`--degree_bias_scale`): `1.0`
- Learning rate (`--lr`): `1.5e-4`, weight decay (`--weight_decay`): `2e-4`, epochs (`--epochs`): `20`

---

## Raw Feature Extraction (Optional)

If starting from raw SMILES strings and protein amino-acid sequences:

```bash
python feature_processing/extract_ecfp.py --input raw_smiles.xlsx --output ECFP4.csv
python feature_processing/extract_e3fp.py --input raw_smiles.xlsx --output E3FP.csv
python feature_processing/extract_molecular_graph.py --input raw_smiles.xlsx --output-dir graph_output
python feature_processing/extract_esm2_features.py --input raw_sequences.xlsx --output-csv herbtarget.csv
```

---

## License

This project is released under the [MIT License](LICENSE).
