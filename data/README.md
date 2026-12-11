# Benchmark Datasets

This directory contains the three TCM ingredient-target interaction benchmark datasets (**HERB 2.0**, **HIT 2.0**, and **BATMAN-TCM 2.0**) evaluated in RABIT:

```text
data/
├── Herb/
│   ├── Comprehensive component characteristics.csv
│   ├── herbtarget.csv
│   ├── interaction_matrix.csv
│   └── Raw data/
│       ├── smiles.xlsx
│       └── sequence.xlsx
├── Hit/
│   ├── Comprehensive component characteristics.csv
│   ├── herbtarget.csv
│   ├── interaction_matrix.csv
│   └── Raw data/
│       ├── smiles.xlsx
│       └── sequence.xlsx
└── Batman/
    ├── Comprehensive component characteristics.csv
    ├── herbtarget-1.csv
    ├── interaction_matrix.csv
    └── Raw data/
        ├── smiles.xlsx
        ├── sequence.xlsx
        └── BAT_unique.xlsx
```

### File Format Specifications

1. **`Comprehensive component characteristics.csv`**:
   - First column: ingredient identifier (aligned row-by-row with `interaction_matrix.csv`).
   - Remaining columns: numerical molecular feature vector (concatenation of ECFP4, E3FP, and 3D molecular graph features).
2. **`herbtarget.csv` / `herbtarget-1.csv`**:
   - First column: target identifier (covering all column headers of `interaction_matrix.csv`).
   - Remaining columns: 1280-dimensional ESM-2 protein representation vector.
3. **`interaction_matrix.csv`**:
   - Binary adjacency matrix (`0` / `1`) where rows correspond to ingredients and columns correspond to protein targets.
