# Melanoma-GATv2 (v1.2.0)

Official, end-to-end reproducible codebase for the manuscript:
> **Integrative multi-omics analysis identifies an immunometabolic signature associated with melanoma survival** (*npj Precision Oncology*).

## Highlights & Q1 Reproducibility Standards
- **Automated + Manual Fallback Data Acquisition (`src/00_download_and_verify_data.py`):** Attempts automated download of public datasets from official mirrors (GEO, cBioPortal, ENA, 10x Genomics, DepMap). If any remote server is unreachable, rate-limited, or requires browser interaction, the script gracefully skips the failed download without crashing and prints exact manual placement instructions, plus verifies all required local files before execution.
- **Full QC & Leakage Auditing (`src/01_sc_preprocessing_and_lopo_graphs.py`):** Implements label-blind cell QC (`>=200` detected genes, `<10%` mitochondrial fraction, total expression `<= median + 3 MAD`), CP10k + `log1p` normalization, strict 12-fold outer LOPO isolation (`PASS_FOLD_LOCAL_TRAIN_ONLY`), `k = 15` symmetric union k-NN graphs, and exports `heldout_graph_internal_audit.csv` (connected components, symmetry, zero duplicates, zero stored base self-loops, degree stats).
- **Exact Manuscript Hyperparameter Alignment (`src/02_train_realgatv2_and_rewiring.py`):**
  - `RealGATv2`: 80 epochs, 3 seeds (`42, 142, 242`), `Adam(lr=1e-3, wd=1e-4)`, `batch_size=4`.
  - Neural baselines (`BaselineGCN`, `CellMLP_no_edges`): 100 epochs, 3 seeds (`47, 147, 247`).
  - `LogisticRegression`: `C in {0.01, 0.1, 1.0}` tuned via inner 3-fold stratified CV.
  - 10-replicate test-time degree-preserving Maslov–Sneppen rewiring (`10 * |E_k|` swaps) with full 10-replicate clustering and degree-preservation audit.
- **Decoupled Post-Hoc PCA Signature & 12-Fold Audit (`src/03_pca_signature_and_12fold_audit.py`):** Runs patient-level PCA group contrasts (`outer_01_final`) independently of GATv2 weights, followed by gene-agnostic dot-product sign alignment across all 12 folds.
- **Zero-Shot External Bulk Validation & Benchmarks (`src/04_external_bulk_survival_and_meta.py`):** Liu et al. (`N=121/118`), Gide et al. (`N=73`), separate non-ICB TCGA-SKCM (`N=245/166`), clinical benchmarks (Ayers IFN-γ, CYT, CD274; OS/PFS C-index & RECIST ORR AUROC), and DerSimonian–Laird + truncated HKSJ (`df=1`) ICB meta-analysis (primary `N=191` and anti-PD-1 monotherapy `N=159`).
- **TME Part–Whole & Dual Permutation Controls (`src/05_tme_part_whole_and_matched_permutations.py`):** 10 curated TME pathways (full vs. non-overlapping, BH-FDR) + both 1,000-iteration **Uniform Random** and **Clean Expression-/Variance-Matched** permutation controls (excluding all 10 signature genes).
- **Orthogonal Exploratory Context (`src/06_spatial_visium_and_depmap_crispr.py`):** 10x Visium FFPE 8-gene spatial score (Moran's I, 999 permutations + descriptive part–whole) and **melanoma-filtered** DepMap 26Q3 CRISPR paired (`N=73`) + single-gene (`GAPDH`, `FKBP1A`, exploratory `PGAM1`) analyses.
- **Zero-Fabrication Figure Generation (`src/07_generate_figures_and_tables.py`):** Generates publication-quality vector PDF + 300-DPI PNG figures strictly from real audited CSV/NPZ outputs.

## Repository Structure

```text
Melanoma-GATv2-v1.2.0/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── run_all.sh
└── src/
    ├── __init__.py
    ├── config.py
    ├── 00_download_and_verify_data.py
    ├── 01_sc_preprocessing_and_lopo_graphs.py
    ├── 02_train_realgatv2_and_rewiring.py
    ├── 03_pca_signature_and_12fold_audit.py
    ├── 04_external_bulk_survival_and_meta.py
    ├── 05_tme_part_whole_and_matched_permutations.py
    ├── 06_spatial_visium_and_depmap_crispr.py
    └── 07_generate_figures_and_tables.py
```

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

export MELANOMA_DATA_DIR=./data
export MELANOMA_OUT_DIR=./results

# Step 0: Attempt automated downloads (with graceful manual fallback if servers fail)
python3 src/00_download_and_verify_data.py --data-dir "$MELANOMA_DATA_DIR"

# Steps 1-7: Run full pipeline
bash run_all.sh
```

If you already downloaded the datasets manually, simply place them in `$MELANOMA_DATA_DIR` according to the paths printed by `00_download_and_verify_data.py --verify-only` and run `bash run_all.sh --skip-download`.
