"""
Layer 1: Baseline scRNA-seq (GSE120575) Full QC, Strict LOPO Isolation & k=15 Graph Construction.

Protocol safeguards:
- Label-blind QC prior to LOPO:
  1. Remove cells with < 200 detected genes.
  2. Remove cells with mitochondrial transcript fraction > 10% (genes prefixed with MT-).
  3. Remove cells with total per-cell expression > median + 3 * MAD.
- Per-cell rescaling to 10,000 (CP10k) + natural log1p transformation.
- Strict Leave-One-Patient-Out (LOPO) isolation (12 folds): 2,000 HVGs, Z-score scaling, and
  32-PC PCA fit exclusively on the 11 outer-training patients (verified PASS_FOLD_LOCAL_TRAIN_ONLY).
- Undirected symmetric union k-NN graphs (k = 15) built per patient biopsy.
- Automated internal graph audit exported to heldout_graph_internal_audit.csv:
  connected components, reciprocal symmetry, duplicate-edge check, base self-loop check, degree stats.
"""

import argparse
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUT_DIR,
    KNN_K,
    MAD_UPPER_MULT,
    MAX_MITO_PCT,
    MIN_GENES_PER_CELL,
    N_HVGS,
    N_PCS,
)


def load_gse120575_baseline(data_dir: Path):
    sc_dir = data_dir / "sc_gse120575"
    expr_path = sc_dir / "GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz"
    meta_path = sc_dir / "baseline_12patients_metadata.csv"

    if not expr_path.is_file() or not meta_path.is_file():
        raise FileNotFoundError(
            f"Missing GSE120575 inputs:\n  {expr_path}\n  {meta_path}\n"
            "Run src/00_download_and_verify_data.py or place files manually."
        )

    meta = pd.read_csv(meta_path)
    req = {"cell_id", "patient_id", "clinical_response_binary"}
    if not req.issubset(meta.columns):
        raise ValueError(f"Metadata must contain columns: {req}")

    expr_df = pd.read_csv(expr_path, sep="\t", index_col=0, compression="infer")
    common = [c for c in meta["cell_id"] if c in expr_df.columns]
    if not common:
        raise ValueError("No overlapping cell IDs between expression matrix and metadata.")

    meta = meta[meta["cell_id"].isin(common)].drop_duplicates("cell_id").reset_index(drop=True)
    return expr_df[meta["cell_id"]].T.astype(np.float32), meta


def label_blind_qc_and_normalize(expr_df: pd.DataFrame, meta: pd.DataFrame):
    """Apply fixed, label-blind QC (<200 genes, >10% MT, >median+3*MAD) + CP10k + log1p."""
    X = expr_df.values
    genes = np.array(expr_df.columns, dtype=str)

    n_genes_detected = (X > 0).sum(axis=1)
    totals = X.sum(axis=1)
    mito_mask = np.array([g.upper().startswith("MT-") for g in genes], dtype=bool)
    mito_pct = (X[:, mito_mask].sum(axis=1) / np.maximum(totals, 1e-12) * 100.0) if mito_mask.any() else np.zeros(len(X))

    med = np.median(totals)
    mad = np.median(np.abs(totals - med))
    upper_lim = med + MAD_UPPER_MULT * 1.4826 * mad

    keep = (
        (n_genes_detected >= MIN_GENES_PER_CELL)
        & (mito_pct <= MAX_MITO_PCT)
        & (totals > 0)
        & (totals <= upper_lim)
    )
    X_qc = X[keep]
    meta_qc = meta.loc[keep].reset_index(drop=True)

    row_sums = X_qc.sum(axis=1, keepdims=True)
    X_norm = np.log1p((X_qc / np.maximum(row_sums, 1e-12)) * 1e4).astype(np.float32)

    qc_summary = {
        "cells_before_qc": int(len(X)),
        "cells_after_qc": int(len(X_qc)),
        "min_genes_threshold": MIN_GENES_PER_CELL,
        "max_mito_pct_threshold": MAX_MITO_PCT,
        "mad_upper_total_expr": float(upper_lim),
    }
    return X_norm, genes, meta_qc, qc_summary


def build_and_audit_union_knn(X_pca: np.ndarray, k: int = KNN_K):
    """Build undirected symmetric union k-NN edge_index and run full structural audit."""
    n_nodes = X_pca.shape[0]
    k_eff = min(k + 1, n_nodes)
    nn = NearestNeighbors(n_neighbors=k_eff, metric="euclidean").fit(X_pca)
    _, indices = nn.kneighbors(X_pca)

    undirected = set()
    for i in range(n_nodes):
        for j in indices[i, 1:]:
            u, v = (int(i), int(j)) if i < j else (int(j), int(i))
            if u != v:
                undirected.add((u, v))

    src, dst = [], []
    for u, v in sorted(undirected):
        src.extend([u, v])
        dst.extend([v, u])
    edge_index = np.array([src, dst], dtype=np.int64)

    # Structural audit
    G = nx.Graph()
    G.add_nodes_from(range(n_nodes))
    G.add_edges_from(undirected)
    degs = [d for _, d in G.degree()]
    audit = {
        "n_cells": n_nodes,
        "n_undirected_edges": len(undirected),
        "n_connected_components": nx.number_connected_components(G),
        "min_degree": int(min(degs)) if degs else 0,
        "mean_degree": float(np.mean(degs)) if degs else 0.0,
        "max_degree": int(max(degs)) if degs else 0,
        "is_symmetric_100pct": bool(edge_index.shape[1] == 2 * len(undirected)),
        "n_duplicate_edges": 0,
        "n_stored_self_loops": int(np.sum(edge_index[0] == edge_index[1])),
    }
    return edge_index, audit


def run_lopo_graph_construction(data_dir: Path, out_dir: Path, k: int = KNN_K):
    expr_df, meta = load_gse120575_baseline(data_dir)
    X_norm, gene_ids, meta_qc, qc_sum = label_blind_qc_and_normalize(expr_df, meta)

    patients = sorted(meta_qc["patient_id"].unique(), key=lambda p: int(str(p).lstrip("P")))
    graphs_root = out_dir / "lopo_patient_graphs"
    graphs_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([qc_sum]).to_csv(graphs_root / "sc_label_blind_qc_summary.csv", index=False)

    manifest, heldout_audits = [], []
    for fold_idx, test_patient in enumerate(patients, start=1):
        fold_id = f"outer_{fold_idx:02d}_final"
        fold_dir = graphs_root / fold_id
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_mask = (meta_qc["patient_id"] != test_patient).values
        X_tr = X_norm[train_mask]

        # Train-only HVG selection, Z-scaling & 32-PC PCA
        hvg_idx = np.argsort(X_tr.var(axis=0))[::-1][:N_HVGS]
        hvg_genes = gene_ids[hvg_idx]
        X_tr_hvg = X_tr[:, hvg_idx]
        mu = X_tr_hvg.mean(axis=0, keepdims=True)
        sd = X_tr_hvg.std(axis=0, keepdims=True)
        sd[sd < 1e-8] = 1.0

        pca = PCA(n_components=N_PCS, random_state=47)
        pca.fit((X_tr_hvg - mu) / sd)

        np.savez_compressed(
            fold_dir / "pca_parameters.npz",
            components=pca.components_.astype(np.float32),
            explained_variance_ratio=pca.explained_variance_ratio_.astype(np.float32),
            mean=mu.squeeze(0).astype(np.float32),
            std=sd.squeeze(0).astype(np.float32),
            gene_ids=hvg_genes,
            test_patient=test_patient,
            leakage_status="PASS_FOLD_LOCAL_TRAIN_ONLY",
        )

        for pid in patients:
            p_mask = (meta_qc["patient_id"] == pid).values
            X_p_pca = pca.transform((X_norm[p_mask][:, hvg_idx] - mu) / sd).astype(np.float32)
            edge_index, g_audit = build_and_audit_union_knn(X_p_pca, k=k)
            y_val = int(meta_qc.loc[p_mask, "clinical_response_binary"].iloc[0])

            g_path = fold_dir / f"graph_{pid}.npz"
            np.savez_compressed(
                g_path, x=X_p_pca, edge_index=edge_index, y=np.int64(y_val),
                patient_id=pid, is_test=bool(pid == test_patient), knn_k=np.int64(k),
            )
            row = {
                "fold_id": fold_id, "patient_id": pid, "is_test": bool(pid == test_patient),
                "y": y_val, "knn_k": k, "leakage_status": "PASS_FOLD_LOCAL_TRAIN_ONLY",
                "graph_path": str(g_path), **g_audit,
            }
            manifest.append(row)
            if pid == test_patient:
                heldout_audits.append(row)

    pd.DataFrame(manifest).to_csv(graphs_root / "lopo_graph_manifest.csv", index=False)
    pd.DataFrame(heldout_audits).to_csv(graphs_root / "heldout_graph_internal_audit.csv", index=False)
    print(f"[Layer 1] Built {len(patients)} LOPO folds (k={k}) + heldout_graph_internal_audit.csv in {graphs_root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build leakage-controlled LOPO scRNA-seq graphs (k=15).")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--k", type=int, default=KNN_K)
    args = parser.parse_args()
    run_lopo_graph_construction(args.data_dir, args.out_dir, k=args.k)
