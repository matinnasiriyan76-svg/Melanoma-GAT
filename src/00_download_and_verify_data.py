"""
Step 0: Automated Public Data Downloader with Graceful Manual-Placement Fallback.

- Attempts to download publicly available files directly from official repositories
  (GEO, cBioPortal, 10x Genomics).
- If any remote server times out, blocks automated requests, or requires portal login/browser
  download (e.g., DepMap custom export or ENA/TCGA curated tables), this script DOES NOT crash;
  instead, it logs the exact manual download URL and target local path so the user can place
  the file manually and re-run with `--verify-only`.
"""

import argparse
from pathlib import Path

import requests

from config import DEFAULT_DATA_DIR

DATA_REGISTRY = [
    {
        "name": "GSE120575 scRNA-seq TPM Matrix (Sade-Feldman et al., 2018)",
        "rel_path": "sc_gse120575/GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz",
        "url": "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE120nnn/GSE120575/suppl/GSE120575_Sade_Feldman_melanoma_single_cells_TPM_GEO.txt.gz",
        "manual_note": "Download from NCBI GEO accession GSE120575 (Supplementary file).",
    },
    {
        "name": "GSE120575 Baseline 12-Patient Clinical Metadata",
        "rel_path": "sc_gse120575/baseline_12patients_metadata.csv",
        "url": None,
        "manual_note": "Extract the 12 pre-treatment anti-PD-1 patients from GSE120575_patient_ID_single_cells.txt.gz (columns: cell_id, patient_id, clinical_response_binary).",
    },
    {
        "name": "Liu et al. (2019) Bulk RNA-seq TPM (cBioPortal mel_dfci_2019)",
        "rel_path": "bulk_liu2019/data_mrna_seq_tpm.txt",
        "url": None,
        "manual_note": "Download mel_dfci_2019.tar.gz from https://www.cbioportal.org/study/summary?id=mel_dfci_2019 and extract data_mrna_seq_tpm.txt.",
    },
    {
        "name": "Liu et al. (2019) Clinical Patient Metadata",
        "rel_path": "bulk_liu2019/data_clinical_patient.txt",
        "url": None,
        "manual_note": "Extract data_clinical_patient.txt from mel_dfci_2019.tar.gz (cBioPortal).",
    },
    {
        "name": "Gide et al. (2019) Normalized Bulk RNA-seq Counts",
        "rel_path": "bulk_gide2019/cancercell_normalized_counts_genenames.txt",
        "url": None,
        "manual_note": "Obtain from ENA PRJEB23709 / Gide et al. (Cancer Cell 2019) supplementary expression table.",
    },
    {
        "name": "Gide et al. (2019) Clinical Metadata",
        "rel_path": "bulk_gide2019/clinical_metadata.csv",
        "url": None,
        "manual_note": "Obtain from Gide et al. (Cancer Cell 2019) Table S1 (pre-treatment N=73 biopsies).",
    },
    {
        "name": "TCGA-SKCM Bulk RNA-seq Expression",
        "rel_path": "bulk_tcga_skcm/tcga_skcm_expression.csv",
        "url": None,
        "manual_note": "Download from GDC / cBioPortal (skcm_tcga_pan_can_atlas_2018).",
    },
    {
        "name": "TCGA-SKCM Clinical Survival Metadata",
        "rel_path": "bulk_tcga_skcm/tcga_skcm_clinical.csv",
        "url": None,
        "manual_note": "Download from GDC / cBioPortal (skcm_tcga_pan_can_atlas_2018).",
    },
    {
        "name": "10x Genomics Visium FFPE Human Cutaneous Melanoma (H5 Matrix)",
        "rel_path": "spatial_visium/CytAssist_FFPE_Human_Skin_Melanoma_filtered_feature_bc_matrix.h5",
        "url": "https://cf.10xgenomics.com/samples/spatial-exp/2.0.0/CytAssist_FFPE_Human_Skin_Melanoma/CytAssist_FFPE_Human_Skin_Melanoma_filtered_feature_bc_matrix.h5",
        "manual_note": "Download from 10x Genomics Public Datasets (CytAssist FFPE Human Skin Melanoma, Space Ranger v2.0.0).",
    },
    {
        "name": "10x Genomics Visium FFPE Tissue Positions",
        "rel_path": "spatial_visium/tissue_positions.csv",
        "url": None,
        "manual_note": "Extract spatial/tissue_positions.csv from the 10x Genomics Visium FFPE spatial archive.",
    },
    {
        "name": "DepMap Public 26Q3 CRISPR Chronos Gene Effects",
        "rel_path": "depmap_26q3/DepMap_Custom_10Genes_Chronos.csv",
        "url": None,
        "manual_note": "Export CRISPRGeneEffect (Chronos) + Model lineage annotations for the 10 signature genes from https://depmap.org/portal/.",
    },
]


def try_download(url: str, dest: Path, timeout: int = 30) -> bool:
    """Attempt streaming HTTP download; return False cleanly on any network/server error."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=timeout) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
        tmp.replace(dest)
        return True
    except Exception as exc:
        if tmp.exists():
            tmp.unlink()
        print(f"  [!] Automatic download failed ({exc}). Please place this file manually.")
        return False


def download_and_verify(data_dir: Path, verify_only: bool = False):
    print(f"=== Data Acquisition & Verification (DATA_DIR = {data_dir.resolve()}) ===\n")
    missing = []

    for item in DATA_REGISTRY:
        target = data_dir / item["rel_path"]
        target.parent.mkdir(parents=True, exist_ok=True)

        if target.is_file() and target.stat().st_size > 0:
            print(f"[OK] Present: {item['rel_path']}")
            continue

        if not verify_only and item["url"]:
            print(f"[DL] Attempting download: {item['name']} ...")
            if try_download(item["url"], target):
                print(f"[OK] Downloaded: {item['rel_path']}")
                continue

        missing.append((item, target))

    print("\n=== Verification Summary ===")
    if not missing:
        print("All 11 required data files are present and verified. Ready to run steps 01-07.")
    else:
        print(f"{len(missing)} file(s) require manual placement due to portal/server restrictions:")
        for item, target in missing:
            print(f"  - Target : {target}")
            print(f"    Source : {item['manual_note']}")
        print("\nOnce placed manually in the paths above, re-run with: bash run_all.sh --skip-download")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download public datasets with graceful manual fallback.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--verify-only", action="store_true", help="Skip network downloads and only verify local files.")
    args = parser.parse_args()
    download_and_verify(args.data_dir, verify_only=args.verify_only)
