"""Step 1B: Extract and cache exact 4-cohort multimodal features (EHR + CNN_3D MRI + BIO),
raw non-label clinical tables (for Graph Agent), and exact baseline split/identity metadata.
Guarantees 100% alignment with DemRKG-model / PrimeKGL evaluation protocol.
"""
from __future__ import annotations

import csv
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("CLINICALKG_PROJECT_ROOT", "./data/raw"))
BASELINE_REPO = Path(os.environ.get("CLINICALKG_BASELINE_REPO", "./data/external/DemRKG-model"))
OUT_DIR = PROJECT_ROOT / "data" / "processed" / "cohort_cache"
OUT_DIR.mkdir(parents=True, exist_ok=True)

if str(BASELINE_REPO) not in sys.path:
    sys.path.insert(0, str(BASELINE_REPO))

os.environ["CLINICALKG_PROJECT_ROOT"] = str(DATA_ROOT)

from clinicalKG.run.common.experiment_split import (
    cohort_frame,
    original_record_indices,
)
from clinicalKG.run.common.kg_ablation import sample_identity, seed_everything


def center_crop_3d(tensor: torch.Tensor, size=(64, 64, 64)) -> torch.Tensor:
    d, h, w = tensor.shape
    td, th, tw = size
    sd = max(0, (d - td) // 2)
    sh = max(0, (h - th) // 2)
    sw = max(0, (w - tw) // 2)
    cropped = tensor[sd : sd + td, sh : sh + th, sw : sw + tw]
    if cropped.shape != size:
        out = torch.zeros(size, dtype=tensor.dtype)
        cd, ch, cw = cropped.shape
        out[:cd, :ch, :cw] = cropped
        return out
    return cropped


class NiiFileListDataset(Dataset):
    def __init__(self, file_paths: list[str]):
        self.file_paths = file_paths

    def __len__(self) -> int:
        return len(self.file_paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        img = nib.load(self.file_paths[idx])
        data = img.get_fdata()
        t = torch.from_numpy(np.asarray(data, dtype=np.float32))
        if t.ndim == 4:
            t = t[..., 0]
        return center_crop_3d(t, (64, 64, 64)).unsqueeze(0)


class CNN_3D(nn.Module):
    """Exact copy of DemRKG-model CNN_3D for 100% identical MRI feature extraction."""

    def __init__(self, num_class: int = 64):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),
            nn.Conv3d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(kernel_size=2, stride=2),
        )
        self.classifier = nn.Sequential(
            nn.Linear(32 * 16 * 16 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, num_class),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


COHORT_SPECS = {
    "PPMI": {
        "groups": [
            ("PD1.csv", "PD", "PD", 0, 120),
            ("control.csv", "Control", "Control", 1, None),
            ("prodromal.csv", "Prodromal", "Prodromal", 3, None),
            ("swedd.csv", "SWEDD", "SWEDD", 2, None),
        ],
        "filename_col_idx": 1,
        "ehr_cols": [4, 5, 82, 83],
        "bio_cols": list(range(12, 45)) + [78, 79, 80, 84],
        "replace_dict": {
            "F": "0", "M": "1", "Normal": "0", "Slight": "1", "Mild": "2",
            "Moderate": "3", "Severe": "4", "T1-anatomical": "1", "Processed": "1",
            "BL": "0", "V04": "1", "V06": "2", "V08": "4", "V10": "5",
            "NiFTI": "1", "": "0", "No": "0", "Yes": "1",
            "Stage 0": "0", "Stage 1": "1", "Stage 2": "2", "Stage 3": "3", "Stage 4": "4",
            "On": "1", "Off": "0",
        },
        "nan_to_zero": True,
        "num_classes": 4,
    },
    "AIBL": {
        "groups": [
            ("AD.csv", "AD", "AD", 2, None),
            ("MCI.csv", "MCI", "MCI", 1, None),
            ("NC.csv", "NC", "NC", 0, None),
        ],
        "filename_col_idx": 1,
        "ehr_cols": [3, 4],
        "bio_cols": [5, 18, 19, 20, 21],
        "replace_dict": {
            "female": "0", "male": "1", "whi": "0", "blk": "1", "": "0",
            "no": "0", "yes": "1", "ans": "2", "haw": "3", "ind": "4", "bl": "1",
        },
        "nan_to_zero": False,
        "num_classes": 3,
    },
    "ADNI": {
        "groups": [
            ("AD.csv", "ad_nii_KG", "AD", 2, None),
            ("mci.csv", "NC_nii_KG", "MCI", 1, None),
            ("normal.csv", "normal_nii_kg", "NC", 0, None),
        ],
        "filename_col_idx": 1,
        "ehr_cols": [2, 3, 4, 5, 6, 57, 58, 59, 60, 61, 62, 63, 64, 65],
        "bio_cols": [7, 20, 21, 22, 66, 67] + list(range(24, 57)),
        "replace_dict": {
            "female": "0", "male": "1", "whi": "0", "blk": "1", "": "0", "ind": "3", "ans": "4",
        },
        "nan_to_zero": False,
        "num_classes": 3,
    },
    "NACC": {
        "groups": [
            ("NACC_ad.csv", "NACC_nii_ad", "AD", 2, None),
            ("NACC_mci.csv", "NACC_mci", "MCI", 1, None),
            ("NACC_normal.csv", "NACC_nii_no", "NC", 0, None),
        ],
        "filename_col_idx": 1,
        "ehr_cols": [3, 4, 5, 6, 7] + list(range(60, 108)),
        "bio_cols": [8] + list(range(18, 60)),
        "replace_dict": {
            "female": "0", "male": "1", "whi": "0", "blk": "1", "": "0",
            "ind": "3", "ans": "4", "no": "0", "yes": "1", "haw": "3",
        },
        "nan_to_zero": True,
        "num_classes": 3,
    },
}


def preprocess_rows(rows: list[list[str]], replace_dict: dict[str, str], target_cols: list[int], nan_to_zero: bool) -> np.ndarray:
    out = []
    for row in rows:
        extracted = [replace_dict.get(row[idx], row[idx]) for idx in target_cols]
        nums = []
        for item in extracted:
            try:
                val = float(item)
                if math.isnan(val):
                    val = 0.0 if nan_to_zero else np.nan
            except ValueError:
                val = 0.0 if nan_to_zero else np.nan
            nums.append(val)
        out.append(nums)
    return np.asarray(out, dtype=np.float32)


def extract_mri(file_paths: list[str], cnn: nn.Module, device: torch.device, batch_size: int = 16, desc: str = "") -> np.ndarray:
    ds = NiiFileListDataset(file_paths)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats = []
    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False):
            out = cnn(batch.to(device))
            feats.append(out.detach().cpu().numpy())
    return np.concatenate(feats, axis=0).astype(np.float32)


def process_cohort(dataset: str, device: torch.device, force: bool = False) -> None:
    out_npz = OUT_DIR / f"{dataset}_multimodal.npz"
    out_meta = OUT_DIR / f"{dataset}_clinical_records.json"
    if out_npz.is_file() and out_meta.is_file() and not force:
        print(f"[{dataset}] Already cached -> {out_npz}", flush=True)
        return

    t0 = time.time()
    spec = COHORT_SPECS[dataset]
    ds_dir = DATA_ROOT / dataset

    # Initialize exact CNN_3D with seed 2026
    seed_everything(2026)
    cnn = CNN_3D(num_class=64).to(device)
    cnn.eval()

    all_ehr, all_mri, all_bio, all_y = [], [], [], []
    frames_for_id, cohort_names_for_id = [], []
    raw_clinical_records = []
    header_cols: list[str] = []

    for csv_name, mri_folder, group_name, label, max_rows in spec["groups"]:
        csv_path = ds_dir / csv_name
        df_raw = pd.read_csv(csv_path)
        if max_rows is not None:
            df_raw = df_raw.iloc[:max_rows].copy()
        frames_for_id.append(df_raw)
        cohort_names_for_id.append(group_name)

        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.reader(f)
            header_cols = next(reader)
            rows = list(reader)
        if max_rows is not None:
            rows = rows[:max_rows]

        ehr = preprocess_rows(rows, spec["replace_dict"], spec["ehr_cols"], spec["nan_to_zero"])
        bio = preprocess_rows(rows, spec["replace_dict"], spec["bio_cols"], spec["nan_to_zero"])

        fn_idx = spec["filename_col_idx"]
        file_paths = [str(ds_dir / mri_folder / str(r[fn_idx]).strip()) for r in rows]
        missing = [p for p in file_paths if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError(f"[{dataset}/{group_name}] Missing {len(missing)} MRI files, e.g. {missing[0]}")

        mri = extract_mri(file_paths, cnn, device, batch_size=16, desc=f"{dataset}/{group_name}")

        all_ehr.append(ehr)
        all_mri.append(mri)
        all_bio.append(bio)
        all_y.append(np.full(len(rows), label, dtype=np.int64))

        # Store ONLY strictly non-label clinical columns (ehr_cols + bio_cols) + filename
        allowed_cols = spec["ehr_cols"] + spec["bio_cols"]
        for r in rows:
            rec = {"filename": str(r[fn_idx]).strip(), "ehr": {}, "bio": {}}
            for idx in spec["ehr_cols"]:
                rec["ehr"][header_cols[idx]] = r[idx]
            for idx in spec["bio_cols"]:
                rec["bio"][header_cols[idx]] = r[idx]
            raw_clinical_records.append(rec)

    X_ehr = np.concatenate(all_ehr, axis=0)
    X_mri = np.concatenate(all_mri, axis=0)
    X_bio = np.concatenate(all_bio, axis=0)
    X_raw = np.concatenate([X_ehr, X_mri, X_bio], axis=1).astype(np.float32)
    y = np.concatenate(all_y, axis=0)

    record_ids, patient_ids = sample_identity(frames_for_id, cohort_names_for_id, dataset=dataset)
    assert len(record_ids) == len(y) == len(raw_clinical_records)

    # Verify exact split alignment with baseline experiment_split.py
    cf = cohort_frame(dataset)
    assert len(cf) == len(y), f"Row count mismatch: {len(cf)} vs {len(y)}"
    assert np.array_equal(cf["_label"].to_numpy(), y), f"Label order mismatch in {dataset}"
    train_idx, val_idx, test_idx = original_record_indices(y)

    # Fit imputer & scaler STRICTLY on Train only (zero leakage)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train = scaler.fit_transform(imputer.fit_transform(X_raw[train_idx])).astype(np.float32)
    X_val = scaler.transform(imputer.transform(X_raw[val_idx])).astype(np.float32)
    X_test = scaler.transform(imputer.transform(X_raw[test_idx])).astype(np.float32)

    # Also build full transformed array for convenience (using train-fitted params)
    X_scaled = scaler.transform(imputer.transform(X_raw)).astype(np.float32)

    # Attach record_id, patient_id, split (NO label!) to clinical records JSON
    split_arr = np.full(len(y), "", dtype=object)
    split_arr[train_idx] = "Train"
    split_arr[val_idx] = "Val"
    split_arr[test_idx] = "Test"
    for i, rec in enumerate(raw_clinical_records):
        rec["index"] = i
        rec["record_id"] = str(record_ids[i])
        rec["patient_id"] = str(patient_ids[i])
        rec["split"] = str(split_arr[i])

    np.savez_compressed(
        out_npz,
        X_raw=X_raw,
        X_scaled=X_scaled,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y=y,
        train_idx=train_idx,
        val_idx=val_idx,
        test_idx=test_idx,
        record_ids=record_ids,
        patient_ids=patient_ids,
        ehr_dim=np.int64(X_ehr.shape[1]),
        img_dim=np.int64(X_mri.shape[1]),
        bio_dim=np.int64(X_bio.shape[1]),
        num_classes=np.int64(spec["num_classes"]),
    )
    out_meta.write_text(json.dumps(raw_clinical_records, ensure_ascii=False), encoding="utf-8")

    # Verify against saved Task 4 baseline validation CSV
    baseline_val_csv = Path(os.environ.get("CLINICALKG_BASELINE_ANALYSIS", "./data/external/DemRKG-model/clinicalKG/analysis")) / f"{dataset}_seeds_11-23-37-51-67_DementiaHKG_seed_11.csv"
    if baseline_val_csv.is_file():
        bdf = pd.read_csv(baseline_val_csv)
        assert list(bdf["record_id"]) == [str(x) for x in record_ids[val_idx]], f"{dataset} val record_ids mismatch!"
        assert list(bdf["y_true"]) == [int(x) for x in y[val_idx]], f"{dataset} val labels mismatch!"
        print(f"  [VERIFIED] 100% exact val record_id & label match with Task 4 baseline ({len(val_idx)} val rows)", flush=True)

    del cnn
    torch.cuda.empty_cache()
    gc.collect()
    dt = time.time() - t0
    print(
        f"[{dataset}] Cached in {dt:.1f}s | N={len(y)} (Train={len(train_idx)}, Val={len(val_idx)}, Test={len(test_idx)}) "
        f"| dims=({X_ehr.shape[1]}, {X_mri.shape[1]}, {X_bio.shape[1]}) -> {out_npz.name}",
        flush=True,
    )


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Caching 4-cohort multimodal tensors on device={device}", flush=True)
    for ds in ("PPMI", "AIBL", "ADNI", "NACC"):
        process_cohort(ds, device)
    print("[ALL COHORTS CACHED SUCCESSFULLY]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
