# ==============================================================================
# ASV-UNet Reproducible Evaluation Pipeline (v2.1)
# ==============================================================================

import os
import sys
import json
import time
import heapq
import math
import shutil
import hashlib
import random
import platform
import warnings
import itertools
import importlib.metadata
from pathlib import Path

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import ndimage, stats
from scipy.optimize import linear_sum_assignment
from skimage.segmentation import watershed as sk_watershed

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, Subset

# ==============================================================================
# 0. CENTRAL CONFIGURATION (SINGLE SOURCE OF TRUTH -> config.json)
# ==============================================================================
CONFIG = {
    "EXPERIMENT_ID": "ASV_UNet_BSPC_v2_1",
    "SEED": 42,
    "IMG_SIZE": 256,
    "INTENDED_SPLIT": {"train": 0.70, "val": 0.15, "test": 0.15},

    # --- Paths (adjust to your local or Google Drive directory structure) ---
    "IMG_DIR": "/content/drive/MyDrive/papsmear_2026/images",
    "MASK_DIR": "/content/drive/MyDrive/papsmear_2026/masks",                # binary semantic GT
    "INST_MASK_DIR": "/content/drive/MyDrive/papsmear_2026/inst_masks",      # OPTIONAL: expert int32/png instance GT
    "DEBRIS_MASK_DIR": "/content/drive/MyDrive/papsmear_2026/debris_masks",  # OPTIONAL: independent debris GT
    "STRATA_CSV": "/content/drive/MyDrive/papsmear_2026/metadata.csv",       # OPTIONAL: stem,slide_id,patient_id,stain_group,illum_group
    "EXTERNAL_PREDS_DIR": "/content/drive/MyDrive/papsmear_2026/external_preds",  # OPTIONAL: {model_name}/{stem}.npy
    "OUTPUT_DIR": "/content/drive/MyDrive/papsmear_2026/reproduction_bundle_v2",

    # --- Selective Resume / Evaluation Settings ---
    # Keep RETRAIN_MODELS empty [] to load released checkpoints for evaluation only.
    "FORCE_RETRAIN": False,
    "RETRAIN_MODELS": [],
    "BACKUP_OLD_BEFORE_RETRAIN": True,
    "SAVE_PRED_MASKS": True,

    # --- Fallback Synthetic GT Option (used only if INST_MASK_DIR is empty) ---
    # False = consistent global EDT threshold (0.30 * max_dist);
    # True  = use peak_local_max to separate touching small/overlapping cells.
    "SYNTH_GT_USE_LOCAL_MAX": False,
    "SYNTH_GT_MIN_DISTANCE": 8,

    # --- Stage 1: ACIP Preprocessing ---
    "ACIP_CLAHE_CLIP": 2.0,
    "ACIP_CLAHE_GRID": [8, 8],
    "ACIP_USE_GAUSSIAN_NORM": False,   # False matches Fig. 1 and released checkpoints (no Gaussian blur)
    "ACIP_GAUSSIAN_KSIZE": 51,         # used only if ACIP_USE_GAUSSIAN_NORM=True
    "ACIP_GAUSSIAN_SIGMA": 15.0,

    # --- Stage 2: Training Schedule ---
    "EPOCHS": 50,
    "BATCH_SIZE": 4,
    "LR": 1e-3,
    "WEIGHT_DECAY": 0.0,
    "NUM_WORKERS": 0,                  # 0 ensures deterministic DataLoader behavior
    "LOSS_BCE_WEIGHT": 0.5,
    "LOSS_DICE_WEIGHT": 0.5,
    "LOG_EVERY_EPOCHS": 5,

    # --- CGAM / 3rd-Class Target Mode ---
    # 'edge_halo'          : 1-px outer halo (3x3 dilation \ GT)
    # 'error_pseudo_label' : single-pass train-only FP map from binary baseline
    # 'independent_debris' : requires complete DEBRIS_MASK_DIR
    "CGAM_TARGET_MODE": "edge_halo",
    "CGAM_CLASS_WEIGHTS": [1.0, 1.0, 5.0],
    "CGAM_MIN_COMP_AREA_STAGE": 15,

    # --- Stage 3: Semantic Fusion & Geodesic Voronoi (tuned on validation set only) ---
    "TUNE_ON_VAL": True,
    "FUSION_DEFAULTS": {
        "t_res_hi": 0.49,
        "t_res_lo": 0.38,
        "t_cell_edge": 0.35,
        "t_art_edge": 0.10,
        "t_raw_hi": 0.49,
        "t_cell_raw": 0.40,
        "t_art_gate": 0.70,
        "t_cell_gate": 0.20,
        "min_comp_area": 5,
    },
    "VAL_TUNE_GRID": {
        "tau_seed": [0.18, 0.22, 0.30, 0.38],
        "geodesic_alpha": [0.5, 1.0, 2.0],
        "min_seed_area": [2, 5],
    },
    "GEODESIC_EPS": 1e-3,
    "SEED_FALLBACK_SINGLE": True,

    # --- Evaluation Definitions ---
    "BOUNDARY_BAND_RADIUS_PX": 2,
    "BOUNDARY_INCLUDE_INTERFACES": True,
    "INST_IOU_THRESH": 0.50,
    "BOOTSTRAP_N": 10000,
    "BOOTSTRAP_ALPHA": 0.05,

    # --- Cellpose Benchmark ---
    "RUN_CELLPOSE": True,
    "CELLPOSE_VAL_GRID": {
        "diameter": [None, 30.0, 50.0, 75.0],
        "flow_threshold": [0.2, 0.4],
        "cellprob_threshold": [-1.0, 0.0],
    },
    "CELLPOSE3_TRY_RESTORE": True,
}

# Mount Google Drive before creating OUTPUT_DIR when running on Google Colab
uses_drive = any(
    str(CONFIG[k]).startswith("/content/drive")
    for k in ("IMG_DIR", "MASK_DIR", "OUTPUT_DIR")
)
if uses_drive and not os.path.exists("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print(f"[WARNING] Failed to auto-mount Google Drive: {e}", flush=True)

OUT = Path(CONFIG["OUTPUT_DIR"])
CKPT_DIR = OUT / "checkpoints"
BACKUP_DIR = OUT / "checkpoints_backup_before_fix"
PRED_DIR = OUT / "predictions"
FIG_DIR = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)
if CONFIG["SAVE_PRED_MASKS"]:
    PRED_DIR.mkdir(parents=True, exist_ok=True)


def seed_everything(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_init_fn(worker_id: int):
    s = CONFIG["SEED"] + worker_id
    np.random.seed(s)
    random.seed(s)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "NOT_INSTALLED"


def json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def maybe_backup_checkpoint(ckpt_path: Path, cfg: dict):
    if cfg.get("BACKUP_OLD_BEFORE_RETRAIN", True) and ckpt_path.exists():
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        dst = BACKUP_DIR / ckpt_path.name
        if not dst.exists():
            shutil.copy2(ckpt_path, dst)
            print(f"[BACKUP] Saved copy of old {ckpt_path.name} -> {dst}", flush=True)


def should_retrain(model_name: str, ckpt_path: Path, cfg: dict) -> bool:
    if cfg.get("FORCE_RETRAIN", False):
        return True
    if model_name in cfg.get("RETRAIN_MODELS", []):
        return True
    if not ckpt_path.exists():
        return True
    return False


seed_everything(CONFIG["SEED"])
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Device: {DEVICE} | Seed: {CONFIG['SEED']} | Output: {OUT}", flush=True)

# ==============================================================================
# 1. PREPROCESSING & DATASET (SUPPORTS TRUE INST, DEBRIS, & SLIDE METADATA)
# ==============================================================================
def apply_acip(image_rgb_u8: np.ndarray, cfg: dict) -> np.ndarray:
    """CIELAB L*-channel CLAHE (+ optional mean-scaled Gaussian illumination division)."""
    lab = cv2.cvtColor(image_rgb_u8, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=float(cfg["ACIP_CLAHE_CLIP"]),
        tileGridSize=tuple(cfg["ACIP_CLAHE_GRID"]),
    )
    l_cl = clahe.apply(l_ch)
    rgb = cv2.cvtColor(cv2.merge((l_cl, a_ch, b_ch)), cv2.COLOR_LAB2RGB)
    rgb_f = rgb.astype(np.float32) / 255.0

    if cfg["ACIP_USE_GAUSSIAN_NORM"]:
        k = int(cfg["ACIP_GAUSSIAN_KSIZE"])
        if k % 2 == 0:
            k += 1
        sig = float(cfg["ACIP_GAUSSIAN_SIGMA"])
        illum = cv2.GaussianBlur(
            rgb_f, (k, k), sigmaX=sig, sigmaY=sig, borderType=cv2.BORDER_REFLECT_101
        )
        mean_l = float(np.mean(illum)) + 1e-6
        rgb_f = np.clip((rgb_f / (illum + 1e-6)) * mean_l, 0.0, 1.0)
    return rgb_f


def collect_file_map(folder: str, exts=(".png", ".jpg", ".jpeg", ".tif", ".tiff", ".npy")) -> dict:
    p = Path(folder)
    if not folder or not p.exists():
        return {}
    out = {}
    for f in sorted(p.iterdir()):
        if f.is_file() and f.suffix.lower() in exts:
            out[f.stem] = str(f)
    return out


def load_instance_array(path: str, target_size: tuple) -> np.ndarray:
    if path.lower().endswith(".npy"):
        arr = np.load(path)
        if np.issubdtype(arr.dtype, np.floating):
            raise ValueError(f"Instance mask .npy must be integer/bool dtype, got {arr.dtype}: {path}")
        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8)
    else:
        arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise FileNotFoundError(f"Failed to read instance mask: {path}")
        if arr.ndim == 3:
            rgb = arr.reshape(-1, 3)
            flat = np.zeros(len(rgb), dtype=np.int32)
            nonzero = np.any(rgb > 0, axis=1)
            if np.any(nonzero):
                _, inv = np.unique(rgb[nonzero], axis=0, return_inverse=True)
                flat[nonzero] = inv + 1
            arr = flat.reshape(arr.shape[:2])
    arr = cv2.resize(arr.astype(np.int32), target_size, interpolation=cv2.INTER_NEAREST)
    uniq = [u for u in np.unique(arr) if u > 0]
    out = np.zeros_like(arr, dtype=np.int32)
    for new_id, u in enumerate(uniq, start=1):
        out[arr == u] = new_id
    return out


def build_synthetic_gt_instances_fixed(
    gt_bin: np.ndarray, use_local_max: bool = False, min_distance: int = 8
) -> np.ndarray:
    """
    FALLBACK ONLY when expert instance masks are unavailable.
    Preserves isolated small cells via connected-component rescue.
    Note: when use_local_max=False, touching small cells or two equally sized
    overlapping cells may remain merged under the global 0.30 * max_dist threshold.
    """
    gt_u8 = (gt_bin > 0).astype(np.uint8)
    if gt_u8.sum() == 0:
        return np.zeros_like(gt_u8, dtype=np.int32)
    dist = ndimage.distance_transform_edt(gt_u8)
    if dist.max() <= 0:
        return gt_u8.astype(np.int32)

    if use_local_max:
        from skimage.feature import peak_local_max
        coords = peak_local_max(dist, min_distance=int(min_distance), labels=gt_u8)
        markers = np.zeros_like(gt_u8, dtype=np.int32)
        for i, (r, c) in enumerate(coords, start=1):
            markers[r, c] = i
        if markers.max() == 0:
            _, cc = cv2.connectedComponents(gt_u8, connectivity=8)
            return cc.astype(np.int32)
    else:
        core = ((dist > 0.30 * dist.max()) & (gt_u8 == 1)).astype(np.uint8)
        n_c, markers = cv2.connectedComponents(core, connectivity=8)
        if n_c <= 2:
            _, cc = cv2.connectedComponents(gt_u8, connectivity=8)
            return cc.astype(np.int32)

    inst = sk_watershed(-dist, markers=markers, mask=(gt_u8 == 1), connectivity=2).astype(np.int32)
    unassigned = (gt_u8 == 1) & (inst == 0)
    if np.any(unassigned):
        n_ex, ex_cc = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=8)
        base_id = int(inst.max())
        for eid in range(1, n_ex):
            inst[ex_cc == eid] = base_id + eid
    return inst


class PapSmearRebuttalDataset(Dataset):
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.target_size = (int(cfg["IMG_SIZE"]), int(cfg["IMG_SIZE"]))
        img_map = collect_file_map(cfg["IMG_DIR"], (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        mask_map = collect_file_map(cfg["MASK_DIR"], (".png", ".jpg", ".jpeg", ".tif", ".tiff"))
        self.inst_map = collect_file_map(cfg["INST_MASK_DIR"])
        self.debris_map = collect_file_map(cfg["DEBRIS_MASK_DIR"], (".png", ".jpg", ".jpeg", ".tif", ".tiff"))

        common_stems = sorted(set(img_map.keys()) & set(mask_map.keys()))
        if not common_stems:
            raise RuntimeError(f"No matched image/mask stems in {cfg['IMG_DIR']} and {cfg['MASK_DIR']}")

        self.stems = common_stems
        self.img_paths = [img_map[s] for s in common_stems]
        self.mask_paths = [mask_map[s] for s in common_stems]
        self.has_real_inst = len(self.inst_map) > 0 and all(s in self.inst_map for s in common_stems)
        self.has_debris = len(self.debris_map) > 0 and all(s in self.debris_map for s in common_stems)

        if not self.has_real_inst:
            print("[WARNING] Real instance masks NOT found for all images in INST_MASK_DIR.", flush=True)
            print("          Using FIXED synthetic EDT-watershed fallback — MUST be flagged in manuscript!", flush=True)
        else:
            print(f"[INFO] Loaded expert instance masks for all {len(self.stems)} images.", flush=True)

        if self.has_debris:
            print(f"[INFO] Loaded independent debris masks for all {len(self.stems)} images.", flush=True)
        else:
            print("[INFO] No independent debris masks detected (DEBRIS_MASK_DIR).", flush=True)

        self.meta_df = pd.DataFrame({"stem": self.stems})
        strata_p = Path(cfg["STRATA_CSV"])
        if cfg["STRATA_CSV"] and strata_p.exists():
            ext_meta = pd.read_csv(strata_p)
            if "stem" not in ext_meta.columns:
                raise ValueError(f"STRATA_CSV must contain a 'stem' column: {strata_p}")
            ext_meta["stem"] = ext_meta["stem"].astype(str)
            if ext_meta["stem"].duplicated().any():
                dups = ext_meta.loc[ext_meta["stem"].duplicated(), "stem"].tolist()[:5]
                raise ValueError(f"Duplicate 'stem' detected in metadata CSV {strata_p}: {dups}")
            self.meta_df = self.meta_df.merge(ext_meta, on="stem", how="left", validate="one_to_one")
            assert len(self.meta_df) == len(self.stems), "Metadata merge changed dataset length!"
            print(f"[INFO] Loaded metadata CSV columns: {list(ext_meta.columns)}", flush=True)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, idx: int):
        stem = self.stems[idx]
        bgr = cv2.imread(self.img_paths[idx], cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Failed to read image: {self.img_paths[idx]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, self.target_size, interpolation=cv2.INTER_LINEAR)

        mask = cv2.imread(self.mask_paths[idx], cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Failed to read mask: {self.mask_paths[idx]}")
        mask = cv2.resize(mask, self.target_size, interpolation=cv2.INTER_NEAREST)
        mask_bin = (mask > 0).astype(np.uint8)

        raw_f = rgb.astype(np.float32) / 255.0
        acip_f = apply_acip(rgb, self.cfg)

        if self.has_real_inst:
            gt_inst = load_instance_array(self.inst_map[stem], self.target_size)
        else:
            gt_inst = build_synthetic_gt_instances_fixed(
                mask_bin,
                use_local_max=bool(self.cfg.get("SYNTH_GT_USE_LOCAL_MAX", False)),
                min_distance=int(self.cfg.get("SYNTH_GT_MIN_DISTANCE", 8)),
            )

        if self.has_debris:
            deb = cv2.imread(self.debris_map[stem], cv2.IMREAD_GRAYSCALE)
            if deb is None:
                raise FileNotFoundError(f"Failed to read debris mask: {self.debris_map[stem]}")
            deb = cv2.resize(deb, self.target_size, interpolation=cv2.INTER_NEAREST)
            debris_bin = (deb > 0).astype(np.uint8)
        else:
            debris_bin = np.zeros_like(mask_bin, dtype=np.uint8)

        x_raw = torch.from_numpy(np.transpose(raw_f, (2, 0, 1)).astype(np.float32))
        x_acip = torch.from_numpy(np.transpose(acip_f, (2, 0, 1)).astype(np.float32))
        y_bin = torch.from_numpy(mask_bin[None, ...].astype(np.float32))
        y_inst = torch.from_numpy(gt_inst.astype(np.int32))
        y_deb = torch.from_numpy(debris_bin.astype(np.uint8))
        return {
            "idx": idx,
            "stem": stem,
            "x_raw": x_raw,
            "x_acip": x_acip,
            "y_bin": y_bin,
            "y_inst": y_inst,
            "y_debris": y_deb,
        }


def make_splits(dataset: PapSmearRebuttalDataset, cfg: dict):
    """
    Uses patient_id / slide_id group-disjoint split when available and complete (>=6 groups).
    Otherwise falls back to a deterministic image-level split with a warning.
    """
    n = len(dataset)
    rng = np.random.RandomState(cfg["SEED"])
    meta = dataset.meta_df.copy()

    group_col = None
    for cand in ("patient_id", "slide_id"):
        if cand in meta.columns and meta[cand].notna().all() and meta[cand].nunique() >= 6:
            group_col = cand
            break

    if group_col is not None:
        groups = meta[group_col].astype(str).values
        uniq_g = np.array(sorted(np.unique(groups)))
        rng.shuffle(uniq_g)
        n_tr_g = max(1, int(round(cfg["INTENDED_SPLIT"]["train"] * len(uniq_g))))
        n_va_g = max(1, int(round(cfg["INTENDED_SPLIT"]["val"] * len(uniq_g))))
        if n_tr_g + n_va_g >= len(uniq_g):
            overflow = n_tr_g + n_va_g - (len(uniq_g) - 1)
            if n_tr_g - overflow >= 1:
                n_tr_g -= overflow
            else:
                n_va_g = max(1, len(uniq_g) - n_tr_g - 1)
        g_tr = set(uniq_g[:n_tr_g])
        g_va = set(uniq_g[n_tr_g:n_tr_g + n_va_g])
        g_te = set(uniq_g[n_tr_g + n_va_g:])
        assert not (g_tr & g_va) and not (g_tr & g_te) and not (g_va & g_te)
        assert len(g_tr) >= 1 and len(g_va) >= 1 and len(g_te) >= 1, "Empty group split!"

        idx_tr = [i for i, g in enumerate(groups) if g in g_tr]
        idx_va = [i for i, g in enumerate(groups) if g in g_va]
        idx_te = [i for i, g in enumerate(groups) if g in g_te]
        split_unit = group_col
        print(
            f"[INFO] Group-disjoint split by '{group_col}': "
            f"groups=({len(g_tr)}/{len(g_va)}/{len(g_te)}), "
            f"images=({len(idx_tr)}/{len(idx_va)}/{len(idx_te)})",
            flush=True,
        )
    else:
        perm = rng.permutation(n).tolist()
        n_tr = int(cfg["INTENDED_SPLIT"]["train"] * n)
        n_va = int(cfg["INTENDED_SPLIT"]["val"] * n)
        idx_tr = sorted(perm[:n_tr])
        idx_va = sorted(perm[n_tr:n_tr + n_va])
        idx_te = sorted(perm[n_tr + n_va:])
        split_unit = "image"
        print("[WARNING] No slide_id/patient_id metadata found (>=6 groups); using image-level split.", flush=True)

    assert len(idx_tr) > 0 and len(idx_va) > 0 and len(idx_te) > 0, "Empty train/val/test split!"

    split_labels = [""] * n
    for i in idx_tr:
        split_labels[i] = "train"
    for i in idx_va:
        split_labels[i] = "val"
    for i in idx_te:
        split_labels[i] = "test"

    manifest = meta.copy()
    manifest["split"] = split_labels
    manifest["split_unit"] = split_unit
    manifest.to_csv(OUT / "split_manifest.csv", index=False)

    actual_pct = {
        "train": [len(idx_tr), round(100.0 * len(idx_tr) / n, 2)],
        "val": [len(idx_va), round(100.0 * len(idx_va) / n, 2)],
        "test": [len(idx_te), round(100.0 * len(idx_te) / n, 2)],
    }
    print(f"[INFO] Actual split counts (%): {actual_pct}", flush=True)
    return idx_tr, idx_va, idx_te, split_unit, actual_pct, manifest


# ==============================================================================
# 2. MODEL ARCHITECTURES (ALL RETURN RAW LOGITS)
# ==============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class ResNetBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c),
        )
        self.skip = (
            nn.Sequential(nn.Conv2d(in_c, out_c, 1, bias=False), nn.BatchNorm2d(out_c))
            if in_c != out_c else nn.Identity()
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv(x) + self.skip(x))


class UNet(nn.Module):
    """3-level Encoder-Decoder U-Net (64->128->256, bottleneck=512). 7,702,977 params."""
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.bottleneck = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class ResUNet(nn.Module):
    """3-level Residual U-Net (64->128->256, bottleneck=512). 8,047,233 params."""
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1 = ResNetBlock(in_channels, 64)
        self.enc2 = ResNetBlock(64, 128)
        self.enc3 = ResNetBlock(128, 256)
        self.bottleneck = ResNetBlock(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = ResNetBlock(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = ResNetBlock(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = ResNetBlock(128, 64)
        self.head = nn.Conv2d(64, out_channels, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)


class CGAM(nn.Module):
    """
    Parallel 3-class Cytology-Guided Attention Module (U-Net DoubleConv backbone).
    7,723,766 params. Outputs 3 raw logits: [k=0: Background, k=1: Cell, k=2: Halo/Artefact].
    """
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.bottleneck = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec3 = DoubleConv(512, 256)
        self.up2 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec2 = DoubleConv(256, 128)
        self.up1 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec1 = DoubleConv(128, 64)

        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(64, 16, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 64, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_att = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bottleneck(self.pool(e3))
        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        ca = d1 * self.channel_att(d1)
        avg_p = torch.mean(ca, dim=1, keepdim=True)
        max_p, _ = torch.max(ca, dim=1, keepdim=True)
        sa = ca * self.spatial_att(torch.cat([avg_p, max_p], dim=1))
        return self.head(sa)


class SegNetEncoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.conv = DoubleConv(in_c, out_c)
        self.pool = nn.MaxPool2d(2, stride=2, return_indices=True)

    def forward(self, x):
        xc = self.conv(x)
        p, idx = self.pool(xc)
        return p, idx, xc


class SegNetDecoderBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int):
        super().__init__()
        self.unpool = nn.MaxUnpool2d(2, stride=2)
        self.conv = DoubleConv(in_c, out_c)

    def forward(self, x, idx, skip=None):
        xu = self.unpool(x, idx, output_size=skip.size() if skip is not None else None)
        if skip is not None:
            xu = xu + skip
        return self.conv(xu)


class DDUSegNetLite(nn.Module):
    """
    Lightweight 2-level SegNet-style dual-stage baseline (233,217 params).
    Unconstrained 1x1 linear Conv2d logit head (no ReLU prior to Sigmoid).
    Reported explicitly as 'DDUSeg-Net (Lite)' in the manuscript.
    """
    def __init__(self, in_channels=3, out_channels=1):
        super().__init__()
        self.enc1_1 = SegNetEncoderBlock(in_channels, 32)
        self.enc1_2 = SegNetEncoderBlock(32, 64)
        self.dec1_2 = SegNetDecoderBlock(64, 32)
        self.dec1_1 = SegNetDecoderBlock(32, 32)
        self.enc2_1 = SegNetEncoderBlock(32, 32)
        self.enc2_2 = SegNetEncoderBlock(32, 64)
        self.dec2_2 = SegNetDecoderBlock(64, 32)
        self.dec2_1 = SegNetDecoderBlock(32, 32)
        self.head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, x):
        p1, i11, s11 = self.enc1_1(x)
        p2, i12, s12 = self.enc1_2(p1)
        d12 = self.dec1_2(p2, i12, s12)
        d11 = self.dec1_1(d12, i11, s11)
        p21, i21, s21 = self.enc2_1(d11)
        p22, i22, s22 = self.enc2_2(p21)
        d22 = self.dec2_2(p22, i22, s22)
        d21 = self.dec2_1(d22, i21, s21)
        return self.head(d21)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==============================================================================
# 3. LOSSES & VALIDATION-SELECTED TRAINING
# ==============================================================================
class BCEWithLogitsDiceLoss(nn.Module):
    def __init__(self, w_bce=0.5, w_dice=0.5, eps=1e-7):
        super().__init__()
        self.w_bce = w_bce
        self.w_dice = w_dice
        self.eps = eps

    def forward(self, logits, target):
        bce = F.binary_cross_entropy_with_logits(logits, target)
        probs = torch.sigmoid(logits)
        pf = probs.reshape(-1)
        tf = target.reshape(-1)
        inter = (pf * tf).sum()
        dice_loss = 1.0 - (2.0 * inter + self.eps) / (pf.sum() + tf.sum() + self.eps)
        return self.w_bce * bce + self.w_dice * dice_loss


def build_cgam_target(batch: dict, mode: str, pseudo_fp_map: dict = None) -> torch.Tensor:
    y_gt = batch["y_bin"].to(DEVICE)
    y_sem = y_gt.squeeze(1).long()
    y_target = y_sem.clone()

    if mode == "edge_halo":
        dilated = F.max_pool2d(y_gt, kernel_size=3, stride=1, padding=1).squeeze(1)
        edge = (dilated > 0.5) & (y_sem == 0)
        y_target[edge] = 2
    elif mode == "error_pseudo_label":
        if pseudo_fp_map is None:
            raise ValueError("pseudo_fp_map required for error_pseudo_label mode")
        for b_i, stem in enumerate(batch["stem"]):
            fp_np = pseudo_fp_map[stem]
            fp_t = torch.from_numpy(fp_np).to(DEVICE, dtype=torch.bool)
            y_target[b_i][fp_t & (y_sem[b_i] == 0)] = 2
    elif mode == "independent_debris":
        deb = batch["y_debris"].to(DEVICE, dtype=torch.bool)
        y_target[deb & (y_sem == 0)] = 2
    else:
        raise ValueError(f"Unknown CGAM_TARGET_MODE: {mode}")
    return y_target


def save_partial_history(history_rows: list):
    if history_rows:
        pd.DataFrame(history_rows).to_csv(OUT / "training_history_partial.csv", index=False)


def train_binary_model(model_name, model, train_loader, val_loader, input_key, cfg, history_rows):
    ckpt_path = CKPT_DIR / f"{model_name}.pth"
    if not should_retrain(model_name, ckpt_path, cfg):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        print(f"[LOAD] {model_name} <- {ckpt_path}", flush=True)
        return ckpt_path, "loaded", None, None

    maybe_backup_checkpoint(ckpt_path, cfg)
    seed_everything(cfg["SEED"])
    opt = optim.Adam(model.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
    crit = BCEWithLogitsDiceLoss(cfg["LOSS_BCE_WEIGHT"], cfg["LOSS_DICE_WEIGHT"])
    best_val_loss = float("inf")
    best_epoch = -1
    log_every = max(1, int(cfg.get("LOG_EVERY_EPOCHS", 5)))
    t0 = time.time()

    print(f"[TRAIN-START] {model_name} ({cfg['EPOCHS']} epochs, input={input_key})", flush=True)
    for ep in range(1, cfg["EPOCHS"] + 1):
        model.train()
        tr_loss_sum = 0.0
        for batch in train_loader:
            x = batch[input_key].to(DEVICE)
            y = batch["y_bin"].to(DEVICE)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * x.size(0)
        tr_loss = tr_loss_sum / len(train_loader.dataset)

        model.eval()
        va_loss_sum = 0.0
        va_dices = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[input_key].to(DEVICE)
                y = batch["y_bin"].to(DEVICE)
                logits = model(x)
                va_loss_sum += crit(logits, y).item() * x.size(0)
                pred = (torch.sigmoid(logits) > 0.5).float()
                inter = (pred * y).sum(dim=(1, 2, 3))
                denom = pred.sum(dim=(1, 2, 3)) + y.sum(dim=(1, 2, 3))
                b_dice = torch.where(denom == 0, torch.ones_like(denom), 2.0 * inter / denom)
                va_dices.extend(b_dice.cpu().tolist())
        va_loss = va_loss_sum / len(val_loader.dataset)
        va_dice = float(np.mean(va_dices))

        history_rows.append({
            "model": model_name,
            "epoch": ep,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "val_dice": va_dice,
        })
        is_best = va_loss < best_val_loss
        if is_best:
            best_val_loss = va_loss
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

        if ep == 1 or ep % log_every == 0 or ep == cfg["EPOCHS"] or is_best:
            elapsed = time.time() - t0
            mark = " *BEST*" if is_best else ""
            print(
                f"  [{model_name}] ep {ep:02d}/{cfg['EPOCHS']} | "
                f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | "
                f"va_dice={va_dice:.4f} | t={elapsed:.1f}s{mark}",
                flush=True,
            )
        save_partial_history(history_rows)

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    print(f"[TRAIN-DONE] {model_name} | best_ep={best_epoch} | best_val_loss={best_val_loss:.4f}", flush=True)
    return ckpt_path, "trained", best_epoch, best_val_loss


def compute_train_only_fp_map(model, train_loader, input_key: str = "x_raw") -> dict:
    """Single-pass train-only false-positive map for CGAM_TARGET_MODE='error_pseudo_label'."""
    model.eval()
    fp_map = {}
    with torch.no_grad():
        for batch in train_loader:
            x = batch[input_key].to(DEVICE)
            y = batch["y_bin"].to(DEVICE)
            pred = torch.sigmoid(model(x)) > 0.5
            gt = y > 0.5
            fp = (pred & (~gt)).squeeze(1).cpu().numpy()
            for i, stem in enumerate(batch["stem"]):
                fp_map[stem] = fp[i]
    return fp_map


def train_cgam_model(
    model_name, model, train_loader, val_loader, input_key, cfg, history_rows, pseudo_fp_map=None
):
    ckpt_path = CKPT_DIR / f"{model_name}.pth"
    if not should_retrain(model_name, ckpt_path, cfg):
        model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
        print(f"[LOAD] {model_name} <- {ckpt_path}", flush=True)
        return ckpt_path, "loaded", None, None

    maybe_backup_checkpoint(ckpt_path, cfg)
    seed_everything(cfg["SEED"])
    weights = torch.tensor(cfg["CGAM_CLASS_WEIGHTS"], dtype=torch.float32, device=DEVICE)
    crit = nn.CrossEntropyLoss(weight=weights)
    opt = optim.Adam(model.parameters(), lr=cfg["LR"], weight_decay=cfg["WEIGHT_DECAY"])
    best_val_loss = float("inf")
    best_epoch = -1
    log_every = max(1, int(cfg.get("LOG_EVERY_EPOCHS", 5)))
    t0 = time.time()

    print(
        f"[TRAIN-START] {model_name} ({cfg['EPOCHS']} epochs, mode={cfg['CGAM_TARGET_MODE']}, "
        f"weights={cfg['CGAM_CLASS_WEIGHTS']})",
        flush=True,
    )
    for ep in range(1, cfg["EPOCHS"] + 1):
        model.train()
        tr_loss_sum = 0.0
        for batch in train_loader:
            x = batch[input_key].to(DEVICE)
            y_t = build_cgam_target(batch, cfg["CGAM_TARGET_MODE"], pseudo_fp_map=pseudo_fp_map)
            opt.zero_grad()
            loss = crit(model(x), y_t)
            loss.backward()
            opt.step()
            tr_loss_sum += loss.item() * x.size(0)
        tr_loss = tr_loss_sum / len(train_loader.dataset)

        model.eval()
        va_loss_sum = 0.0
        va_cell_dices = []
        va_cls2_ious = []
        with torch.no_grad():
            for batch in val_loader:
                x = batch[input_key].to(DEVICE)
                y_t = build_cgam_target(batch, cfg["CGAM_TARGET_MODE"], pseudo_fp_map=pseudo_fp_map)
                logits = model(x)
                va_loss_sum += crit(logits, y_t).item() * x.size(0)
                preds = torch.argmax(logits, dim=1)
                for b_i in range(x.size(0)):
                    p1 = (preds[b_i] == 1).float()
                    t1 = (y_t[b_i] == 1).float()
                    d1 = p1.sum().item() + t1.sum().item()
                    va_cell_dices.append(1.0 if d1 == 0 else (2.0 * (p1 * t1).sum().item() / d1))

                    p2 = preds[b_i] == 2
                    t2 = y_t[b_i] == 2
                    u2 = (p2 | t2).sum().item()
                    va_cls2_ious.append(1.0 if u2 == 0 else ((p2 & t2).sum().item() / u2))

        va_loss = va_loss_sum / len(val_loader.dataset)
        va_dice = float(np.mean(va_cell_dices))
        va_cls2_iou = float(np.mean(va_cls2_ious))
        history_rows.append({
            "model": model_name,
            "epoch": ep,
            "train_loss": tr_loss,
            "val_loss": va_loss,
            "val_dice": va_dice,
            "val_cls2_iou": va_cls2_iou,
        })
        is_best = va_loss < best_val_loss
        if is_best:
            best_val_loss = va_loss
            best_epoch = ep
            torch.save(model.state_dict(), ckpt_path)

        if ep == 1 or ep % log_every == 0 or ep == cfg["EPOCHS"] or is_best:
            elapsed = time.time() - t0
            mark = " *BEST*" if is_best else ""
            print(
                f"  [{model_name}] ep {ep:02d}/{cfg['EPOCHS']} | "
                f"tr_loss={tr_loss:.4f} | va_loss={va_loss:.4f} | "
                f"va_cell_dice={va_dice:.4f} | va_cls2_iou={va_cls2_iou:.4f} | "
                f"t={elapsed:.1f}s{mark}",
                flush=True,
            )
        save_partial_history(history_rows)

    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE, weights_only=True))
    print(f"[TRAIN-DONE] {model_name} | best_ep={best_epoch} | best_val_loss={best_val_loss:.4f}", flush=True)
    return ckpt_path, "trained", best_epoch, best_val_loss


# ==============================================================================
# 4. SEMANTIC FUSION & DISCRETE 8-CONNECTED GEODESIC VORONOI (SPI-VG)
# ==============================================================================
def remove_small_components(bin_mask: np.ndarray, min_area: int) -> np.ndarray:
    m = (bin_mask > 0).astype(np.uint8)
    if min_area <= 1 or m.sum() == 0:
        return m
    n_lbl, labels, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    out = np.zeros_like(m, dtype=np.uint8)
    for lbl in range(1, n_lbl):
        if st[lbl, cv2.CC_STAT_AREA] >= min_area:
            out[labels == lbl] = 1
    return out


def predict_binary_probs(model, x_tensor: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(x_tensor.unsqueeze(0).to(DEVICE))
        prob = torch.sigmoid(logits)[0, 0].cpu().numpy().astype(np.float32)
    return prob


def predict_cgam_probs(model, x_tensor: torch.Tensor) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(x_tensor.unsqueeze(0).to(DEVICE))
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy().astype(np.float32)
    return probs  # [3, H, W]: bg, cell, class2


def stage2_cgam_only(p_cgam: np.ndarray, min_area: int) -> np.ndarray:
    fg = p_cgam[1] > np.maximum(p_cgam[0], p_cgam[2])
    return remove_small_components(fg, int(min_area))


def fuse_semantic_stage3(p_res: np.ndarray, p_raw: np.ndarray, p_cgam: np.ndarray, fd: dict) -> np.ndarray:
    """
    Stage-3 semantic fusion rule using the thresholds defined in FUSION_DEFAULTS.
    """
    p_cell = p_cgam[1]
    p_art = p_cgam[2]
    core_res = p_res >= float(fd["t_res_hi"])
    edge_rescue = (
        (p_res >= float(fd["t_res_lo"]))
        & (p_cell >= float(fd["t_cell_edge"]))
        & (p_art < float(fd["t_art_edge"]))
    )
    raw_rescue = (p_raw >= float(fd["t_raw_hi"])) & (p_cell >= float(fd["t_cell_raw"]))
    cand = core_res | edge_rescue | raw_rescue
    art_suppress = (p_art >= float(fd["t_art_gate"])) & (p_cell < float(fd["t_cell_gate"]))
    fg = cand & (~art_suppress)
    return remove_small_components(fg, int(fd["min_comp_area"]))


def partition_cc(fg_mask: np.ndarray) -> np.ndarray:
    _, cc = cv2.connectedComponents((fg_mask > 0).astype(np.uint8), connectivity=8)
    return cc.astype(np.int32)


def partition_ordinary_watershed(fg_mask: np.ndarray) -> np.ndarray:
    """A13 baseline: pure EDT watershed (0.30 * max_dist) with unassigned-foreground CC rescue."""
    fg = (fg_mask > 0).astype(np.uint8)
    if fg.sum() == 0:
        return np.zeros_like(fg, dtype=np.int32)
    dist = ndimage.distance_transform_edt(fg)
    if dist.max() <= 0:
        return partition_cc(fg)
    core = ((dist > 0.30 * dist.max()) & (fg == 1)).astype(np.uint8)
    n_c, markers = cv2.connectedComponents(core, connectivity=8)
    if n_c <= 2:
        return partition_cc(fg)
    inst = sk_watershed(-dist, markers=markers, mask=(fg == 1), connectivity=2).astype(np.int32)
    unassigned = (fg == 1) & (inst == 0)
    if np.any(unassigned):
        n_ex, ex_cc = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=8)
        base_id = int(inst.max())
        for eid in range(1, n_ex):
            inst[ex_cc == eid] = base_id + eid
    return inst


_SQRT2 = math.sqrt(2.0)


def partition_spi_vg(
    fg_mask: np.ndarray,
    p_cell: np.ndarray,
    p_art: np.ndarray,
    tau_seed: float = 0.22,
    geodesic_alpha: float = 1.0,
    min_seed_area: int = 2,
    geodesic_eps: float = 1e-3,
    seed_fallback_single: bool = True,
) -> np.ndarray:
    """
    A14: True discrete 8-connected multi-source Dijkstra Geodesic Voronoi (SPI-VG).
    1D padded-list implementation for fast execution with identical mathematical output.
    Strictly positive edge weight: step * max(eps, 1 + 0.5 * alpha * (pot[u] + pot[v])).
    """
    fg = fg_mask > 0
    H, W = fg.shape
    inst = np.zeros((H, W), dtype=np.int32)
    if not np.any(fg):
        return inst

    edt = ndimage.distance_transform_edt(fg).astype(np.float32)
    edt_norm = edt / (edt.max() + 1e-6)
    seed_score = edt_norm * np.clip(p_cell, 0.0, 1.0) * np.clip(1.0 - p_art, 0.0, 1.0)
    seed_bin = remove_small_components((seed_score >= float(tau_seed)) & fg, int(min_seed_area))

    n_seeds, markers = cv2.connectedComponents(seed_bin.astype(np.uint8), connectivity=8)
    if n_seeds <= 1:
        return partition_cc(fg) if seed_fallback_single else inst

    W2 = W + 2
    size2 = (H + 2) * W2
    fg_f = np.pad(fg, 1, mode="constant", constant_values=False).ravel().tolist()
    pot_f = np.pad(np.clip(p_art, 0.0, 1.0).astype(np.float64), 1, mode="constant", constant_values=0.0).ravel().tolist()
    markers_pad = np.pad(markers, 1, mode="constant", constant_values=0)

    dist_f = [float("inf")] * size2
    inst_f = [0] * size2
    heap = []

    sr, sc = np.nonzero(markers_pad > 0)
    for r, c in zip(sr.tolist(), sc.tolist()):
        u = r * W2 + c
        lbl = int(markers_pad[r, c])
        dist_f[u] = 0.0
        inst_f[u] = lbl
        heapq.heappush(heap, (0.0, lbl, u))

    eps = max(float(geodesic_eps), 1e-9)
    alpha_half = 0.5 * float(geodesic_alpha)
    offsets = (
        (-W2, 1.0), (W2, 1.0), (-1, 1.0), (1, 1.0),
        (-W2 - 1, _SQRT2), (-W2 + 1, _SQRT2), (W2 - 1, _SQRT2), (W2 + 1, _SQRT2),
    )

    heappop = heapq.heappop
    heappush = heapq.heappush
    while heap:
        d, lbl, u = heappop(heap)
        if d > dist_f[u]:
            continue
        pu = pot_f[u]
        for off, step in offsets:
            v = u + off
            if fg_f[v]:
                w = 1.0 + alpha_half * (pu + pot_f[v])
                if w < eps:
                    w = eps
                nd = d + step * w
                if nd < dist_f[v]:
                    dist_f[v] = nd
                    inst_f[v] = lbl
                    heappush(heap, (nd, lbl, v))

    inst = np.asarray(inst_f, dtype=np.int32).reshape(H + 2, W2)[1:-1, 1:-1].copy()

    if seed_fallback_single:
        unassigned = fg & (inst == 0)
        if np.any(unassigned):
            n_ex, ex_cc = cv2.connectedComponents(unassigned.astype(np.uint8), connectivity=8)
            base_id = int(inst.max())
            for eid in range(1, n_ex):
                inst[ex_cc == eid] = base_id + eid
    return inst


# ==============================================================================
# 5. EVALUATION METRICS (STRICT 1-TO-1 AJI, HUNGARIAN INST-F1, BER, FPR)
# ==============================================================================
def pairwise_iou_matrix(gt_inst: np.ndarray, pred_inst: np.ndarray):
    gt_ids, gt_counts = np.unique(gt_inst, return_counts=True)
    gm = gt_ids > 0
    gt_ids, gt_areas = gt_ids[gm], gt_counts[gm].astype(np.int64)

    pr_ids, pr_counts = np.unique(pred_inst, return_counts=True)
    pm = pr_ids > 0
    pr_ids, pr_areas = pr_ids[pm], pr_counts[pm].astype(np.int64)

    n_gt, n_pr = len(gt_ids), len(pr_ids)
    if n_gt == 0 or n_pr == 0:
        return (
            np.zeros((n_gt, n_pr), dtype=np.float64),
            np.zeros((n_gt, n_pr), dtype=np.int64),
            gt_areas,
            pr_areas,
        )

    gt_remap = np.zeros(int(gt_ids.max()) + 1, dtype=np.int32)
    gt_remap[gt_ids] = np.arange(1, n_gt + 1, dtype=np.int32)
    pr_remap = np.zeros(int(pr_ids.max()) + 1, dtype=np.int32)
    pr_remap[pr_ids] = np.arange(1, n_pr + 1, dtype=np.int32)

    g_m = gt_remap[gt_inst]
    p_m = pr_remap[pred_inst]
    both = (g_m > 0) & (p_m > 0)
    inter = np.zeros((n_gt, n_pr), dtype=np.int64)
    if np.any(both):
        flat_idx = (g_m[both] - 1) * n_pr + (p_m[both] - 1)
        inter = np.bincount(flat_idx, minlength=n_gt * n_pr).reshape(n_gt, n_pr)

    union = gt_areas[:, None] + pr_areas[None, :] - inter
    iou = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)
    return iou, inter, gt_areas, pr_areas


def compute_strict_aji(gt_inst: np.ndarray, pred_inst: np.ndarray):
    """Strict one-to-one Hungarian-matched AJI (returns aji, inter_sum, union_sum)."""
    iou, inter, gt_areas, pr_areas = pairwise_iou_matrix(gt_inst, pred_inst)
    n_gt, n_pr = iou.shape
    if n_gt == 0 and n_pr == 0:
        return 1.0, 0, 0
    if n_gt == 0:
        return 0.0, 0, int(pr_areas.sum())
    if n_pr == 0:
        return 0.0, 0, int(gt_areas.sum())

    row_ind, col_ind = linear_sum_assignment(-iou)
    c_sum, u_sum = 0, 0
    used_gt, used_pr = set(), set()
    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if inter[r, c] > 0:
            c_sum += int(inter[r, c])
            u_sum += int(gt_areas[r] + pr_areas[c] - inter[r, c])
            used_gt.add(r)
            used_pr.add(c)
    for r in range(n_gt):
        if r not in used_gt:
            u_sum += int(gt_areas[r])
    for c in range(n_pr):
        if c not in used_pr:
            u_sum += int(pr_areas[c])
    aji = (c_sum / u_sum) if u_sum > 0 else 1.0
    return float(aji), c_sum, u_sum


def compute_hungarian_inst_f1(gt_inst: np.ndarray, pred_inst: np.ndarray, iou_thresh: float = 0.50):
    iou, _, _, _ = pairwise_iou_matrix(gt_inst, pred_inst)
    n_gt, n_pr = iou.shape
    if n_gt == 0 and n_pr == 0:
        return 1.0, 0, 0, 0
    tp = 0
    if n_gt > 0 and n_pr > 0:
        row_ind, col_ind = linear_sum_assignment(-iou)
        tp = int(sum(iou[r, c] >= iou_thresh for r, c in zip(row_ind, col_ind)))
    fp = n_pr - tp
    fn = n_gt - tp
    denom = 2 * tp + fp + fn
    f1 = (2.0 * tp / denom) if denom > 0 else 1.0
    return float(f1), tp, fp, fn


def extract_boundaries(inst_mask: np.ndarray, include_interfaces: bool = True) -> np.ndarray:
    fg = inst_mask > 0
    if not np.any(fg):
        return np.zeros_like(fg, dtype=bool)
    if not include_interfaces:
        eroded = ndimage.binary_erosion(fg, structure=np.ones((3, 3), dtype=bool), border_value=0)
        return fg & (~eroded)
    pad = np.pad(inst_mask, 1, mode="constant", constant_values=0)
    diff = (
        (pad[1:-1, 1:-1] != pad[:-2, 1:-1])
        | (pad[1:-1, 1:-1] != pad[2:, 1:-1])
        | (pad[1:-1, 1:-1] != pad[1:-1, :-2])
        | (pad[1:-1, 1:-1] != pad[1:-1, 2:])
    )
    return fg & diff


def compute_boundary_er(
    gt_inst: np.ndarray, pred_inst: np.ndarray, radius_px: int = 2, include_interfaces: bool = True
):
    gt_b = extract_boundaries(gt_inst, include_interfaces)
    pr_b = extract_boundaries(pred_inst, include_interfaces)
    n_gt_b, n_pr_b = int(gt_b.sum()), int(pr_b.sum())
    if n_gt_b == 0 and n_pr_b == 0:
        return 0.0, 0.0
    yy, xx = np.ogrid[-radius_px:radius_px + 1, -radius_px:radius_px + 1]
    disk = (yy * yy + xx * xx) <= (radius_px * radius_px)
    gt_band = ndimage.binary_dilation(gt_b, structure=disk)
    pr_band = ndimage.binary_dilation(pr_b, structure=disk)
    bfn = int((gt_b & (~pr_band)).sum())
    bfp = int((pr_b & (~gt_band)).sum())
    ber = (bfn + bfp) / max(1, n_gt_b + n_pr_b)
    bfn_rate = (bfn / n_gt_b) if n_gt_b > 0 else 1.0
    bfp_rate = (bfp / n_pr_b) if n_pr_b > 0 else 1.0
    bal_er = 0.5 * (bfn_rate + bfp_rate)
    return float(ber), float(bal_er)


def evaluate_pair(gt_inst: np.ndarray, pred_inst: np.ndarray, cfg: dict) -> dict:
    gt_fg = gt_inst > 0
    pr_fg = pred_inst > 0
    tp_px = int((gt_fg & pr_fg).sum())
    fp_px = int(((~gt_fg) & pr_fg).sum())
    fn_px = int((gt_fg & (~pr_fg)).sum())
    tn_px = int(((~gt_fg) & (~pr_fg)).sum())

    gt_s = tp_px + fn_px
    pr_s = tp_px + fp_px
    union_s = gt_s + pr_s - tp_px

    dice = 1.0 if (gt_s + pr_s) == 0 else (2.0 * tp_px / (gt_s + pr_s))
    iou = 1.0 if union_s == 0 else (tp_px / union_s)
    prec = 1.0 if (pr_s == 0 and gt_s == 0) else (tp_px / pr_s if pr_s > 0 else 0.0)
    rec = 1.0 if (gt_s == 0 and pr_s == 0) else (tp_px / gt_s if gt_s > 0 else 0.0)
    pixel_fpr = 0.0 if (fp_px + tn_px) == 0 else (fp_px / (fp_px + tn_px))

    aji, aji_c, aji_u = compute_strict_aji(gt_inst, pred_inst)
    inst_f1, tp, fp, fn = compute_hungarian_inst_f1(
        gt_inst, pred_inst, iou_thresh=float(cfg["INST_IOU_THRESH"])
    )
    inst_fdr = 0.0 if (tp + fp) == 0 else (fp / (tp + fp))
    inst_fp_per_gt = float(fp / max(1, tp + fn))

    ber_2px, bal_er = compute_boundary_er(
        gt_inst,
        pred_inst,
        radius_px=int(cfg["BOUNDARY_BAND_RADIUS_PX"]),
        include_interfaces=bool(cfg["BOUNDARY_INCLUDE_INTERFACES"]),
    )
    return {
        "Dice": dice,
        "IoU": iou,
        "Precision": prec,
        "Recall": rec,
        "Pixel_FPR": pixel_fpr,
        "AJI": aji,
        "Inst_F1": inst_f1,
        "Inst_FDR": inst_fdr,
        "Inst_FP_per_GT": inst_fp_per_gt,
        "Boundary_ER_2px": ber_2px,
        "Balanced_ER": bal_er,
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "sem_inter": tp_px,
        "sem_gt": gt_s,
        "sem_pr": pr_s,
        "sem_union": union_s,
        "fp_px": fp_px,
        "tn_px": tn_px,
        "aji_c": aji_c,
        "aji_u": aji_u,
    }


def summarize_macro_pooled(df_per_img: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, g in df_per_img.groupby("method", sort=False):
        tp, fp, fn = int(g["TP"].sum()), int(g["FP"].sum()), int(g["FN"].sum())
        sem_i = int(g["sem_inter"].sum())
        sem_g = int(g["sem_gt"].sum())
        sem_p = int(g["sem_pr"].sum())
        sem_u = int(g["sem_union"].sum())
        fp_px_s = int(g["fp_px"].sum())
        tn_px_s = int(g["tn_px"].sum())
        aji_c, aji_u = int(g["aji_c"].sum()), int(g["aji_u"].sum())

        pooled_dice = 1.0 if (sem_g + sem_p) == 0 else (2.0 * sem_i / (sem_g + sem_p))
        pooled_iou = 1.0 if sem_u == 0 else (sem_i / sem_u)
        pooled_aji = 1.0 if aji_u == 0 else (aji_c / aji_u)
        pooled_f1 = 1.0 if (2 * tp + fp + fn) == 0 else (2.0 * tp / (2 * tp + fp + fn))
        pooled_pfpr = 0.0 if (fp_px_s + tn_px_s) == 0 else (fp_px_s / (fp_px_s + tn_px_s))
        pooled_fdr = 0.0 if (tp + fp) == 0 else (fp / (tp + fp))

        row = {
            "method": method,
            "n_images": len(g),
            "Dice_macro": g["Dice"].mean(),
            "Dice_std": g["Dice"].std(ddof=1) if len(g) > 1 else 0.0,
            "IoU_macro": g["IoU"].mean(),
            "Pixel_FPR_macro": g["Pixel_FPR"].mean(),
            "AJI_macro": g["AJI"].mean(),
            "AJI_std": g["AJI"].std(ddof=1) if len(g) > 1 else 0.0,
            "Inst_F1_macro": g["Inst_F1"].mean(),
            "Inst_F1_std": g["Inst_F1"].std(ddof=1) if len(g) > 1 else 0.0,
            "Inst_FDR_macro": g["Inst_FDR"].mean(),
            "Inst_FP_per_GT_macro": g["Inst_FP_per_GT"].mean(),
            "Boundary_ER_2px_macro": g["Boundary_ER_2px"].mean(),
            "Balanced_ER_macro": g["Balanced_ER"].mean(),
            "Dice_pooled": pooled_dice,
            "IoU_pooled": pooled_iou,
            "Pixel_FPR_pooled": pooled_pfpr,
            "AJI_pooled": pooled_aji,
            "Inst_F1_pooled": pooled_f1,
            "Inst_FDR_pooled": pooled_fdr,
            "TP_sum": tp,
            "FP_sum": fp,
            "FN_sum": fn,
        }
        if "runtime_ms" in g.columns and g["runtime_ms"].notna().any():
            row["runtime_ms_mean"] = g["runtime_ms"].mean()
        rows.append(row)
    return pd.DataFrame(rows)


# ==============================================================================
# 6. VAL-ONLY TUNING, CELLPOSE (v3 vs v4), & EXTERNAL PREDICTIONS LOADER
# ==============================================================================
def detect_cellpose_major_version() -> int:
    ver = get_pkg_version("cellpose")
    if ver == "NOT_INSTALLED":
        return 0
    try:
        return int(ver.split(".")[0])
    except Exception:
        return 0


def load_cellpose_model(cfg: dict):
    major = detect_cellpose_major_version()
    if major == 0:
        print("[INFO] Cellpose not installed; skipping Cellpose benchmark.", flush=True)
        return None, 0, "not_installed"
    from cellpose import models
    use_gpu = torch.cuda.is_available()
    if major >= 4:
        model = models.CellposeModel(gpu=use_gpu)
        return model, major, "cellpose4_cpsam"
    if cfg.get("CELLPOSE3_TRY_RESTORE", True):
        try:
            from cellpose import denoise
            model = denoise.CellposeDenoiseModel(
                gpu=use_gpu, model_type="cyto3", restore_type="denoise_cyto3", chan2_restore=False
            )
            return model, major, "cellpose3_denoise_cyto3"
        except Exception as e:
            print(f"[WARNING] CellposeDenoiseModel failed ({e}); falling back to cyto3.", flush=True)
    model = models.Cellpose(gpu=use_gpu, model_type="cyto3")
    return model, major, "cellpose3_cyto3"


def run_cellpose_single(model, rgb_u8: np.ndarray, params: dict, major_ver: int) -> np.ndarray:
    img = np.ascontiguousarray(rgb_u8)
    kwargs = {
        "diameter": params["diameter"],
        "flow_threshold": float(params["flow_threshold"]),
        "cellprob_threshold": float(params["cellprob_threshold"]),
    }
    if major_ver < 4:
        kwargs["channels"] = [0, 0]
    res = model.eval(img, **kwargs)
    return np.asarray(res[0], dtype=np.int32)


def load_external_preds_for_stems(ext_dir: str, stems: list, target_size: tuple) -> dict:
    root = Path(ext_dir)
    if not ext_dir or not root.exists():
        return {}
    loaded = {}
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        fmap = collect_file_map(str(sub), (".npy", ".png", ".tif", ".tiff"))
        if all(s in fmap for s in stems):
            loaded[sub.name] = {s: load_instance_array(fmap[s], target_size) for s in stems}
            print(f"[INFO] Loaded external predictions '{sub.name}' ({len(stems)} images).", flush=True)
        else:
            missing = sum(s not in fmap for s in stems)
            print(f"[WARNING] Skipping external dir '{sub.name}' ({missing} missing stems).", flush=True)
    return loaded


def tune_spivg_on_val(val_cache: list, cfg: dict):
    grid = cfg["VAL_TUNE_GRID"]
    combos = list(itertools.product(grid["tau_seed"], grid["geodesic_alpha"], grid["min_seed_area"]))
    rows = []
    best_score = (-1.0, -1.0)
    best_params = {
        "tau_seed": grid["tau_seed"][0],
        "geodesic_alpha": grid["geodesic_alpha"][0],
        "min_seed_area": grid["min_seed_area"][0],
    }
    t0 = time.time()
    print(f"[VAL-TUNE] SPI-VG grid search: {len(combos)} combos x {len(val_cache)} val images", flush=True)
    for c_idx, (tau, alpha, msa) in enumerate(combos, start=1):
        ajis, f1s = [], []
        for item in val_cache:
            inst = partition_spi_vg(
                item["fg_stage3"], item["p_cgam"][1], item["p_cgam"][2],
                tau_seed=tau, geodesic_alpha=alpha, min_seed_area=msa,
                geodesic_eps=cfg["GEODESIC_EPS"],
                seed_fallback_single=cfg["SEED_FALLBACK_SINGLE"],
            )
            a, _, _ = compute_strict_aji(item["gt_inst"], inst)
            f, _, _, _ = compute_hungarian_inst_f1(item["gt_inst"], inst, cfg["INST_IOU_THRESH"])
            ajis.append(a)
            f1s.append(f)
        m_aji, m_f1 = float(np.mean(ajis)), float(np.mean(f1s))
        rows.append({
            "tuner": "SPI_VG",
            "tau_seed": tau,
            "geodesic_alpha": alpha,
            "min_seed_area": msa,
            "val_AJI_macro": m_aji,
            "val_Inst_F1_macro": m_f1,
        })
        if (m_aji, m_f1) > best_score:
            best_score = (m_aji, m_f1)
            best_params = {"tau_seed": tau, "geodesic_alpha": alpha, "min_seed_area": msa}
        if c_idx == 1 or c_idx % 4 == 0 or c_idx == len(combos):
            print(
                f"  [SPI-VG {c_idx}/{len(combos)}] tau={tau} alpha={alpha} msa={msa} | "
                f"val_AJI={m_aji:.4f} val_F1={m_f1:.4f} | t={time.time()-t0:.1f}s",
                flush=True,
            )
    print(f"[VAL-TUNE] Best SPI-VG params: {best_params} | val_AJI={best_score[0]:.4f}", flush=True)
    return best_params, rows


def tune_cellpose_on_val(model, major_ver: int, val_cache: list, cfg: dict):
    grid = cfg["CELLPOSE_VAL_GRID"]
    combos = list(itertools.product(grid["diameter"], grid["flow_threshold"], grid["cellprob_threshold"]))
    rows = []
    best_score = (-1.0, -1.0)
    best_params = {
        "diameter": grid["diameter"][0],
        "flow_threshold": grid["flow_threshold"][0],
        "cellprob_threshold": grid["cellprob_threshold"][0],
    }
    t0 = time.time()
    print(f"[VAL-TUNE] Cellpose grid search: {len(combos)} combos x {len(val_cache)} val images", flush=True)
    for c_idx, (diam, ft, cpt) in enumerate(combos, start=1):
        params = {"diameter": diam, "flow_threshold": ft, "cellprob_threshold": cpt}
        ajis, f1s = [], []
        for item in val_cache:
            pred = run_cellpose_single(model, item["rgb_u8"], params, major_ver)
            a, _, _ = compute_strict_aji(item["gt_inst"], pred)
            f, _, _, _ = compute_hungarian_inst_f1(item["gt_inst"], pred, cfg["INST_IOU_THRESH"])
            ajis.append(a)
            f1s.append(f)
        m_aji, m_f1 = float(np.mean(ajis)), float(np.mean(f1s))
        rows.append({
            "tuner": "Cellpose",
            "diameter": diam,
            "flow_threshold": ft,
            "cellprob_threshold": cpt,
            "val_AJI_macro": m_aji,
            "val_Inst_F1_macro": m_f1,
        })
        if (m_aji, m_f1) > best_score:
            best_score = (m_aji, m_f1)
            best_params = params
        if c_idx == 1 or c_idx % 4 == 0 or c_idx == len(combos):
            print(
                f"  [Cellpose {c_idx}/{len(combos)}] d={diam} ft={ft} cpt={cpt} | "
                f"val_AJI={m_aji:.4f} val_F1={m_f1:.4f} | t={time.time()-t0:.1f}s",
                flush=True,
            )
    print(f"[VAL-TUNE] Best Cellpose params: {best_params} | val_AJI={best_score[0]:.4f}", flush=True)
    return best_params, rows


# ==============================================================================
# 7. PAIRED BOOTSTRAP 95% CI, WILCOXON SIGNED-RANK, & HOLM-BONFERRONI
# ==============================================================================
def paired_bootstrap_ci(x: np.ndarray, y: np.ndarray, n_boot=10000, alpha=0.05, seed=42):
    diff = np.asarray(y, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.RandomState(seed)
    means = np.empty(n_boot, dtype=np.float64)
    chunk = 1000
    for start in range(0, n_boot, chunk):
        end = min(n_boot, start + chunk)
        idx = rng.randint(0, n, size=(end - start, n))
        means[start:end] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return float(diff.mean()), float(lo), float(hi)


def wilcoxon_safe(x: np.ndarray, y: np.ndarray):
    diff = np.asarray(y, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return 0.0, 1.0
    try:
        stat, pval = stats.wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
        return float(stat), float(pval)
    except ValueError:
        return 0.0, 1.0


def holm_bonferroni(pvals: list) -> np.ndarray:
    p = np.asarray(pvals, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p)
    adj_sorted = np.empty(m, dtype=np.float64)
    for k, idx in enumerate(order):
        adj_sorted[k] = min(1.0, (m - k) * p[idx])
    for k in range(1, m):
        adj_sorted[k] = max(adj_sorted[k], adj_sorted[k - 1])
    adj = np.empty(m, dtype=np.float64)
    adj[order] = adj_sorted
    return adj


def run_paired_stats(df_per_img: pd.DataFrame, ref_method: str, metrics: tuple, cfg: dict) -> pd.DataFrame:
    if df_per_img.empty or ref_method not in df_per_img["method"].values:
        return pd.DataFrame()
    ref_df = df_per_img[df_per_img["method"] == ref_method].sort_values("stem").reset_index(drop=True)
    others = [m for m in df_per_img["method"].unique() if m != ref_method]
    if not others:
        return pd.DataFrame()
    rows = []
    for met in metrics:
        met_rows = []
        for other in others:
            oth_df = df_per_img[df_per_img["method"] == other].sort_values("stem").reset_index(drop=True)
            assert (ref_df["stem"].values == oth_df["stem"].values).all(), "Stem alignment mismatch!"
            x = oth_df[met].values
            y = ref_df[met].values
            md, ci_lo, ci_hi = paired_bootstrap_ci(
                x, y,
                n_boot=int(cfg["BOOTSTRAP_N"]),
                alpha=float(cfg["BOOTSTRAP_ALPHA"]),
                seed=int(cfg["SEED"]),
            )
            w_stat, p_raw = wilcoxon_safe(x, y)
            met_rows.append({
                "ref_method": ref_method,
                "comparator": other,
                "metric": met,
                "mean_ref": float(y.mean()),
                "mean_comp": float(x.mean()),
                "mean_diff_ref_minus_comp": md,
                "ci95_low": ci_lo,
                "ci95_high": ci_hi,
                "wilcoxon_stat": w_stat,
                "p_raw": p_raw,
            })
        p_adj = holm_bonferroni([r["p_raw"] for r in met_rows])
        for r, pa in zip(met_rows, p_adj):
            r["p_holm"] = float(pa)
            r["sig_0_05"] = bool(pa < cfg["BOOTSTRAP_ALPHA"])
        rows.extend(met_rows)
    return pd.DataFrame(rows)


# ==============================================================================
# 8. VISUALIZATION, HISTORY MERGING, & MAIN EXECUTION PIPELINE
# ==============================================================================
def colorize_instances(inst: np.ndarray, seed: int = 42) -> np.ndarray:
    rng = np.random.RandomState(seed)
    out = np.zeros((*inst.shape, 3), dtype=np.uint8)
    ids = [int(i) for i in np.unique(inst) if i > 0]
    if not ids:
        return out
    palette = rng.randint(55, 255, size=(max(ids) + 1, 3), dtype=np.uint8)
    for i in ids:
        out[inst == i] = palette[i]
    return out


def plot_training_curves(hist_df: pd.DataFrame, save_path: Path):
    if hist_df.empty:
        return
    models = list(hist_df["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in models:
        sub = hist_df[hist_df["model"] == m].sort_values("epoch")
        if "train_loss" in sub.columns:
            axes[0].plot(sub["epoch"], sub["train_loss"], linestyle="--", alpha=0.65, label=f"{m} tr")
        if "val_loss" in sub.columns:
            axes[0].plot(sub["epoch"], sub["val_loss"], linewidth=1.8, label=f"{m} va")
        if "val_dice" in sub.columns:
            axes[1].plot(sub["epoch"], sub["val_dice"], linewidth=1.8, label=m)
    axes[0].set_title("Train & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=7, ncol=2)

    axes[1].set_title("Validation Dice (Per-Image Macro / Logged)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close(fig)


def plot_qualitative_grid(samples: list, col_keys: list, save_path: Path, title: str = ""):
    if not samples or not col_keys:
        return
    n_rows = len(samples)
    n_cols = len(col_keys)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols, 2.5 * n_rows))
    axes = np.atleast_2d(axes)
    if axes.shape != (n_rows, n_cols):
        axes = axes.reshape(n_rows, n_cols)
    for r, s in enumerate(samples):
        for c, k in enumerate(col_keys):
            ax = axes[r, c]
            img = s[k]
            if k == "RGB":
                ax.imshow(img)
            else:
                ax.imshow(colorize_instances(img))
            if r == 0:
                ax.set_title(k, fontsize=9)
            if c == 0:
                ax.set_ylabel(s.get("label", s["stem"]), fontsize=7)
            ax.set_xticks([])
            ax.set_yticks([])
    if title:
        fig.suptitle(title, fontsize=11, y=1.005)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def merge_and_save_history(new_rows: list, out_path: Path, partial_path: Path):
    old_frames = []
    if out_path.exists():
        old_frames.append(pd.read_csv(out_path))
    elif partial_path.exists():
        old_frames.append(pd.read_csv(partial_path))
    old_df = pd.concat(old_frames, ignore_index=True) if old_frames else pd.DataFrame()
    new_df = pd.DataFrame(new_rows)
    if not old_df.empty and not new_df.empty:
        retrained = set(new_df["model"].unique())
        old_df = old_df[~old_df["model"].isin(retrained)]
        merged = pd.concat([old_df, new_df], ignore_index=True)
    elif not new_df.empty:
        merged = new_df
    else:
        merged = old_df
    if not merged.empty:
        merged = merged.sort_values(["model", "epoch"]).reset_index(drop=True)
        merged.to_csv(out_path, index=False)
    return merged


def main():
    t_start = time.time()
    dataset = PapSmearRebuttalDataset(CONFIG)
    if CONFIG["CGAM_TARGET_MODE"] == "independent_debris" and not dataset.has_debris:
        raise RuntimeError("CGAM_TARGET_MODE='independent_debris' requires complete DEBRIS_MASK_DIR.")

    idx_tr, idx_va, idx_te, split_unit, actual_pct, manifest = make_splits(dataset, CONFIG)
    g = torch.Generator().manual_seed(CONFIG["SEED"])
    tr_loader = DataLoader(
        Subset(dataset, idx_tr), batch_size=CONFIG["BATCH_SIZE"], shuffle=True,
        num_workers=CONFIG["NUM_WORKERS"], worker_init_fn=worker_init_fn, generator=g,
    )
    va_loader = DataLoader(
        Subset(dataset, idx_va), batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
        num_workers=CONFIG["NUM_WORKERS"], worker_init_fn=worker_init_fn,
    )
    va_subset = Subset(dataset, idx_va)
    te_subset = Subset(dataset, idx_te)

    # --- Initialize Models ---
    models_dict = {
        "unet_raw": (UNet(3, 1).to(DEVICE), "x_raw"),
        "unet_acip": (UNet(3, 1).to(DEVICE), "x_acip"),
        "resunet_raw": (ResUNet(3, 1).to(DEVICE), "x_raw"),
        "resunet_acip": (ResUNet(3, 1).to(DEVICE), "x_acip"),
        "dduseg_raw": (DDUSegNetLite(3, 1).to(DEVICE), "x_raw"),
        "cgam": (CGAM(3, 3).to(DEVICE), "x_acip"),
    }
    param_counts = {k: count_params(v[0]) for k, v in models_dict.items()}
    param_counts["ASV_UNet_total_3branch"] = (
        param_counts["unet_acip"] + param_counts["resunet_acip"] + param_counts["cgam"]
    )
    with open(OUT / "model_params.json", "w", encoding="utf-8") as f:
        json.dump(param_counts, f, indent=2)
    print(f"[INFO] Trainable params: {param_counts}", flush=True)

    # Load prior history before training updates training_history_partial.csv
    prior_hist_df = pd.DataFrame()
    if (OUT / "training_history.csv").exists():
        prior_hist_df = pd.read_csv(OUT / "training_history.csv")

    history_rows = []
    ckpt_meta = {}
    for name in ("unet_raw", "unet_acip", "resunet_raw", "resunet_acip", "dduseg_raw"):
        m, inp_k = models_dict[name]
        ck_p, status, best_ep, best_vl = train_binary_model(
            name, m, tr_loader, va_loader, inp_k, CONFIG, history_rows
        )
        ckpt_meta[name] = {
            "status": status,
            "best_epoch": best_ep,
            "best_val_loss": best_vl,
            "bytes": ck_p.stat().st_size if ck_p.exists() else None,
            "sha256": sha256_file(ck_p) if ck_p.exists() else None,
        }

    pseudo_fp_map = None
    if CONFIG["CGAM_TARGET_MODE"] == "error_pseudo_label":
        tr_eval_loader = DataLoader(
            Subset(dataset, idx_tr), batch_size=CONFIG["BATCH_SIZE"], shuffle=False,
            num_workers=CONFIG["NUM_WORKERS"],
        )
        pseudo_fp_map = compute_train_only_fp_map(models_dict["unet_raw"][0], tr_eval_loader, "x_raw")

    cgam_m, cgam_inp = models_dict["cgam"]
    ck_p, status, best_ep, best_vl = train_cgam_model(
        "cgam", cgam_m, tr_loader, va_loader, cgam_inp, CONFIG, history_rows, pseudo_fp_map
    )
    ckpt_meta["cgam"] = {
        "status": status,
        "best_epoch": best_ep,
        "best_val_loss": best_vl,
        "bytes": ck_p.stat().st_size if ck_p.exists() else None,
        "sha256": sha256_file(ck_p) if ck_p.exists() else None,
    }

    if not prior_hist_df.empty and history_rows:
        retrained = {r["model"] for r in history_rows}
        kept_df = prior_hist_df[~prior_hist_df["model"].isin(retrained)]
        hist_df = pd.concat([kept_df, pd.DataFrame(history_rows)], ignore_index=True)
        hist_df = hist_df.sort_values(["model", "epoch"]).reset_index(drop=True)
        hist_df.to_csv(OUT / "training_history.csv", index=False)
    else:
        hist_df = merge_and_save_history(
            history_rows, OUT / "training_history.csv", OUT / "training_history_partial.csv"
        )
    plot_training_curves(hist_df, FIG_DIR / "training_curves.png")

    # --- Precompute predictions on VAL and TEST (with runtime & VRAM profiling) ---
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def build_cache(subset, split_name: str):
        cache = []
        t_c0 = time.time()
        for s_i in range(len(subset)):
            item = subset[s_i]
            rgb_u8 = np.clip(
                np.rint(np.transpose(item["x_raw"].numpy(), (1, 2, 0)) * 255.0), 0, 255
            ).astype(np.uint8)

            t0 = time.perf_counter()
            p_unet_raw = predict_binary_probs(models_dict["unet_raw"][0], item["x_raw"])
            t_ur = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            p_unet_acip = predict_binary_probs(models_dict["unet_acip"][0], item["x_acip"])
            t_ua = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            p_res_raw = predict_binary_probs(models_dict["resunet_raw"][0], item["x_raw"])
            t_rr = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            p_res_acip = predict_binary_probs(models_dict["resunet_acip"][0], item["x_acip"])
            t_ra = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            p_ddu_raw = predict_binary_probs(models_dict["dduseg_raw"][0], item["x_raw"])
            t_dd = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            p_cgam = predict_cgam_probs(models_dict["cgam"][0], item["x_acip"])
            t_cg = (time.perf_counter() - t0) * 1000.0

            t0 = time.perf_counter()
            fg_s3 = fuse_semantic_stage3(p_res_acip, p_unet_raw, p_cgam, CONFIG["FUSION_DEFAULTS"])
            t_fuse = (time.perf_counter() - t0) * 1000.0

            cache.append({
                "stem": item["stem"],
                "rgb_u8": rgb_u8,
                "gt_inst": item["y_inst"].numpy(),
                "p_unet_raw": p_unet_raw,
                "p_unet_acip": p_unet_acip,
                "p_res_raw": p_res_raw,
                "p_res_acip": p_res_acip,
                "p_ddu_raw": p_ddu_raw,
                "p_cgam": p_cgam,
                "fg_stage3": fg_s3,
                "t_ms": {
                    "UNet_Raw": t_ur,
                    "UNet_ACIP": t_ua,
                    "ResUNet_Raw": t_rr,
                    "ResUNet_ACIP": t_ra,
                    "DDUSegNetLite_Raw": t_dd,
                    "CGAM_Stage2_Only": t_cg,
                    "Stage3_Shared": t_ra + t_ur + t_cg + t_fuse,
                },
            })
        print(f"[CACHE] Built {split_name} cache ({len(cache)} images) in {time.time()-t_c0:.1f}s", flush=True)
        return cache

    val_cache = build_cache(va_subset, "val")
    test_cache = build_cache(te_subset, "test")
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
        if torch.cuda.is_available() else None
    )

    # --- Validation-only tuning ---
    tune_rows = []
    if CONFIG["TUNE_ON_VAL"] and len(val_cache) > 0:
        spivg_params, rows_s = tune_spivg_on_val(val_cache, CONFIG)
        tune_rows.extend(rows_s)
    else:
        spivg_params = {"tau_seed": 0.22, "geodesic_alpha": 1.0, "min_seed_area": 2}

    cp_model, cp_major, cp_variant = (None, 0, "disabled")
    cp_params = None
    if CONFIG["RUN_CELLPOSE"]:
        try:
            cp_model, cp_major, cp_variant = load_cellpose_model(CONFIG)
            if cp_model is not None and len(val_cache) > 0:
                cp_params, rows_c = tune_cellpose_on_val(cp_model, cp_major, val_cache, CONFIG)
                tune_rows.extend(rows_c)
        except Exception as e:
            print(f"[WARNING] Cellpose pipeline failed ({e}); continuing without Cellpose.", flush=True)
            cp_model, cp_params, cp_variant = None, None, f"error: {e}"

    if tune_rows:
        pd.DataFrame(tune_rows).to_csv(OUT / "val_tuning_results.csv", index=False)

    # --- Load optional external predictions ---
    test_stems = [it["stem"] for it in test_cache]
    ext_preds = load_external_preds_for_stems(
        CONFIG["EXTERNAL_PREDS_DIR"], test_stems, (CONFIG["IMG_SIZE"], CONFIG["IMG_SIZE"])
    )

    # --- Test Evaluation & Bit-Identical Foreground Assertions ---
    per_img_rows = []
    all_samples = []
    meta_lookup = manifest.set_index("stem").to_dict(orient="index")

    for item in test_cache:
        stem = item["stem"]
        gt_inst = item["gt_inst"]
        fg_s3 = item["fg_stage3"]

        t0 = time.perf_counter()
        inst_cc = partition_cc(fg_s3)
        t_cc = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        inst_ws = partition_ordinary_watershed(fg_s3)
        t_ws = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        inst_vg = partition_spi_vg(
            fg_s3, item["p_cgam"][1], item["p_cgam"][2],
            tau_seed=spivg_params["tau_seed"],
            geodesic_alpha=spivg_params["geodesic_alpha"],
            min_seed_area=spivg_params["min_seed_area"],
            geodesic_eps=CONFIG["GEODESIC_EPS"],
            seed_fallback_single=CONFIG["SEED_FALLBACK_SINGLE"],
        )
        t_vg = (time.perf_counter() - t0) * 1000.0

        assert np.array_equal(inst_cc > 0, fg_s3 > 0), f"A12 fg mismatch on {stem}"
        assert np.array_equal(inst_ws > 0, fg_s3 > 0), f"A13 fg mismatch on {stem}"
        assert np.array_equal(inst_vg > 0, fg_s3 > 0), f"A14 fg mismatch on {stem}"

        preds_map = {
            "UNet_Raw": (partition_cc(item["p_unet_raw"] > 0.5), item["t_ms"]["UNet_Raw"]),
            "UNet_ACIP": (partition_cc(item["p_unet_acip"] > 0.5), item["t_ms"]["UNet_ACIP"]),
            "ResUNet_Raw": (partition_cc(item["p_res_raw"] > 0.5), item["t_ms"]["ResUNet_Raw"]),
            "ResUNet_ACIP": (partition_cc(item["p_res_acip"] > 0.5), item["t_ms"]["ResUNet_ACIP"]),
            "DDUSegNetLite_Raw": (partition_cc(item["p_ddu_raw"] > 0.5), item["t_ms"]["DDUSegNetLite_Raw"]),
            "CGAM_Stage2_Only": (
                partition_cc(stage2_cgam_only(item["p_cgam"], CONFIG["CGAM_MIN_COMP_AREA_STAGE"])),
                item["t_ms"]["CGAM_Stage2_Only"],
            ),
            "A12_CC": (inst_cc, item["t_ms"]["Stage3_Shared"] + t_cc),
            "A13_OrdWS": (inst_ws, item["t_ms"]["Stage3_Shared"] + t_ws),
            "A14_SPI_VG": (inst_vg, item["t_ms"]["Stage3_Shared"] + t_vg),
        }

        if cp_model is not None and cp_params is not None:
            t0 = time.perf_counter()
            cp_pred = run_cellpose_single(cp_model, item["rgb_u8"], cp_params, cp_major)
            t_cp = (time.perf_counter() - t0) * 1000.0
            preds_map[f"Cellpose_{cp_variant}"] = (cp_pred, t_cp)

        for ext_name, ext_dict in ext_preds.items():
            preds_map[f"EXT_{ext_name}"] = (ext_dict[stem], np.nan)

        if CONFIG["SAVE_PRED_MASKS"]:
            for m_name, (p_inst, _) in preds_map.items():
                m_dir = PRED_DIR / m_name
                m_dir.mkdir(parents=True, exist_ok=True)
                np.save(m_dir / f"{stem}.npy", p_inst)

        m_info = meta_lookup.get(stem, {})
        a14_aji = None
        for m_name, (p_inst, rt_ms) in preds_map.items():
            met = evaluate_pair(gt_inst, p_inst, CONFIG)
            if m_name == "A14_SPI_VG":
                a14_aji = met["AJI"]
            row = {"stem": stem, "method": m_name, "runtime_ms": rt_ms}
            for col in ("slide_id", "patient_id", "stain_group", "illum_group"):
                if col in m_info:
                    row[col] = m_info[col]
            row.update(met)
            per_img_rows.append(row)

        sample = {
            "stem": stem,
            "a14_aji": a14_aji if a14_aji is not None else 0.0,
            "label": f"{stem}\nAJI={a14_aji:.3f}",
            "RGB": item["rgb_u8"],
            "GT": gt_inst,
            "A12_CC": inst_cc,
            "A13_OrdWS": inst_ws,
            "A14_SPI_VG": inst_vg,
        }
        if cp_model is not None and cp_params is not None:
            sample["Cellpose"] = preds_map[f"Cellpose_{cp_variant}"][0]
        all_samples.append(sample)

    df_per_img = pd.DataFrame(per_img_rows)
    df_per_img.to_csv(OUT / "per_image_metrics_test.csv", index=False)

    df_summary = summarize_macro_pooled(df_per_img)
    df_summary.to_csv(OUT / "summary_macro_pooled_test.csv", index=False)
    print("\n=== TEST SUMMARY (MACRO & POOLED) ===", flush=True)
    print(df_summary.to_string(index=False), flush=True)

    strata_rows = []
    for scol in ("stain_group", "illum_group"):
        if scol in df_per_img.columns and df_per_img[scol].notna().any():
            for grp, gsub in df_per_img.groupby(scol):
                s_df = summarize_macro_pooled(gsub)
                s_df.insert(0, "strata_value", grp)
                s_df.insert(0, "strata_col", scol)
                strata_rows.append(s_df)
    if strata_rows:
        pd.concat(strata_rows, ignore_index=True).to_csv(
            OUT / "stratified_summary_test.csv", index=False
        )

    df_stats = run_paired_stats(
        df_per_img, "A14_SPI_VG", ("AJI", "Inst_F1", "Dice", "Boundary_ER_2px"), CONFIG
    )
    if not df_stats.empty:
        df_stats.to_csv(OUT / "statistical_tests_vs_A14.csv", index=False)

    col_keys = ["RGB", "GT", "A12_CC", "A13_OrdWS", "A14_SPI_VG"]
    if all_samples and "Cellpose" in all_samples[0]:
        col_keys.append("Cellpose")

    plot_qualitative_grid(
        all_samples[:6], col_keys, FIG_DIR / "qualitative_test_grid.png",
        title="Test Qualitative Results (First 6 Images)",
    )
    worst_samples = sorted(all_samples, key=lambda d: d["a14_aji"])[:6]
    plot_qualitative_grid(
        worst_samples, col_keys, FIG_DIR / "failure_cases_test_grid.png",
        title="Worst 6 Failure Cases (Lowest A14_SPI_VG AJI)",
    )

    manifest_json = {
        "config": CONFIG,
        "runtime_sec": round(time.time() - t_start, 2),
        "peak_cuda_vram_mb": peak_vram_mb,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "cuda_version": torch.version.cuda,
            "device": str(DEVICE),
            "numpy": get_pkg_version("numpy"),
            "scipy": get_pkg_version("scipy"),
            "pandas": get_pkg_version("pandas"),
            "opencv": get_pkg_version("opencv-python"),
            "scikit_image": get_pkg_version("scikit-image"),
            "cellpose": get_pkg_version("cellpose"),
        },
        "dataset": {
            "n_total": len(dataset),
            "has_real_inst": bool(dataset.has_real_inst),
            "has_debris": bool(dataset.has_debris),
            "split_unit": split_unit,
            "actual_split_counts_pct": actual_pct,
        },
        "model_param_counts": param_counts,
        "checkpoints": ckpt_meta,
        "tuned_spivg_params": spivg_params,
        "cellpose_variant": cp_variant,
        "tuned_cellpose_params": cp_params,
    }
    with open(OUT / "config.json", "w", encoding="utf-8") as f:
        json.dump(manifest_json, f, indent=2, default=json_default)

    print(f"\n[DONE] Bundle saved to {OUT} in {manifest_json['runtime_sec']}s", flush=True)


if __name__ == "__main__":
    main()
