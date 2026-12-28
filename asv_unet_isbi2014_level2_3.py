# ==============================================================================
# LEVEL 2 + LEVEL 3 BENCHMARK: ASV-UNet & Nucleus-Anchored Whole-Cell SPI-VG
# External Validation on Official ISBI 2014 Overlapping Cervical Cytology Dataset
# (45 Train [36 train / 9 val] -> 90 Test with True Overlapping Whole-Cell GT)
# ==============================================================================
import os, sys, time, json, random, math
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy import ndimage
from scipy.optimize import linear_sum_assignment
from scipy.stats import wilcoxon
from skimage.segmentation import watershed as sk_watershed
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# --- Auto-mount Google Drive if on Colab ---
if not os.path.exists("/content/drive/MyDrive"):
    try:
        from google.colab import drive
        drive.mount("/content/drive")
    except Exception as e:
        print(f"[WARN] Drive mount skipped: {e}")

# ==============================================================================
# 0. CONFIGURATION
# ==============================================================================
CFG = {
    "SEED": 42,
    "IMG_SIZE": 256,
    "ISBI_DIR": "/content/drive/MyDrive/papsmear_2026/isbi2014",
    "OUT_DIR": "/content/drive/MyDrive/papsmear_2026/isbi2014_asvunet_results",
    "EPOCHS": 60,
    "BATCH_SIZE": 4,
    "LR": 1e-3,
    "ACIP_CLAHE_CLIP": 2.0,
    "ACIP_CLAHE_GRID": [8, 8],
    "CGAM_CLASS_WEIGHTS": [1.0, 1.0, 5.0],
    "GEODESIC_EPS": 1e-3,
    "RUN_CELLPOSE": True,
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT = Path(CFG["OUT_DIR"])
CKPT_DIR = OUT / "checkpoints"
FIG_DIR = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CKPT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

def seed_everything(seed: int = 42):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

seed_everything(CFG["SEED"])
print(f"[INFO] Device: {DEVICE} | Output: {OUT}", flush=True)

# ==============================================================================
# 1. ISBI 2014 .MAT LOADER (WHOLE-CELL CYTOPLASM + NUCLEUS + OVERLAP RATIO)
# ==============================================================================
def to_uint8_rgb(img: np.ndarray, size: int) -> np.ndarray:
    arr = np.asarray(img, dtype=np.float32)
    if arr.max() <= 1.0 + 1e-5:
        arr = arr * 255.0
    u8 = np.clip(arr, 0, 255).astype(np.uint8)
    if u8.ndim == 2:
        rgb = cv2.cvtColor(u8, cv2.COLOR_GRAY2RGB)
    else:
        rgb = u8[:, :, :3]
    return cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)

def apply_acip(rgb_u8: np.ndarray, clip: float = 2.0, grid=(8, 8)) -> np.ndarray:
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=tuple(grid))
    l_eq = clahe.apply(l)
    out = cv2.cvtColor(cv2.merge([l_eq, a, b]), cv2.COLOR_LAB2RGB)
    return out.astype(np.float32) / 255.0

def load_isbi_split(img_mat_path: Path, gt_mat_path: Path, img_key: str, cyto_key: str, nuc_key: str, size: int):
    d_img = sio.loadmat(img_mat_path)
    d_gt = sio.loadmat(gt_mat_path)
    imgs = d_img[img_key]
    cytos = d_gt[cyto_key]
    nucs = d_gt[nuc_key]
    ov_raw = d_gt["OverlapRatio"]
    cell_nums = d_gt["CellNum"]

    records = []
    n = imgs.shape[0]
    for i in range(n):
        rgb = to_uint8_rgb(imgs[i, 0], size)
        acip = apply_acip(rgb, CFG["ACIP_CLAHE_CLIP"], CFG["ACIP_CLAHE_GRID"])

        # Nuclei binary mask (whole image)
        nuc_raw = (np.asarray(nucs[i, 0]) > 0).astype(np.uint8)
        nuc_bin = cv2.resize(nuc_raw, (size, size), interpolation=cv2.INTER_NEAREST)
        nuc_bin = (nuc_bin > 0).astype(np.uint8)

        # True individual overlapping whole-cell masks
        cell_arr = cytos[i, 0]
        gt_cells = []
        fg_union = np.zeros((size, size), dtype=np.uint8)
        for c_obj in cell_arr.flat:
            cm = (np.asarray(c_obj) > 0).astype(np.uint8)
            if cm.ndim != 2 or cm.sum() == 0:
                continue
            cm_r = (cv2.resize(cm, (size, size), interpolation=cv2.INTER_NEAREST) > 0).astype(np.uint8)
            if cm_r.sum() > 0:
                gt_cells.append(cm_r)
                fg_union = np.maximum(fg_union, cm_r)
        fg_union = np.maximum(fg_union, nuc_bin)

        # Build disjoint whole-cell GT instance map (for AJI comparison)
        # Non-overlapping pixels keep their exact cell ID; overlapping pixels
        # are assigned to the nearest cell centroid (Voronoi bisector).
        gt_disjoint = np.zeros((size, size), dtype=np.int32)
        if len(gt_cells) > 0:
            stack = np.stack(gt_cells, axis=0)  # (K, H, W)
            cnt = stack.sum(axis=0)
            # Assign unique non-overlapping pixels directly
            for ci in range(len(gt_cells)):
                uniq = (stack[ci] == 1) & (cnt == 1)
                gt_disjoint[uniq] = ci + 1
            # Resolve overlapping pixels by distance to each cell's nucleus/centroid
            ov_mask = cnt > 1
            if np.any(ov_mask):
                yy, xx = np.where(ov_mask)
                centroids = []
                for ci, cm_r in enumerate(gt_cells):
                    nuc_in = cm_r & nuc_bin
                    pts = np.argwhere(nuc_in > 0) if nuc_in.sum() > 0 else np.argwhere(cm_r > 0)
                    centroids.append(pts.mean(axis=0))
                centroids = np.array(centroids)  # (K, 2)
                best_id = np.zeros(len(yy), dtype=np.int32)
                for p_idx in range(len(yy)):
                    y, x = yy[p_idx], xx[p_idx]
                    active = np.where(stack[:, y, x] == 1)[0]
                    dists = ((centroids[active, 0] - y) ** 2 + (centroids[active, 1] - x) ** 2)
                    best_id[p_idx] = active[int(np.argmin(dists))] + 1
                gt_disjoint[yy, xx] = best_id

        ov_val = float(np.mean(ov_raw[i])) if ov_raw.ndim == 2 else float(ov_raw[i])
        records.append({
            "stem": f"{img_key}_{i:03d}",
            "rgb_u8": rgb,
            "x_raw": np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1)),
            "x_acip": np.transpose(acip, (2, 0, 1)),
            "fg_bin": fg_union,
            "nuc_bin": nuc_bin,
            "gt_cells": gt_cells,         # list of true overlapping whole-cell masks
            "gt_disjoint": gt_disjoint,   # disjoint whole-cell instance map
            "n_cells": len(gt_cells),
            "overlap_ratio": ov_val,
        })
    return records

ISBI_DIR = Path(CFG["ISBI_DIR"])
all_train = load_isbi_split(
    ISBI_DIR / "isbi_train.mat", ISBI_DIR / "isbi_train_GT.mat",
    "ISBI_Train", "train_Cytoplasm", "train_Nuclei", CFG["IMG_SIZE"]
)
test_recs = load_isbi_split(
    ISBI_DIR / "isbi_test90.mat", ISBI_DIR / "isbi_test90_GT.mat",
    "ISBI_Test90", "test_Cytoplasm", "test_Nuclei", CFG["IMG_SIZE"]
)

# Deterministic 36 train / 9 val split from the 45 official training images
rng = np.random.RandomState(CFG["SEED"])
perm = rng.permutation(len(all_train))
train_recs = [all_train[i] for i in perm[:36]]
val_recs   = [all_train[i] for i in perm[36:]]

print(f"[DATA] ISBI 2014 loaded: Train={len(train_recs)}, Val={len(val_recs)}, Test={len(test_recs)} "
      f"(total test cells={sum(r['n_cells'] for r in test_recs)})", flush=True)

# ==============================================================================
# 2. MODELS (EXACT ASV-UNet ARCHITECTURES + LIGHTWEIGHT NUCLEUS SEED HEAD)
# ==============================================================================
class DoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
            nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_c), nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class ResDoubleConv(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        self.conv = DoubleConv(in_c, out_c)
        self.skip = nn.Conv2d(in_c, out_c, 1, bias=False) if in_c != out_c else nn.Identity()
    def forward(self, x): return self.conv(x) + self.skip(x)

class UNet(nn.Module):
    def __init__(self, in_c=3, out_c=1, base=32):
        super().__init__()
        self.d1 = DoubleConv(in_c, base)
        self.d2 = DoubleConv(base, base*2)
        self.d3 = DoubleConv(base*2, base*4)
        self.d4 = DoubleConv(base*4, base*8)
        self.bot = DoubleConv(base*8, base*16)
        self.u4 = nn.ConvTranspose2d(base*16, base*8, 2, stride=2); self.c4 = DoubleConv(base*16, base*8)
        self.u3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2);  self.c3 = DoubleConv(base*8, base*4)
        self.u2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2);  self.c2 = DoubleConv(base*4, base*2)
        self.u1 = nn.ConvTranspose2d(base*2, base, 2, stride=2);    self.c1 = DoubleConv(base*2, base)
        self.head = nn.Conv2d(base, out_c, 1)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(self.pool(e1))
        e3 = self.d3(self.pool(e2)); e4 = self.d4(self.pool(e3))
        b = self.bot(self.pool(e4))
        x = self.c4(torch.cat([self.u4(b), e4], 1))
        x = self.c3(torch.cat([self.u3(x), e3], 1))
        x = self.c2(torch.cat([self.u2(x), e2], 1))
        x = self.c1(torch.cat([self.u1(x), e1], 1))
        return self.head(x)

class ResUNet(nn.Module):
    def __init__(self, in_c=3, out_c=1, base=32):
        super().__init__()
        self.d1 = ResDoubleConv(in_c, base)
        self.d2 = ResDoubleConv(base, base*2)
        self.d3 = ResDoubleConv(base*2, base*4)
        self.d4 = ResDoubleConv(base*4, base*8)
        self.bot = ResDoubleConv(base*8, base*16)
        self.u4 = nn.ConvTranspose2d(base*16, base*8, 2, stride=2); self.c4 = ResDoubleConv(base*16, base*8)
        self.u3 = nn.ConvTranspose2d(base*8, base*4, 2, stride=2);  self.c3 = ResDoubleConv(base*8, base*4)
        self.u2 = nn.ConvTranspose2d(base*4, base*2, 2, stride=2);  self.c2 = ResDoubleConv(base*4, base*2)
        self.u1 = nn.ConvTranspose2d(base*2, base, 2, stride=2);    self.c1 = ResDoubleConv(base*2, base)
        self.head = nn.Conv2d(base, out_c, 1)
        self.pool = nn.MaxPool2d(2)
    def forward(self, x):
        e1 = self.d1(x); e2 = self.d2(self.pool(e1))
        e3 = self.d3(self.pool(e2)); e4 = self.d4(self.pool(e3))
        b = self.bot(self.pool(e4))
        x = self.c4(torch.cat([self.u4(b), e4], 1))
        x = self.c3(torch.cat([self.u3(x), e3], 1))
        x = self.c2(torch.cat([self.u2(x), e2], 1))
        x = self.c1(torch.cat([self.u1(x), e1], 1))
        return self.head(x)

class CGAM(nn.Module):
    def __init__(self, in_c=3, num_classes=3, base=32):
        super().__init__()
        self.backbone = UNet(in_c, num_classes, base=base)
    def forward(self, x):
        return self.backbone(x)

# ==============================================================================
# 3. DATASET WITH LIGHT GEOMETRIC AUGMENTATION (TRAIN ONLY)
# ==============================================================================
class ISBIDataset(Dataset):
    def __init__(self, recs, augment=False):
        self.recs = recs
        self.augment = augment
    def __len__(self): return len(self.recs)
    def __getitem__(self, idx):
        r = self.recs[idx]
        xr = r["x_raw"].copy()
        xa = r["x_acip"].copy()
        fg = r["fg_bin"].copy()
        nc = r["nuc_bin"].copy()
        if self.augment:
            if random.random() < 0.5:
                xr = xr[:, :, ::-1].copy(); xa = xa[:, :, ::-1].copy()
                fg = fg[:, ::-1].copy(); nc = nc[:, ::-1].copy()
            if random.random() < 0.5:
                xr = xr[:, ::-1, :].copy(); xa = xa[:, ::-1, :].copy()
                fg = fg[::-1, :].copy(); nc = nc[::-1, :].copy()
            k = random.randint(0, 3)
            if k > 0:
                xr = np.rot90(xr, k, axes=(1, 2)).copy()
                xa = np.rot90(xa, k, axes=(1, 2)).copy()
                fg = np.rot90(fg, k).copy(); nc = np.rot90(nc, k).copy()
        # 3-class CGAM target: 0=BG, 1=Whole Cell, 2=1-px Outer Halo
        dil = cv2.dilate(fg, np.ones((3, 3), np.uint8), iterations=1)
        halo = ((dil == 1) & (fg == 0)).astype(np.uint8)
        cgam_y = np.zeros_like(fg, dtype=np.int64)
        cgam_y[fg == 1] = 1
        cgam_y[halo == 1] = 2
        return {
            "x_raw": torch.from_numpy(xr),
            "x_acip": torch.from_numpy(xa),
            "y_fg": torch.from_numpy(fg[None, ...].astype(np.float32)),
            "y_nuc": torch.from_numpy(nc[None, ...].astype(np.float32)),
            "y_cgam": torch.from_numpy(cgam_y),
        }

tr_loader = DataLoader(ISBIDataset(train_recs, augment=True), batch_size=CFG["BATCH_SIZE"], shuffle=True)
va_loader = DataLoader(ISBIDataset(val_recs, augment=False), batch_size=CFG["BATCH_SIZE"], shuffle=False)

def bce_dice_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1.0) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1.0)).mean()
    return 0.5 * bce + 0.5 * dice

def train_binary(name, model, x_key, y_key):
    ckpt = CKPT_DIR / f"{name}.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f"[LOAD] {name}", flush=True)
        return model
    opt = torch.optim.Adam(model.parameters(), lr=CFG["LR"])
    best_val = 1e9
    t0 = time.time()
    for ep in range(1, CFG["EPOCHS"] + 1):
        model.train()
        for b in tr_loader:
            opt.zero_grad()
            loss = bce_dice_loss(model(b[x_key].to(DEVICE)), b[y_key].to(DEVICE))
            loss.backward(); opt.step()
        model.eval(); vl = []
        with torch.no_grad():
            for b in va_loader:
                vl.append(bce_dice_loss(model(b[x_key].to(DEVICE)), b[y_key].to(DEVICE)).item())
        mv = float(np.mean(vl))
        if mv < best_val:
            best_val = mv
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    print(f"[TRAINED] {name} | best_val_loss={best_val:.4f} | {time.time()-t0:.1f}s", flush=True)
    return model

def train_cgam(name, model):
    ckpt = CKPT_DIR / f"{name}.pt"
    if ckpt.exists():
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        print(f"[LOAD] {name}", flush=True)
        return model
    opt = torch.optim.Adam(model.parameters(), lr=CFG["LR"])
    w = torch.tensor(CFG["CGAM_CLASS_WEIGHTS"], dtype=torch.float32, device=DEVICE)
    ce = nn.CrossEntropyLoss(weight=w)
    best_val = 1e9
    t0 = time.time()
    for ep in range(1, CFG["EPOCHS"] + 1):
        model.train()
        for b in tr_loader:
            opt.zero_grad()
            loss = ce(model(b["x_acip"].to(DEVICE)), b["y_cgam"].to(DEVICE))
            loss.backward(); opt.step()
        model.eval(); vl = []
        with torch.no_grad():
            for b in va_loader:
                vl.append(ce(model(b["x_acip"].to(DEVICE)), b["y_cgam"].to(DEVICE)).item())
        mv = float(np.mean(vl))
        if mv < best_val:
            best_val = mv
            torch.save(model.state_dict(), ckpt)
    model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
    print(f"[TRAINED] {name} | best_val_loss={best_val:.4f} | {time.time()-t0:.1f}s", flush=True)
    return model

unet_raw   = train_binary("isbi_unet_raw",   UNet(3, 1).to(DEVICE),    "x_raw",  "y_fg")
res_acip   = train_binary("isbi_res_acip",   ResUNet(3, 1).to(DEVICE), "x_acip", "y_fg")
cgam_model = train_cgam("isbi_cgam",         CGAM(3, 3).to(DEVICE))
# Level 3 Nucleus Seed Anchor Head (used ONLY as internal seed markers inside whole-cell fg_s3!)
nuc_head   = train_binary("isbi_nuc_anchor", UNet(3, 1, base=16).to(DEVICE), "x_acip", "y_nuc")

# ==============================================================================
# 4. STAGE 3 FUSION & PARTITIONING (A12, A13, A14, AND LEVEL-3 A15_NucSPI_VG)
# ==============================================================================
FUSION_FD = {
    "t_res_hi": 0.49, "t_res_lo": 0.38, "t_cell_edge": 0.35, "t_art_edge": 0.10,
    "t_raw_hi": 0.49, "t_cell_raw": 0.40, "t_art_gate": 0.70, "t_cell_gate": 0.20,
    "min_comp_area": 5,
}

def remove_small(mask_bin, min_area=5):
    u8 = (mask_bin > 0).astype(np.uint8)
    n, lbl, stats, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    out = np.zeros_like(u8)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= min_area:
            out[lbl == i] = 1
    return out

def fuse_stage3(p_res, p_raw, p_cgam, fd=FUSION_FD):
    p_cell, p_art = p_cgam[1], p_cgam[2]
    m1 = p_res >= fd["t_res_hi"]
    m2 = (p_res >= fd["t_res_lo"]) & (p_cell >= fd["t_cell_edge"]) & (p_art < fd["t_art_edge"])
    m3 = (p_raw >= fd["t_raw_hi"]) & (p_cell >= fd["t_cell_raw"])
    fg = (m1 | m2 | m3) & ~((p_art >= fd["t_art_gate"]) & (p_cell < fd["t_cell_gate"]))
    return remove_small(fg.astype(np.uint8), fd["min_comp_area"])

def partition_cc(fg):
    return cv2.connectedComponents((fg > 0).astype(np.uint8), connectivity=8)[1].astype(np.int32)

def partition_ord_ws(fg):
    u8 = (fg > 0).astype(np.uint8)
    if u8.sum() == 0: return np.zeros_like(u8, dtype=np.int32)
    dist = ndimage.distance_transform_edt(u8)
    if dist.max() <= 0: return u8.astype(np.int32)
    core = ((dist > 0.30 * dist.max()) & (u8 == 1)).astype(np.uint8)
    n_c, markers = cv2.connectedComponents(core, connectivity=8)
    if n_c <= 2: return partition_cc(u8)
    inst = sk_watershed(-dist, markers=markers, mask=(u8 == 1), connectivity=2).astype(np.int32)
    un = (u8 == 1) & (inst == 0)
    if np.any(un):
        n_ex, ex = cv2.connectedComponents(un.astype(np.uint8), connectivity=8)
        base = int(inst.max())
        for eid in range(1, n_ex): inst[ex == eid] = base + eid
    return inst

def geodesic_grow_from_markers(fg_u8, markers, p_art, alpha=2.0, eps=1e-3):
    """Exact SPI-VG geodesic Voronoi-watershed growth inside whole-cell fg_u8."""
    import heapq
    H, W = fg_u8.shape
    cost = np.maximum(eps, 1.0 + alpha * np.clip(p_art, 0.0, 1.0)).astype(np.float64)
    dist_map = np.full((H, W), np.inf, dtype=np.float64)
    labels = np.zeros((H, W), dtype=np.int32)
    heap = []
    ys, xs = np.where((markers > 0) & (fg_u8 == 1))
    for y, x in zip(ys, xs):
        lbl = int(markers[y, x])
        dist_map[y, x] = 0.0
        labels[y, x] = lbl
        heapq.heappush(heap, (0.0, int(y), int(x), lbl))
    nbrs = [(-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, 1.4142), (-1, 1, 1.4142), (1, -1, 1.4142), (1, 1, 1.4142)]
    while heap:
        d, y, x, lbl = heapq.heappop(heap)
        if d > dist_map[y, x]:
            continue
        for dy, dx, step in nbrs:
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and fg_u8[ny, nx] == 1:
                nd = d + step * cost[ny, nx]
                if nd < dist_map[ny, nx]:
                    dist_map[ny, nx] = nd
                    labels[ny, nx] = lbl
                    heapq.heappush(heap, (nd, ny, nx, lbl))
    un = (fg_u8 == 1) & (labels == 0)
    if np.any(un):
        n_ex, ex = cv2.connectedComponents(un.astype(np.uint8), connectivity=8)
        base = int(labels.max())
        for eid in range(1, n_ex): labels[ex == eid] = base + eid
    return labels

def partition_spi_vg(fg, p_cell, p_art, tau_seed=0.30, alpha=2.0, min_seed_area=5):
    u8 = (fg > 0).astype(np.uint8)
    if u8.sum() == 0: return np.zeros_like(u8, dtype=np.int32)
    edt = ndimage.distance_transform_edt(u8)
    edt_norm = edt / max(float(edt.max()), 1e-6)
    score = edt_norm * np.clip(p_cell, 0.0, 1.0) * np.clip(1.0 - p_art, 0.0, 1.0)
    seed_bin = ((score >= tau_seed) & (u8 == 1)).astype(np.uint8)
    seed_bin = remove_small(seed_bin, min_seed_area)
    n_c, markers = cv2.connectedComponents(seed_bin, connectivity=8)
    if n_c <= 1:
        return partition_cc(u8)
    return geodesic_grow_from_markers(u8, markers, p_art, alpha=alpha, eps=CFG["GEODESIC_EPS"])

def partition_nuc_anchored_spi_vg(fg, p_cell, p_art, p_nuc, tau_nuc=0.50, alpha=2.0, min_nuc_area=4):
    """
    LEVEL 3: Whole-Cell Nucleus-Anchored SPI-VG (A15_NucSPI_VG).
    - Target remains the COMPLETE CELL (cytoplasm + nucleus) inside debris-free fg_s3.
    - Internal nucleus detections serve ONLY as seed anchors to split overlapping cytoplasms.
    - Any foreground component without a detected nucleus falls back to standard SPI-VG seeds.
    """
    u8 = (fg > 0).astype(np.uint8)
    if u8.sum() == 0: return np.zeros_like(u8, dtype=np.int32)
    nuc_seed = ((p_nuc >= tau_nuc) & (u8 == 1)).astype(np.uint8)
    nuc_seed = remove_small(nuc_seed, min_nuc_area)
    n_nuc, markers = cv2.connectedComponents(nuc_seed, connectivity=8)

    # Fallback: for any fg connected component that has no nucleus seed, place a standard SPI-VG seed
    n_fg, fg_cc = cv2.connectedComponents(u8, connectivity=8)
    next_id = int(markers.max()) + 1
    for cid in range(1, n_fg):
        comp = (fg_cc == cid)
        if not np.any(markers[comp] > 0):
            edt_c = ndimage.distance_transform_edt(comp.astype(np.uint8))
            if edt_c.max() > 0:
                ym, xm = np.unravel_index(np.argmax(edt_c), edt_c.shape)
                markers[ym, xm] = next_id
                next_id += 1
    if markers.max() == 0:
        return partition_cc(u8)
    return geodesic_grow_from_markers(u8, markers, p_art, alpha=alpha, eps=CFG["GEODESIC_EPS"])

# ==============================================================================
# 5. EVALUATION METRICS (BOTH DISJOINT AJI & OFFICIAL ISBI OVERLAPPING CELL-LEVEL)
# ==============================================================================
def compute_aji(gt_inst, pred_inst):
    g_ids = [int(i) for i in np.unique(gt_inst) if i > 0]
    p_ids = [int(i) for i in np.unique(pred_inst) if i > 0]
    if not g_ids and not p_ids: return 1.0
    if not g_ids or not p_ids:  return 0.0
    used_p = set()
    c_inter = 0.0; c_union = 0.0
    for g in g_ids:
        gm = (gt_inst == g); ga = gm.sum()
        best_iou, best_p, best_in, best_un = -1.0, None, 0.0, ga
        for p in p_ids:
            pm = (pred_inst == p)
            inter = float(np.logical_and(gm, pm).sum())
            if inter > 0:
                un = float(ga + pm.sum() - inter)
                iou = inter / un
                if iou > best_iou:
                    best_iou, best_p, best_in, best_un = iou, p, inter, un
        if best_p is not None:
            used_p.add(best_p)
            c_inter += best_in; c_union += best_un
        else:
            c_union += ga
    for p in p_ids:
        if p not in used_p:
            c_union += float((pred_inst == p).sum())
    return c_inter / max(c_union, 1.0)

def evaluate_isbi_sample(rec, pred_inst):
    fg_gt = rec["fg_bin"] > 0
    fg_pr = pred_inst > 0
    inter_fg = np.logical_and(fg_gt, fg_pr).sum()
    dice_fg = float((2.0 * inter_fg) / max(fg_gt.sum() + fg_pr.sum(), 1))

    # 1. Disjoint whole-cell AJI
    aji = compute_aji(rec["gt_disjoint"], pred_inst)

    # 2. True overlapping whole-cell matching (Hungarian on IoU & ISBI Dice >= 0.70)
    gt_cells = rec["gt_cells"]
    p_ids = [int(i) for i in np.unique(pred_inst) if i > 0]
    K, M = len(gt_cells), len(p_ids)
    iou_mat = np.zeros((K, M), dtype=np.float64)
    dc_mat  = np.zeros((K, M), dtype=np.float64)
    for gi, gm in enumerate(gt_cells):
        ga = gm.sum()
        for pi, p in enumerate(p_ids):
            pm = (pred_inst == p)
            inter = np.logical_and(gm > 0, pm).sum()
            if inter > 0:
                pa = pm.sum()
                iou_mat[gi, pi] = inter / (ga + pa - inter)
                dc_mat[gi, pi]  = 2.0 * inter / (ga + pa)

    # Inst-F1 @ IoU >= 0.50 (consistent with main paper)
    tp50 = 0
    if K > 0 and M > 0:
        r_i, c_i = linear_sum_assignment(-iou_mat)
        tp50 = int(sum(iou_mat[r, c] >= 0.50 for r, c in zip(r_i, c_i)))
    fp50 = M - tp50; fn50 = K - tp50
    f1_50 = (2.0 * tp50) / max(2 * tp50 + fp50 + fn50, 1)

    # Official ISBI 2014 metric: Good-cell Dice (DC >= 0.70) & Object FNR (FNR_o)
    good_dices = []
    if K > 0 and M > 0:
        r_d, c_d = linear_sum_assignment(-dc_mat)
        for r, c in zip(r_d, c_d):
            if dc_mat[r, c] >= 0.70:
                good_dices.append(dc_mat[r, c])
    fnr_o = (K - len(good_dices)) / max(K, 1)
    dc_good = float(np.mean(good_dices)) if good_dices else 0.0

    return {
        "FG_Dice": dice_fg, "AJI": aji,
        "Inst_F1_50": f1_50, "TP50": tp50, "FP50": fp50, "FN50": fn50,
        "ISBI_DC_good": dc_good, "ISBI_FNR_o": fnr_o, "ISBI_Matched70": len(good_dices), "N_GT": K
    }

# ==============================================================================
# 6. INFERENCE ON VAL (TUNE tau_seed & tau_nuc) -> TEST (N = 90)
# ==============================================================================
def run_branch_probs(recs):
    unet_raw.eval(); res_acip.eval(); cgam_model.eval(); nuc_head.eval()
    out = []
    with torch.no_grad():
        for r in recs:
            xr = torch.from_numpy(r["x_raw"][None]).to(DEVICE)
            xa = torch.from_numpy(r["x_acip"][None]).to(DEVICE)
            p_raw  = torch.sigmoid(unet_raw(xr))[0, 0].cpu().numpy()
            p_res  = torch.sigmoid(res_acip(xa))[0, 0].cpu().numpy()
            p_cgam = F.softmax(cgam_model(xa), dim=1)[0].cpu().numpy()
            p_nuc  = torch.sigmoid(nuc_head(xa))[0, 0].cpu().numpy()
            fg_s3  = fuse_stage3(p_res, p_raw, p_cgam)
            out.append({"rec": r, "p_cgam": p_cgam, "p_nuc": p_nuc, "fg_s3": fg_s3})
    return out

val_cache = run_branch_probs(val_recs)
test_cache = run_branch_probs(test_recs)

# Tune A14_SPI_VG on val (9 images)
best_a14, best_a14_s = (0.30, 2.0), -1.0
for tau in [0.18, 0.25, 0.30, 0.38]:
    for alpha in [1.0, 2.0]:
        sc = np.mean([evaluate_isbi_sample(x["rec"], partition_spi_vg(x["fg_s3"], x["p_cgam"][1], x["p_cgam"][2], tau, alpha))["AJI"] for x in val_cache])
        if sc > best_a14_s:
            best_a14_s, best_a14 = sc, (tau, alpha)

# Tune A15_NucSPI_VG on val (9 images)
best_a15, best_a15_s = (0.50, 2.0), -1.0
for tnuc in [0.35, 0.50, 0.65]:
    for alpha in [1.0, 2.0]:
        sc = np.mean([evaluate_isbi_sample(x["rec"], partition_nuc_anchored_spi_vg(x["fg_s3"], x["p_cgam"][1], x["p_cgam"][2], x["p_nuc"], tnuc, alpha))["AJI"] for x in val_cache])
        if sc > best_a15_s:
            best_a15_s, best_a15 = sc, (tnuc, alpha)

print(f"[VAL TUNED] A14_SPI_VG={best_a14} (val_AJI={best_a14_s:.4f}) | A15_NucSPI_VG={best_a15} (val_AJI={best_a15_s:.4f})", flush=True)

# Optional Cellpose benchmark on ISBI 2014
cp_model = None
if CFG["RUN_CELLPOSE"]:
    try:
        from cellpose import models as cp_models
        cp_model = cp_models.CellposeModel(gpu=torch.cuda.is_available(), model_type="cyto3")
        print("[INFO] Cellpose cyto3 loaded for ISBI 2014 comparison.", flush=True)
    except Exception as e:
        print(f"[WARN] Cellpose skipped: {e}", flush=True)

rows = []
vis_samples = []
for idx_t, item in enumerate(test_cache):
    r = item["rec"]
    fg_s3 = item["fg_s3"]
    preds = {
        "A12_CC":        partition_cc(fg_s3),
        "A13_OrdWS":     partition_ord_ws(fg_s3),
        "A14_SPI_VG":    partition_spi_vg(fg_s3, item["p_cgam"][1], item["p_cgam"][2], best_a14[0], best_a14[1]),
        "A15_NucSPI_VG": partition_nuc_anchored_spi_vg(fg_s3, item["p_cgam"][1], item["p_cgam"][2], item["p_nuc"], best_a15[0], best_a15[1]),
    }
    if cp_model is not None:
        cp_out = cp_model.eval(r["rgb_u8"], channels=[0, 0], diameter=75.0, flow_threshold=0.2, cellprob_threshold=0.0)
        preds["Cellpose_cyto3"] = cp_out[0].astype(np.int32)

    for m_name, p_inst in preds.items():
        met = evaluate_isbi_sample(r, p_inst)
        met["stem"] = r["stem"]
        met["method"] = m_name
        met["overlap_ratio"] = r["overlap_ratio"]
        rows.append(met)

    if idx_t in [0, 15, 30, 50, 70, 85]:
        vis_samples.append((r, preds))

df_res = pd.DataFrame(rows)
df_res.to_csv(OUT / "isbi2014_per_image_test90.csv", index=False)

# Summary table
summary = df_res.groupby("method", sort=False).agg(
    FG_Dice=("FG_Dice", "mean"),
    AJI_mean=("AJI", "mean"),
    AJI_std=("AJI", "std"),
    InstF1_50=("Inst_F1_50", "mean"),
    ISBI_DC_good=("ISBI_DC_good", "mean"),
    ISBI_FNR_o=("ISBI_FNR_o", "mean"),
    TP50=("TP50", "sum"),
    FP50=("FP50", "sum"),
    FN50=("FN50", "sum"),
).reset_index()
summary.to_csv(OUT / "isbi2014_summary_test90.csv", index=False)
print("\n=== ISBI 2014 EXTERNAL VALIDATION SUMMARY (N=90 TEST, TRUE OVERLAPPING WHOLE-CELL GT) ===")
print(summary.to_string(index=False))

# Paired Wilcoxon tests vs A15_NucSPI_VG and A14_SPI_VG
print("\n=== PAIRED WILCOXON ON ISBI 2014 (N=90) ===")
def w_p(a, b):
    d = np.asarray(a) - np.asarray(b)
    if np.allclose(d, 0): return np.nan
    return float(wilcoxon(d, zero_method="wilcox").pvalue)

a15_df = df_res[df_res["method"] == "A15_NucSPI_VG"].set_index("stem")
for comp in ["A12_CC", "A13_OrdWS", "A14_SPI_VG", "Cellpose_cyto3"]:
    if comp not in df_res["method"].unique(): continue
    c_df = df_res[df_res["method"] == comp].set_index("stem").reindex(a15_df.index)
    print(f"A15_NucSPI_VG vs {comp:15s} | dAJI={(a15_df['AJI']-c_df['AJI']).mean():+.4f} (p={w_p(a15_df['AJI'], c_df['AJI']):.3e}) "
          f"| dInstF1={(a15_df['Inst_F1_50']-c_df['Inst_F1_50']).mean():+.4f} (p={w_p(a15_df['Inst_F1_50'], c_df['Inst_F1_50']):.3e}) "
          f"| dFNRo={(a15_df['ISBI_FNR_o']-c_df['ISBI_FNR_o']).mean():+.4f}")

# Save qualitative figure (300 DPI)
def color_inst(inst):
    rng_c = np.random.RandomState(42)
    ids = [i for i in np.unique(inst) if i > 0]
    vis = np.zeros((*inst.shape, 3), dtype=np.uint8)
    for cid in ids:
        vis[inst == cid] = rng_c.randint(60, 255, size=3)
    return vis

cols = ["RGB", "GT_Disjoint", "A12_CC", "A13_OrdWS", "A14_SPI_VG", "A15_NucSPI_VG"]
if "Cellpose_cyto3" in df_res["method"].unique():
    cols.append("Cellpose_cyto3")

fig, axes = plt.subplots(len(vis_samples), len(cols), figsize=(2.6 * len(cols), 2.5 * len(vis_samples)), dpi=300)
for ri, (r, pr) in enumerate(vis_samples):
    for ci, cname in enumerate(cols):
        ax = axes[ri, ci]
        if cname == "RGB":
            ax.imshow(r["rgb_u8"])
            ax.set_ylabel(f"{r['stem']}\n(N={r['n_cells']}, Ov={r['overlap_ratio']:.2f})", fontsize=7)
        elif cname == "GT_Disjoint":
            ax.imshow(color_inst(r["gt_disjoint"]))
        else:
            ax.imshow(color_inst(pr[cname]))
        if ri == 0:
            ax.set_title(cname, fontsize=8, fontweight="bold")
        ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout()
fig.savefig(FIG_DIR / "ISBI2014_Qualitative_Comparison_300dpi.png", dpi=300, bbox_inches="tight")
plt.close(fig)
print(f"\n[DONE] Saved CSVs & 300-DPI Figure to {OUT}", flush=True)