#!/usr/bin/env python
import os
import sys
import argparse
import configparser
import logging
import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import RandAugment, AutoAugment, AutoAugmentPolicy
from PIL import Image
from sklearn.metrics import f1_score, precision_score

parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from models import ModelFactory

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%H:%M',
    stream=sys.stdout
)

# --- Constants ---
SPECIES_ORDER = [
    "0","1","1e","2","2e","3","3e",
    "4","4k","4x","5","5e","6",
    "7","7e","8","9","9e","9x"
]
NUM_SPECIES = len(SPECIES_ORDER)
SAMPLE_LOWER_LIMIT = 0
SAMPLE_UPPER_LIMIT = 100000
# --- Dataset ---
class FolderDistributionCSV(Dataset):
    def __init__(self, csv_file, root_dir, num_classes, transform=None, extensions=None):
        self.root_dir = root_dir
        self.transform = transform
        self.num_classes = num_classes
        self.extensions = extensions or {".png",".jpg",".jpeg",".tif",".tiff"}
        self.samples = []
        self._load_from_csv(csv_file)

    def _load_from_csv(self, csv_file):
        logging.info(f"Loading CSV: {csv_file}")
        with open(csv_file, newline="") as f:
            reader = __import__('csv').DictReader(f)
            for row in reader:
                folder = row["folder"].strip()
                try:
                    dist = [float(x) for x in row["labels"].split(",")]
                except:
                    continue
                if len(dist) != self.num_classes:
                    continue
                s = sum(dist)
                dist = [v/s for v in dist] if s > 0 else [0.]*self.num_classes
                folder_path = os.path.join(self.root_dir, folder)
                if not os.path.isdir(folder_path):
                    continue
                imgs = [i for i in os.listdir(folder_path)
                        if os.path.splitext(i)[1].lower() in self.extensions]
                n = len(imgs)
                if n == 0:
                    continue
                if n < SAMPLE_LOWER_LIMIT:
                    rpt = SAMPLE_LOWER_LIMIT // n
                    rem = SAMPLE_LOWER_LIMIT % n
                    imgs = imgs * rpt + random.sample(imgs, rem)
                elif n > SAMPLE_UPPER_LIMIT:
                    imgs = random.sample(imgs, SAMPLE_UPPER_LIMIT)
                for fn in imgs:
                    self.samples.append((
                        os.path.join(folder, fn),
                        torch.tensor(dist, dtype=torch.float32)
                    ))
        logging.info(f"  {len(self.samples)} samples loaded")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rel, dist = self.samples[idx]
        img_path = os.path.join(self.root_dir, rel)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            logging.warning("Skipping corrupt image %s: %s", img_path, e)
            return self.__getitem__((idx + 1) % len(self))
        if self.transform:
            img = self.transform(img)
        return img, dist.clone()

# --- Loss ---
class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, alpha=None, reduction="mean"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, logits, targets):
        ce = nn.functional.cross_entropy(logits, targets, reduction="none")
        p = torch.exp(-ce)
        loss = ((1-p)**self.gamma) * ce
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

# --- MixUp ---
def mixup_data(x, y, alpha=0.4):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    x2, y2 = x[idx], y[idx]
    return lam*x + (1-lam)*x2, lam*y + (1-lam)*y2

# --- Utils ---
def one_hot(labels, C):
    return torch.eye(C, device=labels.device)[labels]

# --- Main ---
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_dist.ini")
    args = parser.parse_args()

    cfg = configparser.ConfigParser()
    cfg.read(args.config)
    D = cfg["DEFAULT"]
    M = cfg["MODEL"] if "MODEL" in cfg else {}
    T = cfg["TRAINING"]
    F = cfg["FORMATS"]

    # Paths & data
    data_dir   = D.get("data_dir")
    csv_path   = D.get("csv")
    out_path   = D.get("model_output")
    resolution = D.getint("image_size")
    bs         = D.getint("batch_size", 32)
    val_ratio  = D.getfloat("val_ratio", 0.2)

    # Model setup
    model_type = D.get("model_type")
    variant    = D.get("variant", None)
    pretrained = not bool(D.get("pretrained_weights", "").strip())
    pw_path    = D.get("pretrained_weights", "").strip() or None
    fine_tune  = D.getboolean("fine_tune", False)
    drop_rate  = M.getfloat("drop_rate", 0.1) if "MODEL" in cfg else 0.1
    mlp_ratio  = M.getfloat("mlp_ratio", 4.0) if "MODEL" in cfg else 4.0

    # Optimization
    epochs    = T.getint("epochs", 100)
    lr        = T.getfloat("lr", 1e-3)
    wd        = T.getfloat("weight_decay", 1e-4)
    bbf       = T.getfloat("backbone_lr_factor", 0.1)
    use_soft  = T.getboolean("use_soft_labels", True)
    use_focal = T.getboolean("use_focal_loss", False)
    gamma_f   = T.getfloat("focal_gamma", 2.0)
    alpha_f   = T.getfloat("focal_alpha", 1.0)
    mixup_    = T.getboolean("mixup", False)
    mx_alpha  = T.getfloat("mixup_alpha", 0.4)
    aug_policy= T.get("augment_policy", "none").lower()
    onecycle  = T.getboolean("use_onecycle", False)
    max_lr    = T.getfloat("max_lr", lr)
    use_cos   = T.getboolean("use_cosine", True)
    min_lr    = T.getfloat("min_lr", 1e-5)
    pat_max   = T.getint("early_stopping_patience", 10)
    mon       = T.get("early_stopping_monitor", "val_f1")
    mode      = T.get("early_stopping_mode", "max")
    delta     = T.getfloat("early_stopping_min_delta", 1e-4)

    # Transforms
    aug_list = []
    if aug_policy == "randaugment":
        aug_list.append(RandAugment())
    elif aug_policy == "autoaugment":
        aug_list.append(AutoAugment(AutoAugmentPolicy.IMAGENET))

    train_tf = transforms.Compose([
        *aug_list,
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])
    val_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3),
    ])

    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Using device: {device}")

    # Dataset + loaders
    ds = FolderDistributionCSV(csv_path, data_dir, NUM_SPECIES, train_tf,
                               set(f".{e}" for e in F.get("image_formats").split(",")))
    N = len(ds)
    logging.info(f"{N} samples total")
    idxs = list(range(N))
    random.shuffle(idxs)
    split = int((1 - val_ratio) * N)
    tr_idx, vl_idx = idxs[:split], idxs[split:]
    sampler = WeightedRandomSampler([1.0]*len(tr_idx), len(tr_idx), replacement=True)
    tr_ds = torch.utils.data.Subset(ds, tr_idx)
    ds.transform = val_tf
    vl_ds = torch.utils.data.Subset(ds, vl_idx)

    train_loader = DataLoader(
        tr_ds, batch_size=bs, sampler=sampler,
        num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )
    val_loader = DataLoader(
        vl_ds, batch_size=bs, shuffle=False,
        num_workers=4, pin_memory=True,
        persistent_workers=True, prefetch_factor=2
    )
    logging.info(f"Train/Val: {len(tr_idx)}/{len(vl_idx)}")

    # Build model
    model_kwargs = dict(
        model_type=model_type,
        num_classes=NUM_SPECIES,
        input_shape=(3, resolution, resolution),
        variant=variant,
        fine_tune=fine_tune,
        dropout_rate=drop_rate,
        mlp_ratio=mlp_ratio,
        pretrained=pretrained
    )
    model = ModelFactory.build(**model_kwargs).to(device)
    if pw_path:
        sd = torch.load(pw_path, map_location=device)
        model.load_state_dict(sd, strict=False)

    # Loss
    if use_focal:
        criterion = FocalLoss(gamma=gamma_f, alpha=alpha_f)
    elif use_soft:
        criterion = nn.KLDivLoss(reduction="batchmean")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=0.1)

    # Param groups
    backbone_params = []
    head_params = []
    for n, p in model.named_parameters():
        if "head" in n or "classifier" in n:
            head_params.append(p)
        else:
            backbone_params.append(p)
    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": lr*bbf},
        {"params": head_params,     "lr": lr}
    ], lr=lr, weight_decay=wd)

    # Scheduler
    if onecycle:
        sched = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr, epochs=epochs, steps_per_epoch=len(train_loader)
        )
    elif use_cos:
        sched = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr
        )
    else:
        sched = None

    # Early stopping setup
    best_metric = -np.inf if mode=="max" else np.inf
    patience = 0
    best_ckpt = None

    # Training loop
    for ep in range(1, epochs+1):
        model.train()
        tloss = 0.0
        all_preds, all_targs = [], []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            if mixup_ and use_soft:
                xb, yb = mixup_data(xb, yb, mx_alpha)
            optimizer.zero_grad()
            out = model(xb)
            if use_soft:
                loss = criterion(torch.log_softmax(out, dim=1), yb)
                preds, targs = out.softmax(1), yb
            else:
                y_int = yb.argmax(1).long()
                loss = criterion(out, y_int)
                preds, targs = out.softmax(1), one_hot(y_int, NUM_SPECIES)
            loss.backward()
            optimizer.step()
            tloss += loss.item() * xb.size(0)
            all_preds.append(preds.detach().cpu())
            all_targs.append(targs.cpu())
        if sched:
            sched.step()

        P = torch.cat(all_preds).numpy()
        Tn = torch.cat(all_targs).numpy()
        tr_f1   = f1_score(Tn.argmax(1), P.argmax(1), average="weighted")
        tr_acc  = (P.argmax(1) == Tn.argmax(1)).mean()
        tr_prec = precision_score(Tn.argmax(1), P.argmax(1), average="weighted", zero_division=0)
        tloss  /= len(train_loader.dataset)

        model.eval()
        vloss = 0.0
        all_preds, all_targs = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                if use_soft:
                    loss = criterion(torch.log_softmax(out, dim=1), yb)
                    preds, targs = out.softmax(1), yb
                else:
                    y_int = yb.argmax(1).long()
                    loss = criterion(out, y_int)
                    preds, targs = out.softmax(1), one_hot(y_int, NUM_SPECIES)
                vloss += loss.item() * xb.size(0)
                all_preds.append(preds.cpu())
                all_targs.append(targs.cpu())
        P = torch.cat(all_preds).numpy()
        Tn = torch.cat(all_targs).numpy()
        vl_f1   = f1_score(Tn.argmax(1), P.argmax(1), average="weighted")
        vl_acc  = (P.argmax(1) == Tn.argmax(1)).mean()
        vl_prec = precision_score(Tn.argmax(1), P.argmax(1), average="weighted", zero_division=0)
        vloss  /= len(val_loader.dataset)

        # Early‐Stopping & Checkpoint
        curr     = {"val_loss": vloss, "val_f1": vl_f1}[mon]
        improved = (curr > best_metric + delta) if mode=="max" else (curr < best_metric - delta)
        if improved:
            best_metric = curr
            patience     = 0
            best_ckpt    = {
                "model_args": model_kwargs,
                "state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict()
            }
            torch.save(best_ckpt, out_path)
        else:
            patience += 1

        # Epoch summary
        logging.info(
            f"Epoch {ep}/{epochs} | "
            f"Train L={tloss:.4f} Acc={tr_acc:.4f} Prec={tr_prec:.4f} F1={tr_f1:.4f} | "
            f"Val   L={vloss:.4f} Acc={vl_acc:.4f} Prec={vl_prec:.4f} F1={vl_f1:.4f} | "
            f"Patience={patience}/{pat_max}"
        )

        if patience >= pat_max:
            break

    # Final save if never improved
    if best_ckpt is None:
        torch.save({
            "model_args": model_kwargs,
            "state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        }, out_path)

if __name__ == "__main__":
    main()
