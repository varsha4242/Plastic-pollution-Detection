"""
Train the material classifier (ResNet18, ImageNet-pretrained).

    python train_classifier.py --epochs 25                # provided split (leakage-prone, see below)
    python train_classifier.py --epochs 25 --grouped      # HONEST: validate on videos never seen in training

Why --grouped exists: every val/test video also appears in train, and consecutive
video frames are near-identical, so the provided split rewards memorising the
video. --grouped holds out whole videos (classes from a single video -- glass,
take_away_container -- cannot be held out and are reported as untestable).
Its per-class recall on unseen videos is the number to quote.

Training recipe: 2 warm-up epochs with the backbone frozen, then full fine-tune;
class-weighted cross-entropy + label smoothing; cosine LR; AMP on GPU.
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.classification.model import build_model, get_transforms
from src.data.grouped_split import collect, grouped_split, summarize, leakage_report
from src.utils.config import (CLASSIFICATION_RAW_DIR, CLASSIFIER_MODEL_DIR, CLASSIFIER_WEIGHTS,
                              CLASSIFIER_LABELS_FILE, CLASSIFIER_EVAL_REPORT, IMG_SIZE, RANDOM_SEED)


class FileListDataset(Dataset):
    def __init__(self, rows, class_to_idx, transform):
        self.rows, self.c2i, self.tf = rows, class_to_idx, transform
        self.samples = [(r["path"], class_to_idx[r["cls"]]) for r in rows]

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        p, y = self.samples[i]
        return self.tf(Image.open(p).convert("RGB")), y


def class_weights(samples, n):
    counts = torch.zeros(n)
    for _, y in samples:
        counts[y] += 1
    return counts.sum() / (n * counts.clamp(min=1))


@torch.no_grad()
def evaluate(model, loader, device, n_classes):
    model.eval()
    correct = torch.zeros(n_classes); total = torch.zeros(n_classes)
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        for t, p in zip(y, pred):
            total[t] += 1; correct[t] += int(t == p)
    return correct.sum().item() / max(total.sum().item(), 1), {i: (correct[i] / total[i]).item() if total[i] else None for i in range(n_classes)}


def train(epochs=25, batch_size=32, lr=3e-4, device=None, grouped=False, warmup=2):
    torch.manual_seed(RANDOM_SEED)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    classes = sorted(os.listdir(os.path.join(CLASSIFICATION_RAW_DIR, "train")))
    c2i = {c: i for i, c in enumerate(classes)}
    print(f"[INFO] device={device} classes={classes}")

    rows = collect()
    leak = leakage_report(rows)
    print(f"[INFO] provided split: {leak['test_videos_also_in_train']}/{leak['test_videos_total']} test videos also in train")
    if grouped:
        sp = grouped_split(rows)
        tr_rows, va_rows = sp["train"], sp["heldout"]
        print(f"[INFO] GROUPED split: {summarize(sp)['train_images']} train / {summarize(sp)['heldout_images']} unseen-video val; "
              f"untestable classes: {sp['untestable_classes']}")
    else:
        tr_rows = [r for r in rows if r["orig_split"] == "train"]
        va_rows = [r for r in rows if r["orig_split"] == "val"]
        print("[WARN] provided split leaks videos across train/val -> val accuracy will be optimistic. Use --grouped for an honest number.")

    tr_ds = FileListDataset(tr_rows, c2i, get_transforms(IMG_SIZE, True))
    va_ds = FileListDataset(va_rows, c2i, get_transforms(IMG_SIZE, False))
    tl = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    vl = DataLoader(va_ds, batch_size=batch_size, num_workers=2)

    model = build_model(len(classes), pretrained=True).to(device)
    crit = nn.CrossEntropyLoss(weight=class_weights(tr_ds.samples, len(classes)).to(device), label_smoothing=0.1)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    os.makedirs(CLASSIFIER_MODEL_DIR, exist_ok=True)

    def set_backbone(train_it):
        for n_, p_ in model.named_parameters():
            if not n_.startswith("fc."):
                p_.requires_grad = train_it

    set_backbone(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr * 3, weight_decay=1e-4)
    sched = None
    best, hist, best_per_class = 0.0, [], {}
    for ep in range(1, epochs + 1):
        if ep == warmup + 1:
            set_backbone(True)
            opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs - warmup))
        t0 = time.time(); model.train(); tot = ok = n = 0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                out = model(x); loss = crit(out, y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0); ok += (out.argmax(1) == y).sum().item(); n += x.size(0)
        if sched:
            sched.step()
        val_acc, per_cls = evaluate(model, vl, device, len(classes))
        hist.append({"epoch": ep, "train_loss": tot / n, "train_acc": ok / n, "val_acc": val_acc})
        print(f"[{ep}/{epochs}] loss={tot / n:.4f} train_acc={ok / n:.3f} val_acc={val_acc:.3f} ({time.time() - t0:.0f}s)")
        if val_acc >= best:
            best, best_per_class = val_acc, per_cls
            torch.save(model.state_dict(), CLASSIFIER_WEIGHTS)

    with open(CLASSIFIER_LABELS_FILE, "w") as f:
        json.dump({"classes": classes}, f, indent=2)
    with open(os.path.join(CLASSIFIER_MODEL_DIR, "training_history.json"), "w") as f:
        json.dump(hist, f, indent=2)
    rep = {"mode": "grouped_unseen_videos" if grouped else "provided_split_leaky",
           "best_val_acc": round(best, 4),
           "per_class_recall": {classes[i]: (round(v, 4) if v is not None else "untestable") for i, v in best_per_class.items()},
           "leakage_in_provided_split": leak,
           "note": "Quote the grouped number; the provided-split number is inflated by near-duplicate video frames."}
    with open(CLASSIFIER_EVAL_REPORT, "w") as f:
        json.dump(rep, f, indent=2)
    print(json.dumps(rep, indent=2))
    return best


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--grouped", action="store_true")
    a = ap.parse_args()
    train(a.epochs, a.batch_size, a.lr, grouped=a.grouped)
