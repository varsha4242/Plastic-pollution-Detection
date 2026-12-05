"""
Train U-Net or DeepLabV3+ on (pseudo or real) masks.

    python -m src.segmentation.train --arch unet
    python -m src.segmentation.train --arch deeplabv3plus --epochs 80

Data: data/processed/segmentation/{images,masks}  (build with
`python -m src.segmentation.pseudo_masks`, or drop in real masks).

READ THIS: with the shipped data (5 unique photos, pseudo-masks) the validation
scene is a single photo; the reported IoU is a smoke-test, not evidence of
generalisation. The script prints that warning, and stores the number of
unique scenes in the report so the dashboard can show it too.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.segmentation.dataset import PlasticSegDataset
from src.segmentation.splits import list_pairs, scene_split
from src.segmentation.metrics import mask_metrics, aggregate
from src.segmentation.models import build_seg_model
from src.utils.config import (SEG_DATA_DIR, SEGMENTATION_MODEL_DIR, UNET_WEIGHTS, DEEPLABV3PLUS_WEIGHTS,
                              SEG_INPUT_SIZE, RANDOM_SEED, REPORTS_DIR)


def dice_loss(logits, target, eps=1.0):
    p = torch.sigmoid(logits).flatten(1); t = target.flatten(1)
    return (1 - (2 * (p * t).sum(1) + eps) / (p.sum(1) + t.sum(1) + eps)).mean()


@torch.no_grad()
def evaluate(model, loader, device, thr=0.5):
    model.eval(); per = []
    for x, y in loader:
        pred = (torch.sigmoid(model(x.to(device))) > thr).cpu().numpy()
        for p, g in zip(pred, y.numpy()):
            per.append(mask_metrics(p[0], g[0]))
    return aggregate(per)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="unet", choices=["unet", "deeplabv3plus"])
    ap.add_argument("--data-dir", default=SEG_DATA_DIR)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--patience", type=int, default=15)
    a = ap.parse_args()

    torch.manual_seed(RANDOM_SEED); np.random.seed(RANDOM_SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = list_pairs(a.data_dir)
    if not pairs:
        raise SystemExit(f"No image/mask pairs in {a.data_dir}. Run: python -m src.segmentation.pseudo_masks")
    tr, va, val_scenes = scene_split(pairs)
    from src.segmentation.pseudo_masks import scene_id
    n_scenes = len({scene_id(os.path.basename(p[0])) for p in pairs})
    print(f"[INFO] device={device} | images={len(pairs)} | unique source photos={n_scenes} | "
          f"train={len(tr)} val={len(va)} (held-out scenes: {val_scenes})")
    if n_scenes < 30:
        print(f"[WARN] only {n_scenes} unique photos: results are a smoke test, NOT evidence of generalisation.")

    tl = DataLoader(PlasticSegDataset(tr, SEG_INPUT_SIZE, True), batch_size=a.batch_size, shuffle=True, num_workers=2)
    vl = DataLoader(PlasticSegDataset(va, SEG_INPUT_SIZE, False), batch_size=a.batch_size) if va else None

    model = build_seg_model(a.arch, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=device == "cuda")
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(5.0, device=device))   # plastic pixels are rare

    out_path = UNET_WEIGHTS if a.arch == "unet" else DEEPLABV3PLUS_WEIGHTS
    os.makedirs(SEGMENTATION_MODEL_DIR, exist_ok=True)
    best, bad, hist = -1.0, 0, []
    for ep in range(1, a.epochs + 1):
        model.train(); t0, tot = time.time(), 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=device == "cuda"):
                lo = model(x)
                loss = bce(lo, y) + dice_loss(lo.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tot += loss.item() * x.size(0)
        sched.step()
        m = evaluate(model, vl, device) if vl else {"iou": 0.0}
        hist.append({"epoch": ep, "loss": tot / len(tl.dataset), **m})
        print(f"[{ep}/{a.epochs}] loss={hist[-1]['loss']:.4f} val_iou={m.get('iou', 0):.4f} ({time.time() - t0:.0f}s)")
        score = m.get("iou", 0.0) if vl else -hist[-1]["loss"]
        if score > best:
            best, bad = score, 0
            torch.save({"arch": a.arch, "state_dict": model.state_dict()}, out_path)
        else:
            bad += 1
            if bad >= a.patience:
                print("[INFO] early stopping"); break

    report = {"arch": a.arch, "best_val_iou": round(best, 4) if vl else None, "n_unique_photos": n_scenes,
              "val_scenes": val_scenes, "labels": "pseudo-masks refined from boxes (unless you supplied real masks)",
              "history": hist}
    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, f"seg_train_{a.arch}.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"[DONE] {a.arch}: best val IoU={report['best_val_iou']}  weights -> {out_path}")


if __name__ == "__main__":
    main()
