"""Training data for U-Net / DeepLabV3+.

Small plastic objects, so we train on RANDOM NATIVE-SCALE CROPS (no resizing):
the network sees objects at the same pixel size it will see at inference
time (tiled inference in infer.py). 70% of crops are centred near plastic so
the model isn't drowned in empty water."""
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.segmentation.models import IMAGENET_MEAN, IMAGENET_STD
from src.segmentation.splits import list_pairs, scene_split  # noqa: F401  (re-exported)


def normalize(img_bgr: np.ndarray) -> torch.Tensor:
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.array(IMAGENET_MEAN, np.float32)) / np.array(IMAGENET_STD, np.float32)
    return torch.from_numpy(rgb.transpose(2, 0, 1).copy())


class PlasticSegDataset(Dataset):
    def __init__(self, pairs, crop: int = 512, train: bool = True, fg_bias: float = 0.7):
        self.pairs, self.crop, self.train, self.fg_bias = pairs, crop, train, fg_bias

    def __len__(self):
        return len(self.pairs) * (8 if self.train else 1)      # several random crops per photo per epoch

    def _pad(self, img, msk):
        H, W = msk.shape
        ph, pw = max(0, self.crop - H), max(0, self.crop - W)
        if ph or pw:
            img = cv2.copyMakeBorder(img, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
            msk = cv2.copyMakeBorder(msk, 0, ph, 0, pw, cv2.BORDER_CONSTANT, value=0)
        return img, msk

    def __getitem__(self, i):
        ip, mp = self.pairs[i % len(self.pairs)]
        img, msk = cv2.imread(ip), (cv2.imread(mp, 0) > 127).astype(np.uint8)
        img, msk = self._pad(img, msk)
        H, W = msk.shape
        c = self.crop
        if self.train:
            ys, xs = np.nonzero(msk)
            if len(ys) and random.random() < self.fg_bias:
                k = random.randrange(len(ys))
                y0 = int(np.clip(ys[k] - random.randint(0, c - 1), 0, H - c))
                x0 = int(np.clip(xs[k] - random.randint(0, c - 1), 0, W - c))
            else:
                y0, x0 = random.randint(0, H - c), random.randint(0, W - c)
            img, msk = img[y0:y0 + c, x0:x0 + c], msk[y0:y0 + c, x0:x0 + c]
            if random.random() < 0.5: img, msk = img[:, ::-1], msk[:, ::-1]
            if random.random() < 0.5: img, msk = img[::-1], msk[::-1]
            k = random.randint(0, 3); img, msk = np.rot90(img, k), np.rot90(msk, k)
            a, b = random.uniform(0.8, 1.2), random.uniform(-20, 20)              # contrast / brightness
            img = np.clip(img.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
        else:
            img, msk = img[:c, :c], msk[:c, :c]
            img, msk = self._pad(img, msk)
        return normalize(np.ascontiguousarray(img)), torch.from_numpy(np.ascontiguousarray(msk)).float().unsqueeze(0)
