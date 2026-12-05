"""Torch-free dataset listing + LEAK-FREE scene-level split."""
import glob
import os
import random
from typing import List, Tuple

from src.segmentation.pseudo_masks import scene_id


def list_pairs(data_dir: str) -> List[Tuple[str, str]]:
    pairs = []
    for ip in sorted(glob.glob(os.path.join(data_dir, "images", "*.[jp][pn]g"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        mp = os.path.join(data_dir, "masks", stem + ".png")
        if os.path.exists(mp):
            pairs.append((ip, mp))
    return pairs


def scene_split(pairs: List[Tuple[str, str]], val_fraction: float = 0.25, seed: int = 42):
    """Every augmentation of the same source photo goes to the same side, so
    validation never contains a near-copy of a training image."""
    scenes = sorted({scene_id(os.path.basename(p[0])) for p in pairs})
    rng = random.Random(seed)
    rng.shuffle(scenes)
    n_val = max(1, int(round(len(scenes) * val_fraction))) if len(scenes) > 1 else 0
    val_scenes = set(scenes[:n_val])
    tr = [p for p in pairs if scene_id(os.path.basename(p[0])) not in val_scenes]
    va = [p for p in pairs if scene_id(os.path.basename(p[0])) in val_scenes]
    return tr, va, sorted(val_scenes)
