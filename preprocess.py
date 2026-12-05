"""IMAGE PREPROCESSING stage. Resize/normalisation for the network itself is
done inside Ultralytics / the segmentation wrapper; this stage handles what
they do not: an optional resolution cap and optional CLAHE contrast boost for
hazy or glare-heavy water scenes. Both OFF by default -- the shipped detector
was trained without them, so only enable if it measurably helps on your data."""
import cv2
import numpy as np


def prepare(img_bgr: np.ndarray, clahe: bool = False, max_side: int = 0) -> np.ndarray:
    out = img_bgr
    if max_side and max(out.shape[:2]) > max_side:
        s = max_side / max(out.shape[:2])
        out = cv2.resize(out, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    if clahe:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    return out
