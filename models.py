"""U-Net and DeepLabV3+ via segmentation_models_pytorch (pip install segmentation-models-pytorch).
Both output ONE logit channel (plastic vs background)."""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.utils.config import SEG_ENCODER

ARCHS = {"unet": "Unet", "deeplabv3plus": "DeepLabV3Plus"}


def build_seg_model(arch: str = "unet", encoder: str = SEG_ENCODER, pretrained: bool = True):
    try:
        import segmentation_models_pytorch as smp
    except ImportError as e:
        raise ImportError("pip install segmentation-models-pytorch") from e
    if arch not in ARCHS:
        raise ValueError(f"arch must be one of {list(ARCHS)}")
    cls = getattr(smp, ARCHS[arch])
    try:
        return cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None,
                   in_channels=3, classes=1)
    except Exception as e:      # offline machine: ImageNet encoder can't be downloaded
        print(f"[WARN] could not load ImageNet encoder weights ({e}); using random init")
        return cls(encoder_name=encoder, encoder_weights=None, in_channels=3, classes=1)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
