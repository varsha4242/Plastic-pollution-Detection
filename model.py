"""
Material classifier: ResNet18 (ImageNet-pretrained backbone) fine-tuned on
the 5-class waste-material dataset (data/raw/classification).

This model classifies WHAT an object is (glass / plastic bottle / retort
pouch / takeaway container / tin can). It does NOT locate objects in an
image -- that is the job of the YOLO water detector
(src/detection/detector.py). The two are combined in
src/pipeline/analyze_image.py.
"""
import torch
import torch.nn as nn
from torchvision import models


def build_model(num_classes: int, pretrained: bool = True) -> nn.Module:
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    try:
        model = models.resnet18(weights=weights)
    except Exception as e:
        # Falls back to random init if ImageNet weights can't be downloaded
        # (e.g. restricted/offline network). Training still works, it just
        # starts from scratch instead of a pretrained backbone.
        print(f"[WARN] Could not download pretrained ResNet18 weights ({e}). "
              f"Falling back to random initialization.")
        model = models.resnet18(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def get_transforms(img_size: int, train: bool):
    from torchvision import transforms

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if train:
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.5, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(25),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def load_classifier(weights_path: str, num_classes: int, device: str = "cpu") -> nn.Module:
    model = build_model(num_classes, pretrained=False)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
