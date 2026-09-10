"""
Train the ripeness classifier: a small MobileNetV3-Small, fine-tuned to tell
4 ripeness classes apart (dark_brown_cherry, green_cherry, red_cherry,
yellow_cherry) on the crops produced by build_crop_dataset.py +
make_4class_crops.py. low_visibility_unsure is deliberately excluded -- it
isn't a real color category, just the annotators' own "couldn't tell"
bucket, and trained poorly (58% vs 78-87% for the real classes). The
pipeline flags genuinely ambiguous beans as "uncertain" using this
4-class model's own confidence instead -- see src/tracking/pipeline.py.

This is the second stage of the pipeline -- it never sees a full frame, only
the tight crops the finder (YOLO26n) draws boxes around. Run
build_crop_dataset.py first.

Run from the project root:
    python3 src/classification/train_classifier.py
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CROPS_ROOT = Path("datasets/croppie_coffee_ug/crops_4class")
OUT_DIR = Path("runs/classification/ripeness_mobilenet_v3_small_4class")

IMG_SIZE = 96
BATCH_SIZE = 64
EPOCHS = 20
LR = 1e-3
NUM_WORKERS = 0  # matches the detector scripts' workers=0 (Windows-friendly)


def build_dataloaders():
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(CROPS_ROOT / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(CROPS_ROOT / "val", transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    return train_ds, val_ds, train_loader, val_loader


def class_weights(train_ds, num_classes):
    counts = torch.zeros(num_classes)
    for _, label in train_ds.samples:
        counts[label] += 1
    counts = torch.clamp(counts, min=1)
    weights = counts.sum() / (num_classes * counts)
    return weights


def build_model(num_classes, device):
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model.to(device)


def run_epoch(model, loader, criterion, optimizer, device, train):
    model.train() if train else model.eval()
    total_loss, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(train):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += images.size(0)

    return total_loss / total, correct / total


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, train_loader, val_loader = build_dataloaders()
    class_to_idx = train_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    print("classes:", class_to_idx)

    model = build_model(len(class_to_idx), device)
    weights = class_weights(train_ds, len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer, device, train=False)
        scheduler.step()

        print(f"epoch {epoch:02d}/{EPOCHS}  "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "model_state": model.state_dict(),
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "img_size": IMG_SIZE,
                "val_acc": val_acc,
            }, OUT_DIR / "best.pt")

    print(f"best val_acc={best_val_acc:.4f}, saved to {OUT_DIR / 'best.pt'}")


if __name__ == "__main__":
    main()
