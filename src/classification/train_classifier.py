"""
Train the ripeness classifier: MobileNetV3-Small, fine-tuned to tell 4
ripeness classes apart (dark_brown_cherry, green_cherry, red_cherry,
yellow_cherry) on the crops produced by build_crop_dataset.py +
make_4class_crops.py. low_visibility_unsure is deliberately excluded -- the
pipeline flags ambiguous beans as "uncertain" using this model's own
confidence instead (see src/tracking/pipeline.py).

v2 -- fixing overfitting. The v1 run (ripeness_mobilenet_v3_small_4class)
hit 99% train accuracy but only ~86% val accuracy, and val loss climbed from
0.40 (epoch 7) to 0.62 (epoch 20): the model was memorising the training
crops. Changes in v2, each aimed at that:

  1. Stronger augmentation -- random crop/zoom, vertical flip, rotation, and
     random erasing (blanks out a patch of the crop, like a leaf or another
     bean covering part of it). NO hue changes: color IS the label, so
     shifting hue would turn a red cherry into a "yellow" one.
  2. Label smoothing (0.1) -- stops the model from becoming 100% sure of
     every training crop, which is what memorising looks like.
  3. More dropout in the final layer (0.2 -> 0.4).
  4. AdamW with weight decay -- gently pulls weights toward zero so the
     model can't lean too hard on any one detail.
  5. Lower learning rate for the pretrained backbone than for the new
     final layer, so fine-tuning doesn't wreck what ImageNet already taught it.
  6. Early stopping -- stops once val accuracy hasn't improved for
     PATIENCE epochs, instead of always running the full EPOCHS.

It also saves history.json + curves.png (train vs val accuracy/loss per
epoch) in the run folder, ready to drop into slides next to v1.

Augmentation comparison (--aug), for the slides. Everything else (label
smoothing, dropout, weight decay, learning rates, early stopping) stays the
same, so the only thing that changes between these runs is augmentation:
  strong -- the v2 set above (default; this is the model in the pipeline)
  basic  -- what v1 used: left-right flip, rotation 15, colour jitter
  none   -- no augmentation at all, just resize
Each goes to its own run folder, so nothing gets overwritten.

Run from the project root:
    python src/classification/train_classifier.py                 # strong (v2)
    python src/classification/train_classifier.py --aug none
    python src/classification/train_classifier.py --aug basic
"""

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

CROPS_ROOT = Path("datasets/croppie_coffee_ug/crops_4class")
OUT_DIR_BASE = "runs/classification/ripeness_mobilenet_v3_small_4class_v2"
OUT_DIRS = {
    "strong": Path(OUT_DIR_BASE),             # the v2 run already in the pipeline
    "basic": Path(OUT_DIR_BASE + "_aug-basic"),
    "none": Path(OUT_DIR_BASE + "_aug-none"),
}

IMG_SIZE = 96
BATCH_SIZE = 64
EPOCHS = 40          # upper limit -- early stopping usually ends it sooner
PATIENCE = 8         # stop after this many epochs with no val_acc improvement
HEAD_LR = 1e-3       # new final layer
BACKBONE_LR = 3e-4   # pretrained layers -- smaller steps
WEIGHT_DECAY = 1e-2
LABEL_SMOOTHING = 0.1
DROPOUT = 0.4
NUM_WORKERS = 0      # Windows-friendly, matches the detector scripts

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def train_transform(aug):
    if aug == "strong":
        return transforms.Compose([
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(20),
            # brightness/contrast only (lighting changes) -- no hue, color is the label
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
        ])
    if aug == "basic":  # exactly what v1 used
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    if aug == "none":
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ])
    raise ValueError(aug)


def build_dataloaders(aug):
    train_tf = train_transform(aug)
    val_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=MEAN, std=STD),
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
    return counts.sum() / (num_classes * counts)


def build_model(num_classes, device):
    model = mobilenet_v3_small(weights=MobileNet_V3_Small_Weights.DEFAULT)
    # torchvision's classifier is [Linear, Hardswish, Dropout, Linear]
    model.classifier[2] = nn.Dropout(p=DROPOUT)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model.to(device)


def build_optimizer(model):
    head_params = list(model.classifier.parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW([
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": head_params, "lr": HEAD_LR},
    ], weight_decay=WEIGHT_DECAY)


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


def save_curves(history, path, title):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping curves.png (history.json still saved)")
        return

    epochs = [h["epoch"] for h in history]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, [h["train_acc"] for h in history], label="train")
    ax1.plot(epochs, [h["val_acc"] for h in history], label="val")
    ax1.set_title("Accuracy"); ax1.set_xlabel("epoch"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.plot(epochs, [h["train_loss"] for h in history], label="train")
    ax2.plot(epochs, [h["val_loss"] for h in history], label="val")
    ax2.set_title("Loss"); ax2.set_xlabel("epoch"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aug", choices=["strong", "basic", "none"], default="strong",
                        help="Augmentation set (see top of file)")
    args = parser.parse_args()
    OUT_DIR = OUT_DIRS[args.aug]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds, train_loader, val_loader = build_dataloaders(args.aug)
    class_to_idx = train_ds.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    print("classes:", class_to_idx)
    print("device:", device, "| augmentation:", args.aug)

    model = build_model(len(class_to_idx), device)
    weights = class_weights(train_ds, len(class_to_idx)).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=LABEL_SMOOTHING)
    # plain (unsmoothed) loss for reporting val_loss, so it's comparable to v1
    report_criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = build_optimizer(model)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    history = []
    best_val_acc, best_epoch, epochs_since_best = 0.0, 0, 0
    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, train=True)
        val_loss, val_acc = run_epoch(model, val_loader, report_criterion, optimizer, device, train=False)
        scheduler.step()

        history.append({"epoch": epoch, "train_loss": train_loss, "train_acc": train_acc,
                        "val_loss": val_loss, "val_acc": val_acc})
        print(f"epoch {epoch:02d}/{EPOCHS}  "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f}  "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc, best_epoch, epochs_since_best = val_acc, epoch, 0
            torch.save({
                "model_state": model.state_dict(),
                "class_to_idx": class_to_idx,
                "idx_to_class": idx_to_class,
                "img_size": IMG_SIZE,
                "val_acc": val_acc,
                "dropout": DROPOUT,
                "augmentation": args.aug,
            }, OUT_DIR / "best.pt")
        else:
            epochs_since_best += 1
            if epochs_since_best >= PATIENCE:
                print(f"early stop: no val_acc improvement for {PATIENCE} epochs")
                break

    (OUT_DIR / "history.json").write_text(json.dumps(history, indent=2))
    save_curves(history, OUT_DIR / "curves.png",
                f"Ripeness classifier v2, augmentation: {args.aug} (MobileNetV3-Small, 4 classes)")
    print(f"best val_acc={best_val_acc:.4f} at epoch {best_epoch}, saved to {OUT_DIR / 'best.pt'}")
    print(f"training curves: {OUT_DIR / 'curves.png'}")


if __name__ == "__main__":
    main()
