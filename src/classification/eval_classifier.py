"""
Per-class breakdown for the trained ripeness classifier: how often each
class is guessed correctly, and what it gets confused for when it's wrong.

The training script only prints one aggregate accuracy number -- this fills
in the picture of whether that number is spread evenly across all 5 classes
or propped up by the easy ones (red/green) while the harder ones
(dark_brown_cherry, low_visibility_unsure) quietly underperform.

Run from the project root, after train_classifier.py:
    python src/classification/eval_classifier.py              # v2 (default)
    python src/classification/eval_classifier.py --weights runs/classification/ripeness_mobilenet_v3_small_4class/best.pt   # v1, for comparison
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.models import mobilenet_v3_small

CROPS_ROOT = Path("datasets/croppie_coffee_ug/crops_4class")
WEIGHTS = Path("runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default=str(WEIGHTS))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"weights: {args.weights}")
    ckpt = torch.load(args.weights, map_location=device)
    idx_to_class = ckpt["idx_to_class"]
    img_size = ckpt["img_size"]
    num_classes = len(idx_to_class)
    class_names = [idx_to_class[i] for i in range(num_classes)]

    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_ds = datasets.ImageFolder(CROPS_ROOT / "val", transform=val_tf)
    # ImageFolder builds its own alphabetical class_to_idx -- remap its
    # label indices onto the checkpoint's indices so "dark_brown_cherry"
    # means the same idx on both sides.
    ds_idx_to_name = {v: k for k, v in val_ds.class_to_idx.items()}
    name_to_ckpt_idx = {name: i for i, name in enumerate(class_names)}

    loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=0)

    # confusion[true_class_name][predicted_class_name] = count
    confusion = {name: Counter() for name in class_names}
    correct_total, n_total = 0, 0

    with torch.no_grad():
        for images, ds_labels in loader:
            images = images.to(device)
            true_names = [ds_idx_to_name[l.item()] for l in ds_labels]
            true_ckpt_idx = torch.tensor([name_to_ckpt_idx[n] for n in true_names])

            preds = model(images).argmax(1).cpu()

            for true_name, pred_idx in zip(true_names, preds.tolist()):
                confusion[true_name][class_names[pred_idx]] += 1
            correct_total += (preds == true_ckpt_idx).sum().item()
            n_total += len(true_names)

    print(f"Overall val accuracy: {correct_total / n_total:.4f} ({correct_total}/{n_total})\n")
    print(f"{'true class':<25} {'n':>5} {'correct':>8} {'acc':>7}   most confused with")
    print("-" * 80)
    for name in class_names:
        counter = confusion[name]
        n = sum(counter.values())
        correct = counter[name]
        acc = correct / n if n else 0.0
        others = [(k, v) for k, v in counter.most_common() if k != name][:2]
        others_str = ", ".join(f"{k} ({v})" for k, v in others) if others else "-"
        print(f"{name:<25} {n:>5} {correct:>8} {acc:>7.1%}   {others_str}")


if __name__ == "__main__":
    main()
