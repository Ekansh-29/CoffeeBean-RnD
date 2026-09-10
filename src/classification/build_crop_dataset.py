"""
Build the ripeness-classifier training set: crop every ground-truth bean box
out of its image and file it under its original color/ripeness class.

This uses the ORIGINAL 5-class labels (not the class-agnostic ones the
finder trains on) -- the classifier's whole job is telling those 5 classes
apart, so it needs real examples of each.

Because red/green cherries vastly outnumber the others (~50% / ~33% of all
boxes), each class is capped per split so the classifier dataset stays
roughly balanced and quick to generate. Rare classes (dark_brown,
low_visibility_unsure) keep everything they have.

Safe to re-run: already-written crops are skipped, and each source image is
decoded once regardless of how many boxes are pulled from it.

Run from the project root:
    python3 src/classification/build_crop_dataset.py
"""

import random
from collections import defaultdict
from pathlib import Path

import cv2

ORIG_ROOT = Path("datasets/croppie_coffee_ug/extracted")
OUT_ROOT = Path("datasets/croppie_coffee_ug/crops")

CLASS_NAMES = {
    0: "dark_brown_cherry",
    1: "green_cherry",
    2: "low_visibility_unsure",
    3: "red_cherry",
    4: "yellow_cherry",
}

PER_CLASS_CAP = {"train": 3000, "val": 900}
PAD_FRAC = 0.10        # extra context around each box, as a fraction of box size
MIN_SIDE_PX = 10       # skip crops smaller than this (unusable for classification)
SEED = 0


def yolo_box_to_pixels(cx, cy, w, h, img_w, img_h, pad_frac):
    w *= (1 + pad_frac)
    h *= (1 + pad_frac)
    x1 = max(0, int(round((cx - w / 2) * img_w)))
    y1 = max(0, int(round((cy - h / 2) * img_h)))
    x2 = min(img_w, int(round((cx + w / 2) * img_w)))
    y2 = min(img_h, int(round((cy + h / 2) * img_h)))
    return x1, y1, x2, y2


def collect_boxes(split):
    """Return {class_id: [(image_path, box_idx, cx, cy, w, h), ...]}, sorted
    deterministically so repeated runs sample the same subset."""
    labels_dir = ORIG_ROOT / split / "labels"
    images_dir = ORIG_ROOT / split / "images"
    by_class = defaultdict(list)

    for label_file in sorted(labels_dir.glob("*.txt")):
        img_path = images_dir / (label_file.stem + ".jpg")
        if not img_path.exists():
            continue
        with open(label_file) as f:
            for idx, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                cid, cx, cy, w, h = line.split()
                by_class[int(cid)].append((img_path, idx, float(cx), float(cy), float(w), float(h)))

    return by_class


def main():
    rng = random.Random(SEED)
    for split in ["train", "val"]:
        cap = PER_CLASS_CAP[split]
        by_class = collect_boxes(split)

        # Decide which boxes to keep per class, then group the *selected*
        # boxes by source image so each image is opened/decoded exactly once.
        work_by_image = defaultdict(list)  # image_path -> [(cid, box_idx, cx, cy, w, h), ...]
        for cid in sorted(by_class):
            boxes = by_class[cid]
            rng.shuffle(boxes)
            for img_path, box_idx, cx, cy, w, h in boxes[:cap]:
                work_by_image[img_path].append((cid, box_idx, cx, cy, w, h))

        for cid, name in CLASS_NAMES.items():
            (OUT_ROOT / split / name).mkdir(parents=True, exist_ok=True)

        written, skipped_existing, skipped_small, skipped_unreadable = 0, 0, 0, 0
        for img_path, items in work_by_image.items():
            # Skip decoding entirely if every crop for this image already exists.
            out_paths = [
                OUT_ROOT / split / CLASS_NAMES[cid] / f"{img_path.stem}_{box_idx}.jpg"
                for cid, box_idx, *_ in items
            ]
            if all(p.exists() for p in out_paths):
                skipped_existing += len(items)
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                skipped_unreadable += len(items)
                continue
            img_h, img_w = img.shape[:2]

            for (cid, box_idx, cx, cy, w, h), out_path in zip(items, out_paths):
                if out_path.exists():
                    skipped_existing += 1
                    continue
                x1, y1, x2, y2 = yolo_box_to_pixels(cx, cy, w, h, img_w, img_h, PAD_FRAC)
                if (x2 - x1) < MIN_SIDE_PX or (y2 - y1) < MIN_SIDE_PX:
                    skipped_small += 1
                    continue
                cv2.imwrite(str(out_path), img[y1:y2, x1:x2])
                written += 1

        print(f"[{split}] images_touched={len(work_by_image)} written={written} "
              f"skipped_existing={skipped_existing} skipped_small={skipped_small} "
              f"skipped_unreadable={skipped_unreadable}")


if __name__ == "__main__":
    main()
