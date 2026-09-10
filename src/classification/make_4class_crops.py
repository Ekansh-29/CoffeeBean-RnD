"""
Build a 4-class copy of the classifier's crop dataset, dropping
low_visibility_unsure.

That class isn't a real color/ripeness category -- it was the annotators'
own "I couldn't tell" bucket, which is why it's been the weak point
everywhere it's shown up (barely detectable in the old combined model,
58% accuracy vs 78-87% for the real classes in the classifier). Training on
it likely also blurs the decision boundary for the other four, since those
~400 examples are genuinely ambiguous crops that got dumped in their own
bucket instead of nudging the boundaries of whichever real color they're
closest to.

Files are hardlinked (not copied or symlinked) into the new folder -- a
hardlink is a real, independent directory entry, so this is instant and
uses no extra disk space, and (learned the hard way with the finder
dataset) doesn't have the "resolves back to the original" problem a
symlink/junction can have.

Run from the project root:
    python src/classification/make_4class_crops.py
"""

import os
import shutil
from pathlib import Path

SRC_ROOT = Path("datasets/croppie_coffee_ug/crops")
DST_ROOT = Path("datasets/croppie_coffee_ug/crops_4class")
DROPPED_CLASS = "low_visibility_unsure"
SPLITS = ["train", "val"]


def link_class(split: str, class_name: str) -> int:
    src_dir = SRC_ROOT / split / class_name
    dst_dir = DST_ROOT / split / class_name
    dst_dir.mkdir(parents=True, exist_ok=True)

    linked = 0
    for src_file in src_dir.iterdir():
        if not src_file.is_file():
            continue
        dst_file = dst_dir / src_file.name
        if dst_file.exists():
            continue
        try:
            os.link(src_file, dst_file)
        except OSError:
            shutil.copy2(src_file, dst_file)
        linked += 1
    return linked


def main():
    for split in SPLITS:
        split_dir = SRC_ROOT / split
        class_dirs = [d.name for d in split_dir.iterdir() if d.is_dir() and d.name != DROPPED_CLASS]
        total = 0
        for class_name in sorted(class_dirs):
            total += link_class(split, class_name)
        print(f"{split}: linked {total} files across {len(class_dirs)} classes ({', '.join(sorted(class_dirs))})")
    print(f"dropped: {DROPPED_CLASS}")


if __name__ == "__main__":
    main()
