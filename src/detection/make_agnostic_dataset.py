"""
Build a class-agnostic copy of the Croppie dataset for the "finder" model.

Every original box becomes class 0 ("coffee_bean") regardless of its original
color/ripeness class.

Images are hardlinked into the new dataset root rather than copied or
symlinked. A hardlink is a second, independent directory entry pointing at
the same file data -- unlike a symlink or a Windows directory junction, it
is not a redirect, so Ultralytics can't "resolve" its way back to the
original folder (and the original, wrong, 5-class labels) behind it. It's
also effectively free: no extra disk space, no copying of image bytes.

Only the label .txt files are rewritten (first token forced to "0").

Run this from the project root, using the project's own Python (the venv):
    python src/detection/make_agnostic_dataset.py
"""

import os
import shutil
from pathlib import Path

ORIG_ROOT = Path("datasets/croppie_coffee_ug/extracted")
NEW_ROOT = Path("datasets/croppie_coffee_ug/extracted_finder")
SPLITS = ["train", "val"]


def link_images(split: str) -> int:
    src_dir = ORIG_ROOT / split / "images"
    dst_dir = NEW_ROOT / split / "images"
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
            # Different volume, filesystem that doesn't support hardlinks,
            # etc. -- fall back to an actual copy so training still works.
            shutil.copy2(src_file, dst_file)
        linked += 1
    return linked


def convert_labels(split: str) -> int:
    src_dir = ORIG_ROOT / split / "labels"
    dst_dir = NEW_ROOT / split / "labels"
    dst_dir.mkdir(parents=True, exist_ok=True)

    count = 0
    for label_file in src_dir.glob("*.txt"):
        out_lines = []
        with open(label_file, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                # parts[0] is the original class id -- force it to 0
                parts[0] = "0"
                out_lines.append(" ".join(parts))

        with open(dst_dir / label_file.name, "w") as f:
            f.write("\n".join(out_lines))
            if out_lines:
                f.write("\n")
        count += 1
    return count


def write_data_yaml() -> None:
    # No absolute "path:" key on purpose -- Ultralytics resolves train/val
    # relative to this yaml file's own location, so this stays correct
    # no matter which machine or drive letter the repo lives on.
    yaml_path = NEW_ROOT / "data.yaml"
    yaml_path.write_text(
        "train: train/images\n"
        "val: val/images\n"
        "\n"
        "names:\n"
        "  0: coffee_bean\n"
    )
    print(f"wrote {yaml_path}")


def main() -> None:
    for split in SPLITS:
        n_images = link_images(split)
        n_labels = convert_labels(split)
        print(f"{split}: linked {n_images} images, converted {n_labels} label files to single-class 'coffee_bean'")
    write_data_yaml()


if __name__ == "__main__":
    main()
