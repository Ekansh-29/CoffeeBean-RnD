"""
Train the class-agnostic "finder" model: single class ("coffee_bean").

This model's only job is to draw a box around every bean -- it does not
predict color/ripeness. That's handled by the separate classifier in
src/classification/. Run src/detection/make_agnostic_dataset.py first to
generate the dataset this script trains on.

Default is YOLO26s (small). The earlier YOLO26n (nano) run is kept in
runs/detect/runs/yolo26n_finder-3 for the nano-vs-small comparison.
Every training setting below is IDENTICAL across runs on purpose, so only
the thing being compared (model size, or augmentation) differs.

Augmentation (--aug):
  default -- Ultralytics' built-in augmentation, untouched. This is what
             yolo26s_finder was trained with: mosaic (4 photos stitched
             into one), left-right flips, random zoom (scale 0.5) and shift
             (translate 0.1), colour/brightness jitter (hsv), mosaic
             switched off for the last 10 epochs.
  drone   -- the defaults PLUS changes aimed at drone footage:
               * up-down flips (flipud 0.5): from above, a cherry has no
                 "right way up"
               * rotation up to +/-15 deg: the drone tilts and turns
                 (kept moderate -- rotating makes the boxes looser)
               * motion blur: a moving drone blurs frames
               * brightness/contrast changes: sun vs. shade under trees
               * JPEG compression artefacts: drone video is compressed
             The last three need the `albumentations` package
             (pip install albumentations).

Run from the project root:
    python src/detection/train_finder.py                      # YOLO26s, default aug
    python src/detection/train_finder.py --aug drone          # YOLO26s, drone aug
    python src/detection/train_finder.py --model yolo26n.pt --name yolo26n_finder
    python src/detection/train_finder.py --batch 8            # if you run out of GPU memory
    python src/detection/train_finder.py --aug drone --resume # continue a run that stopped midway

--resume picks up from that run's weights/last.pt (the last finished epoch)
instead of starting over. Use the same --model/--aug/--name as the original
run so it finds the right folder. Ultralytics prints a warning about
"Custom Albumentations transforms ... not being restored" on resume -- that
warning is printed regardless; this script passes them in again, so the
drone augmentations ARE still active.
"""

import argparse
from pathlib import Path

from ultralytics import YOLO


def drone_augmentation():
    """Extra settings for --aug drone. Returns kwargs for model.train()."""
    try:
        import albumentations as A
    except ImportError:
        raise SystemExit(
            "--aug drone needs the albumentations package for motion blur etc.\n"
            "Install it inside the venv first:  pip install albumentations"
        )

    return {
        "flipud": 0.5,
        "degrees": 15.0,
        # Replaces Ultralytics' own tiny default list (blur at p=0.01 etc).
        "augmentations": [
            A.MotionBlur(blur_limit=(3, 9), p=0.2),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.2),
            A.ImageCompression(quality_range=(50, 95), p=0.2),
        ],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo26s.pt",
                        help="Pretrained weights to start from (auto-downloads if missing)")
    parser.add_argument("--aug", choices=["default", "drone"], default="default",
                        help="Augmentation set (see top of file)")
    parser.add_argument("--name", default=None,
                        help="Run folder name (default: <model>_finder, plus _droneaug for --aug drone)")
    parser.add_argument("--data", default="datasets/croppie_coffee_ug/extracted_finder/data.yaml")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--resume", action="store_true",
                        help="Continue a stopped run from its weights/last.pt")
    args = parser.parse_args()

    name = args.name or f"{Path(args.model).stem}_finder" + ("_droneaug" if args.aug == "drone" else "")
    extra = drone_augmentation() if args.aug == "drone" else {}

    if args.resume:
        last = Path("runs/detect/runs") / name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"Nothing to resume: {last} not found")
        print(f"resuming from {last}")
        YOLO(str(last)).train(resume=True, **extra)
        return

    model = YOLO(args.model)
    model.train(
        data=args.data,

        epochs=args.epochs,
        imgsz=640,
        batch=args.batch,

        device=0,
        workers=0,

        patience=10,

        project="runs",
        name=name,

        pretrained=True,
        save=True,
        plots=True,

        **extra,
    )


if __name__ == "__main__":
    main()
