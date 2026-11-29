"""
Drone-style robustness test for the finder models.

The dataset's own val images are sharp, upright, ground-level photos. A drone
sees blurry, tilted, compressed frames in changing light. This script asks:
"how much does each finder's score drop when the SAME val images are made to
look like drone footage?" -- which the normal val score can't tell us.

What it does:
  1. Builds drone-style copies of the val set (same 2,497 images, same beans),
     one copy per kind of damage, plus one with everything at once:
        motion_blur  -- streaky blur in a random direction (camera moving)
        tilt_flip    -- upside-down + rotated up to +/-20 deg (drone turning)
        compression  -- heavy JPEG artefacts, quality 25-45 (video stream)
        lighting     -- brighter/darker + more/less contrast (sun vs shade)
        combined     -- all four together (worst case)
     The damage is random per image but fixed by a seed, so every model is
     tested on exactly the same damaged images. Bean boxes are moved along
     with the image for tilt_flip/combined.
     Strengths are a bit HARSHER than what drone augmentation trained on
     (e.g. blur up to 15px vs 9px in training, JPEG 25-45 vs 50-95), so the
     test isn't just replaying the training augmentation back to it.
  2. Scores every finder model on the clean val set and on each copy.
  3. Saves a table (results.csv), a chart (results.png), and an example
     picture of each kind of damage (examples.jpg) to runs/robustness/.

The copies are built once into datasets/croppie_coffee_ug/robustness/
(~1.3 GB, ignored by git) and reused on later runs (--rebuild to redo).

Run from the project root (takes roughly 10-20 min, mostly the scoring):
    python src/detection/robustness_test.py
"""

import argparse
import csv
import math
from pathlib import Path

import cv2
import numpy as np

CLEAN_ROOT = Path("datasets/croppie_coffee_ug/extracted_finder")
DAMAGED_ROOT = Path("datasets/croppie_coffee_ug/robustness")
OUT_DIR = Path("runs/robustness")
SEED = 0

DEFAULT_MODELS = {
    "YOLO26n (default aug)": "runs/detect/runs/yolo26n_finder-3/weights/best.pt",
    "YOLO26s (default aug)": "runs/detect/runs/yolo26s_finder/weights/best.pt",
    "YOLO26s (drone aug)": "runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt",
}
DAMAGE_TYPES = ["motion_blur", "tilt_flip", "compression", "lighting", "combined"]


# --------------------------------------------------------------------------
# Image damage. Boxes are YOLO format: rows of (cls, cx, cy, w, h), 0-1 scale.
# --------------------------------------------------------------------------

def motion_blur(img, rng):
    k = int(rng.integers(7, 16))  # streak length in px (training used 3-9)
    angle = rng.uniform(0, 180)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), angle, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (k, k))
    kernel /= max(kernel.sum(), 1e-6)
    return cv2.filter2D(img, -1, kernel)


def compression(img, rng):
    q = int(rng.integers(25, 46))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def lighting(img, rng):
    gain = rng.uniform(0.6, 1.4)        # overall brightness
    contrast = rng.uniform(0.7, 1.3)
    f = img.astype(np.float32)
    mean = f.mean()
    f = (f - mean) * contrast + mean * gain
    return np.clip(f, 0, 255).astype(np.uint8)


def tilt_flip(img, boxes, rng):
    """Flip upside down, then rotate by a random angle up to +/-20 deg.

    Cherries are round, so each box is treated as the ellipse inside it and
    the new box is the tight box around the rotated ellipse. (Rotating the
    box corners instead would make every box too loose, which would unfairly
    lower every model's box-fit score.)
    """
    h, w = img.shape[:2]
    img = cv2.flip(img, 0)
    if len(boxes):
        boxes = boxes.copy()
        boxes[:, 2] = 1.0 - boxes[:, 2]

    angle = rng.uniform(-20, 20)
    rot = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    img = cv2.warpAffine(img, rot, (w, h), borderMode=cv2.BORDER_REFLECT_101)

    if not len(boxes):
        return img, boxes
    t = math.radians(angle)
    cos_t, sin_t = abs(math.cos(t)), abs(math.sin(t))
    out = []
    for cls, cx, cy, bw, bh in boxes:
        px, py = cx * w, cy * h
        nx = rot[0, 0] * px + rot[0, 1] * py + rot[0, 2]
        ny = rot[1, 0] * px + rot[1, 1] * py + rot[1, 2]
        a, b = bw * w / 2, bh * h / 2
        half_w = math.sqrt((a * cos_t) ** 2 + (b * sin_t) ** 2)
        half_h = math.sqrt((a * sin_t) ** 2 + (b * cos_t) ** 2)
        x1, x2 = nx - half_w, nx + half_w
        y1, y2 = ny - half_h, ny + half_h
        full_area = (x2 - x1) * (y2 - y1)
        cx1, cx2 = max(x1, 0), min(x2, w)
        cy1, cy2 = max(y1, 0), min(y2, h)
        if cx2 <= cx1 or cy2 <= cy1:
            continue
        # drop beans rotated mostly out of the frame
        if (cx2 - cx1) * (cy2 - cy1) < 0.5 * full_area:
            continue
        out.append([cls, (cx1 + cx2) / 2 / w, (cy1 + cy2) / 2 / h, (cx2 - cx1) / w, (cy2 - cy1) / h])
    return img, np.array(out, dtype=np.float64).reshape(-1, 5)


def damage(img, boxes, kind, rng):
    if kind == "motion_blur":
        return motion_blur(img, rng), boxes
    if kind == "compression":
        return compression(img, rng), boxes
    if kind == "lighting":
        return lighting(img, rng), boxes
    if kind == "tilt_flip":
        return tilt_flip(img, boxes, rng)
    if kind == "combined":
        img, boxes = tilt_flip(img, boxes, rng)
        img = lighting(img, rng)
        img = motion_blur(img, rng)
        img = compression(img, rng)  # last, like a video encoder would be
        return img, boxes
    raise ValueError(kind)


# --------------------------------------------------------------------------
# Building the damaged copies
# --------------------------------------------------------------------------

def read_boxes(path):
    if not path.exists():
        return np.zeros((0, 5))
    rows = [l.split() for l in path.read_text().splitlines() if l.strip()]
    return np.array(rows, dtype=np.float64).reshape(-1, 5)


def write_boxes(path, boxes):
    lines = [f"{int(b[0])} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}" for b in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""))


def write_yaml(root):
    # absolute path: this script always runs on the training machine itself
    (root / "data.yaml").write_text(
        f"path: {root.resolve().as_posix()}\n"
        "train: images\n"
        "val: images\n"
        "\n"
        "names:\n"
        "  0: coffee_bean\n"
    )


def build_damaged_sets(rebuild):
    src_imgs = CLEAN_ROOT / "val" / "images"
    src_lbls = CLEAN_ROOT / "val" / "labels"
    files = sorted(p for p in src_imgs.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))

    for kind in DAMAGE_TYPES:
        root = DAMAGED_ROOT / kind
        img_dir, lbl_dir = root / "images", root / "labels"
        done_marker = root / ".done"
        if done_marker.exists() and not rebuild:
            print(f"[{kind}] already built, reusing")
            write_yaml(root)
            continue
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        cache = lbl_dir.with_suffix(".cache")
        if cache.exists():
            cache.unlink()  # stale label cache from an earlier build

        for i, f in enumerate(files):
            # seed per (damage type, image) -> same damage every time, for every model
            rng = np.random.default_rng([SEED, DAMAGE_TYPES.index(kind), i])
            img = cv2.imread(str(f))
            boxes = read_boxes(src_lbls / (f.stem + ".txt"))
            img, boxes = damage(img, boxes, kind, rng)
            cv2.imwrite(str(img_dir / (f.stem + ".jpg")), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            write_boxes(lbl_dir / (f.stem + ".txt"), boxes)
            if (i + 1) % 500 == 0:
                print(f"[{kind}] {i + 1}/{len(files)} images")

        write_yaml(root)
        done_marker.write_text("ok\n")
        print(f"[{kind}] built {len(files)} images")


def save_examples(path):
    """One val image shown clean and with each kind of damage -- for slides."""
    files = sorted((CLEAN_ROOT / "val" / "images").iterdir())
    f = files[len(files) // 3]
    clean = cv2.imread(str(f))
    tiles = [("clean", clean)]
    for kind in DAMAGE_TYPES:
        dmg = cv2.imread(str(DAMAGED_ROOT / kind / "images" / (f.stem + ".jpg")))
        tiles.append((kind, dmg))
    h = 360
    row = []
    for name, im in tiles:
        im = cv2.resize(im, (int(im.shape[1] * h / im.shape[0]), h))
        cv2.rectangle(im, (0, 0), (im.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(im, name, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        row.append(im)
    cv2.imwrite(str(path), np.hstack(row))


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score(weights, data_yaml, run_name):
    from ultralytics import YOLO
    m = YOLO(weights).val(
        data=str(data_yaml), imgsz=640, batch=16, device=0, workers=0,
        plots=False, verbose=False,
        project=str(OUT_DIR / "val_runs"), name=run_name, exist_ok=True,
    )
    return {"precision": m.box.mp, "recall": m.box.mr, "mAP50": m.box.map50, "mAP50-95": m.box.map}


def save_chart(rows, models, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available -- skipping chart")
        return
    sets = ["clean"] + DAMAGE_TYPES
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for ax, metric in zip(axes, ["recall", "mAP50-95"]):
        x = np.arange(len(sets))
        width = 0.8 / len(models)
        for j, model in enumerate(models):
            vals = [next(r[metric] for r in rows if r["model"] == model and r["test_set"] == s) * 100
                    for s in sets]
            ax.bar(x + (j - (len(models) - 1) / 2) * width, vals, width, label=model)
        ax.set_xticks(x)
        ax.set_xticklabels(sets, rotation=20)
        ax.set_ylabel(f"{metric} (%)")
        ax.set_title(metric)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Finder robustness: clean val images vs drone-style damaged copies")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="Rebuild the damaged image sets")
    args = parser.parse_args()

    models = {name: w for name, w in DEFAULT_MODELS.items() if Path(w).exists()}
    for name, w in DEFAULT_MODELS.items():
        if name not in models:
            print(f"skipping {name}: {w} not found")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_damaged_sets(args.rebuild)
    save_examples(OUT_DIR / "examples.jpg")

    test_sets = {"clean": CLEAN_ROOT / "data.yaml"}
    test_sets.update({k: DAMAGED_ROOT / k / "data.yaml" for k in DAMAGE_TYPES})

    rows = []
    for model_name, weights in models.items():
        for set_name, yaml_path in test_sets.items():
            print(f"\n=== {model_name} on {set_name} ===")
            run_name = f"{Path(weights).parents[1].name}__{set_name}"
            r = score(weights, yaml_path, run_name)
            rows.append({"model": model_name, "test_set": set_name, **r})

    with open(OUT_DIR / "results.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "test_set", "precision", "recall", "mAP50", "mAP50-95"])
        writer.writeheader()
        writer.writerows(rows)
    save_chart(rows, list(models), OUT_DIR / "results.png")

    print("\n\nRecall (%) -- share of real beans found")
    header = f"{'test set':<14}" + "".join(f"{m:>24}" for m in models)
    print(header)
    print("-" * len(header))
    for s in test_sets:
        line = f"{s:<14}"
        for m in models:
            r = next(x for x in rows if x["model"] == m and x["test_set"] == s)
            line += f"{r['recall'] * 100:>23.1f}%"
        print(line)

    print("\nmAP50-95 (%) -- overall score incl. how tight the boxes are")
    print(header)
    print("-" * len(header))
    for s in test_sets:
        line = f"{s:<14}"
        for m in models:
            r = next(x for x in rows if x["model"] == m and x["test_set"] == s)
            line += f"{r['mAP50-95'] * 100:>23.1f}%"
        print(line)

    print(f"\nsaved: {OUT_DIR / 'results.csv'}, {OUT_DIR / 'results.png'}, {OUT_DIR / 'examples.jpg'}")


if __name__ == "__main__":
    main()
