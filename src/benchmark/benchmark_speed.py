"""
Speed vs accuracy benchmark for drone deployment.

Answers: "how fast does each finder run, on a GPU and on CPU only, and what
does it cost in accuracy to make it faster?" CPU-only matters because small
drone computers often don't have a strong GPU -- the CPU numbers here are
the closer stand-in for a drone (a drone's CPU will still be slower than
this laptop's, so treat them as a best case).

What it tries, for YOLO26n and YOLO26s (drone aug):
  * image size 640 (what we trained at) and 480 (smaller = faster, but small
    beans get harder to see)
  * PyTorch on GPU         -- what training/the pipeline uses today
  * PyTorch on CPU         -- same model, no GPU
  * ONNX on CPU            -- converted to a standard, lighter runtime
  * ONNX INT8 on CPU       -- weights squeezed from 32-bit to 8-bit numbers:
                              smaller and usually faster, a little less accurate
It also times the ripeness classifier on GPU and CPU.

Speed: average time per image over 200 val images (after 10 warm-up images).
Accuracy: recall / mAP50 / mAP50-95 on a fixed 500-image slice of the val set
(not all 2,497, so this finishes in reasonable time -- numbers will differ a
little from the full-val numbers, but every row uses the same 500 images, so
the comparison between rows is fair). INT8 conversion is "calibrated" on 300
TRAIN images, never on the images it's scored on.

Outputs in runs/benchmark/:
  results.csv     -- every row
  results.png     -- speed vs accuracy chart (one dot per setup)
  models/         -- the exported ONNX / INT8 models (reused on later runs)

Needs onnx + onnxruntime; Ultralytics installs them automatically the first
time (needs internet). Run from the project root (roughly 20-40 min):
    python src/benchmark/benchmark_speed.py
    python src/benchmark/benchmark_speed.py --quick     # 640 only, fewer images -- for a first check
"""

import argparse
import csv
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np

FINDER_CLEAN = Path("datasets/croppie_coffee_ug/extracted_finder")
SUBSET_ROOT = Path("datasets/croppie_coffee_ug/benchmark_subsets")
OUT_DIR = Path("runs/benchmark")
MODEL_DIR = OUT_DIR / "models"

FINDERS = {
    "YOLO26n": "runs/detect/runs/yolo26n_finder-3/weights/best.pt",
    "YOLO26s-drone": "runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt",
}
CLASSIFIER = "runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt"
CROPS_VAL = Path("datasets/croppie_coffee_ug/crops_4class/val")

N_EVAL = 500
N_CALIB = 300
N_SPEED = 200
N_WARMUP = 10
SEED = 0

FIELDS = ["model", "imgsz", "format", "device", "ms_per_image", "fps",
          "recall", "mAP50", "mAP50-95", "model_MB", "note"]


# --------------------------------------------------------------------------
# Fixed image subsets (hardlinked, no extra disk space)
# --------------------------------------------------------------------------

def make_subset(name, split, n):
    root = SUBSET_ROOT / name
    img_dir, lbl_dir = root / "images", root / "labels"
    if (root / "data.yaml").exists():
        return root / "data.yaml"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    files = sorted((FINDER_CLEAN / split / "images").iterdir())
    rng = np.random.default_rng(SEED)
    pick = sorted(rng.choice(len(files), size=min(n, len(files)), replace=False))
    for i in pick:
        f = files[i]
        dst = img_dir / f.name
        if not dst.exists():
            try:
                os.link(f, dst)
            except OSError:
                shutil.copy2(f, dst)
        lbl = FINDER_CLEAN / split / "labels" / (f.stem + ".txt")
        if lbl.exists():
            shutil.copy2(lbl, lbl_dir / lbl.name)
    (root / "data.yaml").write_text(
        f"path: {root.resolve().as_posix()}\n"
        "train: images\nval: images\n\nnames:\n  0: coffee_bean\n"
    )
    print(f"built subset {name}: {len(pick)} images")
    return root / "data.yaml"


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------

def size_mb(path):
    p = Path(path)
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def export(model_name, weights, imgsz, kind, calib_yaml):
    """kind: 'onnx' or 'onnx_int8'. Each export starts from its own copy of
    the .pt, because Ultralytics writes the export next to the .pt (and the
    INT8 export deletes its intermediate FP32 file)."""
    from ultralytics import YOLO
    tag = f"{model_name}_{imgsz}_{kind}"
    target = MODEL_DIR / (f"{tag}_int8.onnx" if kind == "onnx_int8" else f"{tag}.onnx")
    if target.exists():
        return str(target)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    pt_copy = MODEL_DIR / f"{tag}.pt"
    shutil.copy2(weights, pt_copy)
    kwargs = dict(format="onnx", imgsz=imgsz, device="cpu", batch=1)
    if kind == "onnx_int8":
        kwargs.update(quantize=8, data=str(calib_yaml))
    out = YOLO(str(pt_copy)).export(**kwargs)
    pt_copy.unlink(missing_ok=True)
    if not out or not Path(out).exists():
        raise RuntimeError(f"export produced nothing for {tag}")
    return str(out)


# --------------------------------------------------------------------------
# Measuring
# --------------------------------------------------------------------------

def load_speed_images(eval_yaml_root, n):
    files = sorted((eval_yaml_root / "images").iterdir())[:n + N_WARMUP]
    return [cv2.imread(str(f)) for f in files]


def time_finder(model_path, imgsz, device, images):
    from ultralytics import YOLO
    model = YOLO(model_path, task="detect")
    for im in images[:N_WARMUP]:
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
    t0 = time.perf_counter()
    for im in images[N_WARMUP:]:
        model.predict(im, imgsz=imgsz, device=device, verbose=False)
    ms = (time.perf_counter() - t0) * 1000 / (len(images) - N_WARMUP)
    return ms


def accuracy(model_path, imgsz, device, eval_yaml):
    from ultralytics import YOLO
    m = YOLO(model_path, task="detect").val(
        data=str(eval_yaml), imgsz=imgsz, batch=1, device=device, workers=0,
        plots=False, verbose=False,
        project=str(OUT_DIR / "val_runs"), name="tmp", exist_ok=True,
    )
    return m.box.mr, m.box.map50, m.box.map


def time_classifier(device_name, n_crops=30, repeats=50):
    """Time one batch of n_crops bean crops (roughly one busy frame)."""
    import torch
    from torchvision import transforms
    from torchvision.models import mobilenet_v3_small

    device = torch.device(device_name)
    ckpt = torch.load(CLASSIFIER, map_location=device)
    model = mobilenet_v3_small(weights=None)
    model.classifier[-1] = torch.nn.Linear(model.classifier[-1].in_features, len(ckpt["idx_to_class"]))
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)
    size = ckpt["img_size"]
    tf = transforms.Compose([
        transforms.ToPILImage(), transforms.Resize((size, size)), transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    files = sorted(p for d in CROPS_VAL.iterdir() for p in d.iterdir())[:n_crops]
    crops = [cv2.cvtColor(cv2.imread(str(f)), cv2.COLOR_BGR2RGB) for f in files]

    def once():
        batch = torch.stack([tf(c) for c in crops]).to(device)
        with torch.no_grad():
            model(batch).softmax(1).max(1)
        if device.type == "cuda":
            torch.cuda.synchronize()

    for _ in range(5):
        once()
    t0 = time.perf_counter()
    for _ in range(repeats):
        once()
    return (time.perf_counter() - t0) * 1000 / repeats, len(crops)


# --------------------------------------------------------------------------

def save_chart(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    pts = [r for r in rows if r["device"] == "cpu" and r["mAP50-95"] not in ("", None)]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(8, 5))
    for r in pts:
        x, y = float(r["ms_per_image"]), float(r["mAP50-95"]) * 100
        ax.scatter(x, y, s=40)
        ax.annotate(f"{r['model']} {r['imgsz']} {r['format']}", (x, y),
                    textcoords="offset points", xytext=(5, 4), fontsize=7)
    ax.set_xlabel("CPU time per image (ms)  -- lower is faster")
    ax.set_ylabel("mAP50-95 (%)  -- higher is better")
    ax.set_title("Finder speed vs accuracy on CPU (closer to drone hardware)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    global N_SPEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="640 only and 50 speed images")
    args = parser.parse_args()
    if args.quick:
        N_SPEED = 50
    sizes = [640] if args.quick else [640, 480]

    import torch
    gpu = torch.cuda.is_available()
    print(f"GPU available: {gpu}"
          + (f" ({torch.cuda.get_device_name(0)})" if gpu else "")
          + f" | CPU threads: {os.cpu_count()}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    eval_yaml = make_subset("eval_val500", "val", N_EVAL)
    calib_yaml = make_subset("calib_train300", "train", N_CALIB)
    images = load_speed_images(eval_yaml.parent, N_SPEED)

    rows = []
    csv_path = OUT_DIR / "results.csv"

    def add(row):
        row = {k: row.get(k, "") for k in FIELDS}
        rows.append(row)
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
        acc = f"recall {float(row['recall'])*100:.1f}%  mAP50-95 {float(row['mAP50-95'])*100:.1f}%" \
            if row["recall"] != "" else ""
        print(f"  -> {row['model']} {row['imgsz']} {row['format']} {row['device']}: "
              f"{row['ms_per_image']} ms ({row['fps']} FPS)  {acc} {row['note']}")

    for name, weights in FINDERS.items():
        if not Path(weights).exists():
            print(f"skipping {name}: {weights} not found")
            continue
        for imgsz in sizes:
            print(f"\n=== {name} @ {imgsz} ===")
            # PyTorch: accuracy once (format doesn't change with device), speed on GPU and CPU
            try:
                rec, m50, m95 = accuracy(weights, imgsz, 0 if gpu else "cpu", eval_yaml)
            except Exception as e:
                rec = m50 = m95 = ""
                print(f"  accuracy failed: {e}")
            for dev in (["0"] if gpu else []) + ["cpu"]:
                try:
                    ms = time_finder(weights, imgsz, dev if dev == "cpu" else 0, images)
                    add(dict(model=name, imgsz=imgsz, format="pytorch", device="gpu" if dev == "0" else "cpu",
                             ms_per_image=f"{ms:.1f}", fps=f"{1000/ms:.1f}", recall=rec, mAP50=m50,
                             **{"mAP50-95": m95}, model_MB=f"{size_mb(weights):.1f}"))
                except Exception as e:
                    add(dict(model=name, imgsz=imgsz, format="pytorch", device=dev, note=f"failed: {e}"))

            for kind in ["onnx", "onnx_int8"]:
                try:
                    path = export(name, weights, imgsz, kind, calib_yaml)
                    rec, m50, m95 = accuracy(path, imgsz, "cpu", eval_yaml)
                    ms = time_finder(path, imgsz, "cpu", images)
                    add(dict(model=name, imgsz=imgsz, format=kind, device="cpu",
                             ms_per_image=f"{ms:.1f}", fps=f"{1000/ms:.1f}", recall=rec, mAP50=m50,
                             **{"mAP50-95": m95}, model_MB=f"{size_mb(path):.1f}"))
                except Exception as e:
                    add(dict(model=name, imgsz=imgsz, format=kind, device="cpu", note=f"failed: {e}"))

    print("\n=== ripeness classifier (30 crops = one busy frame) ===")
    for dev in (["cuda"] if gpu else []) + ["cpu"]:
        try:
            ms, n = time_classifier(dev)
            add(dict(model="MobileNetV3-S classifier", imgsz=96, format="pytorch",
                     device="gpu" if dev == "cuda" else "cpu",
                     ms_per_image=f"{ms:.1f}", fps=f"{1000/ms:.1f}",
                     model_MB=f"{size_mb(CLASSIFIER):.1f}", note=f"per batch of {n} crops"))
        except Exception as e:
            add(dict(model="MobileNetV3-S classifier", format="pytorch", device=dev, note=f"failed: {e}"))

    save_chart(rows, OUT_DIR / "results.png")

    print("\n\n" + "=" * 100)
    print(f"{'model':<26}{'size':>5}  {'format':<10}{'device':<7}{'ms/img':>8}{'FPS':>7}"
          f"{'recall':>9}{'mAP50-95':>10}{'MB':>7}")
    print("-" * 100)
    for r in rows:
        rec = f"{float(r['recall'])*100:.1f}%" if r["recall"] != "" else "-"
        m95 = f"{float(r['mAP50-95'])*100:.1f}%" if r["mAP50-95"] != "" else "-"
        print(f"{r['model']:<26}{str(r['imgsz']):>5}  {r['format']:<10}{r['device']:<7}"
              f"{r['ms_per_image'] or '-':>8}{r['fps'] or '-':>7}{rec:>9}{m95:>10}{r['model_MB'] or '-':>7}"
              f"  {r['note']}")
    print(f"\nsaved {csv_path} and {OUT_DIR / 'results.png'}")


if __name__ == "__main__":
    main()
