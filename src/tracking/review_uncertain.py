"""
Check the "uncertain" threshold on a real video.

The pipeline calls a frame's colour guess "uncertain" when the classifier is
less than UNCERTAIN_CONF_THRESHOLD (0.5) sure. This script runs the pipeline
once, remembers every guess, and then:
  1. re-does the final tally at several thresholds (0.3 ... 0.7), so you can
     see how many beans end up "uncertain" at each -- without re-running
     the video each time;
  2. saves picture grids to runs/uncertain_review/ so you can eyeball them:
        uncertain_<thr>.jpg     -- every bean that ends up "uncertain"
        class_<name>.jpg        -- a sample of beans given each colour
     (each tile = the biggest, clearest view of that bean in the video,
     labelled with its id and average classifier confidence)

A good threshold flags beans that a person would also hesitate on (blurry,
half-hidden, in between two colours) and leaves clear beans alone.

Run from the project root:
    python src/tracking/review_uncertain.py --video path/to/video.mp4
"""

import argparse
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from src.tracking.pipeline import UNCERTAIN_CONF_THRESHOLD, UNCERTAIN_LABEL, run  # noqa: E402

OUT_DIR = Path("runs/uncertain_review")
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
TILE = 96


def final_labels(obs, n_classes, threshold):
    """Same rule as the pipeline: below threshold a frame votes 'uncertain'
    (index n_classes) with weight 1-conf, otherwise its class with weight conf."""
    out = {}
    for tid, rows in obs.items():
        votes = Counter()
        for cls, conf in rows:
            if conf >= threshold:
                votes[cls] += conf
            else:
                votes[n_classes] += 1.0 - conf
        out[tid] = votes.most_common(1)[0][0]
    return out


def grid(items, title, path, cols=12):
    """items: list of (crop_bgr, caption)."""
    if not items:
        return False
    rows = (len(items) + cols - 1) // cols
    sheet = np.full((rows * (TILE + 18) + 30, cols * TILE, 3), 255, np.uint8)
    cv2.putText(sheet, title, (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1, cv2.LINE_AA)
    for i, (crop, cap) in enumerate(items):
        r, c = divmod(i, cols)
        y, x = 30 + r * (TILE + 18), c * TILE
        sheet[y:y + TILE, x:x + TILE] = cv2.resize(crop, (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        cv2.putText(sheet, cap, (x + 2, y + TILE + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(path), sheet)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--finder-weights", default="runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt")
    parser.add_argument("--classifier-weights",
                        default="runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt")
    parser.add_argument("--tracker", default="tracktrack.yaml")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    obs = defaultdict(list)     # track id -> [(class_idx, conf), ...]
    best_crop = {}              # track id -> (area, crop)

    def on_crop(tid, frame_idx, crop, class_idx, conf):
        obs[tid].append((class_idx, conf))
        area = crop.shape[0] * crop.shape[1]
        if tid not in best_crop or area > best_crop[tid][0]:
            best_crop[tid] = (area, crop.copy())

    tally, stats = run(args.video, args.finder_weights, args.classifier_weights,
                       tracker=args.tracker, show_progress=False, output_path=None,
                       device_name=args.device, classify_every=1, on_crop=on_crop)
    names = tally.class_names            # 4 colours + "uncertain"
    n_classes = len(names) - 1
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print(tally.report())
    print(f"\n(pipeline threshold today: {UNCERTAIN_CONF_THRESHOLD})\n")

    mean_conf = {t: sum(c for _, c in r) / len(r) for t, r in obs.items()}
    all_confs = [c for r in obs.values() for _, c in r]
    print(f"{len(all_confs)} single-frame guesses for {len(obs)} beans")
    for lo, hi in [(0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.8), (0.8, 1.01)]:
        n = sum(lo <= c < hi for c in all_confs)
        print(f"  confidence {lo:.1f}-{min(hi, 1):.1f}: {n:6d} guesses ({n / len(all_confs):5.1%})")

    print(f"\n{'threshold':>9}" + "".join(f"{n.replace('_cherry', ''):>12}" for n in names))
    by_thr = {}
    for thr in THRESHOLDS:
        labels = final_labels(obs, n_classes, thr)
        by_thr[thr] = labels
        cnt = Counter(labels.values())
        total = len(labels)
        print(f"{thr:>9.1f}" + "".join(f"{cnt.get(i, 0):>5} ({cnt.get(i, 0) / total:4.0%})"
                                       for i in range(len(names))))

    saved = []
    for thr in THRESHOLDS:
        unc = sorted((t for t, l in by_thr[thr].items() if l == n_classes), key=lambda t: mean_conf[t])
        items = [(best_crop[t][1], f"#{t} {mean_conf[t]:.2f}") for t in unc]
        p = OUT_DIR / f"uncertain_{thr:.1f}.jpg"
        if grid(items, f"Beans called '{UNCERTAIN_LABEL}' at threshold {thr} ({len(items)})  "
                       f"-- caption: id, average confidence", p):
            saved.append(p)

    rng = random.Random(0)
    labels = by_thr[UNCERTAIN_CONF_THRESHOLD]
    for i in range(n_classes):
        ids = [t for t, l in labels.items() if l == i]
        pick = rng.sample(ids, min(24, len(ids)))
        items = [(best_crop[t][1], f"#{t} {mean_conf[t]:.2f}") for t in pick]
        p = OUT_DIR / f"class_{names[i]}.jpg"
        if grid(items, f"Sample of beans voted {names[i]} ({len(pick)} of {len(ids)})", p):
            saved.append(p)

    print("\nsaved:")
    for p in saved:
        print(f"  {p}")


if __name__ == "__main__":
    main()
