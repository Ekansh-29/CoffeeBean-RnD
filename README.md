# Coffee Bean Detection, Ripeness Classification and Tracking

R&D project: find coffee cherries in video, decide each one's ripeness
(colour), track them across frames so no cherry is counted twice, and report
the total count and ripeness split — a rough harvest estimate. Long-term the
pipeline is meant to run on a drone; this project focuses on the pipeline
itself.

Dataset: Croppie coffee dataset (Uganda), 4 ripeness colours —
`green_cherry`, `yellow_cherry`, `red_cherry`, `dark_brown_cherry`.

## Pipeline

```
video frame
  -> finder (YOLO26s, one class "coffee_bean") draws a box round every cherry
  -> TrackTrack tracker gives each box a stable id across frames
  -> each box is cut out of the frame (in memory) and the ripeness
     classifier (MobileNetV3-Small, 4 colours) reads it
  -> low-confidence reads count as "uncertain" instead of a colour
  -> every cherry keeps a running vote over all the frames it appears in
     (one blurry frame can't decide its colour)
  -> final tally: unique cherry count + share of each colour (+ uncertain)
```

Why two models instead of one: the original single YOLO model had to find
cherries *and* tell colours apart at once, and found only 54.6% of them.
A colour-blind finder plus a separate classifier lifted that to 84–87%.

## Results (validation set)

| Finder | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| Baseline yolo11n, 5 classes in one model | 80.8% | 54.6% | 58.9% | 41.6% |
| YOLO26n finder | 93.7% | 84.2% | 91.1% | 65.6% |
| YOLO26s finder | 94.7% | 87.4% | 93.1% | 69.2% |
| **YOLO26s finder, drone augmentation (used)** | 94.4% | 86.6% | 92.7% | 67.8% |

The drone-augmented finder is ~1 point lower on clean photos but much more
robust on blurry / tilted / compressed frames (worst-case recall 66.8% vs
54.2%) — see `runs/robustness/`.

Ripeness classifier (MobileNetV3-Small, 4 classes): **85.9%** validation
accuracy; every class between 84% and 88%, mistakes only between
neighbouring ripening stages.

Tracker, tested on a real 4K test clip (172 frames):

| Tracker | Cherries counted | IDs lasting < 5 frames | Typical ID lifetime |
|---|---|---|---|
| **TrackTrack, stock (used)** | 119 | 4% | 109 frames |
| TrackTrack, coffee-tuned | 132 | 0% | 89 frames |
| ByteTrack | 229 | 20% | 50 frames |

ByteTrack keeps losing cherries and giving them new IDs, so it nearly
doubles the count. TrackTrack holds IDs for most of the clip.

## Code layout

| File | What it does |
|---|---|
| `src/detection/make_agnostic_dataset.py` | Builds the one-class dataset for the finder (hardlinks images, relabels boxes) |
| `src/detection/train_finder.py` | Trains the finder. `--model`, `--aug default\|drone`, `--resume` |
| `src/detection/train_baseline.py` | Original 5-class yolo11n baseline, for comparison |
| `src/detection/robustness_test.py` | Scores finders on blurred / tilted / compressed / relit copies of the val set |
| `src/classification/build_crop_dataset.py` | Cuts every labelled cherry out into per-class folders |
| `src/classification/make_4class_crops.py` | Drops the `low_visibility_unsure` class |
| `src/classification/train_classifier.py` | Trains the ripeness classifier. `--aug none\|basic\|strong` |
| `src/classification/eval_classifier.py` | Per-class accuracy + what each class gets confused with |
| `src/tracking/pipeline.py` | Full video pipeline: finder -> tracker -> classifier -> tally |
| `src/tracking/compare_trackers.py` | Runs the pipeline with several tracker settings on one video and compares |
| `src/tracking/review_uncertain.py` | Shows which cherries get called "uncertain" at different thresholds, as picture grids |
| `src/counting/tally.py` | Per-cherry vote and final tally |
| `src/benchmark/benchmark_speed.py` | Speed vs accuracy: GPU / CPU / ONNX / INT8, 640 vs 480 px |
| `configs/tracktrack_coffee.yaml` | TrackTrack tuned for partly hidden cherries |
| `configs/tracktrack_nogmc.yaml` | TrackTrack without camera-motion compensation (speed test only) |

## Running it, in order

Install: `pip install -r requirements.txt` (the drone-augmented finder
weights need `albumentations` installed just to load).

From the project root, with the virtual environment active:

```bash
python src/detection/make_agnostic_dataset.py
python src/detection/train_finder.py --aug drone
python src/classification/build_crop_dataset.py
python src/classification/make_4class_crops.py
python src/classification/train_classifier.py
python src/tracking/pipeline.py --video path/to/video.mp4
```

Useful pipeline options:

```bash
python src/tracking/pipeline.py --video X.mp4 --show              # live window
python src/tracking/pipeline.py --video X.mp4 --classify-every 3  # ~26% faster, same result
python src/tracking/pipeline.py --video X.mp4 --device cpu        # no GPU
python src/tracking/pipeline.py --video X.mp4 --tracker configs/tracktrack_coffee.yaml
```

The pipeline prints the tally and a speed breakdown, and saves an
annotated video (`pipeline_output.mp4`, or `--output`, or `--no-save`).

Optional experiments:

```bash
python src/detection/robustness_test.py
python src/benchmark/benchmark_speed.py
python src/classification/eval_classifier.py
python src/tracking/compare_trackers.py --video X.mp4
python src/tracking/review_uncertain.py --video X.mp4
```

## Technologies

Python, PyTorch, Ultralytics YOLO26, torchvision (MobileNetV3), OpenCV,
TrackTrack (CVPR 2025, via Ultralytics), albumentations, ONNX Runtime.

## Team

- Ekansh Shrivastava
- Love Ratnawat
