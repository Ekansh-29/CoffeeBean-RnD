# Coffee Bean Detection, Classification and Tracking

## Project Overview

This project aims to develop a computer vision system for the coffee
industry capable of detecting and analyzing coffee beans moving through
an industrial conveyor system.

The system will:

1. Detect individual coffee beans.
2. Determine whether a bean is ripe or unripe.
3. Track beans across video frames.
4. Count beans without double-counting the same bean.
5. Estimate the proportion of ripe and unripe beans.

## Pipeline

Two separate models instead of one:

```
video frame
  -> finder (YOLO26n, single class "coffee_bean") detects every bean
  -> box cropped out of the frame in memory (nothing written to disk)
  -> TrackTrack tracker assigns/updates a stable id per bean
  -> ripeness classifier (MobileNetV3-Small) reads each crop, picks one of
     the 5 original classes
  -> running vote per track id (majority wins -- one bad frame doesn't
     decide a bean's label)
  -> final tally: unique bean count + proportion per class
```

Why split the finder from the classifier, and why all 5 original classes
(dark_brown_cherry, green_cherry, low_visibility_unsure, red_cherry,
yellow_cherry) instead of a ripe/unripe split: see
`docs/architecture-decision.md` (mirrors the writeup kept in the Claude
project).

## Code layout

- `src/detection/make_agnostic_dataset.py` -- builds the single-class
  dataset the finder trains on (symlinked images, relabeled boxes).
- `src/detection/train_finder.py` -- trains the finder (YOLO26n).
- `src/detection/train_baseline.py` -- the original 5-class baseline
  (yolo11n), kept for reference/comparison.
- `src/classification/build_crop_dataset.py` -- crops every original
  ground-truth box into per-class folders for the classifier.
- `src/classification/train_classifier.py` -- trains the ripeness
  classifier on those crops.
- `src/tracking/pipeline.py` -- runs the full pipeline end to end on a
  video: finder -> tracker -> classifier -> tally.
- `src/counting/tally.py` -- the per-track vote/tally logic used by the
  pipeline.

## Running it, in order

```bash
python3 src/detection/make_agnostic_dataset.py
python3 src/detection/train_finder.py
python3 src/classification/build_crop_dataset.py
python3 src/classification/train_classifier.py
python3 src/tracking/pipeline.py --video path/to/video.mp4
```

## Technologies

- Python
- PyTorch
- Ultralytics YOLO (YOLO26)
- OpenCV
- TrackTrack (multi-object tracker, CVPR 2025) via Ultralytics
- Git/GitHub

## Project Status

Finder dataset built, all pipeline scripts written. Training the finder
and classifier, and a first end-to-end pipeline run, are next.

## Team

- Ekansh Shrivastava
- Love Ratnawat
