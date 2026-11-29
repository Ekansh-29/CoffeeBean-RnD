# How we're finding and classifying coffee beans

*Living design record for the CoffeeBean R&D project. Baseline: `runs/detect/runs/yolo11n_baseline` (yolo11n, 50 epochs, Croppie Uganda dataset). Dated run-by-run timeline: `claude/progress-log.md` in the Claude project.*

## Current pipeline (as of 2026-11-06)
- Finder: **YOLO26s, drone augmentation**: `runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt` (chosen over default-aug YOLO26s after the robustness test below). Needs `albumentations` installed just to load, since the checkpoint stores its training augmentations.
- Classifier: **MobileNetV3-Small v2** (anti-overfitting retrain, 4 classes, strong augmentation): `runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt`
- Tracker: **TrackTrack, stock settings** (`tracktrack.yaml`, track_buffer = 30 frames), confirmed against ByteTrack and a tuned variant on real video (see Tracking).
- "Uncertain" threshold: **0.5**, checked on real video (see below).

`src/tracking/pipeline.py` defaults point at all of these.

Scope (2026-11-05): drone deployment is the eventual endpoint, not the main focus of this project. The task is the pipeline. Drone work stops at the robustness test + speed benchmark below.

## Result: tracker comparison on real video (2026-11-06)
`src/tracking/compare_trackers.py`, user's test clip `first_test.mp4` (4K, 30 fps, 172 frames), drone-aug finder + classifier v2, classify every frame, run on CPU.

| Tracker | Beans | green | red | dark brown | yellow | uncertain | IDs lasting < 5 frames | Median ID life |
|---|---|---|---|---|---|---|---|---|
| **TrackTrack stock (kept)** | 119 | 79 | 33 | 0 | 0 | 7 | 5 (4%) | 109 frames |
| TrackTrack coffee-tuned | 132 | 90 | 34 | 1 | 0 | 7 | 0 (0%) | 89 frames |
| ByteTrack stock | 229 | 158 | 57 | 5 | 1 | 8 | 45 (20%) | 50 frames |

- **ByteTrack nearly doubles the count.** One in five of its IDs lives < 5 frames and a typical ID lasts only 50 of 172 frames, so it keeps losing cherries and re-counting them under new IDs. This is direct evidence for choosing TrackTrack (built for crowded, occluded scenes, with camera-motion compensation).
- **Coffee-tuned TrackTrack counts 11% more (132 vs 119)** with no flicker IDs. Without a hand count we can't tell whether the extra 13 are half-hidden cherries stock settings missed, or some cherries counted twice (its median ID life is shorter, 89 vs 109). Stock stays the default as the conservative choice; for the report the count is best given as a **range, ~119–132**, depending on tracker sensitivity.
- The ripeness split hardly moves across trackers: green 66–69%, red 25–28%. The harvest *proportion* is much more stable than the raw count.
- On the user's GPU machine the same clip gave 121 (82 green / 34 red / 5 uncertain) vs 119 here on CPU. Tiny numeric differences between machines change a few tracker decisions, so expect ±2.

## Result: "uncertain" threshold check (2026-11-06)
`src/tracking/review_uncertain.py` on the same clip: records all 12,486 single-frame colour guesses for 119 beans, re-does the tally at thresholds 0.3–0.7, and saves picture grids (`runs/uncertain_review/`).

How sure the classifier was per single frame: 64% of guesses ≥ 0.8, 24% 0.6–0.8, 5.5% 0.5–0.6, 5% 0.4–0.5, 1.6% < 0.4.

| threshold | green | red | dark brown | yellow | uncertain |
|---|---|---|---|---|---|
| 0.3 | 81 | 34 | 2 | 2 | 0 (0%) |
| 0.4 | 81 | 33 | 2 | 2 | 1 (1%) |
| **0.5 (used)** | 79 | 33 | 0 | 0 | 7 (6%) |
| 0.6 | 79 | 32 | 0 | 0 | 8 (7%) |
| 0.7 | 74 | 28 | 0 | 0 | 17 (14%) |

Looking at the pictures: the 7 beans flagged at 0.5 are ones a person would also hesitate on. They're cherries turning from green to red, a very dark cherry in shadow, and crops with two overlapping cherries of different colours. At 0.3–0.4 those same in-between beans get forced into dark brown / yellow, which is wrong for this clip. At 0.7, clearly red and clearly green beans start getting flagged too (14%). The sample grids for green and red show correct, clear beans. **0.5 stays; 0.5–0.6 is the sensible range.** Side observation: many crops include part of a neighbouring cherry or a covering leaf, the main source of low-confidence guesses.

## Result: drone-style robustness test (2026-11-05)
`src/detection/robustness_test.py` makes damaged copies of the same 2,497 val images. The damage types are motion blur 7–15 px; upside-down + rotate ±20° (boxes moved along, using the rotated ellipse inside each box since cherries are round); JPEG quality 25–45; brightness/contrast; and all combined. The damage is fixed per image and a bit harsher than the training augmentation. The script scores each finder on clean images and each copy, and writes `runs/robustness/results.csv`, `results.png`, `examples.jpg` (slide-ready).

Recall (%):

| test set | YOLO26n | YOLO26s default aug | YOLO26s drone aug |
|---|---|---|---|
| clean | 84.2 | **87.4** | 86.6 |
| motion blur | 66.7 | 68.2 | **74.3** |
| tilt + flip | 79.7 | 82.2 | **83.5** |
| compression | 82.5 | **84.8** | 84.8 |
| lighting | 83.8 | **86.7** | 86.0 |
| combined (worst case) | 53.5 | 54.2 | **66.8** |

mAP50-95 (%), same order: clean 65.6 / **69.3** / 67.9; motion blur 48.6 / 50.0 / **53.8**; tilt+flip 51.5 / 54.3 / **56.6**; compression 63.2 / **65.6** / 65.1; lighting 65.0 / **68.6** / 67.4; combined 33.3 / 33.5 / **41.4**.

Conclusion: drone aug costs ~1 pt on clean photos but holds up much better on what makes drone footage hard: +6 pts recall on motion blur, **+12.6 pts recall in the worst case (combined)**. Compression and lighting are a tie, since default aug already covers them. → **Drone-aug YOLO26s became the pipeline default.** Nano vs small barely differs under damage (combined 53.5 vs 54.2): model size doesn't buy robustness, augmentation does.

## Result: speed (2026-11-05), deployment readiness only
Full numbers in the progress log. Finder alone: YOLO26s-drone 15.9 ms/img on GPU, 65.9 ms on CPU, 50.4 ms as ONNX on CPU (same accuracy, 24% faster). INT8 was ~2x *slower* and 4–8 pts less accurate on this laptop CPU (it needs hardware built for it). 480 px input is faster but costs ~5 pts recall. In the pipeline, `--classify-every 3` gave +26% FPS (7.3 → 9.2 on GPU) with an identical tally. The pipeline's finder+tracker step (~82 ms/frame) is much slower than the finder alone, because the test clip is **4K**: decoding and camera-motion compensation on 3840×2160 frames dominate. Not pursued further (out of scope).

## Result: data augmentation (2026-10-22 → 11-05)
The professor asked for data augmentation. Augmentation means training on randomly changed versions of each image (flips, rotation, blur, lighting...) so the model learns "bean" instead of memorising specific photos. We use *online* augmentation, a fresh random change every time an image is loaded, not offline copies saved to disk.

Finding: Ultralytics' extra blur/greyscale/CLAHE augmentations need the `albumentations` package, which wasn't installed, so they were silently skipped in all earlier finder runs. They're only p=0.01 each, so earlier results are essentially unaffected. Installed albumentations 2.0.8.

**Classifier: only augmentation changed, everything else v2** (`train_classifier.py --aug none|basic|strong`):

| Augmentation | Val acc | Train acc at end |
|---|---|---|
| none | 85.2% | 100% (memorised) |
| basic (v1's set) | 85.6% | 96.2% |
| strong (v2, in pipeline) | **85.9%** | 92.9% |

The accuracy differences are < 1 pt, about run-to-run noise, so don't claim augmentation raised accuracy. What it clearly did is stop memorisation.

**Finder: drone augmentation** (`train_finder.py --aug drone`, run `yolo26s_finder_droneaug`): Ultralytics defaults plus up-down flip 0.5, rotation ±15°, MotionBlur 3–9 px (p 0.2), RandomBrightnessContrast (p 0.2), JPEG 50–95 (p 0.2). All other settings are identical to `yolo26s_finder`. On clean val it scored P 94.4 vs 94.7, R 86.6 vs 87.4, mAP50 92.7 vs 93.1, mAP50-95 67.8 vs 69.2. That's slightly worse, as expected, since clean val photos are sharp and upright and can only show the cost, not the benefit. The robustness test above is the fair test.

## Decision (2026-09-08)
Two separate models:
1. A **finder** draws a box around every bean and doesn't care what colour it is.
2. A **classifier** (MobileNetV3-Small) looks at each box and says which ripeness class it is.

We are **not collapsing to "ripe"/"unripe"**: the classifier reports real colour classes.

## Decision (2026-09-29, with professor): YOLO26s, more classifier training, drone deployment
The professor agreed with everything done so far. Next round: switch the finder from YOLO26n to **YOLO26s**, train the classifier further / fix its overfitting, and keep drone deployment in mind. Later the professor also asked for data augmentation. Final presentation + progress report ~late Nov 2026.

## Result: YOLO26n vs YOLO26s finder (2026-10-22)
Both used identical training settings (50 epochs, imgsz 640, batch 16, patience 10), so model size is the only difference.

| | YOLO26n (nano) `yolo26n_finder-3` | YOLO26s (small) `yolo26s_finder` |
|---|---|---|
| Precision | 93.7% | **94.7%** |
| Recall | 84.2% | **87.4%** |
| mAP50 | 91.1% | **93.1%** |
| mAP50-95 | 65.6% | **69.2%** |
| Weights file size | 5.4 MB | 20.3 MB |

## Result: classifier v2, overfitting fixed (2026-10-22)
Changes vs v1: stronger augmentation (random zoom/crop, flips, rotation, random erasing to mimic occlusion; no hue jitter, since colour is the label), label smoothing 0.1, dropout 0.2→0.4, AdamW weight decay 1e-2, lower LR for the pretrained backbone (3e-4) than the head (1e-3), and early stopping (patience 8, max 40 epochs).

| | v1 | v2 |
|---|---|---|
| Best val accuracy | 85.9% | 85.9% |
| Train/val accuracy gap | 13 pts (99% vs 86%) | 7 pts (93% vs 86%) |
| Val loss at best epoch | 0.62, rising | 0.43, flat |
| Worst class | yellow 81.1% | red 84.0% |

Per-class (v1 → v2): dark_brown 87.1 → 88.2, green 87.2 → 86.4, red 88.2 → 84.0, yellow 81.1 → 85.2. All confusions are between neighbouring ripening stages. Both versions hit ~86%, so the limit is likely the data (adjacent stages look alike, borderline labels, 96×96 crops).

## Decision (2026-09-09): dropped low_visibility_unsure as a trained class
It's the annotators' "couldn't tell" bucket, not a real colour: 0.026 AP in the old detector and 58.0% in the classifier. The classifier now trains on 4 classes. The pipeline flags a bean **"uncertain"** when the classifier's own confidence is below `UNCERTAIN_CONF_THRESHOLD` (0.5). That frame's vote goes to "uncertain", weighted by how far under the threshold it was.

## Result: the finder split confirmed the theory (2026-09-09)

| | Old baseline (yolo11n, 5 classes) | Finder (yolo26n, 1 class) |
|---|---|---|
| Precision | 80.8% | **93.7%** |
| Recall | 54.6% | **84.2%** |
| mAP50 | 58.9% | **91.1%** |
| mAP50-95 | 41.6% | **65.6%** |

## Why we split the finder from the classifier
The original single model found AND coloured beans in one step and found only 54.6% of them. Red and green beans were found 85–90% of the time, yellow ~65%, dark_brown ~54% (it looks like bark/dead leaves), and low_visibility_unsure ~3%. The hard colour cases dragged down how well it found beans at all. A colour-blind finder plus a separate crop classifier lets each model do one easier job.

## Why YOLO26 for the finder
YOLO26 drops NMS, the step that throws away boxes overlapping another box, which was a real problem for tightly clustered cherries. It also trains with changes aimed at small objects.

## Tracking (avoiding double-counting)
- TrackTrack is built for dense, occlusion-heavy scenes. Camera-motion compensation (`gmc_method: sparseOptFlow`) handles the moving camera, and it keeps a hidden bean's ID alive for 30 frames.
- `configs/tracktrack_coffee.yaml` is a tuned variant for partly hidden beans: `new_track_thresh` 0.7→0.5, `track_high_thresh` 0.6→0.5, `lost_match_thr` 0→0.9. It counted 11% more on the test clip; see the comparison above.
- `configs/tracktrack_nogmc.yaml` turns camera-motion compensation off. Speed test only.

## The pipeline, step by step
```
video frame
  → finder (YOLO26s, drone aug) detects beans (just boxes, no colour)
  → TrackTrack gives each box a stable ID
  → each box is cut out (in memory) and the classifier (MobileNetV3-Small v2) reads it
  → guesses below 0.5 confidence become an "uncertain" vote
  → each ID keeps a running vote across the frames it's seen in
  → final tally: unique bean count + share per colour (+ "uncertain")
```
Options: `--output` / `--no-save`, `--show`, `--classify-every N`, `--max-votes N`, `--device cpu`, `--imgsz`, `--tracker`. The pipeline prints the tally plus a speed breakdown.

## Gotchas (for next time)
1. Symlinks made from a helper VM → Windows couldn't read them (`WinError 1920`).
2. Windows directory junctions → Ultralytics resolved them to the real target and silently used the 5-class labels → `CUDA error: index out of bounds`.
3. Per-file hardlinks worked. Never link folders for "same images, different labels".
4. `git` run from the sandboxed helper leaves a stale `.git/index.lock`. Run git yourself.
5. Long Windows runs can "freeze" (PowerShell selection mode; press Enter) or the PC sleeps. Use `train_finder.py --resume`.
6. Albumentations-based augmentations are silently skipped if `albumentations` isn't installed, and the drone-aug checkpoint won't even load without it.

## Status (2026-11-06)
Done: finder (nano, small, small-drone), classifier v1/v2 + augmentation ablation, robustness test, speed benchmark, pipeline with speed options, tracker comparison, uncertain-threshold check, README and requirements updated.

Left for the user: commit + push all round-2 work. Decided not to do: a hand count. Future work (not needed for the report): bigger classifier / 160 px crops, longer training, drone-aug nano, faster crop preprocessing.
