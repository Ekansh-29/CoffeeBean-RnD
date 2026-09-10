# How we're finding and classifying coffee beans

*Based on the baseline run in `runs/detect/runs/yolo11n_baseline` (yolo11n, 50 epochs, Croppie Uganda dataset).*

## Decision (2026-09-08)
Two separate models:
1. A **finder** -- YOLO26n, just draws a box around every bean, doesn't care what color it is.
2. A **classifier** -- MobileNetV3-Small, looks at each box and says which of the 5 original classes it is: dark_brown_cherry, green_cherry, low_visibility_unsure, red_cherry, or yellow_cherry.

We are **keeping all 5 original classes** for the final output -- we are not collapsing them down to just "ripe" / "unripe".

Tracker: **TrackTrack** (see below).

## Why we're splitting the finder from the classifier
Right now, one model (yolo11n) does both jobs at once: it finds a bean AND decides its color in a single step. Its numbers: precision 80.8%, recall 54.6% -- meaning it's missing about 45% of the beans that are actually there.

Looking at the results per class tells a clearer story:
- red_cherry and green_cherry: found about 85-90% of the time. Good.
- yellow_cherry: found about 65% of the time. OK.
- dark_brown_cherry: found only about 54% of the time.
- low_visibility_unsure: found only about 3% of the time -- basically never.

So the overall 54.6% recall isn't one even problem across all beans. It's mostly dragged down by two classes: dark_brown (which looks a lot like the dead leaves and bark in the photos, so the model confuses it with background) and low_visibility_unsure (which is really an "I couldn't tell" label the human annotators used -- it was never meant to be a distinct visual class, so there's nothing consistent for a model to learn).

When one model has to find AND tell colors apart at the same time, the hard color cases (dark_brown, low_visibility_unsure) drag down how well it finds beans too. If we let the finder just answer "is this a bean, yes or no" without worrying about color, it should get much closer to that 85-90% we already see on the easy colors. Then the classifier -- a separate, smaller model -- can focus only on getting the color right, which is a much easier job once it's already looking at a bean crop instead of a whole cluttered photo.

## Why YOLO26n for the finder
YOLO26 drops the filtering step (NMS) that older YOLO versions use to throw out boxes that overlap too much with another box. That filter is a real problem for us specifically -- our cherries sit in tight, overlapping clusters, so NMS was likely throwing away real, separate beans just because their boxes overlap. YOLO26 also trains with changes aimed at small, hard-to-see objects. It's more accurate than YOLO11 at every size and faster too. Nano (`yolo26n.pt`) is the size we're starting with; `yolo26s.pt` is the fallback if recall still isn't high enough once trained.

## About "storing" beans
The word "store" made this sound heavier than it is. It doesn't mean saving bean images to disk. In practice, for every video frame: find the beans -> cut out each box from that frame in memory -> run the small classifier on those cutouts -> move to the next frame. No files get written, nothing is saved. It's still one pass through the video, just like before.

## Tracking (avoiding double-counting)
We're using **TrackTrack** rather than ByteTrack or BoT-SORT. Reasoning:
- Our scene is dense and occlusion-heavy (cherries cluster tightly, beans get partly hidden behind leaves/other beans) -- TrackTrack is built for exactly that and ranks best for keeping stable ids in crowded scenes.
- The camera isn't fixed (someone walks the row filming the trees), so we need camera-motion compensation. TrackTrack has it (`gmc_method`); plain ByteTrack doesn't.
- Trade-off: TrackTrack is slower than ByteTrack. That's fine for now since we're processing recorded video, not a live feed. If we ever need real-time on constrained hardware, ByteTrack is the fallback -- same `model.track(tracker=...)` call, just swap the yaml.
- It ships with our installed `ultralytics` version already (`ultralytics/cfg/trackers/tracktrack.yaml`), so no extra setup.

Either way, tracking is independent of the finder/classifier split above -- it just follows boxes across frames and gives each one an id, regardless of which model produced the color label.

## The pipeline, step by step
```
video frame
  -> finder (YOLO26n) detects beans (just boxes, no color)
  -> cut out each box from the frame (in memory)
  -> TrackTrack gives each box a stable ID, or updates an existing one
  -> classifier (MobileNetV3-Small) reads each cutout and picks one of the 5 classes
  -> for each ID, keep a running vote across the frames it's seen in
    (one blurry or badly-lit frame shouldn't decide the whole label)
  -> final tally after the video: unique bean count + proportion per class
```

## Status
Built:
- `src/detection/make_agnostic_dataset.py` -- single-class dataset for the finder (done, ran successfully: 5,836 train / 2,497 val labels converted).
- `src/detection/train_finder.py` -- trains YOLO26n on it.
- `src/classification/build_crop_dataset.py` -- crops from the original 5-class boxes for the classifier (done, ran successfully: ~2.5-2.8k crops/class train, ~0.8k/class val, low_visibility_unsure kept smaller since that's all there is).
- `src/classification/train_classifier.py` -- trains the MobileNetV3-Small classifier.
- `src/tracking/pipeline.py` + `src/counting/tally.py` -- full video pipeline and the vote/tally logic (tally logic unit-tested and verified).

Still to do (needs to run on a machine with the project's GPU/venv -- training doesn't fit in this session):
1. Run `train_finder.py` -- see if recall jumps toward that 85-90% ceiling once the finder no longer has to tell colors apart.
2. Run `train_classifier.py` (the crop dataset it needs is already built).
3. Run `pipeline.py --video ...` on a real farm video for a first end-to-end count.
4. `low_visibility_unsure` is still only ~0.5% of the data and hard to learn -- worth revisiting whether it's worth keeping in the classifier once real numbers come back.
