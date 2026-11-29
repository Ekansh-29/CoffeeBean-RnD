"""
Full video pipeline: finder (YOLO26s) -> TrackTrack tracker -> ripeness
classifier -> per-track vote -> final harvest tally.

Nothing is written to disk mid-pipeline except the annotated output video
(if you want one, which is the default -- pass --no-save to skip it). For
every frame: the finder draws boxes, the tracker gives each box a stable
id, each box is cropped straight out of the frame in memory and classified,
and the vote for that track id is updated. At the end, every track's final
class is whatever it was voted most often, and the tally is the harvest
estimate.

The classifier only knows 4 real color classes (dark_brown_cherry,
green_cherry, red_cherry, yellow_cherry) -- low_visibility_unsure was
dropped from training since it isn't a real color, just the annotators'
own "couldn't tell" bucket, and it trained poorly (58% vs 78-87%). Instead,
a genuinely ambiguous bean is flagged "uncertain" here, based on the
classifier's OWN confidence on that crop (see UNCERTAIN_CONF_THRESHOLD) --
this tends to be a more honest uncertainty signal than a dedicated class
trained on ~400 inherently noisy examples.

Usage:
    python src/tracking/pipeline.py --video path/to/video.mp4
    python src/tracking/pipeline.py --video path/to/video.mp4 --show
    python src/tracking/pipeline.py --video path/to/video.mp4 --output out.mp4

Speed options (for drone deployment -- see the timing summary printed at the end):
    --classify-every 3   classify each bean only every 3rd frame it's seen in
                         (its vote is spread over many frames anyway)
    --max-votes 10       stop classifying a bean once it has 10 votes
    --device cpu         run everything on CPU, closer to drone hardware
    --imgsz 480          smaller finder input: faster, but small beans get harder
    --finder-weights runs/benchmark/models/<name>.onnx   use an exported model
                         from src/benchmark/benchmark_speed.py

Defaults assume:
  - finder weights:     runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt
    (drone-augmentation YOLO26s: same accuracy as the default-aug model on
    clean photos within ~1 pt, but holds up much better on blurry / tilted /
    worst-case frames -- see runs/robustness/)
  - classifier weights: runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt
Override with --finder-weights / --classifier-weights if you trained
elsewhere.
"""

import argparse
import sys
import time
from pathlib import Path

# Make `src` importable regardless of the current working directory this
# script is launched from.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import torch
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import mobilenet_v3_small
from ultralytics import YOLO

from src.counting.tally import TrackTally

# Same tracker config Ultralytics ships as ultralytics/cfg/trackers/tracktrack.yaml.
# TrackTrack is built for exactly our situation -- crowded, occlusion-heavy scenes,
# ranked best for keeping stable ids in that setting (see project doc for why).
DEFAULT_TRACKER = "tracktrack.yaml"

# Below this top-class confidence, a single frame's guess counts as a vote
# for "uncertain" instead of whichever color it leaned towards. 0.5 is a
# starting point for a 4-way classifier (where random guessing is 0.25) --
# tune it after seeing how the "uncertain" share looks on real video: too
# high and everything gets flagged uncertain, too low and it never
# triggers.
UNCERTAIN_CONF_THRESHOLD = 0.5
UNCERTAIN_LABEL = "uncertain"

# One fixed BGR color per class so the same color always means the same
# ripeness class across the whole video, easy to eyeball at a glance.
CLASS_COLORS = {
    "dark_brown_cherry": (42, 42, 165),    # brown
    "green_cherry": (0, 180, 0),           # green
    "red_cherry": (0, 0, 220),             # red
    "yellow_cherry": (0, 220, 220),        # yellow
    UNCERTAIN_LABEL: (180, 180, 180),      # grey -- we're not confident either
}
FALLBACK_COLOR = (255, 255, 255)


def load_classifier(weights_path, device):
    ckpt = torch.load(weights_path, map_location=device)
    idx_to_class = ckpt["idx_to_class"]
    img_size = ckpt["img_size"]
    num_classes = len(idx_to_class)

    model = mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, num_classes)
    model.load_state_dict(ckpt["model_state"])
    model.eval().to(device)

    class_names = [idx_to_class[i] for i in range(num_classes)]
    preprocess = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    return model, preprocess, class_names


def classify_crops(model, preprocess, crops_bgr, device):
    """crops_bgr: list of HxWx3 numpy arrays (BGR, as read by OpenCV/Ultralytics).
    Returns (class_idx, confidence) per crop -- the classifier's raw top
    guess, before any uncertainty thresholding."""
    if not crops_bgr:
        return []

    batch = torch.stack([
        preprocess(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)) for crop in crops_bgr
    ]).to(device)

    with torch.no_grad():
        logits = model(batch)
        probs = F.softmax(logits, dim=1)
        confs, idxs = probs.max(dim=1)

    return list(zip(idxs.tolist(), confs.tolist()))


def resolve_vote(class_idx, confidence, class_names, uncertain_idx):
    """Turns one crop's raw classifier output into what actually gets voted
    on for its track. Below the confidence threshold, the vote goes to
    "uncertain" instead of the raw guess -- weighted by how far under the
    threshold it was, so a barely-uncertain frame counts less than a
    completely-clueless one."""
    if confidence >= UNCERTAIN_CONF_THRESHOLD:
        return class_idx, confidence
    return uncertain_idx, 1.0 - confidence


def draw_annotations(frame, track_ids, xyxy, tally):
    """Draws a box + track id + current best-guess class on every tracked
    bean in this frame, using whatever the running vote says *right now*
    (not just this single frame's classification, which is noisier)."""
    for track_id, (x1, y1, x2, y2) in zip(track_ids, xyxy):
        best = tally.current_best(track_id)
        if best is None:
            label = f"#{track_id} ..."
            color = FALLBACK_COLOR
        else:
            _, class_name, confidence = best
            color = CLASS_COLORS.get(class_name, FALLBACK_COLOR)
            label = f"#{track_id} {class_name} {confidence:.0%}"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 6)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, max(th, y1 - 4)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame, tally):
    """Small running-total readout in the corner."""
    text = f"unique beans so far: {tally.num_tracks()}"
    cv2.rectangle(frame, (0, 0), (330, 30), (0, 0, 0), -1)
    cv2.putText(frame, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def run(video_path, finder_weights, classifier_weights, tracker=DEFAULT_TRACKER,
        conf=0.25, show_progress=True, output_path=None, show_live=False,
        device_name=None, imgsz=640, classify_every=1, max_votes=0, on_crop=None):
    """on_crop: optional callback(track_id, frame_idx, crop_bgr, class_idx, confidence),
    called for every crop that gets classified -- used by the analysis scripts
    (src/tracking/review_uncertain.py) to look at what the classifier saw."""
    if device_name is None:
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device("cuda" if device_name in ("cuda", "0", "gpu") else device_name)
    yolo_device = 0 if device.type == "cuda" else "cpu"

    finder = YOLO(finder_weights, task="detect")
    classifier, preprocess, class_names = load_classifier(classifier_weights, device)

    # "uncertain" is a reporting bucket, not something the classifier itself
    # predicts -- it's appended after the real classes so it gets its own
    # slot in the tally/report without the classifier needing to know about it.
    uncertain_idx = len(class_names)
    tally_class_names = class_names + [UNCERTAIN_LABEL]
    tally = TrackTally(tally_class_names)

    # Pull fps/size from the source so the annotated video plays back at the
    # same speed as the original, instead of drifting.
    writer = None
    if output_path:
        probe = cv2.VideoCapture(video_path)
        fps = probe.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(probe.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(probe.get(cv2.CAP_PROP_FRAME_HEIGHT))
        probe.release()
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    results_stream = finder.track(
        source=video_path,
        tracker=tracker,
        conf=conf,
        imgsz=imgsz,
        device=yolo_device,
        persist=True,
        stream=True,
        verbose=False,
    )

    # Per-track bookkeeping for the speed options.
    last_classified = {}   # track id -> frame index it was last classified in
    votes_taken = {}       # track id -> number of times it has been classified
    timing = {"finder_tracker": 0.0, "classifier": 0.0, "drawing_saving": 0.0}
    crops_classified = 0
    crops_skipped = 0
    n_frames = 0
    wall_start = time.perf_counter()
    t_prev = time.perf_counter()

    try:
        for frame_idx, result in enumerate(results_stream):
            t_got = time.perf_counter()
            timing["finder_tracker"] += t_got - t_prev
            n_frames += 1
            frame = result.orig_img  # BGR numpy array, already in memory -- no disk I/O
            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().tolist()
                xyxy_raw = boxes.xyxy.round().int().tolist()

                clamped_xyxy, clamped_ids, crops, crop_ids = [], [], [], []
                for tid, (x1, y1, x2, y2) in zip(track_ids, xyxy_raw):
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    clamped_xyxy.append((x1, y1, x2, y2))
                    clamped_ids.append(tid)
                    # Speed options: skip this bean this frame if it was
                    # classified recently, or already has enough votes. A
                    # brand-new bean is always classified straight away.
                    seen_before = tid in last_classified
                    if seen_before and frame_idx - last_classified[tid] < classify_every:
                        crops_skipped += 1
                        continue
                    if max_votes and votes_taken.get(tid, 0) >= max_votes:
                        crops_skipped += 1
                        continue
                    crops.append(frame[y1:y2, x1:x2])
                    crop_ids.append(tid)

                if crops:
                    t_cls = time.perf_counter()
                    predictions = classify_crops(classifier, preprocess, crops, device)
                    timing["classifier"] += time.perf_counter() - t_cls
                    crops_classified += len(crops)
                    for tid, (class_idx, conf_score) in zip(crop_ids, predictions):
                        vote_idx, vote_weight = resolve_vote(
                            class_idx, conf_score, class_names, uncertain_idx)
                        tally.add_observation(tid, vote_idx, frame_idx, weight=vote_weight)
                        last_classified[tid] = frame_idx
                        votes_taken[tid] = votes_taken.get(tid, 0) + 1
                    if on_crop is not None:
                        for tid, crop, (class_idx, conf_score) in zip(crop_ids, crops, predictions):
                            on_crop(tid, frame_idx, crop, class_idx, conf_score)

                t_draw = time.perf_counter()
                frame = draw_annotations(frame, clamped_ids, clamped_xyxy, tally)
            else:
                t_draw = time.perf_counter()

            frame = draw_hud(frame, tally)

            if writer is not None:
                writer.write(frame)
            if show_live:
                cv2.imshow("Coffee bean pipeline (press q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if show_progress and frame_idx % 50 == 0:
                print(f"frame {frame_idx}: {tally.num_tracks()} unique beans so far")

            t_prev = time.perf_counter()
            timing["drawing_saving"] += t_prev - t_draw
    finally:
        if writer is not None:
            writer.release()
        if show_live:
            cv2.destroyAllWindows()

    wall = time.perf_counter() - wall_start
    stats = {
        "frames": n_frames,
        "seconds": wall,
        "fps": n_frames / wall if wall > 0 else 0.0,
        "timing": timing,
        "crops_classified": crops_classified,
        "crops_skipped": crops_skipped,
        "device": device.type,
        "imgsz": imgsz,
        "classify_every": classify_every,
        "max_votes": max_votes,
    }
    return tally, stats


def timing_report(stats):
    t = stats["timing"]
    n = max(stats["frames"], 1)
    total = sum(t.values()) or 1.0
    lines = [
        "Speed",
        f"  device={stats['device']}  imgsz={stats['imgsz']}  "
        f"classify_every={stats['classify_every']}  max_votes={stats['max_votes'] or 'off'}",
        f"  {stats['frames']} frames in {stats['seconds']:.1f} s  ->  {stats['fps']:.1f} FPS overall",
    ]
    for k, label in [("finder_tracker", "finder + tracker (incl. reading video)"),
                     ("classifier", "classifier"),
                     ("drawing_saving", "drawing + saving video")]:
        lines.append(f"  {label:<40} {t[k] * 1000 / n:7.1f} ms/frame  ({t[k] / total:5.1%})")
    seen = stats["crops_classified"] + stats["crops_skipped"]
    if seen:
        lines.append(f"  bean crops classified: {stats['crops_classified']} of {seen} "
                     f"({stats['crops_classified'] / seen:.0%}); skipped by speed options: {stats['crops_skipped']}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--finder-weights", default="runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt")
    parser.add_argument("--classifier-weights",
                         default="runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt")
    parser.add_argument("--tracker", default=DEFAULT_TRACKER,
                         help="Any tracker yaml Ultralytics ships, e.g. bytetrack.yaml, botsort.yaml")
    parser.add_argument("--conf", type=float, default=0.25, help="Finder confidence threshold")
    parser.add_argument("--output", default="pipeline_output.mp4",
                         help="Where to save the annotated video (boxes + track ids + predicted class). "
                              "Pass --no-save to skip writing one.")
    parser.add_argument("--no-save", action="store_true", help="Don't write an annotated output video")
    parser.add_argument("--show", action="store_true",
                         help="Also pop up a live window while processing (press q to stop early)")
    parser.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    parser.add_argument("--imgsz", type=int, default=640, help="Finder input size")
    parser.add_argument("--classify-every", type=int, default=1,
                        help="Classify each bean only every N frames it's seen in (1 = every frame)")
    parser.add_argument("--max-votes", type=int, default=0,
                        help="Stop classifying a bean after this many votes (0 = never stop)")
    args = parser.parse_args()

    output_path = None if args.no_save else args.output

    tally, stats = run(args.video, args.finder_weights, args.classifier_weights,
                       tracker=args.tracker, conf=args.conf,
                       output_path=output_path, show_live=args.show,
                       device_name=args.device, imgsz=args.imgsz,
                       classify_every=args.classify_every, max_votes=args.max_votes)

    print()
    print(tally.report())
    print()
    print(timing_report(stats))
    if output_path:
        print(f"\nAnnotated video saved to {output_path}")


if __name__ == "__main__":
    main()
