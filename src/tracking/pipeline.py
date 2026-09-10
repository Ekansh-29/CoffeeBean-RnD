"""
Full video pipeline: finder (YOLO26n) -> TrackTrack tracker -> ripeness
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

Defaults assume:
  - finder weights:     runs/detect/runs/yolo26n_finder-3/weights/best.pt
  - classifier weights: runs/classification/ripeness_mobilenet_v3_small_4class/best.pt
Override with --finder-weights / --classifier-weights if you trained
elsewhere.
"""

import argparse
import sys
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
        conf=0.25, show_progress=True, output_path=None, show_live=False):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    finder = YOLO(finder_weights)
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
        persist=True,
        stream=True,
        verbose=False,
    )

    try:
        for frame_idx, result in enumerate(results_stream):
            frame = result.orig_img  # BGR numpy array, already in memory -- no disk I/O
            boxes = result.boxes

            if boxes is not None and boxes.id is not None:
                track_ids = boxes.id.int().tolist()
                xyxy_raw = boxes.xyxy.round().int().tolist()

                clamped_xyxy, clamped_ids, crops = [], [], []
                for tid, (x1, y1, x2, y2) in zip(track_ids, xyxy_raw):
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    clamped_xyxy.append((x1, y1, x2, y2))
                    clamped_ids.append(tid)
                    crops.append(frame[y1:y2, x1:x2])

                if crops:
                    predictions = classify_crops(classifier, preprocess, crops, device)
                    for tid, (class_idx, conf_score) in zip(clamped_ids, predictions):
                        vote_idx, vote_weight = resolve_vote(
                            class_idx, conf_score, class_names, uncertain_idx)
                        tally.add_observation(tid, vote_idx, frame_idx, weight=vote_weight)

                frame = draw_annotations(frame, clamped_ids, clamped_xyxy, tally)

            frame = draw_hud(frame, tally)

            if writer is not None:
                writer.write(frame)
            if show_live:
                cv2.imshow("Coffee bean pipeline (press q to stop)", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            if show_progress and frame_idx % 50 == 0:
                print(f"frame {frame_idx}: {tally.num_tracks()} unique beans so far")
    finally:
        if writer is not None:
            writer.release()
        if show_live:
            cv2.destroyAllWindows()

    return tally


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", required=True, help="Path to the input video")
    parser.add_argument("--finder-weights", default="runs/detect/runs/yolo26n_finder-3/weights/best.pt")
    parser.add_argument("--classifier-weights",
                         default="runs/classification/ripeness_mobilenet_v3_small_4class/best.pt")
    parser.add_argument("--tracker", default=DEFAULT_TRACKER,
                         help="Any tracker yaml Ultralytics ships, e.g. bytetrack.yaml, botsort.yaml")
    parser.add_argument("--conf", type=float, default=0.25, help="Finder confidence threshold")
    parser.add_argument("--output", default="pipeline_output.mp4",
                         help="Where to save the annotated video (boxes + track ids + predicted class). "
                              "Pass --no-save to skip writing one.")
    parser.add_argument("--no-save", action="store_true", help="Don't write an annotated output video")
    parser.add_argument("--show", action="store_true",
                         help="Also pop up a live window while processing (press q to stop early)")
    args = parser.parse_args()

    output_path = None if args.no_save else args.output

    tally = run(args.video, args.finder_weights, args.classifier_weights,
                tracker=args.tracker, conf=args.conf,
                output_path=output_path, show_live=args.show)

    print()
    print(tally.report())
    if output_path:
        print(f"\nAnnotated video saved to {output_path}")


if __name__ == "__main__":
    main()
