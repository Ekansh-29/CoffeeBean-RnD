"""
Run the full pipeline on one video with several tracker settings and compare.

There's no hand count, so this can't say which count is *right*. What it can
show is how each tracker behaves:
  * unique beans  -- the final count
  * short tracks  -- ids that lived < 5 frames. A real cherry in a slow
                     pan stays on screen much longer, so lots of very short
                     ids usually means flicker (a leaf blob seen once) or a
                     real bean whose id broke and restarted (a double count).
  * median life   -- how many frames a typical id lasts. Longer = the
                     tracker holds on to beans better.
  * ripeness split and speed.

Run from the project root:
    python src/tracking/compare_trackers.py --video path/to/video.mp4
"""

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.tracking.pipeline import run  # noqa: E402

TRACKERS = {
    "TrackTrack (stock)": "tracktrack.yaml",
    "TrackTrack (coffee-tuned)": "configs/tracktrack_coffee.yaml",
    "ByteTrack (stock)": "bytetrack.yaml",
}
SHORT_TRACK_FRAMES = 5


def describe(tally, stats):
    final = tally.finalize()
    lives = [tally._last_seen[t] - tally._first_seen[t] + 1 for t in final]
    total = len(final)
    counts = {}
    for _, name, _ in final.values():
        counts[name] = counts.get(name, 0) + 1
    short = sum(1 for l in lives if l < SHORT_TRACK_FRAMES)
    return {
        "total": total,
        "counts": counts,
        "short": short,
        "short_pct": short / total if total else 0.0,
        "median_life": statistics.median(lives) if lives else 0,
        "fps": stats["fps"],
        "frames": stats["frames"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--finder-weights", default="runs/detect/runs/yolo26s_finder_droneaug/weights/best.pt")
    parser.add_argument("--classifier-weights",
                        default="runs/classification/ripeness_mobilenet_v3_small_4class_v2/best.pt")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    results = {}
    class_names = None
    for label, tracker in TRACKERS.items():
        print(f"\n=== {label} ({tracker}) ===")
        tally, stats = run(args.video, args.finder_weights, args.classifier_weights,
                           tracker=tracker, show_progress=False, output_path=None,
                           device_name=args.device, classify_every=1)
        class_names = tally.class_names
        results[label] = describe(tally, stats)
        print(tally.report())

    print("\n" + "=" * 96)
    head = f"{'tracker':<28}{'beans':>7}" + "".join(f"{n.replace('_cherry', ''):>11}" for n in class_names) \
        + f"{'short ids':>12}{'median life':>13}{'FPS':>7}"
    print(head)
    print("-" * len(head))
    for label, r in results.items():
        line = f"{label:<28}{r['total']:>7}"
        for n in class_names:
            line += f"{r['counts'].get(n, 0):>11}"
        line += f"{r['short']:>6} ({r['short_pct']:4.0%})" + f"{r['median_life']:>10} fr" + f"{r['fps']:>7.1f}"
        print(line)
    print(f"\nshort ids = ids that lasted fewer than {SHORT_TRACK_FRAMES} frames "
          f"(video has {next(iter(results.values()))['frames']} frames)")


if __name__ == "__main__":
    main()
