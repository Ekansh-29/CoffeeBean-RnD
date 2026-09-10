"""
Per-track vote aggregation and final harvest tally.

A bean is usually visible for several frames while it has a track id. Each
of those frames gives the classifier its own opinion on the bean's ripeness
class -- instead of trusting a single frame (which might be blurry, at a bad
angle, or partly occluded), we keep a running vote per track id and only
lock in a final answer once we've seen everything that track has to offer.
"""

from collections import Counter, defaultdict


class TrackTally:
    def __init__(self, class_names):
        """class_names: list of class names, index-aligned with the
        classifier's output indices (its idx_to_class mapping, in order)."""
        self.class_names = class_names
        self._votes = defaultdict(Counter)       # track_id -> Counter({class_idx: weight})
        self._first_seen = {}                     # track_id -> frame_idx
        self._last_seen = {}                      # track_id -> frame_idx

    def add_observation(self, track_id, class_idx, frame_idx, weight=1.0):
        self._votes[track_id][class_idx] += weight
        self._first_seen.setdefault(track_id, frame_idx)
        self._last_seen[track_id] = frame_idx

    def num_tracks(self):
        return len(self._votes)

    def current_best(self, track_id):
        """Best-guess class for one track right now, without waiting for the
        video to end -- used to label a track on screen while processing.
        Returns (class_idx, class_name, vote_confidence) or None if this
        track has no votes yet."""
        counter = self._votes.get(track_id)
        if not counter:
            return None
        class_idx, votes = counter.most_common(1)[0]
        confidence = votes / sum(counter.values())
        return class_idx, self.class_names[class_idx], confidence

    def finalize(self):
        """Returns {track_id: (class_idx, class_name, vote_confidence)}"""
        final = {}
        for track_id, counter in self._votes.items():
            class_idx, votes = counter.most_common(1)[0]
            confidence = votes / sum(counter.values())
            final[track_id] = (class_idx, self.class_names[class_idx], confidence)
        return final

    def summarize(self):
        """Returns (total_count, {class_name: count}, {class_name: proportion})"""
        final = self.finalize()
        total = len(final)
        counts = Counter(name for _, name, _ in final.values())
        proportions = {name: counts.get(name, 0) / total for name in self.class_names} if total else {}
        return total, dict(counts), proportions

    def report(self):
        total, counts, proportions = self.summarize()
        lines = [f"Total unique beans counted: {total}"]
        for name in self.class_names:
            c = counts.get(name, 0)
            p = proportions.get(name, 0.0)
            lines.append(f"  {name:<25} {c:>6}  ({p * 100:5.1f}%)")
        return "\n".join(lines)
