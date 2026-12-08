"""Gaze features, calibration and blink detection from MediaPipe face landmarks."""
import numpy as np

# (outer corner, inner corner, upper lid, lower lid, iris centre)
EYES = [(33, 133, 159, 145, 468), (362, 263, 386, 374, 473)]
CLOSED_RATIO = 0.18             # eyelid gap / eye width
CLICK_SECONDS = (0.4, 1.5)      # longer than a natural blink


def point(landmarks, index, width, height):
    mark = landmarks[index]
    return np.array([mark.x * width, mark.y * height])


def eye_features(landmarks, width, height):
    """Return (iris offset x, y) and eye openness, averaged over both eyes."""
    offsets, openness = [], []
    for left, right, top, bottom, iris in EYES:
        a, b, t, d, i = (point(landmarks, n, width, height)
                         for n in (left, right, top, bottom, iris))
        axis = b - a
        size = np.linalg.norm(axis)
        axis = axis / size
        normal = np.array([-axis[1], axis[0]])
        shift = i - (a + b) / 2
        offsets.append([shift @ axis / size, shift @ normal / size])
        openness.append(np.linalg.norm(t - d) / size)
    return np.mean(offsets, axis=0), float(np.mean(openness))


def fit(features, targets):
    """Least-squares mapping from iris offsets to screen positions."""
    design = np.c_[features, np.ones(len(features))]
    weights, *_ = np.linalg.lstsq(design, np.array(targets), rcond=None)
    return weights


def predict(weights, feature):
    return np.r_[feature, 1.0] @ weights


class BlinkClicker:
    """True once when eyes reopen after a deliberate long blink."""

    def __init__(self):
        self.closed_at = None

    def update(self, openness, now):
        if openness < CLOSED_RATIO:
            if self.closed_at is None:
                self.closed_at = now
            return False
        if self.closed_at is None:
            return False
        duration, self.closed_at = now - self.closed_at, None
        return CLICK_SECONDS[0] <= duration <= CLICK_SECONDS[1]
