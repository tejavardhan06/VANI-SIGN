"""Convert camera hand landmarks into the trained model's input features."""
import numpy as np

LABELS = ["accident", "call", "doctor", "help", "pain"]
DISPLAY = ["Accident", "Call", "Doctor", "Help", "Pain"]
FEATURE_VERSION = "hands-xy-sequence-local-32-v1"


def hand_groups(result):
    groups = {"pose": None, "left_hand": None, "right_hand": None}
    # MediaPipe Hands assumes mirrored input; both our raw videos and inference
    # use unmirrored input, so invert its handedness names consistently.
    for points, handedness in zip(result.multi_hand_landmarks or [], result.multi_handedness or []):
        name = "right_hand" if handedness.classification[0].label == "Left" else "left_hand"
        if groups[name] is None:
            groups[name] = [[p.x, p.y, p.z] for p in points.landmark]
    return groups


def features(frames):
    if len(frames) < 8:
        raise ValueError("At least eight frames are needed.")
    times = np.array([frame["elapsed_seconds"] for frame in frames], dtype=float)
    if not np.isfinite(times).all() or np.any(np.diff(times) < 0) or times[-1] - times[0] < 0.5:
        raise ValueError("Capture at least half a second with ordered timestamps.")
    present = np.array([[frame.get(group) is not None for group in ("left_hand", "right_hand")] for frame in frames])
    if np.mean(present.any(axis=1)) < 0.3:
        raise ValueError("Hands were visible in fewer than 30% of frames. Improve lighting and framing.")
    all_points = np.array([point[:2] for frame in frames for group in ("left_hand", "right_hand") for point in (frame.get(group) or [])], dtype=float)
    if not np.isfinite(all_points).all():
        raise ValueError("Non-finite hand coordinates.")
    center = np.median(all_points, axis=0)
    scale = max(float(np.max(np.percentile(all_points, 95, axis=0) - np.percentile(all_points, 5, axis=0))), 0.05)
    rows = []
    for frame in frames:
        row = []
        for group in ("left_hand", "right_hand"):
            points = frame.get(group)
            if points is None:
                row.extend([0.0] * 87)
                continue
            xy = np.array(points, dtype=float)
            if xy.shape != (21, 3) or not np.isfinite(xy).all():
                raise ValueError("Unexpected hand landmark shape.")
            xy = xy[:, :2]
            local_scale = max(float(np.linalg.norm(xy[9] - xy[0])), 0.02)
            row.extend(np.clip((xy - xy[0]) / local_scale, -5, 5).reshape(-1))
            row.extend(np.clip((xy - center) / scale, -5, 5).reshape(-1))
            row.extend([*(xy[0] - center) / scale, 1.0])
        rows.append(row)
    targets = np.linspace(times[0], times[-1], 32)
    right = np.clip(np.searchsorted(times, targets), 0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    selected = np.where(abs(times[left] - targets) <= abs(times[right] - targets), left, right)
    return np.asarray(rows, dtype=float)[selected].reshape(-1)
