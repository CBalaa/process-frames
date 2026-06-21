from __future__ import annotations

import numpy as np


def detect_events_for_site(
    frames: list[int],
    states: np.ndarray,
    confidences: np.ndarray,
    site: dict[str, object],
    stable_len: int,
    visible: np.ndarray | None = None,
) -> list[dict[str, object]]:
    events: list[dict[str, object]] = []
    n = len(states)
    if n < 2 * stable_len + 1:
        return events
    if visible is None:
        visible = np.ones(n, dtype=bool)

    for index in range(stable_len, n - stable_len + 1):
        before = states[index - stable_len : index]
        after = states[index : index + stable_len]
        before_visible = visible[index - stable_len : index]
        after_visible = visible[index : index + stable_len]
        if not (np.all(before_visible) and np.all(after_visible)):
            continue
        event_type: str | None = None
        if np.all(before == 0) and np.all(after == 1):
            event_type = "appeared"
        elif np.all(before == 1) and np.all(after == 0):
            event_type = "disappeared"
        if event_type is None:
            continue

        confidence_window = confidences[index - stable_len : index + stable_len]
        confidence = float(np.nanmean(confidence_window)) if confidence_window.size else 0.0
        events.append(
            {
                "site_id": int(site["site_id"]),
                "event_type": event_type,
                "event_frame": int(frames[index]),
                "x_ref": float(site["x_ref"]),
                "y_ref": float(site["y_ref"]),
                "confidence": confidence,
                "before_frames": "|".join(str(frame) for frame in frames[index - stable_len : index]),
                "after_frames": "|".join(str(frame) for frame in frames[index : index + stable_len]),
                "visible_before_count": int(np.sum(before_visible)),
                "visible_after_count": int(np.sum(after_visible)),
            }
        )
    return events
