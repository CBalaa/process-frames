from __future__ import annotations

import cv2
import numpy as np

from .utils import Config


def _near_selected(
    x: float,
    y: float,
    grid: dict[tuple[int, int], list[tuple[float, float]]],
    radius: float,
) -> bool:
    cell_size = max(radius, 1.0)
    cx = int(x // cell_size)
    cy = int(y // cell_size)
    r2 = radius * radius
    for yy in range(cy - 1, cy + 2):
        for xx in range(cx - 1, cx + 2):
            for sx, sy in grid.get((xx, yy), []):
                if (sx - x) ** 2 + (sy - y) ** 2 <= r2:
                    return True
    return False


def detect_spots_from_dog(
    dog: np.ndarray,
    gray: np.ndarray,
    mask: np.ndarray,
    config: Config,
) -> list[dict[str, float]]:
    valid = dog[mask]
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return []
    threshold = float(np.percentile(valid, config.detection_percentile))
    threshold = max(threshold, 0.0)

    work = dog.copy()
    work[~mask] = -np.inf
    distance = max(1, int(config.local_max_distance))
    kernel = np.ones((2 * distance + 1, 2 * distance + 1), dtype=np.uint8)
    local_max = cv2.dilate(work, kernel)
    peak_mask = (work == local_max) & (work >= threshold) & mask
    ys, xs = np.where(peak_mask)
    if xs.size == 0:
        return []

    scores = work[ys, xs]
    order = np.argsort(scores)[::-1]
    selected: list[dict[str, float]] = []
    grid: dict[tuple[int, int], list[tuple[float, float]]] = {}
    radius = float(config.local_max_distance)
    cell_size = max(radius, 1.0)

    for index in order:
        x = float(xs[index])
        y = float(ys[index])
        if _near_selected(x, y, grid, radius):
            continue
        selected.append(
            {
                "x": x,
                "y": y,
                "score": float(scores[index]),
                "intensity": float(gray[int(y), int(x)]),
            }
        )
        cx = int(x // cell_size)
        cy = int(y // cell_size)
        grid.setdefault((cx, cy), []).append((x, y))
        if len(selected) >= config.max_detections_per_frame:
            break

    return selected

