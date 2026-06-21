from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from .io import write_image
from .utils import normalize01


GREEN = (0, 220, 0)
RED = (0, 0, 255)
YELLOW = (0, 220, 255)
CYAN = (255, 220, 0)
PURPLE = (220, 0, 220)


def to_bgr(gray: np.ndarray) -> np.ndarray:
    if gray.ndim == 3:
        return gray.copy()
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def save_detection_preview(
    path: Path,
    gray: np.ndarray,
    detections: list[dict[str, float]],
) -> None:
    image = to_bgr(gray)
    for detection in detections:
        center = (int(round(detection["x"])), int(round(detection["y"])))
        cv2.circle(image, center, 4, CYAN, 1, lineType=cv2.LINE_AA)
    write_image(path, image)


def save_alignment_overlay(path: Path, ref_gray: np.ndarray, aligned_gray: np.ndarray) -> None:
    ref_edges = cv2.Canny(ref_gray, 60, 160)
    cur_edges = cv2.Canny(aligned_gray, 60, 160)
    base = cv2.cvtColor(cv2.addWeighted(ref_gray, 0.5, aligned_gray, 0.5, 0), cv2.COLOR_GRAY2BGR)
    base[ref_edges > 0] = (0, 255, 0)
    base[cur_edges > 0] = (0, 0, 255)
    both = (ref_edges > 0) & (cur_edges > 0)
    base[both] = (0, 255, 255)
    write_image(path, base)


def save_score_map(path: Path, dog: np.ndarray, mask: np.ndarray) -> None:
    norm = normalize01(dog, mask)
    gray = (norm * 255).astype(np.uint8)
    colored = cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)
    colored[~mask] = 0
    write_image(path, colored)


def save_visibility_map(path: Path, gray: np.ndarray, visibility_mask: np.ndarray) -> None:
    image = to_bgr(gray)
    overlay = image.copy()
    overlay[~visibility_mask] = (0, 0, 180)
    image = cv2.addWeighted(image, 0.72, overlay, 0.28, 0)
    write_image(path, image)


def save_preprocess_preview(path: Path, preprocessed: dict[str, np.ndarray]) -> None:
    gray = preprocessed["gray"]
    norm = (normalize01(preprocessed["norm"], preprocessed["mask"]) * 255).astype(np.uint8)
    top_hat = (normalize01(preprocessed["top_hat"], preprocessed["mask"]) * 255).astype(np.uint8)
    dog = (normalize01(preprocessed["dog"], preprocessed["mask"]) * 255).astype(np.uint8)
    rows = [
        np.hstack([gray, norm]),
        np.hstack([top_hat, dog]),
    ]
    canvas = np.vstack(rows)
    write_image(path, canvas)


def _event_color(event_type: str) -> tuple[int, int, int]:
    if event_type == "appeared":
        return GREEN
    if event_type == "disappeared":
        return RED
    return YELLOW


def save_annotated_frames(
    output_dir: Path,
    aligned_frames: dict[int, np.ndarray],
    events: list[dict[str, object]],
) -> None:
    by_frame: dict[int, list[dict[str, object]]] = defaultdict(list)
    for event in events:
        by_frame[int(event["event_frame"])].append(event)

    for frame, frame_events in by_frame.items():
        base = aligned_frames.get(frame)
        if base is None:
            continue
        image = to_bgr(base)
        for event in frame_events:
            center = (int(round(float(event["x_ref"]))), int(round(float(event["y_ref"]))))
            cv2.circle(image, center, 8, _event_color(str(event["event_type"])), 2, lineType=cv2.LINE_AA)
        write_image(output_dir / "annotated" / f"frame_{frame:04d}.png", image)


def save_cumulative_images(
    output_dir: Path,
    ref_gray: np.ndarray,
    events: list[dict[str, object]],
) -> None:
    appeared = to_bgr(ref_gray)
    disappeared = to_bgr(ref_gray)
    all_events = to_bgr(ref_gray)

    types_by_site: dict[int, set[str]] = defaultdict(set)
    for event in events:
        types_by_site[int(event["site_id"])].add(str(event["event_type"]))

    for event in events:
        center = (int(round(float(event["x_ref"]))), int(round(float(event["y_ref"]))))
        event_type = str(event["event_type"])
        if event_type == "appeared":
            cv2.circle(appeared, center, 7, GREEN, 2, lineType=cv2.LINE_AA)
        elif event_type == "disappeared":
            cv2.circle(disappeared, center, 7, RED, 2, lineType=cv2.LINE_AA)

        site_types = types_by_site[int(event["site_id"])]
        color = YELLOW if {"appeared", "disappeared"}.issubset(site_types) else _event_color(event_type)
        cv2.circle(all_events, center, 7, color, 2, lineType=cv2.LINE_AA)

    write_image(output_dir / "annotated" / "cumulative_appeared.png", appeared)
    write_image(output_dir / "annotated" / "cumulative_disappeared.png", disappeared)
    write_image(output_dir / "annotated" / "cumulative_all_events.png", all_events)
