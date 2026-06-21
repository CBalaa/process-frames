from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def frame_number(path: Path) -> int | None:
    try:
        return int(path.stem)
    except ValueError:
        return None


def load_frame_index(input_dir: Path, start: int, end: int) -> tuple[list[tuple[int, Path]], list[int]]:
    indexed: dict[int, Path] = {}
    for path in input_dir.glob("*.tif"):
        number = frame_number(path)
        if number is None:
            continue
        if start <= number <= end:
            indexed[number] = path

    frames = [(number, indexed[number]) for number in sorted(indexed)]
    missing = [number for number in range(start, end + 1) if number not in indexed]
    return frames, missing


def read_gray(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise OSError(f"Could not read image: {path}")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return image


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(path), image)
    if not ok:
        raise OSError(f"Could not write image: {path}")

