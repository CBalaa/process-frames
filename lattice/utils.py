from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class Config:
    input_dir: Path
    output_dir: Path
    start: int = 126
    end: int = 866
    ref: int = 126
    roi: Optional[tuple[int, int, int, int]] = None
    crop_right: int = 50
    y_min: int = 40
    border_margin: int = 8
    stable_len: int = 3
    match_radius: float = 5.0
    site_radius: float = 4.0
    preview_every: int = 25
    save_aligned: bool = False

    dot_sigma_small: float = 1.1
    dot_sigma_large: float = 4.0
    top_hat_radius: int = 5
    unsharp_sigma: float = 1.0
    unsharp_amount: float = 1.2
    local_max_distance: int = 4
    detection_percentile: float = 98.5
    min_site_support: int = 2
    max_detections_per_frame: int = 2500

    visibility_margin: int = 3
    visibility_min_fraction: float = 0.85

    use_dot_registration: bool = True
    dot_match_radius: float = 8.0
    dot_ransac_reproj_threshold: float = 3.0
    dot_reliable_rmse: float = 2.0
    min_dot_matches: int = 30
    max_dot_features: int = 900
    max_dot_registration_jump: float = 20.0
    registration_feature_margin: int = 24
    max_neighbor_registration_jump: float = 12.0
    max_ecc_dot_delta: float = 4.0
    neighbor_residual_reliable: float = 0.22
    min_registration_visible_fraction: float = 0.65

    ecc_max_iter: int = 500
    ecc_eps: float = 1.0e-6
    min_cc: float = 0.6
    low_threshold: Optional[float] = None
    high_threshold: Optional[float] = None

    def to_jsonable(self) -> dict:
        data = asdict(self)
        data["input_dir"] = str(self.input_dir)
        data["output_dir"] = str(self.output_dir)
        return data


def parse_roi(value: str | None) -> Optional[tuple[int, int, int, int]]:
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError("--roi must use x1,y1,x2,y2 format")
    x1, y1, x2, y2 = parts
    if x2 <= x1 or y2 <= y1:
        raise ValueError("--roi requires x2 > x1 and y2 > y1")
    return x1, y1, x2, y2


def ensure_output_dirs(output_dir: Path, save_aligned: bool = False) -> None:
    subdirs = [
        output_dir,
        output_dir / "annotated",
        output_dir / "debug" / "detections",
        output_dir / "debug" / "alignment_overlay",
        output_dir / "debug" / "score_maps",
        output_dir / "debug" / "visibility",
        output_dir / "debug" / "preprocess",
    ]
    if save_aligned:
        subdirs.append(output_dir / "aligned")
    for subdir in subdirs:
        subdir.mkdir(parents=True, exist_ok=True)


def normalize01(values: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    arr = values.astype(np.float32, copy=False)
    if mask is not None and np.any(mask):
        valid = arr[mask]
    else:
        valid = arr.reshape(-1)
    valid = valid[np.isfinite(valid)]
    if valid.size == 0:
        return np.zeros_like(arr, dtype=np.float32)
    lo, hi = np.percentile(valid, [1.0, 99.0])
    if hi <= lo:
        lo = float(valid.min())
        hi = float(valid.max())
    if hi <= lo:
        return np.zeros_like(arr, dtype=np.float32)
    out = (arr - lo) / (hi - lo)
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def should_preview(frame: int, first_frame: int, every: int) -> bool:
    if every <= 0:
        return False
    return frame == first_frame or (frame - first_frame) % every == 0
