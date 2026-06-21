from __future__ import annotations

import numpy as np

from .utils import Config


def site_window_bounds(
    shape: tuple[int, int],
    site: dict[str, object],
    radius: float,
) -> tuple[int, int, int, int]:
    x = float(site["x_ref"])
    y = float(site["y_ref"])
    height, width = shape
    x0 = max(0, int(np.floor(x - radius - 1)))
    x1 = min(width, int(np.ceil(x + radius + 2)))
    y0 = max(0, int(np.floor(y - radius - 1)))
    y1 = min(height, int(np.ceil(y + radius + 2)))
    return x0, x1, y0, y1


def compute_site_visibility(
    visibility_mask: np.ndarray,
    site: dict[str, object],
    config: Config,
) -> bool:
    x = float(site["x_ref"])
    y = float(site["y_ref"])
    inner_radius = min(3.0, max(1.0, float(config.site_radius)))
    outer_inner = max(inner_radius + 2.0, float(config.site_radius) + 1.0)
    outer_outer = max(outer_inner + 3.0, 8.0)
    x0, x1, y0, y1 = site_window_bounds(visibility_mask.shape, site, outer_outer)
    if x1 <= x0 or y1 <= y0:
        return False
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - x) ** 2 + (yy - y) ** 2
    footprint = dist2 <= outer_outer**2
    if not np.any(footprint):
        return False
    visible_fraction = float(np.mean(visibility_mask[y0:y1, x0:x1][footprint]))
    return visible_fraction >= float(config.visibility_min_fraction)


def compute_site_score(
    dog: np.ndarray,
    site: dict[str, object],
    config: Config,
    visibility_mask: np.ndarray | None = None,
) -> float:
    if visibility_mask is not None and not compute_site_visibility(visibility_mask, site, config):
        return float("nan")

    x = float(site["x_ref"])
    y = float(site["y_ref"])
    inner_radius = min(3.0, max(1.0, float(config.site_radius)))
    outer_inner = max(inner_radius + 2.0, float(config.site_radius) + 1.0)
    outer_outer = max(outer_inner + 3.0, 8.0)

    x0, x1, y0, y1 = site_window_bounds(dog.shape, site, outer_outer)
    if x1 <= x0 or y1 <= y0:
        return float("nan")

    patch = dog[y0:y1, x0:x1]
    yy, xx = np.ogrid[y0:y1, x0:x1]
    dist2 = (xx - x) ** 2 + (yy - y) ** 2
    inner_mask = dist2 <= inner_radius**2
    outer_mask = (dist2 >= outer_inner**2) & (dist2 <= outer_outer**2)
    if not np.any(inner_mask) or not np.any(outer_mask):
        return float("nan")

    inner = patch[inner_mask]
    outer = patch[outer_mask]
    inner_response = float(np.max(inner))
    outer_background = float(np.median(outer))
    return inner_response - outer_background


def compute_site_scores(
    dog: np.ndarray,
    sites: list[dict[str, object]],
    config: Config,
    visibility_mask: np.ndarray | None = None,
) -> np.ndarray:
    return np.array([compute_site_score(dog, site, config, visibility_mask) for site in sites], dtype=np.float32)


def compute_site_scores_and_visibility(
    dog: np.ndarray,
    sites: list[dict[str, object]],
    config: Config,
    visibility_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    visible = np.array([compute_site_visibility(visibility_mask, site, config) for site in sites], dtype=bool)
    scores = np.array(
        [
            compute_site_score(dog, site, config, visibility_mask) if visible[index] else float("nan")
            for index, site in enumerate(sites)
        ],
        dtype=np.float32,
    )
    return scores, visible


def estimate_thresholds(scores: np.ndarray, config: Config) -> tuple[float, float]:
    valid = scores[np.isfinite(scores)]
    if valid.size == 0:
        return 0.0, 1.0

    low = float(config.low_threshold) if config.low_threshold is not None else float(np.percentile(valid, 35.0))
    high = float(config.high_threshold) if config.high_threshold is not None else float(np.percentile(valid, 65.0))
    if high <= low:
        median = float(np.median(valid))
        spread = float(np.std(valid))
        spread = spread if spread > 1.0e-6 else 1.0e-3
        low = median - 0.25 * spread
        high = median + 0.25 * spread
    return low, high


def classify_scores(
    scores: np.ndarray,
    low: float,
    high: float,
    reliable: bool,
    visible: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    raw = np.full(scores.shape, -1, dtype=np.int16)
    confidence = np.full(scores.shape, 0.2 if not reliable else 0.35, dtype=np.float32)
    if visible is None:
        visible = np.ones(scores.shape, dtype=bool)
    raw[~visible] = -1
    confidence[~visible] = 0.0
    if not reliable:
        return raw, confidence

    valid = visible & np.isfinite(scores)
    raw[valid & (scores >= high)] = 1
    raw[valid & (scores <= low)] = 0

    span = max(high - low, 1.0e-6)
    present = raw == 1
    absent = raw == 0
    confidence[present] = np.clip(0.5 + (scores[present] - high) / span, 0.5, 1.0)
    confidence[absent] = np.clip(0.5 + (low - scores[absent]) / span, 0.5, 1.0)
    invalid = ~np.isfinite(scores)
    confidence[invalid] = 0.0
    raw[invalid] = -1
    return raw, confidence


def _fill_uncertain(states: np.ndarray) -> np.ndarray:
    filled = states.copy()
    n = len(filled)
    i = 0
    while i < n:
        if filled[i] != -1:
            i += 1
            continue
        j = i
        while j < n and filled[j] == -1:
            j += 1
        prev_value = filled[i - 1] if i > 0 else -1
        next_value = filled[j] if j < n else -1
        if prev_value in (0, 1) and prev_value == next_value:
            filled[i:j] = prev_value
        i = j
    return filled


def _majority_filter(states: np.ndarray) -> np.ndarray:
    if len(states) < 3:
        return states.copy()
    out = states.copy()
    for index in range(1, len(states) - 1):
        window = states[index - 1 : index + 2]
        known = window[np.isin(window, [0, 1])]
        if known.size < 2:
            continue
        zeros = int(np.sum(known == 0))
        ones = int(np.sum(known == 1))
        if zeros >= 2:
            out[index] = 0
        elif ones >= 2:
            out[index] = 1
    return out


def _remove_short_runs(states: np.ndarray, stable_len: int) -> np.ndarray:
    out = states.copy()
    n = len(out)
    i = 0
    while i < n:
        value = out[i]
        j = i + 1
        while j < n and out[j] == value:
            j += 1
        run_len = j - i
        if value in (0, 1) and run_len < stable_len:
            prev_value = out[i - 1] if i > 0 else -1
            next_value = out[j] if j < n else -1
            if prev_value in (0, 1) and prev_value == next_value:
                out[i:j] = prev_value
            elif prev_value in (0, 1) and next_value == -1:
                out[i:j] = prev_value
            elif next_value in (0, 1) and prev_value == -1:
                out[i:j] = next_value
            else:
                out[i:j] = -1
        i = j
    return out


def smooth_states(
    raw_states: np.ndarray,
    stable_len: int,
    visible: np.ndarray | None = None,
) -> np.ndarray:
    states = raw_states.astype(np.int16, copy=True)
    if visible is not None:
        states[~visible.astype(bool)] = -2
    states = _fill_uncertain(states)
    states = _majority_filter(states)
    states = _remove_short_runs(states, max(1, stable_len))
    states[states == -2] = -1
    return states.astype(np.int16)


def state_reasons(
    states: np.ndarray,
    raw_states: np.ndarray,
    visible: np.ndarray,
    reliable: bool,
) -> list[str]:
    reasons: list[str] = []
    for state, raw, is_visible in zip(states, raw_states, visible):
        if not is_visible:
            reasons.append("out_of_view")
        elif not reliable:
            reasons.append("low_registration")
        elif state == 1:
            reasons.append("present")
        elif state == 0:
            reasons.append("absent")
        elif raw == -1:
            reasons.append("uncertain")
        else:
            reasons.append("filtered_uncertain")
    return reasons
