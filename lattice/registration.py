from __future__ import annotations

import math

import cv2
import numpy as np

from .utils import Config, normalize01


MODEL_ORDER = [
    ("affine", cv2.MOTION_AFFINE),
    ("euclidean", cv2.MOTION_EUCLIDEAN),
    ("translation", cv2.MOTION_TRANSLATION),
]


def identity_warp() -> np.ndarray:
    return np.eye(2, 3, dtype=np.float32)


def _to_homogeneous(warp: np.ndarray) -> np.ndarray:
    out = np.eye(3, dtype=np.float32)
    out[:2, :] = warp.astype(np.float32, copy=False)
    return out


def compose_warps(second: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Return a warp equivalent to applying first, then second."""
    composed = _to_homogeneous(second) @ _to_homogeneous(first)
    return composed[:2, :].astype(np.float32)


def warp_translation(warp: np.ndarray) -> float:
    return float(np.linalg.norm(warp[:, 2]))


def warp_translation_delta(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a[:, 2] - b[:, 2]))


def warp_image(image: np.ndarray, warp: np.ndarray, output_shape: tuple[int, int]) -> np.ndarray:
    height, width = output_shape
    return cv2.warpAffine(
        image,
        warp,
        (width, height),
        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def warp_mask(mask: np.ndarray, warp: np.ndarray, output_shape: tuple[int, int], erode_px: int = 0) -> np.ndarray:
    height, width = output_shape
    warped = cv2.warpAffine(
        (mask.astype(np.uint8) * 255),
        warp,
        (width, height),
        flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    out = warped > 127
    if erode_px > 0 and np.any(out):
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        out = cv2.erode(out.astype(np.uint8), kernel) > 0
    return out


def apply_warp_to_points(points: np.ndarray, warp: np.ndarray) -> np.ndarray:
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    pts = points.astype(np.float32, copy=False)
    return pts @ warp[:, :2].T + warp[:, 2]


def registration_residual(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    if not np.any(mask):
        return float("nan")
    a_norm = normalize01(a, mask)
    b_norm = normalize01(b, mask)
    diff = np.abs(a_norm - b_norm)
    valid = diff[mask]
    valid = valid[np.isfinite(valid)]
    return float(np.mean(valid)) if valid.size else float("nan")


def _filter_registration_detections(
    detections: list[dict[str, float]],
    shape: tuple[int, int],
    config: Config,
) -> list[dict[str, float]]:
    height, width = shape
    margin = max(0, int(config.registration_feature_margin))
    filtered = [
        detection
        for detection in detections
        if margin <= detection["x"] < width - margin and margin <= detection["y"] < height - margin
    ]
    filtered.sort(key=lambda item: item.get("score", 0.0), reverse=True)
    return filtered[: max(8, int(config.max_dot_features))]


def _nearest_moving_detections(
    predicted: np.ndarray,
    moving_points: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    if predicted.size == 0 or moving_points.size == 0:
        return np.empty((0,), dtype=np.int32), np.empty((0,), dtype=np.int32)

    cell_size = max(float(radius), 1.0)
    grid: dict[tuple[int, int], list[int]] = {}
    for idx, (x, y) in enumerate(moving_points):
        grid.setdefault((int(x // cell_size), int(y // cell_size)), []).append(idx)

    src_indices: list[int] = []
    dst_indices: list[int] = []
    used: set[int] = set()
    radius2 = radius * radius
    for src_idx, (x, y) in enumerate(predicted):
        cx = int(x // cell_size)
        cy = int(y // cell_size)
        best_idx: int | None = None
        best_dist2 = radius2
        for yy in range(cy - 1, cy + 2):
            for xx in range(cx - 1, cx + 2):
                for dst_idx in grid.get((xx, yy), []):
                    if dst_idx in used:
                        continue
                    mx, my = moving_points[dst_idx]
                    dist2 = float((mx - x) ** 2 + (my - y) ** 2)
                    if dist2 <= best_dist2:
                        best_idx = dst_idx
                        best_dist2 = dist2
        if best_idx is not None:
            src_indices.append(src_idx)
            dst_indices.append(best_idx)
            used.add(best_idx)
    return np.array(src_indices, dtype=np.int32), np.array(dst_indices, dtype=np.int32)


def _rmse(src: np.ndarray, dst: np.ndarray, warp: np.ndarray) -> float:
    predicted = apply_warp_to_points(src, warp)
    residual = predicted - dst
    return float(np.sqrt(np.mean(np.sum(residual * residual, axis=1)))) if len(src) else float("nan")


def estimate_dot_warp(
    ref_detections: list[dict[str, float]],
    moving_detections: list[dict[str, float]],
    image_shape: tuple[int, int],
    init_warp: np.ndarray,
    config: Config,
) -> tuple[np.ndarray | None, dict[str, object]]:
    if not config.use_dot_registration:
        return None, {"success": False, "notes": "disabled", "matches": 0, "inliers": 0, "rmse": float("nan")}

    ref_filtered = _filter_registration_detections(ref_detections, image_shape, config)
    moving_filtered = _filter_registration_detections(moving_detections, image_shape, config)
    if len(ref_filtered) < config.min_dot_matches or len(moving_filtered) < config.min_dot_matches:
        return None, {
            "success": False,
            "notes": "too_few_dot_features",
            "matches": 0,
            "inliers": 0,
            "rmse": float("nan"),
        }

    ref_points = np.array([[d["x"], d["y"]] for d in ref_filtered], dtype=np.float32)
    moving_points = np.array([[d["x"], d["y"]] for d in moving_filtered], dtype=np.float32)
    predicted = apply_warp_to_points(ref_points, init_warp)
    src_idx, dst_idx = _nearest_moving_detections(predicted, moving_points, float(config.dot_match_radius))
    if len(src_idx) < config.min_dot_matches:
        return None, {
            "success": False,
            "notes": "too_few_dot_matches",
            "matches": int(len(src_idx)),
            "inliers": 0,
            "rmse": float("nan"),
        }

    src = ref_points[src_idx]
    dst = moving_points[dst_idx]
    found, inliers = cv2.estimateAffinePartial2D(
        src,
        dst,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(config.dot_ransac_reproj_threshold),
        maxIters=2000,
        confidence=0.99,
        refineIters=10,
    )
    notes = "partial_affine_ransac"
    if found is None or inliers is None or int(np.sum(inliers)) < config.min_dot_matches:
        offsets = dst - src
        median_dx, median_dy = np.median(offsets, axis=0)
        found = identity_warp()
        found[0, 2] = float(median_dx)
        found[1, 2] = float(median_dy)
        inliers = np.ones((len(src), 1), dtype=np.uint8)
        notes = "median_translation"

    found = found.astype(np.float32)
    inlier_mask = inliers.reshape(-1).astype(bool)
    jump = float(np.linalg.norm(found[:, 2] - init_warp[:, 2]))
    if jump > float(config.max_dot_registration_jump):
        return None, {
            "success": False,
            "notes": f"dot_jump_too_large:{jump:.2f}",
            "matches": int(len(src_idx)),
            "inliers": int(np.sum(inlier_mask)),
            "rmse": float("nan"),
        }

    rmse = _rmse(src[inlier_mask], dst[inlier_mask], found)
    return found, {
        "success": True,
        "notes": notes,
        "matches": int(len(src_idx)),
        "inliers": int(np.sum(inlier_mask)),
        "rmse": rmse,
    }


def _initial_warp_for_model(init_warp: np.ndarray, model: int) -> np.ndarray:
    warp = init_warp.astype(np.float32, copy=True)
    if model == cv2.MOTION_TRANSLATION:
        out = identity_warp()
        out[0, 2] = warp[0, 2]
        out[1, 2] = warp[1, 2]
        return out
    if model == cv2.MOTION_EUCLIDEAN:
        # Preserve the previous translation and reset shear/scale if the prior
        # affine matrix is too far from a rotation-like transform.
        a, b = float(warp[0, 0]), float(warp[0, 1])
        c, d = float(warp[1, 0]), float(warp[1, 1])
        if not all(math.isfinite(v) for v in [a, b, c, d]):
            out = identity_warp()
            out[0, 2] = warp[0, 2]
            out[1, 2] = warp[1, 2]
            return out
    return warp


def _warp_stats(warp: np.ndarray) -> dict[str, float]:
    return {
        "dx": float(warp[0, 2]),
        "dy": float(warp[1, 2]),
        "a00": float(warp[0, 0]),
        "a01": float(warp[0, 1]),
        "a10": float(warp[1, 0]),
        "a11": float(warp[1, 1]),
    }


def align_to_reference(
    ref_reg: np.ndarray,
    moving_reg: np.ndarray,
    moving_gray: np.ndarray,
    mask: np.ndarray,
    init_warp: np.ndarray,
    config: Config,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        config.ecc_max_iter,
        config.ecc_eps,
    )
    mask_u8 = (mask.astype(np.uint8) * 255)
    notes: list[str] = []

    for model_name, model in MODEL_ORDER:
        warp = _initial_warp_for_model(init_warp, model)
        try:
            cc, found = cv2.findTransformECC(
                ref_reg,
                moving_reg,
                warp,
                model,
                criteria,
                mask_u8,
                5,
            )
            if np.isfinite(cc):
                aligned = warp_image(moving_gray, found, ref_reg.shape)
                qc = {
                    "cc": float(cc),
                    "motion_model": model_name,
                    "success": True,
                    "notes": "" if cc >= config.min_cc else "low_cc",
                    **_warp_stats(found),
                }
                return aligned, found.astype(np.float32), qc
        except cv2.error as exc:
            notes.append(f"{model_name}: {str(exc).splitlines()[0]}")

    fallback = init_warp.astype(np.float32, copy=True)
    aligned = warp_image(moving_gray, fallback, ref_reg.shape)
    qc = {
        "cc": 0.0,
        "motion_model": "previous",
        "success": False,
        "notes": "; ".join(notes)[:300] if notes else "ecc_failed",
        **_warp_stats(fallback),
    }
    return aligned, fallback, qc
