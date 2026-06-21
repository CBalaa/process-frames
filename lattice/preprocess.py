from __future__ import annotations

import cv2
import numpy as np

from .utils import Config, normalize01


def build_mask(shape: tuple[int, int], config: Config) -> np.ndarray:
    height, width = shape
    mask = np.ones((height, width), dtype=bool)

    if config.border_margin > 0:
        margin = min(config.border_margin, height // 2, width // 2)
        mask[:margin, :] = False
        mask[-margin:, :] = False
        mask[:, :margin] = False
        mask[:, -margin:] = False
    if config.y_min > 0:
        mask[: min(config.y_min, height), :] = False
    if config.crop_right > 0:
        x_stop = max(0, width - config.crop_right)
        mask[:, x_stop:] = False
    if config.roi is not None:
        x1, y1, x2, y2 = config.roi
        roi_mask = np.zeros_like(mask)
        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))
        if x2 > x1 and y2 > y1:
            roi_mask[y1:y2, x1:x2] = True
        mask &= roi_mask
    return mask


def dog_response(norm: np.ndarray, config: Config) -> np.ndarray:
    small = cv2.GaussianBlur(norm, (0, 0), config.dot_sigma_small)
    large = cv2.GaussianBlur(norm, (0, 0), config.dot_sigma_large)
    return (small - large).astype(np.float32)


def white_top_hat(gray: np.ndarray, config: Config) -> np.ndarray:
    radius = max(1, int(config.top_hat_radius))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


def unsharp_mask(norm: np.ndarray, config: Config) -> np.ndarray:
    sigma = max(0.1, float(config.unsharp_sigma))
    blurred = cv2.GaussianBlur(norm, (0, 0), sigma)
    amount = max(0.0, float(config.unsharp_amount))
    sharp = cv2.addWeighted(norm, 1.0 + amount, blurred, -amount, 0.0)
    return np.clip(sharp, 0.0, 1.0).astype(np.float32)


def preprocess_image(
    image: np.ndarray, config: Config, mask: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    gray = image
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    if gray.dtype != np.uint8:
        gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    if mask is None:
        mask = build_mask(gray.shape, config)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    equalized = clahe.apply(gray)
    equalized_norm = normalize01(equalized, mask)
    top_hat = white_top_hat(equalized, config)
    top_hat_norm = normalize01(top_hat, mask)
    sharp = unsharp_mask(equalized_norm, config)
    enhanced = normalize01(0.65 * sharp + 0.35 * top_hat_norm, mask)
    dog = dog_response(enhanced, config)
    dog = dog.astype(np.float32)
    dog[~mask] = 0.0

    return {
        "gray": gray,
        "clahe": equalized,
        "top_hat": top_hat_norm,
        "sharp": sharp,
        "norm": enhanced,
        "dog": dog,
        "mask": mask,
    }


def registration_image(preprocessed: dict[str, np.ndarray]) -> np.ndarray:
    norm = preprocessed["norm"]
    mask = preprocessed["mask"]
    grad_x = cv2.Sobel(norm, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(norm, cv2.CV_32F, 0, 1, ksize=3)
    grad = cv2.magnitude(grad_x, grad_y)
    reg = normalize01(grad, mask)
    reg[~mask] = 0.0
    return reg.astype(np.float32)
