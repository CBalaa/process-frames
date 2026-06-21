#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from lattice.events import detect_events_for_site
from lattice.io import load_frame_index, read_gray, write_image
from lattice.lattice_sites import build_lattice_sites
from lattice.occupancy import (
    classify_scores,
    compute_site_scores_and_visibility,
    estimate_thresholds,
    smooth_states,
)
from lattice.preprocess import preprocess_image, registration_image
from lattice.registration import (
    align_to_reference,
    compose_warps,
    estimate_dot_warp,
    identity_warp,
    registration_residual,
    warp_image,
    warp_mask,
    warp_translation,
    warp_translation_delta,
)
from lattice.spot_detection import detect_spots_from_dog
from lattice.utils import Config, ensure_output_dirs, parse_roi, should_preview
from lattice.visualize import (
    save_alignment_overlay,
    save_cumulative_images,
    save_detection_preview,
    save_annotated_frames,
    save_preprocess_preview,
    save_score_map,
    save_visibility_map,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Registration-aware lattice-site occupancy tracking for TIFF frame sequences."
    )
    parser.add_argument("--input", default="movie1-0710", help="Input folder containing numeric .tif frames.")
    parser.add_argument("--start", type=int, default=126, help="Start frame number.")
    parser.add_argument("--end", type=int, default=866, help="End frame number.")
    parser.add_argument("--ref", type=int, default=None, help="Reference frame number. Defaults to --start.")
    parser.add_argument("--out", default="output_movie1_0710", help="Output folder.")
    parser.add_argument("--roi", default=None, help="Optional ROI as x1,y1,x2,y2.")
    parser.add_argument("--crop-right", type=int, default=50, help="Pixels excluded at the right border.")
    parser.add_argument("--y-min", type=int, default=40, help="Only analyze pixels with y >= y_min.")
    parser.add_argument("--border-margin", type=int, default=8, help="Pixels excluded on image edges.")
    parser.add_argument("--stable-len", type=int, default=3, help="Stable frame count needed for events.")
    parser.add_argument("--match-radius", type=float, default=5.0, help="Site clustering radius in pixels.")
    parser.add_argument("--site-radius", type=float, default=4.0, help="Occupancy scoring radius in pixels.")
    parser.add_argument("--preview-every", type=int, default=25, help="Save debug previews every N frames.")
    parser.add_argument("--save-aligned", action="store_true", help="Save aligned frame images.")

    parser.add_argument("--dot-sigma-small", type=float, default=1.1)
    parser.add_argument("--dot-sigma-large", type=float, default=4.0)
    parser.add_argument("--top-hat-radius", type=int, default=5)
    parser.add_argument("--unsharp-sigma", type=float, default=1.0)
    parser.add_argument("--unsharp-amount", type=float, default=1.2)
    parser.add_argument("--local-max-distance", type=int, default=4)
    parser.add_argument("--detection-percentile", type=float, default=98.5)
    parser.add_argument("--min-site-support", type=int, default=2)
    parser.add_argument("--max-detections-per-frame", type=int, default=2500)

    parser.add_argument("--visibility-margin", type=int, default=3)
    parser.add_argument("--visibility-min-fraction", type=float, default=0.85)

    parser.add_argument("--disable-dot-registration", action="store_true")
    parser.add_argument("--dot-match-radius", type=float, default=8.0)
    parser.add_argument("--dot-ransac-reproj-threshold", type=float, default=3.0)
    parser.add_argument("--dot-reliable-rmse", type=float, default=2.0)
    parser.add_argument("--min-dot-matches", type=int, default=30)
    parser.add_argument("--max-dot-features", type=int, default=900)
    parser.add_argument("--max-dot-registration-jump", type=float, default=20.0)
    parser.add_argument("--registration-feature-margin", type=int, default=24)
    parser.add_argument("--max-neighbor-registration-jump", type=float, default=12.0)
    parser.add_argument("--max-ecc-dot-delta", type=float, default=4.0)
    parser.add_argument("--neighbor-residual-reliable", type=float, default=0.22)
    parser.add_argument("--min-registration-visible-fraction", type=float, default=0.65)

    parser.add_argument("--ecc-max-iter", type=int, default=500)
    parser.add_argument("--ecc-eps", type=float, default=1.0e-6)
    parser.add_argument("--min-cc", type=float, default=0.6)
    parser.add_argument("--low-threshold", type=float, default=None)
    parser.add_argument("--high-threshold", type=float, default=None)
    return parser.parse_args()


def make_config(args: argparse.Namespace) -> Config:
    ref = args.ref if args.ref is not None else args.start
    return Config(
        input_dir=Path(args.input),
        output_dir=Path(args.out),
        start=args.start,
        end=args.end,
        ref=ref,
        roi=parse_roi(args.roi),
        crop_right=args.crop_right,
        y_min=args.y_min,
        border_margin=args.border_margin,
        stable_len=args.stable_len,
        match_radius=args.match_radius,
        site_radius=args.site_radius,
        preview_every=args.preview_every,
        save_aligned=args.save_aligned,
        dot_sigma_small=args.dot_sigma_small,
        dot_sigma_large=args.dot_sigma_large,
        top_hat_radius=args.top_hat_radius,
        unsharp_sigma=args.unsharp_sigma,
        unsharp_amount=args.unsharp_amount,
        local_max_distance=args.local_max_distance,
        detection_percentile=args.detection_percentile,
        min_site_support=args.min_site_support,
        max_detections_per_frame=args.max_detections_per_frame,
        visibility_margin=args.visibility_margin,
        visibility_min_fraction=args.visibility_min_fraction,
        use_dot_registration=not args.disable_dot_registration,
        dot_match_radius=args.dot_match_radius,
        dot_ransac_reproj_threshold=args.dot_ransac_reproj_threshold,
        dot_reliable_rmse=args.dot_reliable_rmse,
        min_dot_matches=args.min_dot_matches,
        max_dot_features=args.max_dot_features,
        max_dot_registration_jump=args.max_dot_registration_jump,
        registration_feature_margin=args.registration_feature_margin,
        max_neighbor_registration_jump=args.max_neighbor_registration_jump,
        max_ecc_dot_delta=args.max_ecc_dot_delta,
        neighbor_residual_reliable=args.neighbor_residual_reliable,
        min_registration_visible_fraction=args.min_registration_visible_fraction,
        ecc_max_iter=args.ecc_max_iter,
        ecc_eps=args.ecc_eps,
        min_cc=args.min_cc,
        low_threshold=args.low_threshold,
        high_threshold=args.high_threshold,
    )


def write_sites_csv(path: Path, sites: list[dict[str, object]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["site_id", "x_ref", "y_ref", "support_count", "mean_score", "site_type"],
        )
        writer.writeheader()
        for site in sites:
            writer.writerow(
                {
                    "site_id": site["site_id"],
                    "x_ref": f"{float(site['x_ref']):.3f}",
                    "y_ref": f"{float(site['y_ref']):.3f}",
                    "support_count": site["support_count"],
                    "mean_score": f"{float(site['mean_score']):.6f}",
                    "site_type": site["site_type"],
                }
            )


def write_registration_qc(path: Path, rows: list[dict[str, object]]) -> None:
    fieldnames = [
        "frame",
        "cc",
        "motion_model",
        "success",
        "reliable",
        "anchor_frame",
        "frame_gap",
        "dx",
        "dy",
        "a00",
        "a01",
        "a10",
        "a11",
        "neighbor_dx",
        "neighbor_dy",
        "neighbor_translation",
        "ecc_dot_delta",
        "prev_residual",
        "ref_residual",
        "dot_success",
        "dot_matches",
        "dot_inliers",
        "dot_rmse",
        "visible_fraction",
        "notes",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            out = row.copy()
            out.setdefault("dot_success", False)
            out.setdefault("dot_matches", 0)
            out.setdefault("dot_inliers", 0)
            out.setdefault("dot_rmse", 0.0)
            out.setdefault("visible_fraction", 0.0)
            out.setdefault("reliable", False)
            out.setdefault("anchor_frame", out.get("frame", 0))
            out.setdefault("frame_gap", 0)
            out.setdefault("neighbor_dx", 0.0)
            out.setdefault("neighbor_dy", 0.0)
            out.setdefault("neighbor_translation", 0.0)
            out.setdefault("ecc_dot_delta", 0.0)
            out.setdefault("prev_residual", 0.0)
            out.setdefault("ref_residual", 0.0)
            for key in [
                "cc",
                "dx",
                "dy",
                "a00",
                "a01",
                "a10",
                "a11",
                "neighbor_dx",
                "neighbor_dy",
                "neighbor_translation",
                "ecc_dot_delta",
                "prev_residual",
                "ref_residual",
                "dot_rmse",
                "visible_fraction",
            ]:
                out[key] = f"{float(out[key]):.8f}"
            writer.writerow(out)


def write_events_csv(path: Path, events: list[dict[str, object]]) -> None:
    fieldnames = [
        "event_id",
        "site_id",
        "event_type",
        "event_frame",
        "x_ref",
        "y_ref",
        "confidence",
        "before_frames",
        "after_frames",
        "visible_before_count",
        "visible_after_count",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for event_id, event in enumerate(events):
            row = event.copy()
            row["event_id"] = event_id
            row["x_ref"] = f"{float(row['x_ref']):.3f}"
            row["y_ref"] = f"{float(row['y_ref']):.3f}"
            row["confidence"] = f"{float(row['confidence']):.4f}"
            writer.writerow(row)


def write_occupancy_csv(
    path: Path,
    frames: list[int],
    sites: list[dict[str, object]],
    scores: np.ndarray,
    states: np.ndarray,
    raw_states: np.ndarray,
    confidences: np.ndarray,
    visibility: np.ndarray,
    reliable_by_frame: list[bool],
) -> None:
    fieldnames = [
        "frame",
        "site_id",
        "x_ref",
        "y_ref",
        "score",
        "state",
        "raw_state",
        "confidence",
        "visible",
        "state_reason",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for frame_index, frame in enumerate(frames):
            for site_index, site in enumerate(sites):
                is_visible = bool(visibility[frame_index, site_index])
                if not is_visible:
                    reason = "out_of_view"
                elif not reliable_by_frame[frame_index]:
                    reason = "low_registration"
                elif int(states[frame_index, site_index]) == 1:
                    reason = "present"
                elif int(states[frame_index, site_index]) == 0:
                    reason = "absent"
                else:
                    reason = "uncertain"
                writer.writerow(
                    {
                        "frame": frame,
                        "site_id": site["site_id"],
                        "x_ref": f"{float(site['x_ref']):.3f}",
                        "y_ref": f"{float(site['y_ref']):.3f}",
                        "score": f"{float(scores[frame_index, site_index]):.6f}",
                        "state": int(states[frame_index, site_index]),
                        "raw_state": int(raw_states[frame_index, site_index]),
                        "confidence": f"{float(confidences[frame_index, site_index]):.4f}",
                        "visible": int(is_visible),
                        "state_reason": reason,
                    }
                )


def is_registration_reliable(row: dict[str, object], config: Config) -> bool:
    if "reliable" in row:
        return bool(row["reliable"])

    ecc_ok = bool(row["success"]) and float(row["cc"]) >= config.min_cc
    dot_ok = (
        bool(row.get("dot_success", False))
        and int(row.get("dot_inliers", 0)) >= int(config.min_dot_matches)
        and float(row.get("dot_rmse", float("inf"))) <= float(config.dot_reliable_rmse)
    )
    visible_ok = float(row.get("visible_fraction", 1.0)) >= float(config.min_registration_visible_fraction)
    return (ecc_ok or dot_ok) and visible_ok


def _dot_registration_reliable(row: dict[str, object], config: Config) -> bool:
    return (
        bool(row.get("success", False))
        and int(row.get("inliers", 0)) >= int(config.min_dot_matches)
        and float(row.get("rmse", float("inf"))) <= float(config.dot_reliable_rmse)
    )


def _global_warp_stats(warp: np.ndarray) -> dict[str, float]:
    return {
        "dx": float(warp[0, 2]),
        "dy": float(warp[1, 2]),
        "a00": float(warp[0, 0]),
        "a01": float(warp[0, 1]),
        "a10": float(warp[1, 0]),
        "a11": float(warp[1, 1]),
    }


def _finite_or_zero(value: float) -> float:
    return float(value) if np.isfinite(value) else 0.0


def run(config: Config) -> dict[str, object]:
    ensure_output_dirs(config.output_dir, config.save_aligned)
    frames_with_paths, missing_frames = load_frame_index(config.input_dir, config.start, config.end)
    if not frames_with_paths:
        raise SystemExit(f"No .tif frames found in {config.input_dir} for {config.start}..{config.end}")

    frame_to_path = dict(frames_with_paths)
    if config.ref not in frame_to_path:
        raise SystemExit(f"Reference frame {config.ref} is not available in {config.input_dir}")

    first_available = frames_with_paths[0][0]
    ref_gray = read_gray(frame_to_path[config.ref])
    ref_pre = preprocess_image(ref_gray, config)
    ref_mask = ref_pre["mask"]
    ref_reg = registration_image(ref_pre)
    ref_registration_detections = detect_spots_from_dog(ref_pre["dog"], ref_gray, ref_mask, config)

    all_detections: dict[int, list[dict[str, float]]] = {}
    aligned_frames: dict[int, np.ndarray] = {}
    visibility_masks: dict[int, np.ndarray] = {}
    registration_qc: list[dict[str, object]] = []
    anchor_frame = config.ref
    anchor_pre = ref_pre
    anchor_reg = ref_reg
    anchor_detections_raw = ref_registration_detections
    anchor_warp = identity_warp()
    anchor_aligned = ref_gray
    anchor_visibility_mask = ref_mask.copy()

    print(f"Processing {len(frames_with_paths)} frames from {config.start} to {config.end}...")
    for frame_index, (frame, path) in enumerate(frames_with_paths, start=1):
        gray = read_gray(path)
        if frame == config.ref:
            aligned = gray
            warp = identity_warp()
            qc = {
                "frame": frame,
                "cc": 1.0,
                "motion_model": "identity",
                "success": True,
                "reliable": True,
                "anchor_frame": frame,
                "frame_gap": 0,
                "dx": 0.0,
                "dy": 0.0,
                "a00": 1.0,
                "a01": 0.0,
                "a10": 0.0,
                "a11": 1.0,
                "neighbor_dx": 0.0,
                "neighbor_dy": 0.0,
                "neighbor_translation": 0.0,
                "ecc_dot_delta": 0.0,
                "prev_residual": 0.0,
                "ref_residual": 0.0,
                "dot_success": False,
                "dot_matches": 0,
                "dot_inliers": 0,
                "dot_rmse": 0.0,
                "visible_fraction": float(np.mean(ref_mask)),
                "notes": "reference",
            }
            visibility_mask = ref_mask.copy()
            anchor_frame = frame
            anchor_pre = ref_pre
            anchor_reg = ref_reg
            anchor_detections_raw = ref_registration_detections
            anchor_warp = identity_warp()
            anchor_aligned = aligned
            anchor_visibility_mask = visibility_mask
        else:
            moving_pre = preprocess_image(gray, config)
            moving_detections_raw = detect_spots_from_dog(moving_pre["dog"], gray, moving_pre["mask"], config)
            dot_warp, dot_qc = estimate_dot_warp(
                anchor_detections_raw,
                moving_detections_raw,
                gray.shape,
                identity_warp(),
                config,
            )
            dot_ok = _dot_registration_reliable(dot_qc, config)
            init_warp = dot_warp if dot_warp is not None and dot_ok else identity_warp()
            moving_reg = registration_image(moving_pre)
            _, link_warp, qc = align_to_reference(
                anchor_reg,
                moving_reg,
                gray,
                anchor_pre["mask"],
                init_warp,
                config,
            )
            ecc_dot_delta = (
                warp_translation_delta(link_warp, dot_warp)
                if dot_warp is not None and dot_ok
                else 0.0
            )
            notes: list[str] = []
            if dot_ok and ecc_dot_delta > float(config.max_ecc_dot_delta):
                notes.append(f"ecc_dot_delta_too_large:{ecc_dot_delta:.2f}")
                link_warp = dot_warp.astype(np.float32, copy=True)
                qc["motion_model"] = "dot_only"
                qc["success"] = False

            warp = compose_warps(link_warp, anchor_warp)
            aligned = warp_image(gray, warp, ref_reg.shape)
            source_visibility = moving_pre["mask"]
            visibility_mask = warp_mask(source_visibility, warp, ref_reg.shape, config.visibility_margin) & ref_mask
            visible_fraction = float(np.mean(visibility_mask[ref_mask])) if np.any(ref_mask) else 0.0
            prev_residual = registration_residual(
                anchor_aligned,
                aligned,
                visibility_mask & anchor_visibility_mask & ref_mask,
            )
            ref_residual = registration_residual(ref_gray, aligned, visibility_mask & ref_mask)
            frame_gap = abs(int(frame) - int(anchor_frame))
            allowed_jump = float(config.max_neighbor_registration_jump) * max(1, frame_gap)
            neighbor_translation = warp_translation(link_warp)
            ecc_ok = bool(qc.get("success", False)) and float(qc.get("cc", 0.0)) >= float(config.min_cc)
            translation_ok = neighbor_translation <= allowed_jump
            residual_ok = np.isfinite(prev_residual) and prev_residual <= float(config.neighbor_residual_reliable)
            visible_ok = visible_fraction >= float(config.min_registration_visible_fraction)
            reliable = (ecc_ok or dot_ok) and translation_ok and residual_ok and visible_ok

            dot_note = str(dot_qc.get("notes", ""))
            base_notes = str(qc.get("notes", ""))
            if not translation_ok:
                notes.append(f"neighbor_jump_too_large:{neighbor_translation:.2f}>{allowed_jump:.2f}")
            if not residual_ok:
                notes.append(f"prev_residual_high:{_finite_or_zero(prev_residual):.3f}")
            if not visible_ok:
                notes.append(f"visible_fraction_low:{visible_fraction:.3f}")
            qc["notes"] = "; ".join(
                part
                for part in [
                    base_notes,
                    f"dot:{dot_note}" if dot_note else "",
                    *notes,
                    "" if reliable else "unreliable",
                ]
                if part
            )
            qc.update(
                {
                    "reliable": bool(reliable),
                    "anchor_frame": int(anchor_frame),
                    "frame_gap": int(frame_gap),
                    **_global_warp_stats(warp),
                    "neighbor_dx": float(link_warp[0, 2]),
                    "neighbor_dy": float(link_warp[1, 2]),
                    "neighbor_translation": float(neighbor_translation),
                    "ecc_dot_delta": float(ecc_dot_delta),
                    "prev_residual": _finite_or_zero(prev_residual),
                    "ref_residual": _finite_or_zero(ref_residual),
                    "dot_success": bool(dot_qc.get("success", False)),
                    "dot_matches": int(dot_qc.get("matches", 0)),
                    "dot_inliers": int(dot_qc.get("inliers", 0)),
                    "dot_rmse": float(dot_qc.get("rmse", 0.0) or 0.0),
                    "visible_fraction": visible_fraction,
                }
            )
            qc = {"frame": frame, **qc}
            if reliable:
                anchor_frame = frame
                anchor_pre = moving_pre
                anchor_reg = moving_reg
                anchor_detections_raw = moving_detections_raw
                anchor_warp = warp
                anchor_aligned = aligned
                anchor_visibility_mask = visibility_mask

        aligned_frames[frame] = aligned
        visibility_masks[frame] = visibility_mask
        aligned_pre = preprocess_image(aligned, config, visibility_mask)
        detections = detect_spots_from_dog(aligned_pre["dog"], aligned, visibility_mask, config)
        all_detections[frame] = detections if is_registration_reliable(qc, config) else []
        registration_qc.append(qc)

        if config.save_aligned:
            write_image(config.output_dir / "aligned" / f"frame_{frame:04d}.png", aligned)

        if should_preview(frame, first_available, config.preview_every):
            save_detection_preview(
                config.output_dir / "debug" / "detections" / f"frame_{frame:04d}.png",
                aligned,
                detections,
            )
            save_alignment_overlay(
                config.output_dir / "debug" / "alignment_overlay" / f"frame_{frame:04d}.png",
                ref_gray,
                aligned,
            )
            save_score_map(
                config.output_dir / "debug" / "score_maps" / f"frame_{frame:04d}.png",
                aligned_pre["dog"],
                visibility_mask,
            )
            save_visibility_map(
                config.output_dir / "debug" / "visibility" / f"frame_{frame:04d}.png",
                aligned,
                visibility_mask,
            )
            save_preprocess_preview(
                config.output_dir / "debug" / "preprocess" / f"frame_{frame:04d}.png",
                aligned_pre,
            )

        if frame_index == 1 or frame_index % 25 == 0 or frame_index == len(frames_with_paths):
            print(
                f"  frame {frame} ({frame_index}/{len(frames_with_paths)}): "
                f"{len(detections)} detections, cc={float(qc['cc']):.4f}, "
                f"model={qc['motion_model']}, dot_inliers={int(qc.get('dot_inliers', 0))}, "
                f"visible={float(qc.get('visible_fraction', 0.0)):.3f}, "
                f"prev_residual={float(qc.get('prev_residual', 0.0)):.3f}, "
                f"reliable={bool(qc.get('reliable', False))}"
            )

    write_registration_qc(config.output_dir / "registration_qc.csv", registration_qc)

    sites = build_lattice_sites(all_detections, config)
    write_sites_csv(config.output_dir / "sites.csv", sites)
    print(f"Built {len(sites)} candidate lattice sites.")

    frames = [frame for frame, _ in frames_with_paths]
    if sites:
        score_matrix = np.empty((len(frames), len(sites)), dtype=np.float32)
        visibility_matrix = np.empty((len(frames), len(sites)), dtype=bool)
        for frame_index, frame in enumerate(frames):
            frame_visibility = visibility_masks[frame]
            pre = preprocess_image(aligned_frames[frame], config, frame_visibility)
            scores, visible = compute_site_scores_and_visibility(pre["dog"], sites, config, frame_visibility)
            score_matrix[frame_index, :] = scores
            visibility_matrix[frame_index, :] = visible
    else:
        score_matrix = np.empty((len(frames), 0), dtype=np.float32)
        visibility_matrix = np.empty((len(frames), 0), dtype=bool)

    low_threshold, high_threshold = estimate_thresholds(score_matrix, config)
    raw_matrix = np.empty(score_matrix.shape, dtype=np.int16)
    confidence_matrix = np.empty(score_matrix.shape, dtype=np.float32)
    qc_by_frame = {int(row["frame"]): row for row in registration_qc}
    reliable_by_frame: list[bool] = []
    for frame_index, frame in enumerate(frames):
        qc = qc_by_frame[frame]
        reliable = is_registration_reliable(qc, config)
        reliable_by_frame.append(reliable)
        raw, confidence = classify_scores(
            score_matrix[frame_index, :],
            low_threshold,
            high_threshold,
            reliable,
            visibility_matrix[frame_index, :],
        )
        raw_matrix[frame_index, :] = raw
        confidence_matrix[frame_index, :] = confidence

    reliable_visibility_matrix = visibility_matrix & np.array(reliable_by_frame, dtype=bool)[:, None]
    state_matrix = np.empty(raw_matrix.shape, dtype=np.int16)
    for site_index in range(len(sites)):
        state_matrix[:, site_index] = smooth_states(
            raw_matrix[:, site_index],
            config.stable_len,
            reliable_visibility_matrix[:, site_index],
        )

    write_occupancy_csv(
        config.output_dir / "occupancy_long.csv",
        frames,
        sites,
        score_matrix,
        state_matrix,
        raw_matrix,
        confidence_matrix,
        visibility_matrix,
        reliable_by_frame,
    )

    events: list[dict[str, object]] = []
    for site_index, site in enumerate(sites):
        events.extend(
            detect_events_for_site(
                frames,
                state_matrix[:, site_index],
                confidence_matrix[:, site_index],
                site,
                config.stable_len,
                reliable_visibility_matrix[:, site_index],
            )
        )
    events.sort(key=lambda event: (int(event["event_frame"]), int(event["site_id"]), str(event["event_type"])))
    write_events_csv(config.output_dir / "events.csv", events)

    save_annotated_frames(config.output_dir, aligned_frames, events)
    save_cumulative_images(config.output_dir, ref_gray, events)

    summary = {
        "config": config.to_jsonable(),
        "frame_count": len(frames),
        "missing_frame_count": len(missing_frames),
        "missing_frames": missing_frames,
        "site_count": len(sites),
        "event_count": len(events),
        "appeared_count": sum(1 for event in events if event["event_type"] == "appeared"),
        "disappeared_count": sum(1 for event in events if event["event_type"] == "disappeared"),
        "low_threshold": low_threshold,
        "high_threshold": high_threshold,
        "low_cc_frame_count": sum(
            1 for row in registration_qc if (not bool(row["success"])) or float(row["cc"]) < config.min_cc
        ),
        "low_registration_frame_count": sum(1 for row in registration_qc if not is_registration_reliable(row, config)),
        "dot_registration_success_count": sum(1 for row in registration_qc if bool(row.get("dot_success", False))),
        "mean_dot_inliers": float(np.mean([int(row.get("dot_inliers", 0)) for row in registration_qc])),
        "mean_visible_fraction": float(np.mean([float(row.get("visible_fraction", 0.0)) for row in registration_qc])),
        "mean_prev_residual": float(np.mean([float(row.get("prev_residual", 0.0)) for row in registration_qc])),
        "max_neighbor_translation": float(
            np.max([float(row.get("neighbor_translation", 0.0)) for row in registration_qc])
        ),
        "out_of_view_observation_count": int(np.size(visibility_matrix) - np.count_nonzero(visibility_matrix)),
        "outputs": {
            "sites": str(config.output_dir / "sites.csv"),
            "occupancy_long": str(config.output_dir / "occupancy_long.csv"),
            "events": str(config.output_dir / "events.csv"),
            "registration_qc": str(config.output_dir / "registration_qc.csv"),
            "cumulative_all_events": str(config.output_dir / "annotated" / "cumulative_all_events.png"),
        },
    }
    with (config.output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2)

    print(
        "Done: "
        f"{len(frames)} frames, {len(sites)} sites, {len(events)} events "
        f"(appeared={summary['appeared_count']}, disappeared={summary['disappeared_count']})."
    )
    return summary


def main() -> None:
    args = parse_args()
    config = make_config(args)
    run(config)


if __name__ == "__main__":
    main()
