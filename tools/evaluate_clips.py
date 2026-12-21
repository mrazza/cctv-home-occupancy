#!/usr/bin/env python3
"""
Offline replay benchmark for evaluating YOLO models, preprocessing, ROI cropping,
BoT-SORT thresholds, and crossing state machines on recorded diagnostic clips.

All camera geometry, ROIs, zones, and inference dimensions are read from the
configured JSON file (or CameraConfig defaults when absent) and optional CLI overrides.

Usage:
    python tools/evaluate_clips.py --config config.json --manifest benchmarks/manifest.json --mode all
"""
import argparse
import json
import os
import sys
import tempfile
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Union

import cv2
import numpy as np

# Ensure repository root is importable when invoked as a script
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.config import CameraConfig, load_config
from src.object_tracker import ObjectTracker
from src.preprocessing import enhance_low_light


DEFAULT_MODES = [
    "config",
    "baseline_dual",
    "dual_zone",
    "corridor",
    "corridor_centroid",
    "corridor_bottom",
]


def parse_imgsz(value: str) -> Union[int, List[int]]:
    """Parses an integer or comma-separated 'H,W' string into a YOLO imgsz value."""
    text = value.strip()
    if "," in text:
        parts = [int(p.strip()) for p in text.split(",") if p.strip()]
        if len(parts) != 2 or any(p <= 0 for p in parts):
            raise argparse.ArgumentTypeError("imgsz must be a positive integer or two comma-separated integers (H,W)")
        return parts
    try:
        size = int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("imgsz must be a positive integer or two comma-separated integers (H,W)") from exc
    if size <= 0:
        raise argparse.ArgumentTypeError("imgsz must be positive")
    return size


def load_eval_config(config_path: Optional[str]) -> CameraConfig:
    """
    Loads evaluation settings from a JSON config file without leaving os.environ mutated.
    Falls back to CameraConfig defaults when config_path is None or does not exist.
    """
    if not config_path or not os.path.exists(config_path):
        return CameraConfig()

    prev_env = os.environ.get("CCTV_CONFIG_PATH")
    os.environ["CCTV_CONFIG_PATH"] = config_path
    try:
        return load_config()
    finally:
        if prev_env is None:
            os.environ.pop("CCTV_CONFIG_PATH", None)
        else:
            os.environ["CCTV_CONFIG_PATH"] = prev_env


def _base_tracker_kwargs(config: CameraConfig, conf_override: Optional[float] = None) -> Dict[str, Any]:
    conf = config.tracker_confidence if conf_override is None else conf_override
    return {
        "tripwire_line": config.tripwire_line,
        "dead_zone_width": config.tripwire_dead_zone_width,
        "tripwire_strict_segment": config.tripwire_strict_segment,
        "conf": conf,
        "track_buffer": config.track_buffer,
        "tracker_point": config.tracker_point,
        "track_stitching": config.track_stitching,
        "track_stitching_max_frames": config.track_stitching_max_frames,
        "track_stitching_max_dist": config.track_stitching_max_dist,
        "track_high_thresh": config.track_high_thresh,
        "track_low_thresh": config.track_low_thresh,
        "new_track_thresh": config.new_track_thresh,
        "track_match_thresh": config.track_match_thresh,
        "detection_roi": config.detection_roi,
        "tracking_roi": config.tracking_roi,
        "min_person_height_frac": config.min_person_height_frac,
        "detection_containment_threshold": config.detection_containment_threshold,
        "min_track_frames": config.min_track_frames,
        "crossing_cooldown_frames": config.crossing_cooldown_frames,
        "crossing_mode": config.crossing_mode,
        "approach_zone": config.approach_zone,
        "doorway_zone": config.doorway_zone,
        "porch_visit_enabled": config.porch_visit_enabled,
        "doorway_vanish_frames": config.doorway_vanish_frames,
        "doorway_emergence_enabled": config.doorway_emergence_enabled,
        "near_miss_min_frames": config.near_miss_min_frames,
    }


def build_mode_spec(
    mode: str,
    config: CameraConfig,
    imgsz_override: Optional[Union[int, List[int]]] = None,
    conf_override: Optional[float] = None,
) -> Dict[str, Any]:
    """Builds an evaluation spec derived entirely from config and optional CLI overrides."""
    imgsz = config.yolo_imgsz if imgsz_override is None else imgsz_override
    kwargs = _base_tracker_kwargs(config, conf_override=conf_override)

    if mode == "config":
        return {
            "name": "config",
            "use_low_light": config.low_light_enhancement,
            "imgsz": imgsz,
            "tracker_kwargs": kwargs,
        }
    if mode == "baseline_dual":
        kwargs.update({
            "crossing_mode": "dual_zone",
            "tracker_point": "centroid",
            "track_stitching": False,
            "detection_roi": None,
            "tracking_roi": None,
            "crossing_cooldown_frames": 0,
        })
        return {
            "name": "baseline_dual",
            "use_low_light": True,
            "imgsz": imgsz,
            "tracker_kwargs": kwargs,
        }
    if mode == "dual_zone":
        kwargs["crossing_mode"] = "dual_zone"
        return {
            "name": "dual_zone",
            "use_low_light": False,
            "imgsz": imgsz,
            "tracker_kwargs": kwargs,
        }
    if mode == "corridor":
        kwargs["crossing_mode"] = "doorway_corridor"
        return {
            "name": "corridor",
            "use_low_light": False,
            "imgsz": imgsz,
            "tracker_kwargs": kwargs,
        }
    if mode == "corridor_centroid":
        spec = build_mode_spec("corridor", config, imgsz_override=imgsz_override, conf_override=conf_override)
        spec["name"] = "corridor_centroid"
        spec["tracker_kwargs"]["tracker_point"] = "centroid"
        return spec
    if mode == "corridor_bottom":
        spec = build_mode_spec("corridor", config, imgsz_override=imgsz_override, conf_override=conf_override)
        spec["name"] = "corridor_bottom"
        spec["tracker_kwargs"]["tracker_point"] = "bottom_center"
        return spec
    if mode == "corridor_upper_torso":
        spec = build_mode_spec("corridor", config, imgsz_override=imgsz_override, conf_override=conf_override)
        spec["name"] = "corridor_upper_torso"
        spec["tracker_kwargs"]["tracker_point"] = "upper_torso"
        return spec
    raise ValueError(f"Unknown mode: {mode}")


def load_frames(clip_path: str) -> List[np.ndarray]:
    cap = cv2.VideoCapture(clip_path)
    frames: List[np.ndarray] = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def evaluate_mode(
    manifest_clips: List[Dict[str, Any]],
    clips_dir: str,
    model_name: str,
    device: str,
    spec: Dict[str, Any],
    config: CameraConfig,
    max_clips: Optional[int] = None,
) -> Dict[str, Any]:
    subset = manifest_clips[:max_clips] if max_clips else manifest_clips
    total_frames = 0
    total_infer_sec = 0.0
    total_tracks = 0
    matched_expected = 0
    wrong_type = 0
    missed = 0
    extra_events = 0
    by_bucket: Dict[str, Dict[str, int]] = defaultdict(lambda: {"n": 0, "hit": 0, "miss": 0, "extra": 0})
    failures: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory() as tmp_snaps:
        for item in subset:
            clip_path = os.path.join(clips_dir, item["clip"])
            if not os.path.exists(clip_path):
                continue
            frames = load_frames(clip_path)
            if not frames:
                continue

            tracker = ObjectTracker(
                model_name=model_name,
                snapshot_dir=tmp_snaps,
                yolo_imgsz=spec["imgsz"],
                yolo_device=device,
                **spec["tracker_kwargs"],
            )

            seen_tids = set()
            events = []
            t0 = time.perf_counter()
            for fr in frames:
                if spec["use_low_light"]:
                    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
                    if float(np.mean(gray)) < config.low_light_threshold:
                        fr = enhance_low_light(
                            fr,
                            method=config.low_light_method,
                            clip_limit=config.clahe_clip_limit,
                            grid_size=config.clahe_grid_size,
                            gamma=config.gamma_value,
                            denoise_prefilter=config.low_light_denoise_prefilter,
                        )
                evts = tracker.process_frame(fr)
                events.extend(evts)
                if tracker.latest_boxes is not None and tracker.latest_boxes.id is not None:
                    for tid in tracker.latest_boxes.id.cpu().numpy().astype(int):
                        seen_tids.add(int(tid))
            elapsed = time.perf_counter() - t0
            total_frames += len(frames)
            total_infer_sec += elapsed
            total_tracks += len(seen_tids)

            # Flush pending doorway/edge vanish ENTER events at clip boundary
            events.extend(tracker.flush_pending_tracks())

            expected = item["expected_type"]
            bucket = item.get("bucket", "unknown")
            by_bucket[bucket]["n"] += 1

            ev_types = [e.event_type for e in events]
            occ_ev_types = [t for t in ev_types if t in ("ENTER", "LEAVE")]
            hit = expected in occ_ev_types
            if hit:
                matched_expected += 1
                by_bucket[bucket]["hit"] += 1
                if len(occ_ev_types) > 1:
                    extra_events += len(occ_ev_types) - 1
                    by_bucket[bucket]["extra"] += len(occ_ev_types) - 1
            elif occ_ev_types:
                wrong_type += 1
                by_bucket[bucket]["miss"] += 1
                extra_events += len(occ_ev_types)
                by_bucket[bucket]["extra"] += len(occ_ev_types)
                failures.append({
                    "clip": item["clip"],
                    "bucket": bucket,
                    "expected": expected,
                    "got": [(e.event_type, e.reason, round(e.confidence, 2)) for e in events],
                })
            else:
                missed += 1
                by_bucket[bucket]["miss"] += 1
                failures.append({
                    "clip": item["clip"],
                    "bucket": bucket,
                    "expected": expected,
                    "got": [(e.event_type, e.reason, round(e.confidence, 2)) for e in events],
                })

    n = max(1, matched_expected + missed + wrong_type)
    avg_ms = (total_infer_sec / max(1, total_frames)) * 1000.0
    return {
        "mode": spec["name"],
        "model": model_name,
        "device": device,
        "clips": n,
        "matched": matched_expected,
        "recall": matched_expected / n,
        "missed": missed,
        "wrong_type": wrong_type,
        "extra_events": extra_events,
        "total_tracks": total_tracks,
        "avg_ms_per_frame": avg_ms,
        "fps": 1000.0 / avg_ms if avg_ms > 0 else 0.0,
        "by_bucket": dict(by_bucket),
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate CCTV occupancy tracker across recorded diagnostic clips.")
    parser.add_argument(
        "--config",
        default="config.json",
        help="Path to JSON config file supplying ROIs, zones, tripwire, thresholds, and imgsz",
    )
    parser.add_argument("--manifest", default="benchmarks/manifest.json", help="Path to manifest JSON")
    parser.add_argument("--clips-dir", default="benchmarks/clips", help="Directory containing clip MP4 files")
    parser.add_argument("--model", default=None, help="YOLO model path/name (defaults to config model_name)")
    parser.add_argument("--device", default=None, help="Inference device (defaults to config yolo_device or 'cpu')")
    parser.add_argument("--imgsz", type=parse_imgsz, default=None, help="Optional YOLO imgsz override (int or H,W)")
    parser.add_argument("--conf", type=float, default=None, help="Optional confidence threshold override")
    parser.add_argument(
        "--mode",
        default="config",
        help=(
            "Mode to evaluate: config, baseline_dual, dual_zone, corridor, "
            "corridor_centroid, corridor_bottom, corridor_upper_torso, comma-separated list, or 'all'"
        ),
    )
    parser.add_argument("--max-clips", type=int, default=None, help="Limit number of clips for quick runs")
    parser.add_argument("--save-json", default=None, help="Optional path to write JSON report")
    args = parser.parse_args()

    config = load_eval_config(args.config)
    model_name = args.model or config.model_name
    device = args.device or config.yolo_device or "cpu"

    with open(args.manifest, "r") as f:
        manifest = json.load(f)
    clips = manifest["clips"]

    modes = DEFAULT_MODES if args.mode == "all" else [m.strip() for m in args.mode.split(",") if m.strip()]

    reports = []
    clip_count = len(clips[:args.max_clips]) if args.max_clips else len(clips)
    print(f"\nEvaluating {clip_count} clips on device='{device}' model='{model_name}' (config='{args.config}')\n")
    print(f"{'MODE':24s} | {'HIT/N':7s} | {'RECALL':6s} | {'MISS':4s} | {'WRONG':5s} | {'EXTRA':5s} | {'TRACKS':6s} | {'ms/f':6s} | {'FPS':5s}")
    print("-" * 92)
    for m in modes:
        spec = build_mode_spec(m, config, imgsz_override=args.imgsz, conf_override=args.conf)
        rep = evaluate_mode(clips, args.clips_dir, model_name, device, spec, config, max_clips=args.max_clips)
        reports.append(rep)
        print(
            f"{rep['mode']:24s} | {rep['matched']:2d}/{rep['clips']:2d}  | {rep['recall']*100:5.1f}% | "
            f"{rep['missed']:4d} | {rep['wrong_type']:5d} | {rep['extra_events']:5d} | "
            f"{rep['total_tracks']:6d} | {rep['avg_ms_per_frame']:6.1f} | {rep['fps']:5.1f}"
        )
        b_parts = [f"{b}:{d['hit']}/{d['n']}" for b, d in sorted(rep["by_bucket"].items())]
        print(f"   buckets: {'  '.join(b_parts)}")

    if args.save_json:
        os.makedirs(os.path.dirname(args.save_json) or ".", exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(reports, f, indent=2)
        print(f"\nSaved full JSON report to {args.save_json}")


if __name__ == "__main__":
    main()
