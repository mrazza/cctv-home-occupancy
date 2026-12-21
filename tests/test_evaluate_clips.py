import argparse
import json
import os
import pytest

from src.config import CameraConfig
from tools.evaluate_clips import build_mode_spec, load_eval_config, parse_imgsz


def test_parse_imgsz():
    assert parse_imgsz("640") == 640
    assert parse_imgsz("320, 480") == [320, 480]
    with pytest.raises(argparse.ArgumentTypeError):
        parse_imgsz("invalid")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_imgsz("320,480,640")
    with pytest.raises(argparse.ArgumentTypeError):
        parse_imgsz("0")


def test_load_eval_config_from_json_and_preserves_env(tmp_path, monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "original.json")
    for key in list(os.environ.keys()):
        if key.startswith("CCTV_") and key != "CCTV_CONFIG_PATH":
            monkeypatch.delenv(key, raising=False)

    cfg_file = tmp_path / "eval_cfg.json"
    cfg_file.write_text(json.dumps({
        "tripwire_line": [[0.25, 0.2], [0.25, 0.8]],
        "detection_roi": [0.1, 0.1, 0.9, 0.9],
        "tracking_roi": [[0.15, 0.15], [0.85, 0.15], [0.85, 0.85]],
        "approach_zone": [[0.1, 0.1], [0.4, 0.1], [0.4, 0.9], [0.1, 0.9]],
        "doorway_zone": [[0.5, 0.1], [0.9, 0.1], [0.9, 0.9], [0.5, 0.9]],
        "yolo_imgsz": [384, 640],
        "tracker_confidence": 0.18,
    }))

    cfg = load_eval_config(str(cfg_file))
    assert os.environ.get("CCTV_CONFIG_PATH") == "original.json"
    assert cfg.tripwire_line == [(0.25, 0.2), (0.25, 0.8)]
    assert cfg.detection_roi == [0.1, 0.1, 0.9, 0.9]
    assert cfg.tracking_roi == [(0.15, 0.15), (0.85, 0.15), (0.85, 0.85)]
    assert cfg.yolo_imgsz == [384, 640]
    assert cfg.tracker_confidence == 0.18

    fallback = load_eval_config(str(tmp_path / "missing.json"))
    assert fallback.tripwire_line == CameraConfig().tripwire_line


def test_build_mode_spec_uses_config_geometry():
    cfg = CameraConfig(
        tripwire_line=[(0.4, 0.1), (0.4, 0.9)],
        detection_roi=[0.2, 0.0, 0.9, 1.0],
        tracking_roi=[(0.2, 0.1), (0.9, 0.1), (0.9, 0.9)],
        approach_zone=[(0.1, 0.1), (0.35, 0.1), (0.35, 0.9), (0.1, 0.9)],
        doorway_zone=[(0.45, 0.1), (0.9, 0.1), (0.9, 0.9), (0.45, 0.9)],
        yolo_imgsz=[320, 512],
        tracker_confidence=0.22,
        low_light_enhancement=True,
    )

    spec_cfg = build_mode_spec("config", cfg)
    assert spec_cfg["imgsz"] == [320, 512]
    assert spec_cfg["use_low_light"] is True
    assert spec_cfg["tracker_kwargs"]["tripwire_line"] == cfg.tripwire_line
    assert spec_cfg["tracker_kwargs"]["detection_roi"] == cfg.detection_roi
    assert spec_cfg["tracker_kwargs"]["detection_containment_threshold"] == cfg.detection_containment_threshold
    assert spec_cfg["tracker_kwargs"]["conf"] == 0.22

    spec_base = build_mode_spec("baseline_dual", cfg)
    assert spec_base["imgsz"] == [320, 512]
    assert spec_base["use_low_light"] is True
    assert spec_base["tracker_kwargs"]["crossing_mode"] == "dual_zone"
    assert spec_base["tracker_kwargs"]["tracker_point"] == "centroid"
    assert spec_base["tracker_kwargs"]["detection_roi"] is None
    assert spec_base["tracker_kwargs"]["track_stitching"] is False

    spec_dual = build_mode_spec("dual_zone", cfg, imgsz_override=640, conf_override=0.15)
    assert spec_dual["imgsz"] == 640
    assert spec_dual["use_low_light"] is False
    assert spec_dual["tracker_kwargs"]["crossing_mode"] == "dual_zone"
    assert spec_dual["tracker_kwargs"]["conf"] == 0.15

    spec_corr = build_mode_spec("corridor", cfg)
    assert spec_corr["tracker_kwargs"]["crossing_mode"] == "doorway_corridor"
    assert spec_corr["tracker_kwargs"]["approach_zone"] == cfg.approach_zone
    assert spec_corr["tracker_kwargs"]["doorway_zone"] == cfg.doorway_zone

    assert build_mode_spec("corridor_centroid", cfg)["tracker_kwargs"]["tracker_point"] == "centroid"
    assert build_mode_spec("corridor_bottom", cfg)["tracker_kwargs"]["tracker_point"] == "bottom_center"
    assert build_mode_spec("corridor_upper_torso", cfg)["tracker_kwargs"]["tracker_point"] == "upper_torso"

    with pytest.raises(ValueError):
        build_mode_spec("nonexistent_mode", cfg)
