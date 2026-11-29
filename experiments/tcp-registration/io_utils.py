"""Unicode-safe image/JSON I/O (supports Windows Chinese paths like D:\\work\\光模块\\...)
and LabelMe annotation helpers for TCP1 / TCP2 / TCP3."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


def imread_gray_unicode(path: Path | str) -> np.ndarray:
    """Read an image as uint8 grayscale safely across Windows non-ASCII paths."""
    raw = np.frombuffer(Path(path).read_bytes(), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Failed to decode image: {path}")
    if img.dtype == np.uint16:
        img = np.clip(img / 256.0, 0, 255).astype(np.uint8)
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def imread_bgr_unicode(path: Path | str) -> np.ndarray:
    """Read an image as 3-channel uint8 BGR safely across Windows non-ASCII paths."""
    gray = imread_gray_unicode(path)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def imwrite_unicode(path: Path | str, img: np.ndarray) -> None:
    """Write an image safely across Windows non-ASCII paths."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    suffix = target.suffix.lower() or ".png"
    ok, buf = cv2.imencode(suffix, img)
    if not ok:
        raise OSError(f"Failed to encode image for: {target}")
    target.write_bytes(buf.tobytes())


def read_labelme_json(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path: Path | str, payload: dict) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def shape_bounds(shape: dict) -> Tuple[float, float, float, float]:
    pts = np.asarray(shape["points"], dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
        raise ValueError(f"Invalid shape points for label={shape.get('label')}")
    return float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())


def scale_annotation_if_needed(annotation: dict, actual_h: int, actual_w: int) -> Tuple[float, float]:
    """Return (sx, sy) scale factors from JSON coordinate space to actual decoded image pixels."""
    json_w = float(annotation.get("imageWidth") or actual_w)
    json_h = float(annotation.get("imageHeight") or actual_h)
    return actual_w / json_w, actual_h / json_h


def extract_search_roi(
    annotation: dict,
    img_h: int,
    img_w: int,
    sx: float = 1.0,
    sy: float = 1.0,
    margin: int = 0,
) -> Tuple[int, int, int, int]:
    """Return integer (left, top, right, bottom) search_roi in decoded image coordinates."""
    roi_shapes = [s for s in annotation.get("shapes", []) if s.get("label") == "search_roi"]
    if not roi_shapes:
        return 0, 0, img_w, img_h
    x1, y1, x2, y2 = shape_bounds(roi_shapes[0])
    left = max(0, math.floor(x1 * sx) - margin)
    top = max(0, math.floor(y1 * sy) - margin)
    right = min(img_w, math.ceil(x2 * sx) + 1 + margin)
    bottom = min(img_h, math.ceil(y2 * sy) + 1 + margin)
    return left, top, right, bottom


def infer_tcp_type(annotation: dict, json_path: Optional[Path] = None) -> str:
    """Infer 'tcp1', 'tcp2', or 'tcp3' from shape labels, filename, or parent directory."""
    labels = {s.get("label", "").lower() for s in annotation.get("shapes", [])}
    for prefix in ("tcp1", "tcp2", "tcp3"):
        if any(lbl.startswith(prefix) for lbl in labels):
            return prefix
    if json_path is not None:
        import re
        for part in json_path.parts[::-1]:
            m = re.search(r"(tcp[123])", part.lower())
            if m:
                return m.group(1)
    raise ValueError(f"Cannot infer TCP type from labels={labels} or path={json_path}")


def extract_gt_tcp_from_labelme(
    annotation: dict,
    sx: float = 1.0,
    sy: float = 1.0,
    tcp_type: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    """Extract Ground-Truth TCP (x, y) in decoded image space and return (xy, source_note).

    Supports:
    - Explicit 'tcp' point shape
    - Single spanning box ('tcp1', 'tcp2', 'tcp3', 'tcp1_nozzle')
    - Two 'tcp2_blade' line shapes (midpoint of the two blade lines)
    - Legacy 'tcp3_jaw_face' x 2 (symmetric outer-edge & upper-aligned x midpoint)
    - Legacy 'tcp2_jaw_face' x 2 (marked as 'legacy_inner_block_approx' warning)
    """
    shapes = annotation.get("shapes", [])
    scale = np.array([sx, sy], dtype=np.float64)

    for s in shapes:
        if s.get("label") in {"tcp", "tcp_center", "tcp_point"} and s.get("shape_type") == "point":
            pt = np.asarray(s["points"][0], dtype=np.float64) * scale
            return pt, "explicit_tcp_point"

    objs = [
        s for s in shapes
        if s.get("label") not in {"search_roi"}
        and not s.get("label", "").startswith("coplanar_mask")
        and s.get("label") not in {"tcp_a", "tcp_b"}
    ]
    if not objs:
        raise ValueError("No TCP target shapes found in LabelMe JSON")

    if tcp_type is None:
        tcp_type = infer_tcp_type(annotation)

    blade_lines = [s for s in objs if s.get("label") == "tcp2_blade"]
    if len(blade_lines) == 2:
        pts = np.vstack([np.asarray(s["points"], dtype=np.float64) * scale for s in blade_lines])
        xy = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
        return xy, "tcp2_blade_lines"

    if len(objs) == 1:
        x1, y1, x2, y2 = shape_bounds(objs[0])
        return np.array([0.5 * (x1 + x2) * sx, 0.5 * (y1 + y2) * sy], dtype=np.float64), "single_box_center"

    if len(objs) == 2:
        b0 = shape_bounds(objs[0])
        b1 = shape_bounds(objs[1])
        lbl = objs[0].get("label", "")
        if tcp_type == "tcp3" or lbl == "tcp3_jaw_face":
            top_b, bot_b = sorted([b0, b1], key=lambda b: b[1])
            # Guard against bottom-left overexposure bleed into base block
            x_left = top_b[0] if abs(bot_b[0] - top_b[0]) * sx > 10.0 else min(top_b[0], bot_b[0])
            x_right = max(top_b[2], bot_b[2])
            cx = 0.5 * (x_left + x_right) * sx
            cy = 0.25 * (top_b[1] + top_b[3] + bot_b[1] + bot_b[3]) * sy
            return np.array([cx, cy], dtype=np.float64), "tcp3_dual_jaw_merged"
        cx = 0.25 * (b0[0] + b0[2] + b1[0] + b1[2]) * sx
        cy = 0.25 * (b0[1] + b0[3] + b1[1] + b1[3]) * sy
        max_w_orig = max(b0[2] - b0[0], b1[2] - b1[0])
        if lbl == "tcp2_jaw_face":
            note = "tcp2_true_blade_boxes" if max_w_orig < 45.0 else "legacy_tcp2_inner_block_approx"
        else:
            note = "dual_box_midpoint"
        return np.array([cx, cy], dtype=np.float64), note

    raise ValueError(f"Unsupported object shape count ({len(objs)}) for {tcp_type}")
