"""Template specification and LabelMe template bootstrapper for single-template TCP registration.

A template JSON is a standard LabelMe file containing:
1. `search_roi` (rectangle): coarse cropping region in camera coordinates.
2. `tcp` (point): exact reference TCP coordinate (u_ref, v_ref) in full image coordinates
   (or 2 `tcp2_blade` lines, from which `tcp` is computed automatically).
3. `coplanar_mask` (one or more polygons/rectangles): strictly coplanar front tool surface(s)
   at Z = Z_tcp, EXCLUDING deeper mounting screws, brackets, and background calibration plates.
   Optional split-jaw mode for variable-stroke grippers:
   - `coplanar_mask_a` + `tcp_a` (point)
   - `coplanar_mask_b` + `tcp_b` (point)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

from io_utils import (
    extract_gt_tcp_from_labelme,
    extract_search_roi,
    imread_gray_unicode,
    infer_tcp_type,
    read_labelme_json,
    scale_annotation_if_needed,
    shape_bounds,
    write_json,
)


@dataclass
class JawPartTemplate:
    name: str
    mask_roi: np.ndarray       # uint8 (H_roi, W_roi), 255 inside coplanar rigid part
    anchor_roi: np.ndarray     # float64 (2,) reference point in ROI coordinates


@dataclass
class RegistrationTemplate:
    tcp_type: str
    image_path: Path
    full_gray: np.ndarray                  # uint8 (H, W)
    roi_xyxy: Tuple[int, int, int, int]    # (left, top, right, bottom) in full_gray
    roi_gray: np.ndarray                   # uint8 (H_roi, W_roi)
    coplanar_mask_roi: np.ndarray          # uint8 (H_roi, W_roi), 255 inside valid coplanar region
    tcp_full: np.ndarray                   # float64 (2,) in full_gray coordinates
    tcp_roi: np.ndarray                    # float64 (2,) in roi_gray coordinates
    split_parts: Optional[List[JawPartTemplate]] = None  # populated if jaw_a / jaw_b masks exist
    z_parallax_kappa: float = 0.0          # dZ / Z_tcp step-height parallax factor between mask plane and protruding tip


def _rasterize_shapes(
    shapes: List[dict],
    roi_xyxy: Tuple[int, int, int, int],
    sx: float,
    sy: float,
) -> np.ndarray:
    left, top, right, bottom = roi_xyxy
    h, w = bottom - top, right - left
    mask = np.zeros((h, w), dtype=np.uint8)
    scale = np.array([sx, sy], dtype=np.float64)
    offset = np.array([left, top], dtype=np.float64)

    for s in shapes:
        stype = s.get("shape_type", "polygon")
        pts = np.asarray(s["points"], dtype=np.float64) * scale - offset
        if stype == "rectangle":
            x1, y1 = np.floor(pts.min(axis=0)).astype(int)
            x2, y2 = np.ceil(pts.max(axis=0)).astype(int)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 255, thickness=-1)
        elif stype == "circle" and len(pts) >= 2:
            center = np.round(pts[0]).astype(int)
            radius = int(round(float(np.linalg.norm(pts[1] - pts[0]))))
            cv2.circle(mask, tuple(center), max(1, radius), 255, thickness=-1)
        else:
            poly = np.round(pts).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(mask, [poly], 255)
    return mask


def _auto_coplanar_mask_from_legacy_shapes(
    annotation: dict,
    tcp_type: str,
    roi_xyxy: Tuple[int, int, int, int],
    sx: float,
    sy: float,
) -> Tuple[np.ndarray, Optional[List[Tuple[str, np.ndarray, np.ndarray]]]]:
    """Build a safe coplanar front-surface mask when loading an existing LabelMe annotation
    that only has object boxes/lines (before manual mask customization)."""
    left, top, right, bottom = roi_xyxy
    h, w = bottom - top, right - left
    mask = np.zeros((h, w), dtype=np.uint8)
    shapes = [s for s in annotation.get("shapes", []) if s.get("label") != "search_roi"]

    if tcp_type == "tcp1":
        # Dilate slightly around the concentric nozzle end-face so outer circular edge is included,
        # while excluding the deeper hex nut and aluminum bracket.
        x1, y1, x2, y2 = shape_bounds(shapes[0])
        cx = 0.5 * (x1 + x2) * sx - left
        cy = 0.5 * (y1 + y2) * sy - top
        rx = 0.5 * (x2 - x1) * sx + max(6, int(18 * sx))
        ry = 0.5 * (y2 - y1) * sy + max(6, int(18 * sy))
        cv2.ellipse(
            mask,
            (int(round(cx)), int(round(cy))),
            (int(round(rx)), int(round(ry))),
            0.0,
            0.0,
            360.0,
            255,
            thickness=-1,
        )
        return mask, None

    if tcp_type == "tcp2":
        # Include the blade groove + inner clamping block (both coplanar at the front jaw),
        # while strictly excluding the recessed outer screw ears on left & right!
        blade_lines = [s for s in shapes if s.get("label") == "tcp2_blade"]
        if len(blade_lines) == 2:
            ordered = sorted(blade_lines, key=lambda s: np.mean([p[0] for p in s["points"]]))
            parts_out = []
            for idx, (name, s) in enumerate(zip(("jaw_a", "jaw_b"), ordered)):
                pts = np.asarray(s["points"], dtype=np.float64) * np.array([sx, sy]) - np.array([left, top])
                bx = float(pts[:, 0].mean())
                y_min = max(0, int(round(pts[:, 1].min() - 18 * sy)))
                y_max = min(h, int(round(pts[:, 1].max() + 18 * sy)))
                # Extend inward across coplanar inner block (~125 orig px), outward only ~22 orig px (avoid screw ears)
                if idx == 0:
                    xa = max(0, int(round(bx - 22 * sx)))
                    xb = min(w, int(round(bx + 125 * sx)))
                else:
                    xa = max(0, int(round(bx - 125 * sx)))
                    xb = min(w, int(round(bx + 22 * sx)))
                pmask = np.zeros((h, w), dtype=np.uint8)
                cv2.rectangle(pmask, (xa, y_min), (xb, y_max), 255, thickness=-1)
                mask = cv2.bitwise_or(mask, pmask)
                parts_out.append((name, pmask, pts.mean(axis=0)))
            return mask, parts_out

        ordered = sorted(shapes, key=lambda s: shape_bounds(s)[0])
        b_left, b_right = shape_bounds(ordered[0]), shape_bounds(ordered[1])
        is_narrow_blade = max(b_left[2] - b_left[0], b_right[2] - b_right[0]) < 45.0
        parts_out = []
        for idx, (name, s) in enumerate(zip(("jaw_a", "jaw_b"), ordered[:2])):
            x1, y1, x2, y2 = shape_bounds(s)
            y_min = max(0, int(round((y1 - 22.0) * sy - top)))
            y_max = min(h, int(round((y2 + 22.0) * sy - top)))
            if is_narrow_blade:
                # Shape is already on the true razor blade! Cover coplanar jaw finger (outer lip + blade + inner block)
                bx_orig = 0.5 * (x1 + x2)
                if idx == 0:
                    xa = max(0, int(round((bx_orig - 75.0) * sx - left)))
                    xb = min(w, int(round((bx_orig + 135.0) * sx - left)))
                else:
                    xa = max(0, int(round((bx_orig - 135.0) * sx - left)))
                    xb = min(w, int(round((bx_orig + 55.0) * sx - left)))
                anchor_x = bx_orig * sx - left
            else:
                # Legacy wide inner-block annotation fallback
                if idx == 0:
                    xa = max(0, int(round((x1 - 42.0) * sx - left)))
                    xb = min(w, int(round((x2 + 16.0) * sx - left)))
                    anchor_x = (x1 - 21.0) * sx - left
                else:
                    xa = max(0, int(round((x1 - 16.0) * sx - left)))
                    xb = min(w, int(round((x2 + 42.0) * sx - left)))
                    anchor_x = (x2 + 21.0) * sx - left
            pmask = np.zeros((h, w), dtype=np.uint8)
            cv2.rectangle(pmask, (xa, y_min), (xb, y_max), 255, thickness=-1)
            mask = cv2.bitwise_or(mask, pmask)
            parts_out.append((name, pmask, np.array([anchor_x, 0.5 * (y1 + y2) * sy - top], dtype=np.float64)))
        return mask, parts_out

    if tcp_type == "tcp3":
        # Include both horizontal CNC metal blocks (excluding recessed left base bracket)
        ordered = sorted(shapes, key=lambda s: shape_bounds(s)[1])
        parts_out = []
        if len(ordered) == 2:
            top_b = shape_bounds(ordered[0])
            bot_b = shape_bounds(ordered[1])
            clean_x1 = top_b[0] if abs(bot_b[0] - top_b[0]) * sx > 10.0 else min(top_b[0], bot_b[0])
            for name, b in (("jaw_a", top_b), ("jaw_b", bot_b)):
                xa = max(0, int(round((clean_x1 + 25.0) * sx - left)))  # trim left seam to avoid base bleed
                xb = min(w, int(round(b[2] * sx - left + 20 * sx)))
                ya = max(0, int(round(b[1] * sy - top - 18 * sy)))
                yb = min(h, int(round(b[3] * sy - top + 18 * sy)))
                pmask = np.zeros((h, w), dtype=np.uint8)
                cv2.rectangle(pmask, (xa, ya), (xb, yb), 255, thickness=-1)
                mask = cv2.bitwise_or(mask, pmask)
                anchor = np.array([0.5 * (clean_x1 + b[2]) * sx - left, 0.5 * (b[1] + b[3]) * sy - top])
                parts_out.append((name, pmask, anchor))
            return mask, parts_out

    # Generic fallback: dilate union of foreground shapes
    mask = _rasterize_shapes(shapes, roi_xyxy, sx, sy)
    k = max(5, int(round(20 * sx)) | 1)
    mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return mask, None


def load_registration_template(
    image_path: Path | str,
    json_path: Path | str,
    use_coplanar_mask: bool = True,
) -> RegistrationTemplate:
    """Load a template image + LabelMe JSON into a ready-to-match RegistrationTemplate."""
    image_path = Path(image_path)
    json_path = Path(json_path)
    full_gray = imread_gray_unicode(image_path)
    ann = read_labelme_json(json_path)
    h, w = full_gray.shape[:2]
    sx, sy = scale_annotation_if_needed(ann, h, w)
    tcp_type = infer_tcp_type(ann, json_path)
    roi_xyxy = extract_search_roi(ann, h, w, sx=sx, sy=sy)
    left, top, right, bottom = roi_xyxy
    roi_gray = full_gray[top:bottom, left:right].copy()

    tcp_full, _ = extract_gt_tcp_from_labelme(ann, sx=sx, sy=sy, tcp_type=tcp_type)
    tcp_roi = tcp_full - np.array([left, top], dtype=np.float64)

    if not use_coplanar_mask:
        full_roi_mask = np.full(roi_gray.shape, 255, dtype=np.uint8)
        return RegistrationTemplate(
            tcp_type=tcp_type,
            image_path=image_path,
            full_gray=full_gray,
            roi_xyxy=roi_xyxy,
            roi_gray=roi_gray,
            coplanar_mask_roi=full_roi_mask,
            tcp_full=tcp_full,
            tcp_roi=tcp_roi,
            split_parts=None,
        )

    shapes = ann.get("shapes", [])
    explicit_masks = [s for s in shapes if s.get("label") == "coplanar_mask"]
    mask_a_shapes = [s for s in shapes if s.get("label") == "coplanar_mask_a"]
    mask_b_shapes = [s for s in shapes if s.get("label") == "coplanar_mask_b"]

    split_parts: Optional[List[JawPartTemplate]] = None
    if mask_a_shapes and mask_b_shapes:
        ma = _rasterize_shapes(mask_a_shapes, roi_xyxy, sx, sy)
        mb = _rasterize_shapes(mask_b_shapes, roi_xyxy, sx, sy)
        coplanar_mask = cv2.bitwise_or(ma, mb)

        def _part_anchor(lbl: str, fallback_mask: np.ndarray) -> np.ndarray:
            for s in shapes:
                if s.get("label") == lbl and s.get("shape_type") == "point":
                    return np.asarray(s["points"][0], dtype=np.float64) * np.array([sx, sy]) - np.array([left, top])
            ys, xs = np.nonzero(fallback_mask)
            return np.array([float(xs.mean()), float(ys.mean())], dtype=np.float64)

        pa = _part_anchor("tcp_a", ma)
        pb = _part_anchor("tcp_b", mb)
        split_parts = [JawPartTemplate("jaw_a", ma, pa), JawPartTemplate("jaw_b", mb, pb)]
        # If no explicit 'tcp' point was provided, tcp_roi is the midpoint of (tcp_a, tcp_b)
        if not any(s.get("label") in {"tcp", "tcp_center", "tcp_point"} for s in shapes):
            tcp_roi = 0.5 * (pa + pb)
            tcp_full = tcp_roi + np.array([left, top], dtype=np.float64)
    elif explicit_masks:
        coplanar_mask = _rasterize_shapes(explicit_masks, roi_xyxy, sx, sy)
    else:
        coplanar_mask, raw_parts = _auto_coplanar_mask_from_legacy_shapes(ann, tcp_type, roi_xyxy, sx, sy)
        if raw_parts is not None:
            split_parts = [JawPartTemplate(name, m, pt) for name, m, pt in raw_parts]
            if tcp_type == "tcp2" and not any(
                s.get("label") in {"tcp", "tcp2_blade"} for s in shapes
            ):
                tcp_roi = 0.5 * (split_parts[0].anchor_roi + split_parts[1].anchor_roi)
                tcp_full = tcp_roi + np.array([left, top], dtype=np.float64)

    kappa = float(ann.get("flags", {}).get("z_parallax_kappa", 0.0))
    return RegistrationTemplate(
        tcp_type=tcp_type,
        image_path=image_path,
        full_gray=full_gray,
        roi_xyxy=roi_xyxy,
        roi_gray=roi_gray,
        coplanar_mask_roi=coplanar_mask,
        tcp_full=tcp_full,
        tcp_roi=tcp_roi,
        split_parts=split_parts,
        z_parallax_kappa=kappa,
    )


def export_editable_labelme_template(
    src_image: Path | str,
    src_json: Path | str,
    dst_dir: Path | str,
) -> Path:
    """Create a starter LabelMe template JSON with explicit `tcp` point and `coplanar_mask`
    rectangles so the user can inspect/fine-tune it directly in LabelMe."""
    src_image = Path(src_image)
    src_json = Path(src_json)
    dst_dir = Path(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    tmpl = load_registration_template(src_image, src_json, use_coplanar_mask=True)
    ann = read_labelme_json(src_json)
    h, w = tmpl.full_gray.shape[:2]
    sx, sy = scale_annotation_if_needed(ann, h, w)
    inv_scale = np.array([1.0 / sx, 1.0 / sy], dtype=np.float64)
    left, top, _, _ = tmpl.roi_xyxy

    new_shapes = [s for s in ann.get("shapes", []) if s.get("label") == "search_roi"]
    tcp_orig = (tmpl.tcp_full * inv_scale).tolist()
    new_shapes.append({
        "label": "tcp",
        "points": [tcp_orig],
        "group_id": None,
        "description": "Reference TCP center on template",
        "shape_type": "point",
        "flags": {},
    })

    if tmpl.split_parts:
        for suffix, part in zip(("a", "b"), tmpl.split_parts):
            ys, xs = np.nonzero(part.mask_roi)
            p1 = ((np.array([xs.min() + left, ys.min() + top]) * inv_scale)).tolist()
            p2 = ((np.array([xs.max() + left, ys.max() + top]) * inv_scale)).tolist()
            new_shapes.append({
                "label": f"coplanar_mask_{suffix}",
                "points": [p1, p2],
                "group_id": None,
                "description": "Coplanar rigid jaw mask (exclude recessed screws/base)",
                "shape_type": "rectangle",
                "flags": {},
            })
            anchor_orig = ((part.anchor_roi + np.array([left, top])) * inv_scale).tolist()
            new_shapes.append({
                "label": f"tcp_{suffix}",
                "points": [anchor_orig],
                "group_id": None,
                "description": f"Reference point on jaw {suffix}",
                "shape_type": "point",
                "flags": {},
            })
    else:
        ys, xs = np.nonzero(tmpl.coplanar_mask_roi)
        p1 = ((np.array([xs.min() + left, ys.min() + top]) * inv_scale)).tolist()
        p2 = ((np.array([xs.max() + left, ys.max() + top]) * inv_scale)).tolist()
        new_shapes.append({
            "label": "coplanar_mask",
            "points": [p1, p2],
            "group_id": None,
            "description": "Coplanar front surface mask",
            "shape_type": "rectangle",
            "flags": {},
        })

    out_img = dst_dir / f"template_{tmpl.tcp_type}{src_image.suffix}"
    if src_image.resolve() != out_img.resolve():
        out_img.write_bytes(src_image.read_bytes())

    out_json = dst_dir / f"template_{tmpl.tcp_type}.json"
    out_payload = {
        "version": ann.get("version", "4.3.3"),
        "flags": {},
        "shapes": new_shapes,
        "imagePath": out_img.name,
        "imageData": None,
        "imageHeight": ann.get("imageHeight", h),
        "imageWidth": ann.get("imageWidth", w),
    }
    write_json(out_json, out_payload)
    return out_json
