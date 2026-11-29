"""Companion Track-B Converter: Unified Single-Box YOLO26n Dataset Builder.

Converts LabelMe annotations (e.g. `D:\\work\\光模块\\calibration\\tcp_roi400_labelme`) into
a unified 3-class Single-Box YOLO dataset (`0: tcp1`, `1: tcp2`, `2: tcp3`):
- `tcp1`: Reuses existing `tcp1_nozzle` concentric outer metal end-face box directly (0 rework).
- `tcp2`: Converts 2 `tcp2_blade` `line` annotations (or 1 spanning rectangle) into 1 spanning box
          whose left/right edges sit directly on the two razor blades.
- `tcp3`: Auto-merges existing `2 x tcp3_jaw_face` into 1 spanning box (aligning `xmin` to the
          clean upper jaw when bottom-left overexposure bleed > 10 px).
"""

from __future__ import annotations

import argparse
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import List, Tuple

import numpy as np
import yaml

from evaluate_registration import discover_labelme_pairs
from io_utils import (
    extract_search_roi,
    imread_bgr_unicode,
    imwrite_unicode,
    read_labelme_json,
    scale_annotation_if_needed,
    shape_bounds,
    write_json,
)

CLASSES = {"tcp1": 0, "tcp2": 1, "tcp3": 2}


def extract_unified_single_box(
    annotation: dict,
    tcp_type: str,
    sx: float = 1.0,
    sy: float = 1.0,
    allow_legacy_tcp2: bool = False,
) -> Tuple[float, float, float, float]:
    objs = [
        s for s in annotation.get("shapes", [])
        if s.get("label") != "search_roi" and not s.get("label", "").startswith("coplanar_mask")
    ]
    if tcp_type == "tcp1":
        if len(objs) != 1:
            raise ValueError(f"Expected 1 shape for tcp1, got {len(objs)}")
        x1, y1, x2, y2 = shape_bounds(objs[0])
        return x1 * sx, y1 * sy, x2 * sx, y2 * sy

    if tcp_type == "tcp2":
        labels = {s.get("label") for s in objs}
        if "tcp2_jaw_face" in labels and not allow_legacy_tcp2:
            raise ValueError(
                "Found legacy 'tcp2_jaw_face' (inner block); re-annotate TCP2 blades with 2 'tcp2_blade' lines "
                "or pass --allow-legacy-tcp2 for dry-run testing."
            )
        pts = np.vstack([np.asarray(s["points"], dtype=np.float64) for s in objs])
        return (
            float(pts[:, 0].min() * sx),
            float(pts[:, 1].min() * sy),
            float(pts[:, 0].max() * sx),
            float(pts[:, 1].max() * sy),
        )

    if tcp_type == "tcp3":
        if len(objs) == 1:
            x1, y1, x2, y2 = shape_bounds(objs[0])
            return x1 * sx, y1 * sy, x2 * sx, y2 * sy
        if len(objs) == 2:
            b0, b1 = shape_bounds(objs[0]), shape_bounds(objs[1])
            top_b, bot_b = sorted([b0, b1], key=lambda b: b[1])
            x1 = top_b[0] if abs(bot_b[0] - top_b[0]) * sx > 10.0 else min(top_b[0], bot_b[0])
            x2 = max(top_b[2], bot_b[2])
            return x1 * sx, top_b[1] * sy, x2 * sx, bot_b[3] * sy

    raise ValueError(f"Unsupported shapes for {tcp_type}: count={len(objs)}")


def infer_group_id(img_path: Path) -> str:
    m = re.match(r"(run_\d+)_P\d+", img_path.stem)
    if m:
        return m.group(1)
    m_cap = re.match(r"(capture_\d{8}_\d{4})", img_path.stem)
    if m_cap:
        return m_cap.group(1)
    return img_path.stem


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Unified 3-Class Single-Box YOLO Dataset")
    parser.add_argument("--data-dir", required=True, help="Source LabelMe directory")
    parser.add_argument("--output-dir", required=True, help="Output YOLO dataset directory")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--allow-legacy-tcp2", action="store_true",
                        help="Allow legacy tcp2_jaw_face union box for pipeline dry-runs")
    args = parser.parse_args()

    grouped = discover_labelme_pairs(Path(args.data_dir))
    if not grouped:
        raise SystemExit(f"No LabelMe pairs found in {args.data_dir}")

    out_dir = Path(args.output_dir)
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (out_dir / kind / split).mkdir(parents=True, exist_ok=True)

    counts = defaultdict(Counter)
    skipped = []
    manifest_rows = []

    for tcp_type, pairs in sorted(grouped.items()):
        by_group: dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
        for img_p, json_p in pairs:
            by_group[infer_group_id(img_p)].append((img_p, json_p))

        groups_sorted = sorted(by_group.items(), key=lambda kv: kv[0])
        val_groups = set()
        if len(groups_sorted) >= 2:
            target = max(1, round(len(pairs) * args.val_ratio))
            acc = 0
            for g_name, g_items in groups_sorted[::-1]:
                if acc < target and (len(pairs) - (acc + len(g_items))) >= 1:
                    val_groups.add(g_name)
                    acc += len(g_items)

        for idx, (img_p, json_p) in enumerate(pairs):
            ann = read_labelme_json(json_p)
            bgr = imread_bgr_unicode(img_p)
            h, w = bgr.shape[:2]
            sx, sy = scale_annotation_if_needed(ann, h, w)
            left, top, right, bottom = extract_search_roi(ann, h, w, sx=sx, sy=sy)
            cw, ch = right - left, bottom - top

            try:
                x1, y1, x2, y2 = extract_unified_single_box(
                    ann, tcp_type, sx=sx, sy=sy, allow_legacy_tcp2=args.allow_legacy_tcp2
                )
            except ValueError as exc:
                skipped.append({"image": str(img_p), "reason": str(exc)})
                continue

            x1 = float(np.clip(x1, left, right))
            x2 = float(np.clip(x2, left, right))
            y1 = float(np.clip(y1, top, bottom))
            y2 = float(np.clip(y2, top, bottom))
            if not (x2 > x1 and y2 > y1):
                skipped.append({"image": str(img_p), "reason": "Degenerate clipped box"})
                continue

            gid = infer_group_id(img_p)
            split = "val" if gid in val_groups else "train"
            stem = f"{tcp_type}_{idx:03d}_{img_p.stem}"
            img_rel = Path("images") / split / f"{stem}.png"
            lbl_rel = Path("labels") / split / f"{stem}.txt"

            imwrite_unicode(out_dir / img_rel, bgr[top:bottom, left:right])
            cx = (0.5 * (x1 + x2) - left) / cw
            cy = (0.5 * (y1 + y2) - top) / ch
            bw = (x2 - x1) / cw
            bh = (y2 - y1) / ch
            (out_dir / lbl_rel).write_text(
                f"{CLASSES[tcp_type]} {cx:.8f} {cy:.8f} {bw:.8f} {bh:.8f}\n", encoding="utf-8"
            )
            counts[split][tcp_type] += 1
            manifest_rows.append({
                "tcp": tcp_type,
                "group_id": gid,
                "split": split,
                "source_image": str(img_p),
                "search_roi_xyxy": [left, top, right, bottom],
                "yolo_image": img_rel.as_posix(),
                "yolo_labels": lbl_rel.as_posix(),
            })

    data_yaml = {
        "path": str(out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {idx: name for name, idx in CLASSES.items()},
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    summary = {
        "counts": {k: dict(v) for k, v in counts.items()},
        "skipped_count": len(skipped),
        "skipped": skipped[:20],
        "samples": manifest_rows,
    }
    write_json(out_dir / "single_box_split.json", summary)
    print(f"Prepared single-box dataset at {out_dir}: counts={summary['counts']}, skipped={len(skipped)}")


if __name__ == "__main__":
    main()
