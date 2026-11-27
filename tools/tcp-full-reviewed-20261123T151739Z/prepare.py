from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
import hashlib
import json
import math
import tempfile

import cv2
import numpy as np
import yaml


ROOT = Path("/mnt/harddisk/yolo26n-training")
VERSION = "reviewed-20261123T151739Z"
BASE = ROOT / "datasets" / "tcp_labelme"
DATASET = ROOT / "datasets" / f"tcp_labelme_yolo_full_{VERSION}"
ARCHIVE_HASH = "9b1c0b177b1693ba2b30aa1bb274a4876aef097391ba05491c12cd64a24b6367"
EXPECTED_COUNTS = {"tcp1": 43, "tcp2": 51, "tcp3": 59}
CLASSES = {"tcp1_nozzle": 0, "tcp2_jaw_face": 1, "tcp3_jaw_face": 2}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def reviewed_root():
    if not (BASE / "current").is_symlink():
        raise RuntimeError("The reviewed dataset has not been published")
    source = (BASE / "current").resolve(strict=True)
    if source != BASE / VERSION:
        raise RuntimeError(f"Expected dataset {VERSION}, found {source.name}")
    transfer = read_json(source / "transfer.json")
    if (transfer["version"], transfer["archive_sha256"], transfer["counts"],
            transfer["verified_png_and_labelme"]) != (VERSION, ARCHIVE_HASH, EXPECTED_COUNTS, 306):
        raise RuntimeError("The transfer record does not match the expected reviewed data")
    return source


def checked_bytes(source, row, kind):
    rel = Path(row[kind])
    if len(rel.parts) != 2 or rel.parts[0] != row["tcp"] or rel.name in {".", ".."}:
        raise ValueError(f"Unexpected {kind} path: {rel}")
    contents = (source / rel).read_bytes()
    expected = row[f"{kind}_sha256"]
    if hashlib.sha256(contents).hexdigest() != expected:
        raise ValueError(f"Changed {kind}: {rel}")
    return contents


def validation_groups(samples):
    # This reviewed archive contains no exact duplicates. Refuse duplicates if
    # the captured source changes rather than allow a duplicate across splits.
    hashes = [row["image_sha256"] for row in samples]
    if len(set(hashes)) != len(hashes):
        raise ValueError("Duplicate source images require a grouped split")
    groups = defaultdict(list)
    for row in samples:
        groups[row["group_id"]].append(row)
    by_tcp = defaultdict(list)
    for group, rows in groups.items():
        tcp = {row["tcp"] for row in rows}
        if len(tcp) != 1:
            raise ValueError(f"Mixed class capture group: {group}")
        by_tcp[tcp.pop()].append((group, len(rows)))
    validation = set()
    for tcp, choices in by_tcp.items():
        options = (
            (sum(count for _, count in held_out), tuple(name for name, _ in held_out))
            for size in range(1, len(choices))
            for held_out in combinations(sorted(choices), size)
        )
        target = EXPECTED_COUNTS[tcp] * 0.2
        val_count, selected = min(options, key=lambda item: (abs(item[0] - target), len(item[1]), item[1]))
        if not 0 < val_count < EXPECTED_COUNTS[tcp]:
            raise ValueError(f"No valid capture-group split for {tcp}")
        validation.update(selected)
    return validation


def corners(shape):
    points = np.asarray(shape["points"], dtype=float)
    if shape["shape_type"] != "rectangle" or points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError(f"Invalid rectangle for {shape['label']}")
    return *points.min(axis=0), *points.max(axis=0)


def convert_sample(source, row, staging, split, index):
    image_raw = checked_bytes(source, row, "image")
    annotation = json.loads(checked_bytes(source, row, "labelme").decode("utf-8-sig"))
    if annotation["checked"] is not True or annotation["imagePath"] != Path(row["image"]).name:
        raise ValueError(f"Annotation is not the reviewed image pair: {row['image']}")
    image = cv2.imdecode(np.frombuffer(image_raw, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (row["height"], row["width"]):
        raise ValueError(f"Decoded image shape differs from manifest: {row['image']}")
    shapes = annotation["shapes"]
    xmin, ymin, xmax, ymax = corners(next(shape for shape in shapes if shape["label"] == "search_roi"))
    left, top = max(0, math.floor(xmin)), max(0, math.floor(ymin))
    right, bottom = min(row["width"], math.ceil(xmax) + 1), min(row["height"], math.ceil(ymax) + 1)
    width, height = right - left, bottom - top
    if width <= 0 or height <= 0:
        raise ValueError(f"Empty search ROI: {row['image']}")
    boxes = []
    for shape in shapes:
        label = shape["label"]
        if label == "search_roi":
            continue
        x1, y1, x2, y2 = corners(shape)
        if not (left <= x1 < x2 <= right and top <= y1 < y2 <= bottom):
            raise ValueError(f"Object box lies outside the search ROI: {row['image']}")
        boxes.append((CLASSES[label], (x1 + x2 - 2 * left) / (2 * width),
                      (y1 + y2 - 2 * top) / (2 * height), (x2 - x1) / width, (y2 - y1) / height))
    if len(boxes) != (1 if row["tcp"] == "tcp1" else 2):
        raise ValueError(f"Unexpected object-label count: {row['image']}")
    basename = f"{row['tcp']}_{index:03d}_{Path(row['image']).stem}"
    output = Path("images") / split / f"{basename}.png"
    labels = Path("labels") / split / f"{basename}.txt"
    crop = image[top:bottom, left:right]
    if not cv2.imwrite(str(staging / output), crop, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Could not write {output}")
    (staging / labels).write_text("".join(
        f"{box[0]} " + " ".join(f"{v:.8f}" for v in box[1:]) + "\n" for box in boxes
    ), encoding="utf-8")
    return {**row, "split": split, "search_roi_xyxy": [left, top, right, bottom],
            "yolo_image": output.as_posix(), "yolo_labels": labels.as_posix()}


def main():
    source = reviewed_root()
    manifest = read_json(source / "manifest.json")
    actual = Counter(row["tcp"] for row in manifest["samples"])
    if manifest["version"] != VERSION or actual != EXPECTED_COUNTS:
        raise ValueError("Published manifest does not match the expected reviewed sample counts")
    if DATASET.exists():
        info = read_json(DATASET / "split.json")
        if info["archive_sha256"] != ARCHIVE_HASH or info["counts"] != {
                "train": {"tcp1": 34, "tcp2": 42, "tcp3": 50},
                "val": {"tcp1": 9, "tcp2": 9, "tcp3": 9}}:
            raise RuntimeError(f"Existing dataset does not match the verified split: {DATASET}")
        print(DATASET, flush=True)
        return
    holdout = validation_groups(manifest["samples"])
    staging = Path(tempfile.mkdtemp(prefix=f".staging_{DATASET.name}_", dir=DATASET.parent))
    for kind in ("images", "labels"):
        for split in ("train", "val"):
            (staging / kind / split).mkdir(parents=True)
    counts = defaultdict(Counter)
    samples = []
    for index, row in enumerate(manifest["samples"]):
        split = "val" if row["group_id"] in holdout else "train"
        samples.append(convert_sample(source, row, staging, split, index))
        counts[split][row["tcp"]] += 1
    if set(counts["train"]) != set(EXPECTED_COUNTS) or set(counts["val"]) != set(EXPECTED_COUNTS):
        raise ValueError("Both splits must contain every TCP class")
    config = {"path": str(DATASET), "train": "images/train", "val": "images/val",
              "names": {idx: label for label, idx in CLASSES.items()}}
    (staging / "data.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    report = {"version": VERSION, "archive_sha256": ARCHIVE_HASH, "source": str(source),
              "counts": dict(counts), "validation_groups": sorted(holdout), "samples": samples}
    (staging / "split.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    staging.rename(DATASET)
    print(json.dumps({"dataset": str(DATASET), "counts": dict(counts), "validation_groups": sorted(holdout)}), flush=True)


if __name__ == "__main__":
    main()
