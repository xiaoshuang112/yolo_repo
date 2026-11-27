from pathlib import Path
import ast
import fcntl
import hashlib
import json

import cv2
import numpy as np
import onnx
from ultralytics import YOLO

from prepare_round import CLASSES, DATASET, ROOT, VERSION


RUN = ROOT / "runs" / f"tcp_full_100_{VERSION}"
WEIGHTS = ROOT / "weights" / "yolo26n.pt"
EXPECTED_NAMES = {index: name for name, index in CLASSES.items()}


def evaluate(best, data, name):
    scores = YOLO(str(best)).val(data=str(data), imgsz=640, batch=4, workers=4, device=0,
                                 plots=False, project=str(RUN.parent / f"{RUN.name}_evaluation"), name=name)
    rows = {
        EXPECTED_NAMES[int(cls)]: {
            "precision": float(scores.box.p[i]),
            "recall": float(scores.box.r[i]),
            "mAP50": float(scores.box.ap50[i]),
            "mAP50_95": float(scores.box.ap[i]),
        }
        for i, cls in enumerate(scores.box.ap_class_index)
    }
    if set(rows) != set(CLASSES):
        raise RuntimeError("Validation did not measure every TCP class")
    return {"mAP50": float(scores.box.map50), "mAP50_95": float(scores.box.map), "classes": rows}


def image_tensor(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]
    scale = 640 / max(width, height)
    resized = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_LINEAR)
    top, left = (640 - resized.shape[0]) // 2, (640 - resized.shape[1]) // 2
    pixels = np.full((640, 640, 3), 114, dtype=np.uint8)
    pixels[top:top + resized.shape[0], left:left + resized.shape[1]] = resized[..., ::-1]
    return np.ascontiguousarray(pixels.transpose(2, 0, 1)[None], dtype=np.float32) / 255


def verify_onnx(export, split):
    model = onnx.load(export)
    onnx.checker.check_model(model)
    metadata = {row.key: row.value for row in model.metadata_props}
    if ast.literal_eval(metadata["names"]) != EXPECTED_NAMES or metadata.get("task") != "detect":
        raise RuntimeError("The exported model class order or task differs from the C++ contract")

    def tensor_shape(value):
        tensor = value.type.tensor_type
        if tensor.elem_type != onnx.TensorProto.FLOAT:
            raise RuntimeError("Expected FP32 model")
        return [dim.dim_value for dim in tensor.shape.dim]

    inputs, outputs = model.graph.input, model.graph.output
    if (len(inputs), len(outputs)) != (1, 1):
        raise RuntimeError("Expected a single model input and output")
    if tensor_shape(inputs[0]) != [1, 3, 640, 640] or tensor_shape(outputs[0]) != [1, 300, 6]:
        raise RuntimeError("The exported model does not satisfy the C++ tensor contract")
    if [(item.domain, item.version) for item in model.opset_import] != [("", 17)]:
        raise RuntimeError("The exported model uses an unexpected operator set")

    sample = next(row for row in split["samples"] if row["split"] == "val")
    params = {inputs[0].name: image_tensor(DATASET / sample["yolo_image"])}
    import onnxruntime as ort
    engine = ort.InferenceSession(str(export), providers=["CPUExecutionProvider"])
    evaluator = "ONNX Runtime " + ort.__version__
    result = engine.run([outputs[0].name], params)[0]
    if result.shape != (1, 300, 6) or result.dtype != np.float32 or not np.isfinite(result).all():
        raise RuntimeError("ONNX inference did not emit valid FP32 detection rows")
    with export.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(export), "sha256": digest, "input_shape": [1, 3, 640, 640],
            "output_shape": [1, 300, 6], "classes": EXPECTED_NAMES, "evaluator": evaluator,
            "smoke_top_confidence": float(result[0, :, 4].max())}


def main():
    if RUN.exists():
        raise RuntimeError(f"Run directory already exists: {RUN}")
    data = DATASET / "data.yaml"
    split = json.loads((DATASET / "split.json").read_text())
    old = ROOT / "runs/tcp_full_100_reviewed-merged-20261124T0127/weights/best.pt"
    prior_metrics = evaluate(old, data, "previous_model_same_validation")
    print("Prior model on this validation split:", json.dumps(prior_metrics), flush=True)
    print("Training YOLO26n on the updated reviewed capture groups", flush=True)
    YOLO(str(WEIGHTS)).train(data=str(data), epochs=100, patience=0,
                            imgsz=640, batch=4, workers=4, device=0, amp=False,
                            deterministic=False, seed=42,
                            mosaic=0.0, fliplr=0.0, flipud=0.0, translate=0.05, scale=0.15,
                            project=str(RUN.parent), name=RUN.name)
    best = RUN / "weights" / "best.pt"
    metrics = evaluate(best, data, "heldout_validation")
    export = Path(YOLO(str(best)).export(format="onnx", imgsz=640, device="cpu",
                                         dynamic=False, half=False, simplify=False,
                                         opset=17, nms=False, max_det=300))
    onnx_summary = verify_onnx(export, split)
    report = {"dataset": str(DATASET), "counts": split["counts"], "validation_groups": split["validation_groups"],
              "epochs_requested": 100, "initial_weights": str(WEIGHTS), "best_weights": str(best), "best_validation": metrics, "previous_model_same_validation": prior_metrics,
              "onnx": onnx_summary}
    (RUN / "training-summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    with (ROOT / "tools" / "tcp-training-gpu.lock").open("a") as gpu_lock:
        print("Waiting for the GPU training lock", flush=True)
        fcntl.flock(gpu_lock.fileno(), fcntl.LOCK_EX)
        main()
