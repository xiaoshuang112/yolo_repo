"""End-to-end Experiment Runner for Single-Template TCP Registration.

Subcommands:
1. `init-templates`      : Bootstrap editable LabelMe template files (`template_tcp1/2/3.json`)
                           from `D:\\work\\光模块\\calibration\\tcp_roi400_labelme`.
2. `benchmark-synthetic` : Controlled sub-pixel ground-truth benchmark on real TCP1/2/3 images
                           testing:
                           (a) Rigid pose + illumination/255-glare perturbation (`coarse` vs `edge_icp`)
                           (b) Non-coplanar 3D depth parallax (`no_mask` vs `coplanar_mask`)
                           (c) Variable gripper jaw stroke (`global_rigid` vs `split_jaw`)
3. `eval-dataset`        : Batch Zero-Shot evaluation over a full LabelMe directory, saving
                           `summary.json`, `per_sample.csv`, and visual diagnostic overlays.
"""

from __future__ import annotations

import argparse
import csv
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from geometry_refine import RegistrationResult, TemplateRegistrar
from io_utils import (
    extract_gt_tcp_from_labelme,
    extract_search_roi,
    imread_bgr_unicode,
    imread_gray_unicode,
    imwrite_unicode,
    infer_tcp_type,
    read_labelme_json,
    scale_annotation_if_needed,
    write_json,
)
from matchers import build_matcher
from template_spec import (
    RegistrationTemplate,
    export_editable_labelme_template,
    load_registration_template,
)


def discover_labelme_pairs(root: Path) -> Dict[str, List[Tuple[Path, Path]]]:
    """Scan `root` recursively for paired (<stem>.png/.jpg/.bmp, <stem>.json) grouped by tcp1/2/3."""
    grouped: Dict[str, List[Tuple[Path, Path]]] = defaultdict(list)
    exts = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")
    for json_file in sorted(root.rglob("*.json")):
        if json_file.name.startswith(("template_", "manifest", "split", "transfer", "summary", "metrics")):
            continue
        try:
            ann = read_labelme_json(json_file)
        except Exception:
            continue
        if "shapes" not in ann:
            continue
        img_file: Optional[Path] = None
        if ann.get("imagePath"):
            cand = json_file.parent / Path(ann["imagePath"]).name
            if cand.is_file():
                img_file = cand
        if img_file is None:
            for ext in exts:
                cand = json_file.with_suffix(ext)
                if cand.is_file():
                    img_file = cand
                    break
        if img_file is None:
            continue
        try:
            tcp_type = infer_tcp_type(ann, json_file)
        except ValueError:
            continue
        grouped[tcp_type].append((img_file, json_file))
    return dict(grouped)


def draw_diagnostic_overlay(
    qry_bgr: np.ndarray,
    tmpl: RegistrationTemplate,
    res: RegistrationResult,
    qry_roi_xyxy: Tuple[int, int, int, int],
    gt_full: Optional[np.ndarray] = None,
) -> np.ndarray:
    vis = qry_bgr.copy()
    ql, qt, qr, qb = qry_roi_xyxy
    cv2.rectangle(vis, (ql, qt), (qr - 1, qb - 1), (0, 180, 0), 2)

    if res.success:
        # Project template coplanar mask contours onto query image
        contours, _ = cv2.findContours(tmpl.coplanar_mask_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            pts = cnt.reshape(-1, 2).astype(np.float64)
            proj = (pts @ res.matrix_roi_to_roi[:, :2].T) + res.matrix_roi_to_roi[:, 2] + np.array([ql, qt])
            poly = np.round(proj).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [poly], isClosed=True, color=(255, 200, 0), thickness=2)

        # Coarse TCP (yellow small cross) & Final Refined TCP (cyan crosshair)
        cx0, cy0 = np.round(res.tcp_coarse_full).astype(int)
        cv2.drawMarker(vis, (int(cx0), int(cy0)), (0, 220, 255), cv2.MARKER_TILTED_CROSS, 16, 2)

        px, py = np.round(res.tcp_full).astype(int)
        cv2.drawMarker(vis, (int(px), int(py)), (255, 255, 0), cv2.MARKER_CROSS, 26, 2)
        cv2.circle(vis, (int(px), int(py)), 10, (255, 255, 0), 2)

    if gt_full is not None:
        gx, gy = np.round(gt_full).astype(int)
        cv2.drawMarker(vis, (int(gx), int(gy)), (60, 60, 255), cv2.MARKER_DIAMOND, 22, 2)

    return vis


def _summarize_errors(errors: List[float]) -> dict:
    if not errors:
        return {"count": 0}
    arr = np.asarray(errors, dtype=np.float64)
    return {
        "count": int(len(arr)),
        "mean_px": round(float(arr.mean()), 4),
        "median_px": round(float(np.median(arr)), 4),
        "p95_px": round(float(np.percentile(arr, 95)), 4),
        "max_px": round(float(arr.max()), 4),
    }


def cmd_init_templates(args: argparse.Namespace) -> None:
    grouped = discover_labelme_pairs(Path(args.data_dir))
    if not grouped:
        raise SystemExit(f"No LabelMe image/json pairs found under: {args.data_dir}")
    out_dir = Path(args.output_dir)
    created = {}
    for tcp_type, pairs in sorted(grouped.items()):
        img_path, json_path = pairs[0]
        out_json = export_editable_labelme_template(img_path, json_path, out_dir)
        created[tcp_type] = {"source_image": str(img_path), "template_json": str(out_json)}
    print(f"Created {len(created)} starter template(s) in {out_dir}:")
    for k, v in created.items():
        print(f"  {k}: {v['template_json']} (from {v['source_image']})")


def _apply_synthetic_test_case(
    tmpl: RegistrationTemplate,
    dx: float,
    dy: float,
    dtheta_deg: float,
    gain: float = 1.0,
    glare_strength: float = 0.0,
    bg_parallax_dx: float = 0.0,
    jaw_half_stroke_dx: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Synthesize a realistic query image from `tmpl` with known exact sub-pixel ground-truth TCP.

    Supports simulating:
    - Rigid pose change (dx, dy, dtheta_deg) around template TCP
    - Illumination gain + local specular 255 glare patch
    - Non-coplanar background parallax (`bg_parallax_dx` shifts outside `coplanar_mask` differently!)
    - Symmetrical gripper jaw opening/closing (`jaw_half_stroke_dx` moves jaw_a / jaw_b apart!)
    """
    h, w = tmpl.full_gray.shape[:2]
    left, top, right, bottom = tmpl.roi_xyxy
    full_mask = np.zeros((h, w), dtype=np.uint8)
    full_mask[top:bottom, left:right] = tmpl.coplanar_mask_roi

    center = tuple(tmpl.tcp_full.astype(float))
    # Forward transform mapping ref -> qry around template TCP
    rad = np.deg2rad(dtheta_deg)
    c, s = float(np.cos(rad)), float(np.sin(rad))
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    c_vec = tmpl.tcp_full.copy()
    t_fg = c_vec - rot @ c_vec + np.array([dx, dy], dtype=np.float64)
    mat_fg = np.hstack([rot, t_fg[:, None]])

    if abs(jaw_half_stroke_dx) > 1e-6 and tmpl.split_parts and len(tmpl.split_parts) == 2:
        # Move jaw_a by -jaw_half_stroke_dx and jaw_b by +jaw_half_stroke_dx along tool axis before rigid pose
        axis = tmpl.split_parts[1].anchor_roi - tmpl.split_parts[0].anchor_roi
        unit_axis = axis / max(float(np.linalg.norm(axis)), 1e-6)
        warped_fg = cv2.warpAffine(tmpl.full_gray, mat_fg, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        for sign, part in zip((-1.0, +1.0), tmpl.split_parts):
            pmask_full = np.zeros((h, w), dtype=np.uint8)
            pmask_full[top:bottom, left:right] = part.mask_roi
            shift_local = sign * jaw_half_stroke_dx * unit_axis
            t_part = c_vec - rot @ (c_vec - shift_local) + np.array([dx, dy], dtype=np.float64)
            mat_p = np.hstack([rot, t_part[:, None]])
            w_img = cv2.warpAffine(tmpl.full_gray, mat_p, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
            w_msk = cv2.warpAffine(pmask_full, mat_p, (w, h), flags=cv2.INTER_NEAREST)
            warped_fg = np.where(w_msk > 0, w_img, warped_fg)
        warped_mask = cv2.warpAffine(full_mask, mat_fg, (w, h), flags=cv2.INTER_NEAREST)
    else:
        warped_fg = cv2.warpAffine(tmpl.full_gray, mat_fg, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        warped_mask = cv2.warpAffine(full_mask, mat_fg, (w, h), flags=cv2.INTER_NEAREST)

    if abs(bg_parallax_dx) > 1e-6:
        # Simulate deeper Z-plane (screws / base bracket) translating with different parallax!
        mat_bg = mat_fg.copy()
        mat_bg[0, 2] += bg_parallax_dx
        warped_bg = cv2.warpAffine(tmpl.full_gray, mat_bg, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        alpha = cv2.GaussianBlur((warped_mask > 0).astype(np.float32), (7, 7), 1.5)
        comp = warped_fg.astype(np.float32) * alpha + warped_bg.astype(np.float32) * (1.0 - alpha)
    else:
        comp = warped_fg.astype(np.float32)

    comp = comp * gain
    if glare_strength > 0.0:
        # Add synthetic 255 specular highlight blob across one side of the tool
        yy, xx = np.ogrid[:h, :w]
        gx0 = c_vec[0] + dx - 40.0
        gy0 = c_vec[1] + dy + 50.0
        sigma2 = 2.0 * (95.0 ** 2)
        blob = glare_strength * 255.0 * np.exp(-((xx - gx0) ** 2 + (yy - gy0) ** 2) / sigma2)
        comp = comp + blob

    qry_gray = np.clip(np.round(comp), 0, 255).astype(np.uint8)
    gt_tcp = tmpl.tcp_full + np.array([dx, dy], dtype=np.float64)
    return qry_gray, gt_tcp


def cmd_benchmark_synthetic(args: argparse.Namespace) -> None:
    grouped = discover_labelme_pairs(Path(args.data_dir))
    if not grouped:
        raise SystemExit(f"No LabelMe image/json pairs found under: {args.data_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matcher = build_matcher(args.matcher)
    rng = np.random.default_rng(42)

    report = {"matcher": args.matcher, "trials_per_tcp": args.trials, "experiments": {}}

    for tcp_type, pairs in sorted(grouped.items()):
        img_path, json_path = pairs[0]
        tmpl_masked = load_registration_template(img_path, json_path, use_coplanar_mask=True)
        tmpl_unmasked = load_registration_template(img_path, json_path, use_coplanar_mask=False)

        # Scale synthetic shifts proportionally if sample image was downscaled vs JSON imageWidth
        ann = read_labelme_json(json_path)
        sx, _ = scale_annotation_if_needed(ann, tmpl_masked.full_gray.shape[0], tmpl_masked.full_gray.shape[1])

        reg_coarse = TemplateRegistrar(tmpl_masked, matcher, refine_mode="none")
        reg_icp = TemplateRegistrar(tmpl_masked, matcher, refine_mode="edge_icp")
        reg_nomask_icp = TemplateRegistrar(tmpl_unmasked, matcher, refine_mode="edge_icp")
        reg_split = TemplateRegistrar(tmpl_masked, matcher, refine_mode="edge_icp", split_jaw_mode=True)

        err_coarse, err_icp = [], []
        err_parallax_nomask, err_parallax_masked = [], []
        err_stroke_global, err_stroke_split = [], []

        for t_idx in range(args.trials):
            dx = float(rng.uniform(-35.0, 35.0) * sx)
            dy = float(rng.uniform(-35.0, 35.0) * sx)
            dtheta = float(rng.uniform(-3.5, 3.5))
            gain = float(rng.uniform(0.82, 1.18))
            glare = float(rng.choice([0.0, 0.35, 0.65]))

            # (A) Rigid + Illumination + Specular Glare test
            qry_a, gt_a = _apply_synthetic_test_case(tmpl_masked, dx, dy, dtheta, gain=gain, glare_strength=glare)
            r_c = reg_coarse.register(qry_a)
            r_i = reg_icp.register(qry_a)
            if r_c.success:
                err_coarse.append(float(np.linalg.norm(r_c.tcp_full - gt_a)) / sx)
            if r_i.success:
                err_icp.append(float(np.linalg.norm(r_i.tcp_full - gt_a)) / sx)
                if t_idx == 0:
                    vis = draw_diagnostic_overlay(
                        cv2.cvtColor(qry_a, cv2.COLOR_GRAY2BGR), tmpl_masked, r_i, tmpl_masked.roi_xyxy, gt_a
                    )
                    imwrite_unicode(out_dir / f"vis_syn_{tcp_type}_glare.png", vis)

            # (B) 3D Non-Coplanar Depth Parallax test (background screws shift by +22 orig px relative to blade!)
            qry_b, gt_b = _apply_synthetic_test_case(
                tmpl_masked, dx, dy, dtheta * 0.5, gain=1.0, bg_parallax_dx=22.0 * sx
            )
            r_nm = reg_nomask_icp.register(qry_b)
            r_mk = reg_icp.register(qry_b)
            if r_nm.success:
                err_parallax_nomask.append(float(np.linalg.norm(r_nm.tcp_full - gt_b)) / sx)
            if r_mk.success:
                err_parallax_masked.append(float(np.linalg.norm(r_mk.tcp_full - gt_b)) / sx)

            # (C) Variable Jaw Stroke test (only applicable to 2-jaw grippers tcp2 / tcp3)
            if tmpl_masked.split_parts:
                stroke_dx = float(rng.uniform(-16.0, 16.0) * sx)
                qry_c, gt_c = _apply_synthetic_test_case(
                    tmpl_masked, dx * 0.5, dy * 0.5, dtheta * 0.4, jaw_half_stroke_dx=stroke_dx
                )
                r_gl = reg_icp.register(qry_c)
                r_sp = reg_split.register(qry_c)
                if r_gl.success:
                    err_stroke_global.append(float(np.linalg.norm(r_gl.tcp_full - gt_c)) / sx)
                if r_sp.success:
                    err_stroke_split.append(float(np.linalg.norm(r_sp.tcp_full - gt_c)) / sx)

        tcp_summary = {
            "source_image": img_path.name,
            "scale_to_4024_space": round(1.0 / sx, 4),
            "exp_A_rigid_and_glare_4k_px": {
                "coarse_only": _summarize_errors(err_coarse),
                "coarse_plus_edge_icp": _summarize_errors(err_icp),
            },
            "exp_B_3d_parallax_22px_4k_px": {
                "without_coplanar_mask": _summarize_errors(err_parallax_nomask),
                "with_coplanar_mask": _summarize_errors(err_parallax_masked),
            },
        }
        if tmpl_masked.split_parts:
            tcp_summary["exp_C_variable_jaw_stroke_4k_px"] = {
                "single_global_rigid": _summarize_errors(err_stroke_global),
                "split_dual_jaw_rigid": _summarize_errors(err_stroke_split),
            }
        report["experiments"][tcp_type] = tcp_summary

    out_json = out_dir / "synthetic_benchmark_summary.json"
    write_json(out_json, report)
    import json
    print(json.dumps(report, ensure_ascii=False, indent=2))


def cmd_eval_dataset(args: argparse.Namespace) -> None:
    grouped = discover_labelme_pairs(Path(args.data_dir))
    if not grouped:
        raise SystemExit(f"No LabelMe image/json pairs found under: {args.data_dir}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    matcher = build_matcher(args.matcher)

    templates: Dict[str, RegistrationTemplate] = {}
    if args.template_dir:
        tdir = Path(args.template_dir)
        for tcp_type in grouped:
            t_json = tdir / f"template_{tcp_type}.json"
            if t_json.is_file():
                ann = read_labelme_json(t_json)
                t_img = tdir / ann["imagePath"]
                templates[tcp_type] = load_registration_template(t_img, t_json, use_coplanar_mask=not args.no_mask)

    summary = {"matcher": args.matcher, "refine": args.refine, "by_tcp": {}}
    csv_rows = []

    for tcp_type, pairs in sorted(grouped.items()):
        if tcp_type not in templates:
            templates[tcp_type] = load_registration_template(
                pairs[0][0], pairs[0][1], use_coplanar_mask=not args.no_mask
            )
        tmpl = templates[tcp_type]
        registrar = TemplateRegistrar(
            tmpl,
            matcher,
            allow_scale=args.allow_scale,
            refine_mode=args.refine,
            split_jaw_mode=args.split_jaws,
            z_parallax_kappa=args.z_parallax_kappa,
        )

        errs_coarse, errs_final, errs_verified_final, latencies_ms = [], [], [], []
        success_cnt = 0

        for idx, (img_path, json_path) in enumerate(pairs):
            qry_gray = imread_gray_unicode(img_path)
            ann = read_labelme_json(json_path)
            sx, sy = scale_annotation_if_needed(ann, qry_gray.shape[0], qry_gray.shape[1])
            qry_roi = extract_search_roi(ann, qry_gray.shape[0], qry_gray.shape[1], sx=sx, sy=sy)
            gt_tcp, gt_note = extract_gt_tcp_from_labelme(ann, sx=sx, sy=sy, tcp_type=tcp_type)

            t0 = time.perf_counter()
            res = registrar.register(qry_gray, qry_roi_xyxy=qry_roi)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(dt_ms)

            # Report error normalized to full 4024x3036 sensor pixels
            err_c = float(np.linalg.norm((res.tcp_coarse_full - gt_tcp) / np.array([sx, sy]))) if res.success else -1.0
            err_f = float(np.linalg.norm((res.tcp_full - gt_tcp) / np.array([sx, sy]))) if res.success else -1.0
            if res.success:
                success_cnt += 1
                errs_coarse.append(err_c)
                errs_final.append(err_f)
                if gt_note != "legacy_tcp2_inner_block_approx" and img_path != tmpl.image_path:
                    errs_verified_final.append(err_f)

            csv_rows.append({
                "tcp": tcp_type,
                "image": img_path.name,
                "success": int(res.success),
                "pred_x": round(float(res.tcp_full[0] / sx), 3),
                "pred_y": round(float(res.tcp_full[1] / sy), 3),
                "gt_x": round(float(gt_tcp[0] / sx), 3),
                "gt_y": round(float(gt_tcp[1] / sy), 3),
                "gt_source": gt_note,
                "coarse_err_px": round(err_c, 4),
                "final_err_px": round(err_f, 4),
                "angle_deg": round(res.angle_deg, 4),
                "inliers": res.num_inliers,
                "icp_inliers": res.edge_icp_inliers,
                "latency_ms": round(dt_ms, 2),
            })

            if idx < args.max_vis:
                vis = draw_diagnostic_overlay(
                    imread_bgr_unicode(img_path), tmpl, res, qry_roi, gt_full=gt_tcp
                )
                imwrite_unicode(out_dir / "vis" / f"{tcp_type}_{idx:03d}_{img_path.stem}.png", vis)

        summary["by_tcp"][tcp_type] = {
            "total_samples": len(pairs),
            "template_image": tmpl.image_path.name,
            "z_parallax_kappa": registrar.z_parallax_kappa,
            "success_rate": round(success_cnt / max(len(pairs), 1), 4),
            "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
            "coarse_error_all_4k_px": _summarize_errors(errs_coarse),
            "final_error_all_4k_px": _summarize_errors(errs_final),
            "final_error_heldout_verified_gt_4k_px": _summarize_errors(errs_verified_final),
        }

    csv_path = out_dir / "per_sample_metrics.csv"
    if csv_rows:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
            writer.writeheader()
            writer.writerows(csv_rows)

    write_json(out_dir / "eval_summary.json", summary)
    import json
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Zero-Shot Neural & Edge-ICP Registration Experiments for Robotic TCPs")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-templates", help="Create editable LabelMe templates from dataset")
    p_init.add_argument("--data-dir", required=True, help="Root folder of LabelMe images + JSONs")
    p_init.add_argument("--output-dir", required=True, help="Output folder for template_tcp1/2/3.json")
    p_init.set_defaults(func=cmd_init_templates)

    p_syn = sub.add_parser("benchmark-synthetic", help="Run controlled sub-pixel warp/glare/parallax benchmark")
    p_syn.add_argument("--data-dir", required=True, help="Folder containing at least 1 sample pair per TCP")
    p_syn.add_argument("--output-dir", required=True, help="Directory for JSON report and visual overlays")
    p_syn.add_argument("--matcher", default="edge_template",
                       choices=["loftr", "xfeat_star", "edge_template", "akaze", "sift"])
    p_syn.add_argument("--trials", type=int, default=20, help="Number of random trials per TCP")
    p_syn.set_defaults(func=cmd_benchmark_synthetic)

    p_eval = sub.add_parser("eval-dataset", help="Batch-evaluate single-template registration on LabelMe dataset")
    p_eval.add_argument("--data-dir", required=True, help="Root folder (e.g. D:\\work\\光模块\\calibration\\tcp_roi400_labelme)")
    p_eval.add_argument("--template-dir", default=None, help="Optional folder with custom template_tcp1/2/3.json")
    p_eval.add_argument("--output-dir", required=True, help="Directory for CSV, summary JSON, and vis/")
    p_eval.add_argument("--matcher", default="loftr",
                        choices=["loftr", "xfeat_star", "edge_template", "akaze", "sift"])
    p_eval.add_argument("--refine", default="edge_icp", choices=["edge_icp", "ecc", "none"])
    p_eval.add_argument("--allow-scale", action="store_true", help="Use 4-DoF Similarity instead of 3-DoF Rigid")
    p_eval.add_argument("--split-jaws", action="store_true", help="Register left/right (or top/bottom) jaws independently")
    p_eval.add_argument("--z-parallax-kappa", type=float, default=None,
                        help="3D step-height parallax factor dZ/Z_tip (e.g. 0.0185 for TCP2 protruding blades)")
    p_eval.add_argument("--no-mask", action="store_true", help="Ablation: disable coplanar mask")
    p_eval.add_argument("--max-vis", type=int, default=15, help="Max visual overlays saved per TCP")
    p_eval.set_defaults(func=cmd_eval_dataset)
    return p


if __name__ == "__main__":
    parser = build_parser()
    cli_args = parser.parse_args()
    cli_args.func(cli_args)
